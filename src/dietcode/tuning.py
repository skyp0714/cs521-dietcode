"""Joint tuner (DietCode §3.3), a per-shape tuner baseline, and kernel-set selection.

Joint tuning: every shape searches the same config space and trains the SAME cost
model, so a measurement on one shape improves predictions for all shapes.

    1. Seed      measure every config on a few shapes (different K-step counts), fit.
    2. Rounds    for every shape, rank configs by predicted latency; measure the top
                 few not yet measured there, plus a few random pairs; refit.
    3. Stop      when the budget is spent, or the predicted best config of every shape
                 has not changed for ``patience`` rounds and nothing near the top is
                 left to measure.
    4. Select    a small kernel set (<= 8) for the dispatcher, greedily, over every
                 shape the dispatcher may see (predictions only).

The per-shape tuner (Ansor / Triton-autotune analogue) tunes each shape on its own:
with the same measurement function and an equal share of the budget, it measures
configs in random order and keeps the fastest. Our cost model learns per-config
parameters, so a model trained on one shape cannot rank configs that shape has not
measured; random order is therefore the fair per-shape search.

Measurements come from a ``Measure`` callable: ``GpuMeasurer`` runs kernels, and
``TableMeasurer`` replays a complete measurement table for offline simulation.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Callable, Iterable, Mapping, Sequence

from .contracts import KernelConfig, Problem
from .cost_model import (
    DietCodePredictor, ModelSpec, Sample, alignment_class, config_key, fit,
)


@dataclass(frozen=True)
class Measurement:
    sample: Sample | None       # None: unsupported, failed to compile, or wrong result
    n_spills: int = 0
    seconds: float = 0.0        # GPU time spent (compile + timing)
    compiled: bool = False      # this call compiled a new kernel variant


Pair = tuple[Problem, KernelConfig]
Measure = Callable[[Problem, KernelConfig], Measurement]


@dataclass
class TuneResult:
    model: DietCodePredictor | None
    samples: dict = field(default_factory=dict)      # Pair -> Sample
    attempted: set = field(default_factory=set)      # Pairs measured (ok or not)
    excluded: set = field(default_factory=set)       # configs dropped (failed or spilled)
    measurements: int = 0
    failures: int = 0
    compiles: int = 0
    seconds: float = 0.0
    rounds: list = field(default_factory=list)       # one dict per round

    def record(self, pair: Pair, m: Measurement) -> None:
        self.attempted.add(pair)
        self.measurements += 1
        self.seconds += m.seconds
        self.compiles += m.compiled
        if m.sample is None:
            self.failures += 1
            self.excluded.add(pair[1])
        elif m.n_spills > 0:
            self.excluded.add(pair[1])  # slow and badly predicted; never the best in our data
        else:
            self.samples[pair] = m.sample

    def usable_samples(self) -> list[Sample]:
        return [s for (_, c), s in self.samples.items() if c not in self.excluded]


# ---------------------------------------------------------------- joint tuner


def _seed_pairs(shapes: Sequence[Problem], configs: Sequence[KernelConfig], per_config: int,
                rng: random.Random) -> list[Pair]:
    """Every config on ``per_config`` shapes, spread evenly over shapes, with distinct
    K-step counts where possible (a config needs two to learn its per-tile cost alpha)."""
    order = list(shapes)
    rng.shuffle(order)
    pairs = []
    for i, config in enumerate(configs):
        start = (i * per_config) % len(order)
        chosen, k_steps = [], set()
        for j in range(len(order)):
            shape = order[(start + j) % len(order)]
            steps = math.ceil(shape.k / config.block_k)
            if steps not in k_steps:
                chosen.append(shape)
                k_steps.add(steps)
                if len(chosen) == per_config:
                    break
        for j in range(len(order)):  # all shapes share one K-step count: fill in order
            if len(chosen) == min(per_config, len(order)):
                break
            if order[(start + j) % len(order)] not in chosen:
                chosen.append(order[(start + j) % len(order)])
        pairs += [(shape, config) for shape in chosen]
    return pairs


def best_configs(model: DietCodePredictor, shapes: Iterable[Problem], configs: Iterable[KernelConfig],
                 excluded: set = frozenset()) -> dict[Problem, KernelConfig]:
    """The config the dispatcher would pick for each shape: lowest predicted latency."""
    usable = [c for c in configs if c not in excluded and model.knows(c)]
    return {s: min(usable, key=lambda c: model.predict_us(s, c)) for s in shapes}


def joint_tune(shapes: Sequence[Problem], configs: Sequence[KernelConfig], measure: Measure,
               limits: Mapping[str, int], *, budget: int, seed_per_config: int = 2, top_k: int = 2,
               window: int = 8, explore: float = 0.1, patience: int = 2, max_rounds: int = 100,
               spec: ModelSpec = ModelSpec(), rng_seed: int = 0,
               on_round: Callable[[int, TuneResult], dict] | None = None) -> TuneResult:
    """Tune all ``shapes`` together; returns the final model and everything measured.

    Each round, per shape, the ``top_k`` best-predicted configs among the first
    ``window`` that are not yet measured on that shape are measured, plus
    ``explore`` x that many random unmeasured pairs. ``on_round`` (used by the
    simulation to score against the full table) returns extra fields for the log.
    """
    rng = random.Random(rng_seed)
    shapes, configs = list(dict.fromkeys(shapes)), list(dict.fromkeys(configs))
    result = TuneResult(model=None)

    def run(pairs: Iterable[Pair]) -> int:
        done = 0
        for pair in pairs:
            if result.measurements >= budget:
                break
            if pair in result.attempted or pair[1] in result.excluded:
                continue
            result.record(pair, measure(*pair))
            done += 1
        return done

    def refit() -> None:
        samples = result.usable_samples()
        result.model = fit(samples, limits, spec) if samples else None

    def log(round_index: int, measured: int, changed: int) -> None:
        entry = {"round": round_index, "measured_this_round": measured, "changed_picks": changed,
                 "measurements": result.measurements, "compiles": result.compiles,
                 "seconds": result.seconds, "excluded": len(result.excluded)}
        if on_round is not None:
            entry.update(on_round(round_index, result))
        result.rounds.append(entry)

    order = list(configs)
    rng.shuffle(order)
    run(_seed_pairs(shapes, order, seed_per_config, rng))
    refit()
    if result.model is None:
        return result
    picks = best_configs(result.model, shapes, configs, result.excluded)
    log(0, result.measurements, len(shapes))

    stable = 0
    for round_index in range(1, max_rounds + 1):
        if result.measurements >= budget:
            break
        batch = []
        usable = [c for c in configs if c not in result.excluded and result.model.knows(c)]
        for shape in shapes:
            ranked = sorted(usable, key=lambda c: result.model.predict_us(shape, c))[:window]
            batch += [(shape, c) for c in ranked if (shape, c) not in result.attempted][:top_k]
        frontier = len(batch)
        if explore > 0:
            pool = [(s, c) for s in shapes for c in usable if (s, c) not in result.attempted]
            batch += rng.sample(pool, min(len(pool), math.ceil(explore * max(frontier, 1))))
        measured = run(batch)
        refit()
        new_picks = best_configs(result.model, shapes, configs, result.excluded)
        changed = sum(new_picks[s] != picks[s] for s in shapes)
        picks = new_picks
        log(round_index, measured, changed)
        stable = stable + 1 if changed == 0 else 0
        if measured == 0 or (stable >= patience and frontier == 0) or stable >= patience + 2:
            break
    return result


# ---------------------------------------------------------------- per-shape baseline


def per_shape_tune(shapes: Sequence[Problem], configs: Sequence[KernelConfig], measure: Measure, *,
                   budget: int, rng_seed: int = 0,
                   on_round: Callable[[int, dict, TuneResult], dict] | None = None
                   ) -> tuple[dict[Problem, KernelConfig], TuneResult]:
    """Tune each shape independently, round-robin with equal budget per shape.

    Each shape measures configs in its own random order; its pick is the fastest
    measured. Returns (pick per shape, log). ``on_round`` gets the current picks.
    """
    rng = random.Random(rng_seed)
    shapes = list(dict.fromkeys(shapes))
    orders = {s: rng.sample(list(configs), len(configs)) for s in shapes}
    best: dict[Problem, tuple[float, KernelConfig]] = {}
    result = TuneResult(model=None)
    for round_index in range(len(configs)):
        if result.measurements >= budget:
            break
        for shape in shapes:
            if result.measurements >= budget:
                break
            pair = (shape, orders[shape][round_index])
            m = measure(*pair)
            result.record(pair, m)
            if m.sample is not None and (shape not in best or m.sample.latency_us < best[shape][0]):
                best[shape] = (m.sample.latency_us, pair[1])
        if on_round is not None and len(best) == len(shapes):
            result.rounds.append({"round": round_index, "measurements": result.measurements,
                                  "seconds": result.seconds,
                                  **on_round(round_index, {s: c for s, (_, c) in best.items()}, result)})
    return {s: c for s, (_, c) in best.items()}, result


# ---------------------------------------------------------------- kernel set


def select_kernel_set(model: DietCodePredictor, shapes: Sequence[Problem], configs: Iterable[KernelConfig], *,
                      max_size: int = 8, min_gain: float = 0.01, excluded: set = frozenset()
                      ) -> list[KernelConfig]:
    """Greedily pick configs so that, for every shape, the set's best predicted config is
    close to the best predicted config overall.

    Score = sum over shapes of log(best-in-set / best-overall), so a 2x slowdown counts
    the same on a 2 us BMM as on a 200 us GEMM. "Best in set" uses predictions, exactly
    as the dispatcher picks. Stops at ``max_size`` or when the next config improves the
    geometric-mean slowdown by less than ``min_gain``.
    """
    usable = [c for c in configs if c not in excluded and model.knows(c)]
    pred = [[model.predict_us(s, c) for c in usable] for s in shapes]
    best = [min(row) for row in pred]
    current = [math.inf] * len(shapes)
    chosen: list[int] = []
    previous = math.inf
    while len(chosen) < min(max_size, len(usable)):
        scores = {}
        for j in range(len(usable)):
            if j not in chosen:
                scores[j] = sum(math.log(min(cur, row[j]) / b) for cur, row, b in zip(current, pred, best))
        j = min(scores, key=scores.get)
        if chosen and (previous - scores[j]) / len(shapes) < math.log1p(min_gain):
            break
        chosen.append(j)
        previous = scores[j]
        current = [min(cur, row[j]) for cur, row in zip(current, pred)]
    return [usable[j] for j in chosen]


# ---------------------------------------------------------------- measurement sources


class TableMeasurer:
    """Replays a complete measurement table: tuning without a GPU (offline simulation).

    ``seconds`` per measurement = ``timing_seconds`` + the table's median compile time
    when this call is the first for its (config, alignment pattern) variant.
    """

    def __init__(self, samples: Mapping[Pair, Sample], spills: Mapping[Pair, int],
                 compile_seconds: float, timing_seconds: float = 0.05):
        self.samples, self.spills = dict(samples), dict(spills)
        self.compile_seconds, self.timing_seconds = compile_seconds, timing_seconds
        self._compiled: set = set()
        self.best: dict[Problem, float] = {}
        for (problem, _), s in self.samples.items():
            self.best[problem] = min(self.best.get(problem, math.inf), s.latency_us)

    def reset(self) -> None:
        self._compiled.clear()

    def __call__(self, problem: Problem, config: KernelConfig) -> Measurement:
        variant = (config, alignment_class(problem))
        compiled = variant not in self._compiled
        self._compiled.add(variant)
        seconds = self.timing_seconds + (self.compile_seconds if compiled else 0.0)
        sample = self.samples.get((problem, config))
        return Measurement(sample, self.spills.get((problem, config), 0), seconds, compiled)

    def regret(self, problem: Problem, config: KernelConfig) -> float:
        """Latency of ``config`` / best measured latency for ``problem`` (inf if missing)."""
        sample = self.samples.get((problem, config))
        return sample.latency_us / self.best[problem] if sample else math.inf

    @classmethod
    def from_jsonl(cls, paths: Sequence[str | Path], latency: str = "kernel-min", timing_seconds: float = 0.05
                   ) -> tuple["TableMeasurer", dict, dict[Problem, dict]]:
        """Load eval/space-check JSONL files. Returns (measurer, header, info per shape),
        where info has the row's ``split``, ``workload`` and ``t`` when present."""
        samples, spills, info, header, compile_ms = {}, {}, {}, {}, []
        for path in paths:
            for line in Path(path).read_text().splitlines():
                row = json.loads(line)
                if row.get("kind") == "header":
                    header = header or row
                    continue
                if not row.get("ok"):
                    continue
                problem, config = Problem(**row["problem"]), KernelConfig(**row["config"])
                value = row["kernel_us"] if latency == "kernel-min" else row["kernel_us_median"]
                value = min(value) if isinstance(value, list) else value
                pair = (problem, config)
                if pair in samples and samples[pair].latency_us <= value:
                    continue
                samples[pair] = Sample(problem, config, float(value), row.get("n_regs"), row.get("shared_bytes"))
                spills[pair] = row.get("n_spills") or 0
                info.setdefault(problem, {k: row.get(k) for k in ("split", "workload", "t")})
                if row.get("compiled"):
                    compile_ms.append(row["first_call_ms"])
        compile_s = statistics.median(compile_ms) / 1000 if compile_ms else 1.0
        return cls(samples, spills, compile_s, timing_seconds), header, info


class GpuMeasurer:
    """Measures on the current GPU through ``measure.measure_config`` (kernel-only time)."""

    def __init__(self, warmup: int = 5, repeats: int = 15):
        import torch

        self.torch, self.warmup, self.repeats = torch, warmup, repeats
        self.device = torch.device("cuda", torch.cuda.current_device())
        self._inputs: dict[Problem, tuple] = {}
        self.records: list[dict] = []

    def __call__(self, problem: Problem, config: KernelConfig) -> Measurement:
        from .measure import make_inputs, measure_config

        if problem not in self._inputs:
            self._inputs[problem] = make_inputs(self.torch, problem, self.device)
        start = time.perf_counter()
        record = measure_config(self.torch, config, problem, self._inputs[problem],
                                warmup=self.warmup, repeats=self.repeats)
        seconds = time.perf_counter() - start
        record["kind"] = "measurement"
        self.records.append(record)
        if not record.get("ok"):
            return Measurement(None, 0, seconds, bool(record.get("compiled")))
        sample = Sample(problem, config, float(min(record["kernel_us"])),
                        record.get("n_regs"), record.get("shared_bytes"))
        return Measurement(sample, record.get("n_spills") or 0, seconds, bool(record.get("compiled")))
