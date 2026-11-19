"""Micro-kernel cost model (DietCode §4.2, Eq. 3) written as latency.

For problem P = (batch, m, n, k) and micro-kernel M:

    tiles     = batch * ceil(m/BM) * ceil(n/BN)          # padded tile count  (f_pad)
    k_steps   = ceil(k/BK)                               # padded K loop      (f_pad)
    slots     = num_SMs * blocks_per_SM(M)
    f_occ     = kappa * tiles / ceil_by(tiles, slots) + (1 - kappa)
    latency   = (tiles / slots) / f_occ * (alpha_M + beta_M * k_steps)

``alpha_M + beta_M * k_steps`` is the time of one full wave of tiles: the
shape-generic, learned part (f_MK). The paper's single throughput per kernel is
the special case alpha_M = 0. The shape-dependent part (tiles, k_steps, f_occ) is
analytic. With kappa = 1 the prefactor is exactly the number of waves.

Two additions over the paper, motivated by the laptop policy check:
- ``alpha_M`` (fixed per-tile cost: prologue, epilogue, pipeline fill), since
  the sweeps mix K = 64, K = 768 and K = T;
- separate parameters for 16-aligned and unaligned shapes, because Triton
  compiles a different (slower, more register-hungry) variant for unaligned ones.
Both can be switched off in ``ModelSpec`` for ablations.

Prediction is pure Python. Fitting is also pure Python: closed-form weighted
least squares per kernel for (alpha, beta) inside a grid search over kappa.
"""

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .contracts import KernelConfig, Problem
from .search_space import WARP_SIZE, accumulators_per_thread, shared_memory_bytes

SCHEMA_VERSION = 1
DEFAULT_KAPPAS = tuple(i / 20 for i in range(21))


@dataclass(frozen=True)
class ModelSpec:
    occupancy: bool = True      # wave quantization term f_occ
    padding: bool = True        # count padded tiles and K steps (f_pad)
    tile_overhead: bool = True  # alpha_M; False gives the paper's single theta per kernel
    alignment: bool = True      # separate parameters for 16-aligned and unaligned shapes


@dataclass(frozen=True)
class Sample:
    problem: Problem
    config: KernelConfig
    latency_us: float
    n_regs: int | None = None
    shared_bytes: int | None = None


def config_key(config: KernelConfig) -> str:
    return (f"bm{config.block_m}_bn{config.block_n}_bk{config.block_k}"
            f"_w{config.num_warps}_s{config.num_stages}")


def is_aligned(problem: Problem) -> bool:
    """Proxy for Triton's divisibility-by-16 specialization of sizes and strides."""
    return problem.m % 16 == 0 and problem.n % 16 == 0 and problem.k % 16 == 0


def _size_class(value: int) -> str:
    return "1" if value == 1 else ("a" if value % 16 == 0 else "u")


def alignment_class(problem: Problem) -> str:
    """Which compiled variant Triton is likely to use for this shape: one letter per m, n, k.

    Triton specializes each integer argument separately: "1" if it equals 1, "a" if it is
    a multiple of 16, "u" otherwise. So "aaa" is a fully aligned shape, "uau" an odd-T
    BMM-NN (odd m and k) and "uua" an odd-T BMM-NT (odd m and n). Each pattern compiles to
    a different kernel; an odd K, for example, changes how every K step loads A.
    """
    return "".join(_size_class(v) for v in (problem.m, problem.n, problem.k))


def param_key(config: KernelConfig, problem: Problem | None, spec: ModelSpec) -> str:
    if not spec.alignment or problem is None:
        return config_key(config)
    return f"{config_key(config)}|{alignment_class(problem)}"


def blocks_per_sm(config: KernelConfig, limits: Mapping[str, int],
                  n_regs: int | None = None, shared_bytes: int | None = None) -> int:
    """Resident blocks per SM from threads, registers and shared memory."""
    threads = WARP_SIZE * config.num_warps
    if not n_regs:
        n_regs = min(255, int(accumulators_per_thread(config)) + 96)  # rough fallback
    if not shared_bytes:
        shared_bytes = shared_memory_bytes(config)
    regs_per_warp = math.ceil(n_regs * WARP_SIZE / 256) * 256  # allocation granularity
    by_threads = limits.get("max_threads_per_sm", 2048) // threads
    by_regs = limits.get("max_regs_per_sm", 65536) // regs_per_warp // config.num_warps
    smem_sm = limits.get("max_shared_mem_per_sm", limits["max_shared_mem"] + 1024)
    by_smem = smem_sm // (shared_bytes + 1024)  # 1 KiB reserved per block (sm_80+)
    return max(1, min(32, by_threads, by_regs, by_smem))


def shape_terms(problem: Problem, config: KernelConfig, slots: int, kappa: float,
                spec: ModelSpec) -> tuple[float, float]:
    """(wave factor, K steps): latency = wave_factor * (alpha + beta * k_steps)."""
    if spec.padding:
        tiles = problem.batch * math.ceil(problem.m / config.block_m) * math.ceil(problem.n / config.block_n)
        k_steps = math.ceil(problem.k / config.block_k)
    else:
        tiles = problem.batch * (problem.m / config.block_m) * (problem.n / config.block_n)
        k_steps = problem.k / config.block_k
    waves = tiles / slots
    if spec.occupancy:
        f_occ = kappa * tiles / (math.ceil(tiles / slots) * slots) + (1 - kappa)
        waves /= f_occ
    return waves, k_steps


class DietCodePredictor:
    """Frozen cost model implementing the ``Predictor`` protocol."""

    def __init__(self, params: Mapping[str, Mapping[str, float]], kappa: float,
                 limits: Mapping[str, int], spec: ModelSpec = ModelSpec(),
                 metadata: Mapping | None = None):
        self.params = {k: dict(v) for k, v in params.items()}
        self.kappa = float(kappa)
        self.limits = dict(limits)
        self.spec = spec
        self.metadata = dict(metadata or {})

    def _lookup(self, problem: Problem, config: KernelConfig) -> Mapping[str, float]:
        key = param_key(config, problem, self.spec)
        entry = self.params.get(key)
        if entry is None and self.spec.alignment:
            # This alignment pattern was never measured: reuse the closest measured one
            # (fewest differing letters, K first since it changes every load), unadjusted.
            wanted = key.rsplit("|", 1)[1]
            prefix = config_key(config) + "|"
            measured = sorted(k[len(prefix):] for k in self.params if k.startswith(prefix))

            def distance(other: str) -> tuple[int, int]:
                return (sum(a != b for a, b in zip(wanted, other)), other[2] != wanted[2])

            if measured:
                entry = self.params[prefix + min(measured, key=distance)]
        if entry is None:
            raise KeyError(f"config {config_key(config)} was never measured; it has no parameters")
        return entry

    def knows(self, config: KernelConfig) -> bool:
        name = config_key(config)
        return any(k == name or k.startswith(name + "|") for k in self.params)

    def predict_us(self, problem: Problem, config: KernelConfig) -> float:
        entry = self._lookup(problem, config)
        slots = self.limits["num_sms"] * entry["blocks_per_sm"]
        waves, k_steps = shape_terms(problem, config, slots, self.kappa, self.spec)
        return waves * (entry["alpha"] + entry["beta"] * k_steps)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "spec": asdict(self.spec), "kappa": self.kappa,
                "limits": self.limits, "metadata": self.metadata, "params": self.params}

    @classmethod
    def from_dict(cls, data: Mapping) -> "DietCodePredictor":
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported model schema {data.get('schema_version')}")
        return cls(data["params"], data["kappa"], data["limits"], ModelSpec(**data["spec"]),
                   data.get("metadata"))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "DietCodePredictor":
        return cls.from_dict(json.loads(Path(path).read_text()))


# ---------------------------------------------------------------- fitting


def _fit_wave_time(rows: Sequence[tuple[float, float, float]], overhead: bool) -> tuple[float, float]:
    """Fit z = alpha + beta * k_steps, z = latency / wave_factor, in relative error."""
    zs = [y / w for w, _, y in rows]
    ks = [k for _, k, _ in rows]

    def beta_only():
        return 0.0, math.exp(sum(math.log(z / k) for z, k in zip(zs, ks)) / len(zs))

    if not overhead or len(set(ks)) < 2:
        return beta_only()
    weights = [1 / (z * z) for z in zs]
    s_w = sum(weights)
    s_k = sum(w * k for w, k in zip(weights, ks))
    s_kk = sum(w * k * k for w, k in zip(weights, ks))
    s_z = sum(w * z for w, z in zip(weights, zs))
    s_kz = sum(w * k * z for w, k, z in zip(weights, ks, zs))
    det = s_w * s_kk - s_k * s_k
    if det <= 0:
        return beta_only()
    alpha = (s_kk * s_z - s_k * s_kz) / det
    beta = (s_w * s_kz - s_k * s_z) / det
    if alpha < 0:
        return beta_only()
    if beta < 0:
        return math.exp(sum(math.log(z) for z in zs) / len(zs)), 0.0
    return alpha, beta


def fit(samples: Iterable[Sample], limits: Mapping[str, int], spec: ModelSpec = ModelSpec(),
        kappas: Sequence[float] = DEFAULT_KAPPAS, metadata: Mapping | None = None) -> DietCodePredictor:
    """Least squares on log latency; kappa by grid search (ignored if spec.occupancy is False)."""
    groups: dict[str, list[Sample]] = {}
    for s in samples:
        if not (s.latency_us > 0 and math.isfinite(s.latency_us)):
            raise ValueError(f"bad latency {s.latency_us} for {config_key(s.config)}")
        groups.setdefault(param_key(s.config, s.problem, spec), []).append(s)
    if not groups:
        raise ValueError("no samples to fit")

    occupancy = {}
    for key, group in groups.items():
        regs = sorted(s.n_regs for s in group if s.n_regs)
        smem = sorted(s.shared_bytes for s in group if s.shared_bytes)
        occupancy[key] = blocks_per_sm(group[0].config, limits,
                                       regs[len(regs) // 2] if regs else None,
                                       smem[len(smem) // 2] if smem else None)

    best = None
    for kappa in (kappas if spec.occupancy else (0.0,)):
        params, loss = {}, 0.0
        for key, group in groups.items():
            slots = limits["num_sms"] * occupancy[key]
            rows = []
            for s in group:
                waves, k_steps = shape_terms(s.problem, s.config, slots, kappa, spec)
                rows.append((waves, k_steps, s.latency_us))
            alpha, beta = _fit_wave_time(rows, spec.tile_overhead)
            params[key] = {"alpha": alpha, "beta": beta, "blocks_per_sm": occupancy[key]}
            loss += sum(math.log(y / (w * (alpha + beta * k))) ** 2 for w, k, y in rows)
        if best is None or loss < best[0]:
            best = (loss, kappa, params)
    loss, kappa, params = best
    n = sum(len(g) for g in groups.values())
    meta = {"train_samples": n, "train_rmse_log": math.sqrt(loss / n), **(metadata or {})}
    return DietCodePredictor(params, kappa, limits, spec, meta)


# ---------------------------------------------------------------- data and accuracy


def load_samples(path: str | Path, latency: str = "kernel") -> tuple[list[Sample], dict]:
    """Read a measurement JSONL (as written by scripts/check_search_space.py).

    ``latency`` is "kernel" (median of CUDA-graph replays), "kernel-min" (their
    minimum; robust to interference on shared or laptop GPUs) or "call" (median
    per-call CUDA events, including launch overhead).
    """
    field_name = {"kernel": "kernel_us_median", "kernel-min": "kernel_us",
                  "call": "call_us_median"}[latency]
    header, samples = {}, []
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row.get("kind") == "header":
            header = row
        elif row.get("ok") and row.get(field_name):
            value = row[field_name]
            value = min(value) if isinstance(value, list) else value
            samples.append(Sample(Problem(**row["problem"]), KernelConfig(**row["config"]),
                                  float(value), row.get("n_regs"), row.get("shared_bytes")))
    return samples, header


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for idx in order[i:j + 1]:
            ranks[idx] = (i + j) / 2
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("need two equal-length sequences of at least 2 values")
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    var = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return cov / var if var else 0.0


@dataclass
class ShapeScore:
    problem: Problem
    spearman: float
    regret: float          # latency(predicted best) / latency(true best)
    predicted_best: str
    true_best: str
    extra: dict = field(default_factory=dict)


def score_shape(predictor: DietCodePredictor, samples: Sequence[Sample]) -> ShapeScore:
    """Accuracy on the measured configs of one shape."""
    usable = [s for s in samples if predictor.knows(s.config)]
    predicted = [predictor.predict_us(s.problem, s.config) for s in usable]
    measured = [s.latency_us for s in usable]
    pick = min(range(len(usable)), key=predicted.__getitem__)
    best = min(range(len(usable)), key=measured.__getitem__)
    return ShapeScore(usable[0].problem, spearman(predicted, measured), measured[pick] / measured[best],
                      config_key(usable[pick].config), config_key(usable[best].config))


def leave_one_shape_out(samples: Sequence[Sample], limits: Mapping[str, int],
                        spec: ModelSpec = ModelSpec()) -> list[ShapeScore]:
    by_shape: dict[Problem, list[Sample]] = {}
    for s in samples:
        by_shape.setdefault(s.problem, []).append(s)
    scores = []
    for problem, held_out in by_shape.items():
        train = [s for s in samples if s.problem != problem]
        scores.append(score_shape(fit(train, limits, spec), held_out))
    return scores
