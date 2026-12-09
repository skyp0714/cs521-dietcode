import json
from pathlib import Path
import tempfile
import unittest

from dietcode.contracts import KernelConfig, Problem
from dietcode.cost_model import DietCodePredictor, ModelSpec, Sample, blocks_per_sm, config_key, shape_terms
from dietcode.tuning import (
    Measurement, TableMeasurer, best_configs, joint_tune, per_shape_tune, select_kernel_set,
)

LIMITS = {"max_shared_mem": 101376, "max_shared_mem_per_sm": 102400, "max_threads_per_block": 1024,
          "max_threads_per_sm": 2048, "max_regs_per_sm": 65536, "num_sms": 8}
CONFIGS = [KernelConfig(bm, bn, bk, w, 2) for bm, bn, bk, w in [
    (16, 16, 32, 2), (16, 64, 16, 2), (32, 32, 32, 4), (32, 64, 64, 4), (64, 32, 32, 4),
    (64, 64, 32, 4), (64, 128, 32, 8), (128, 64, 64, 8), (128, 128, 32, 8), (32, 128, 16, 4)]]
# Per-config (alpha, beta): small tiles have low fixed cost, large tiles high throughput.
TRUTH = {c: (0.4 + 0.002 * c.block_m * c.block_n / c.num_warps, 0.02 * c.block_m * c.block_n * c.block_k / 65536 + 0.05)
         for c in CONFIGS}
SHAPES = ([Problem("gemm", 16 * t, 2304, 768, dtype="float16") for t in (1, 4, 16, 64)]
          + [Problem("bmm", t, 64, t, batch=192, dtype="float16") for t in (16, 32, 64, 128)]
          + [Problem("bmm", t, t, 64, batch=192, dtype="float16") for t in (16, 48, 128)])
REGS, SMEM = 64, 8192


def true_latency(problem, config):
    slots = LIMITS["num_sms"] * blocks_per_sm(config, LIMITS, REGS, SMEM)
    waves, k_steps = shape_terms(problem, config, slots, 0.8, ModelSpec())
    alpha, beta = TRUTH[config]
    return waves * (alpha + beta * k_steps)


class FakeGpu:
    def __init__(self, spilling=(), failing=()):
        self.calls = []
        self.spilling, self.failing = set(spilling), set(failing)

    def __call__(self, problem, config):
        self.calls.append((problem, config))
        if config in self.failing:
            return Measurement(None, seconds=0.1)
        sample = Sample(problem, config, true_latency(problem, config), REGS, SMEM)
        return Measurement(sample, 7 if config in self.spilling else 0, seconds=0.1)


def true_best(problem, configs=CONFIGS):
    return min(configs, key=lambda c: true_latency(problem, c))


class JointTunerTests(unittest.TestCase):
    def test_finds_planted_best_with_fraction_of_grid(self):
        gpu = FakeGpu()
        result = joint_tune(SHAPES, CONFIGS, gpu, LIMITS, budget=10**6)
        picks = best_configs(result.model, SHAPES, CONFIGS, result.excluded)
        for shape in SHAPES:
            self.assertEqual(picks[shape], true_best(shape), shape)
        self.assertLess(result.measurements, len(SHAPES) * len(CONFIGS))
        self.assertEqual(result.measurements, len(gpu.calls))
        self.assertGreaterEqual(len(result.rounds), 2)

    def test_budget_and_no_repeated_pairs(self):
        for budget in (5, 20, 37):
            gpu = FakeGpu()
            result = joint_tune(SHAPES, CONFIGS, gpu, LIMITS, budget=budget)
            self.assertLessEqual(len(gpu.calls), budget)
            self.assertEqual(len(set(gpu.calls)), len(gpu.calls))
            self.assertAlmostEqual(result.seconds, 0.1 * len(gpu.calls))

    def test_seed_measures_every_config_with_distinct_k_steps(self):
        gpu = FakeGpu()
        joint_tune(SHAPES, CONFIGS, gpu, LIMITS, budget=2 * len(CONFIGS), seed_per_config=2)
        for config in CONFIGS:
            shapes = [p for p, c in gpu.calls if c == config]
            self.assertEqual(len(shapes), 2)
            self.assertEqual(len({-(-p.k // config.block_k) for p in shapes}), 2, config)

    def test_spilling_and_failing_configs_are_never_picked(self):
        winners = {true_best(s) for s in SHAPES}
        spilling, failing = sorted(winners, key=config_key)[:2]
        gpu = FakeGpu(spilling=[spilling], failing=[failing])
        result = joint_tune(SHAPES, CONFIGS, gpu, LIMITS, budget=10**6)
        self.assertIn(spilling, result.excluded)
        self.assertIn(failing, result.excluded)
        self.assertGreaterEqual(result.failures, 1)
        picks = best_configs(result.model, SHAPES, CONFIGS, result.excluded)
        rest = [c for c in CONFIGS if c not in (spilling, failing)]
        for shape in SHAPES:
            self.assertEqual(picks[shape], true_best(shape, rest))
        self.assertEqual(sum(1 for _, c in gpu.calls if c in (spilling, failing)), 2)

    def test_on_round_fields_are_logged(self):
        result = joint_tune(SHAPES, CONFIGS, FakeGpu(), LIMITS, budget=60,
                            on_round=lambda i, r: {"samples": len(r.samples)})
        self.assertTrue(all("samples" in e and "measurements" in e for e in result.rounds))


class PerShapeTunerTests(unittest.TestCase):
    def test_equal_share_and_best_measured(self):
        gpu = FakeGpu()
        picks, result = per_shape_tune(SHAPES, CONFIGS, gpu, budget=3 * len(SHAPES))
        self.assertEqual(result.measurements, 3 * len(SHAPES))
        for shape in SHAPES:
            measured = [c for p, c in gpu.calls if p == shape]
            self.assertEqual(len(measured), 3)
            self.assertEqual(picks[shape], min(measured, key=lambda c: true_latency(shape, c)))

    def test_full_budget_is_exhaustive(self):
        picks, _ = per_shape_tune(SHAPES, CONFIGS, FakeGpu(), budget=10**6)
        self.assertEqual(picks, {s: true_best(s) for s in SHAPES})


class KernelSetTests(unittest.TestCase):
    def setUp(self):
        self.model = joint_tune(SHAPES, CONFIGS, FakeGpu(), LIMITS, budget=10**6).model

    def test_greedy_set_covers_every_winner(self):
        winners = {true_best(s) for s in SHAPES}
        chosen = select_kernel_set(self.model, SHAPES, CONFIGS, max_size=len(CONFIGS), min_gain=0.0)
        self.assertEqual(set(chosen[:len(winners)]), winners)

    def test_first_pick_is_best_single_config_and_limits_hold(self):
        import math
        single = select_kernel_set(self.model, SHAPES, CONFIGS, max_size=1)
        self.assertEqual(len(single), 1)
        best_single = min(CONFIGS, key=lambda c: sum(
            math.log(self.model.predict_us(s, c)) for s in SHAPES))
        self.assertEqual(single[0], best_single)
        self.assertLessEqual(len(select_kernel_set(self.model, SHAPES, CONFIGS, max_size=3)), 3)
        excluded = {single[0]}
        self.assertNotIn(single[0], select_kernel_set(self.model, SHAPES, CONFIGS, excluded=excluded))

    def test_min_gain_stops_early(self):
        many = select_kernel_set(self.model, SHAPES, CONFIGS, max_size=8, min_gain=0.0)
        few = select_kernel_set(self.model, SHAPES, CONFIGS, max_size=8, min_gain=10.0)
        self.assertEqual(len(few), 1)
        self.assertGreater(len(many), 1)


class TableMeasurerTests(unittest.TestCase):
    def test_replay_compiles_once_per_variant(self):
        rows = [{"kind": "header", "limits": LIMITS, "gpu": "fake"}]
        for problem in SHAPES[:3]:
            for config in CONFIGS[:2]:
                rows.append({"kind": "measurement", "ok": True, "problem": problem.__dict__,
                             "config": config.__dict__, "kernel_us": [true_latency(problem, config), 99.0],
                             "kernel_us_median": 50.0, "n_regs": REGS, "shared_bytes": SMEM,
                             "n_spills": 0, "compiled": True, "first_call_ms": 500.0,
                             "split": "train", "workload": "dense", "t": problem.m // 16})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            tm, header, info = TableMeasurer.from_jsonl([path], timing_seconds=0.01)
        self.assertEqual(header["gpu"], "fake")
        self.assertEqual(info[SHAPES[0]]["split"], "train")
        self.assertAlmostEqual(tm.compile_seconds, 0.5)
        first = tm(SHAPES[0], CONFIGS[0])  # dense shapes are all "aaa": one compile per config
        second = tm(SHAPES[1], CONFIGS[0])
        self.assertTrue(first.compiled)
        self.assertFalse(second.compiled)
        self.assertAlmostEqual(first.seconds, 0.51)
        self.assertAlmostEqual(first.sample.latency_us, true_latency(SHAPES[0], CONFIGS[0]))
        self.assertIsNone(tm(SHAPES[0], CONFIGS[5]).sample)
        best = min(CONFIGS[:2], key=lambda c: true_latency(SHAPES[0], c))
        self.assertAlmostEqual(tm.regret(SHAPES[0], best), 1.0)


if __name__ == "__main__":
    unittest.main()
