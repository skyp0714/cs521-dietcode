import json
import math
from pathlib import Path
import tempfile
import unittest

from dietcode.benchmark import load_dispatcher
from dietcode.contracts import KernelConfig, Problem
from dietcode.cost_model import (
    DietCodePredictor, ModelSpec, Sample, blocks_per_sm, config_key, fit, leave_one_shape_out,
    load_samples, score_shape, shape_terms, spearman,
)
from dietcode.dispatch import RuntimeDispatcher
from dietcode.contracts import KernelCandidate

LIMITS = {"max_shared_mem": 101376, "max_shared_mem_per_sm": 102400, "max_threads_per_block": 1024,
          "max_threads_per_sm": 2048, "max_regs_per_sm": 65536, "num_sms": 4}
CONFIGS = [KernelConfig(64, 64, 32, 4, 3), KernelConfig(32, 128, 64, 4, 2), KernelConfig(16, 32, 16, 2, 4)]
SHAPES = [Problem("gemm", m, n, k, dtype="float16")
          for m, n, k in [(64, 64, 64), (128, 256, 512), (512, 512, 128), (96, 320, 1024),
                          (1024, 128, 32), (256, 1024, 256)]]
SHAPES += [Problem("bmm", m, n, k, batch=8, dtype="float16") for m, n, k in [(32, 32, 64), (128, 64, 128)]]


def synthetic(kappa, truth, spec=ModelSpec(), regs=128, smem=16384):
    samples = []
    for config, (alpha, beta) in zip(CONFIGS, truth):
        slots = LIMITS["num_sms"] * blocks_per_sm(config, LIMITS, regs, smem)
        for problem in SHAPES:
            waves, k_steps = shape_terms(problem, config, slots, kappa, spec)
            samples.append(Sample(problem, config, waves * (alpha + beta * k_steps), regs, smem))
    return samples


class ShapeTermTests(unittest.TestCase):
    def test_padding_and_occupancy_hand_computed(self):
        problem = Problem("gemm", 100, 100, 100)
        config = KernelConfig(64, 64, 32)
        # 2x2 = 4 padded tiles, ceil(100/32) = 4 K steps.
        self.assertEqual(shape_terms(problem, config, 2, 1.0, ModelSpec()), (2.0, 4))
        waves, k_steps = shape_terms(problem, config, 3, 1.0, ModelSpec())
        self.assertAlmostEqual(waves, 2.0)  # 4 tiles on 3 slots -> 2 full waves
        waves, _ = shape_terms(problem, config, 3, 0.0, ModelSpec())
        self.assertAlmostEqual(waves, 4 / 3)  # kappa = 0: no wave quantization
        waves, k_steps = shape_terms(problem, config, 3, 0.5, ModelSpec())
        self.assertAlmostEqual(waves, (4 / 3) / (0.5 * 4 / 6 + 0.5))
        waves, k_steps = shape_terms(problem, config, 4, 1.0, ModelSpec(padding=False))
        self.assertAlmostEqual(waves, (100 / 64) ** 2 / 4 / ((100 / 64) ** 2 / 4))
        self.assertAlmostEqual(k_steps, 100 / 32)

    def test_batch_counts_tiles(self):
        problem = Problem("bmm", 1, 1, 1, batch=192)
        self.assertEqual(shape_terms(problem, KernelConfig(16, 16, 16), 192, 1.0, ModelSpec()), (1.0, 1))
        self.assertEqual(shape_terms(problem, KernelConfig(16, 16, 16), 96, 1.0, ModelSpec()), (2.0, 1))

    def test_blocks_per_sm_limits(self):
        config = KernelConfig(64, 64, 32, 4, 3)
        self.assertEqual(blocks_per_sm(config, LIMITS, 32, 1024), 16)            # threads: 2048 / 128
        self.assertEqual(blocks_per_sm(config, LIMITS, 128, 1024), 4)            # registers
        self.assertEqual(blocks_per_sm(config, LIMITS, 32, 50000), 2)            # shared memory
        self.assertEqual(blocks_per_sm(KernelConfig(256, 256, 64, 8, 2), LIMITS, 255, 200000), 1)


class FitTests(unittest.TestCase):
    def test_dispatch_loads_only_measured_default_candidates_for_target_gpu(self):
        model = fit(synthetic(0.6, [(3, .5), (1, 2), (.5, .25)]), LIMITS,
                    metadata={"gpu": "test GPU"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model.save(path)
            dispatcher = load_dispatcher(path, "test GPU")
            self.assertEqual([c.config for c in dispatcher.candidates], [CONFIGS[0]])
            self.assertEqual(dispatcher.predictor.predict_us(SHAPES[0], CONFIGS[0]),
                             model.predict_us(SHAPES[0], CONFIGS[0]))
            with self.assertRaisesRegex(ValueError, "trained on"):
                load_dispatcher(path, "other GPU")

    def test_recovers_synthetic_parameters(self):
        truth = [(3.0, 0.5), (1.0, 2.0), (0.5, 0.25)]
        model = fit(synthetic(0.6, truth), LIMITS)
        self.assertAlmostEqual(model.kappa, 0.6)
        for config, (alpha, beta) in zip(CONFIGS, truth):
            params = model.params[f"{config_key(config)}|aaa"]
            self.assertAlmostEqual(params["alpha"], alpha, places=6)
            self.assertAlmostEqual(params["beta"], beta, places=6)
        self.assertLess(model.metadata["train_rmse_log"], 1e-9)

    def test_paper_variant_recovers_theta(self):
        spec = ModelSpec(tile_overhead=False, alignment=False)
        truth = [(0.0, 0.5), (0.0, 2.0), (0.0, 0.25)]
        model = fit(synthetic(1.0, truth, spec), LIMITS, spec)
        self.assertEqual(model.kappa, 1.0)
        self.assertAlmostEqual(model.params[config_key(CONFIGS[1])]["beta"], 2.0)

    def test_perfect_model_scores(self):
        samples = synthetic(0.6, [(3.0, 0.5), (1.0, 2.0), (0.5, 0.25)])
        model = fit(samples, LIMITS)
        score = score_shape(model, [s for s in samples if s.problem == SHAPES[1]])
        self.assertAlmostEqual(score.spearman, 1.0)
        self.assertAlmostEqual(score.regret, 1.0)
        scores = leave_one_shape_out(samples, LIMITS)
        self.assertEqual(len(scores), len(SHAPES))
        self.assertTrue(all(abs(s.regret - 1) < 1e-9 for s in scores))

    def test_alignment_fallback_and_unknown_config(self):
        model = fit(synthetic(0.6, [(3.0, 0.5), (1.0, 2.0), (0.5, 0.25)]), LIMITS)
        unaligned = Problem("gemm", 100, 300, 70, dtype="float16")
        self.assertGreater(model.predict_us(unaligned, CONFIGS[0]), 0)
        with self.assertRaises(KeyError):
            model.predict_us(unaligned, KernelConfig(128, 128, 64, 8, 2))

    def test_alignment_classes_and_fallback(self):
        from dietcode.cost_model import alignment_class

        self.assertEqual(alignment_class(Problem("gemm", 64, 64, 64)), "aaa")
        self.assertEqual(alignment_class(Problem("bmm", 43, 64, 43, batch=192)), "uau")  # BMM-NN, odd T
        self.assertEqual(alignment_class(Problem("bmm", 43, 43, 64, batch=192)), "uua")  # BMM-NT, odd T
        self.assertEqual(alignment_class(Problem("bmm", 1, 64, 1, batch=192)), "1a1")
        model = fit(synthetic(0.6, [(3.0, 0.5), (1.0, 2.0), (0.5, 0.25)]), LIMITS)  # aligned only
        size_one = Problem("bmm", 1, 1, 64, batch=4, dtype="float16")
        self.assertGreater(model.predict_us(size_one, CONFIGS[0]), 0)  # falls back to "a"

    def test_rejects_bad_latency(self):
        with self.assertRaises(ValueError):
            fit([Sample(SHAPES[0], CONFIGS[0], 0.0)], LIMITS)
        with self.assertRaises(ValueError):
            fit([], LIMITS)


class PredictorTests(unittest.TestCase):
    def test_json_round_trip_finite_nonnegative(self):
        model = fit(synthetic(0.6, [(3.0, 0.5), (1.0, 2.0), (0.5, 0.25)]), LIMITS, metadata={"gpu": "fake"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model.save(path)
            loaded = DietCodePredictor.load(path)
        self.assertEqual(loaded.metadata["gpu"], "fake")
        for problem in SHAPES + [Problem("bmm", 1, 1, 1, batch=192, dtype="float16")]:
            for config in CONFIGS:
                value = loaded.predict_us(problem, config)
                self.assertTrue(math.isfinite(value) and value >= 0)
                self.assertAlmostEqual(value, model.predict_us(problem, config))

    def test_dispatcher_uses_predictor(self):
        model = fit(synthetic(0.6, [(3.0, 0.5), (1.0, 2.0), (0.5, 0.25)]), LIMITS)
        candidates = [KernelCandidate(config_key(c), c, lambda *a: True, lambda a, b: None) for c in CONFIGS]
        problem = SHAPES[2]
        chosen = RuntimeDispatcher(candidates, model).select(problem, "cuda:0", (1, 1), (1, 1))
        expected = min(CONFIGS, key=lambda c: model.predict_us(problem, c))
        self.assertEqual(chosen.config, expected)


class DataTests(unittest.TestCase):
    def test_spearman(self):
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(spearman([1, 2, 2, 3], [1, 2, 2, 3]), 1.0)

    def test_load_samples(self):
        rows = [
            {"kind": "header", "limits": LIMITS},
            {"kind": "measurement", "ok": True, "problem": {"op": "gemm", "m": 8, "n": 8, "k": 8,
             "batch": 1, "dtype": "float16"}, "config": {"block_m": 16, "block_n": 16, "block_k": 16,
             "num_warps": 2, "num_stages": 2}, "kernel_us_median": 3.0, "kernel_us": [2.0, 3.0, 9.0],
             "call_us_median": 40.0, "n_regs": 40, "shared_bytes": 1024},
            {"kind": "measurement", "ok": False, "error_type": "OutOfResources"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            samples, header = load_samples(path)
            self.assertEqual(header["limits"], LIMITS)
            self.assertEqual([s.latency_us for s in samples], [3.0])
            self.assertEqual(load_samples(path, "kernel-min")[0][0].latency_us, 2.0)
            self.assertEqual(load_samples(path, "call")[0][0].latency_us, 40.0)


if __name__ == "__main__":
    unittest.main()
