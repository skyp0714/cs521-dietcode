"""GPU tests for the tuning harness (measure.py) on Person 1's kernels."""

import importlib.util
import unittest

from dietcode.contracts import KernelConfig, Problem


def _cuda_available():
    if not (importlib.util.find_spec("torch") and importlib.util.find_spec("triton")):
        return False
    import torch
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


@unittest.skipUnless(_cuda_available(), "CUDA SM80+ and Triton required")
class MeasureTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        torch.manual_seed(521)

    def test_irregular_bmm_record(self):
        from dietcode.measure import make_inputs, measure_config

        torch = self.torch
        problem = Problem("bmm", 33, 47, 70, batch=3, dtype="float16")
        inputs = make_inputs(torch, problem, torch.device("cuda"))
        config = KernelConfig(16, 64, 16, 4, 4)  # compiled by no other test, so resources are captured
        record = measure_config(torch, config, problem, inputs, warmup=1, repeats=3)
        self.assertTrue(record["ok"], record)
        self.assertTrue(record["compiled"])
        self.assertGreater(record["n_regs"], 0)
        self.assertGreater(record["shared_bytes"], 0)
        self.assertGreater(record["kernel_us_median"], 0)
        self.assertEqual(len(record["call_us"]), 3)
        again = measure_config(torch, config, problem, inputs, warmup=1, repeats=3)
        self.assertFalse(again["compiled"])
        self.assertEqual(again["n_regs"], record["n_regs"])

    def test_rejected_config_is_recorded_not_raised(self):
        from dietcode.measure import kernel_accepts, make_inputs, measure_config

        torch = self.torch
        problem = Problem("gemm", 16, 16, 16, dtype="float16")
        inputs = make_inputs(torch, problem, torch.device("cuda"))
        config = KernelConfig(128, 128, 32, 4, 2)
        self.assertFalse(kernel_accepts(config))
        record = measure_config(torch, config, problem, inputs)
        self.assertFalse(record["ok"])
        self.assertEqual(record["error_type"], "Unsupported")


if __name__ == "__main__":
    unittest.main()
