import importlib.util
import unittest

from dietcode.contracts import KernelConfig, Problem
from dietcode.dispatch import RuntimeDispatcher


def _cuda_available():
    if not (importlib.util.find_spec("torch") and importlib.util.find_spec("triton")):
        return False
    import torch
    return torch.cuda.is_available()


@unittest.skipUnless(_cuda_available(), "CUDA and Triton required")
class StandInKernelTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        torch.manual_seed(521)

    def test_irregular_gemm_bmm_and_strided_inputs(self):
        from dietcode.triton_kernels import make_candidate

        torch = self.torch
        candidates = [make_candidate(KernelConfig(16, 64, 32, 2, 2)),
                      make_candidate(KernelConfig(64, 64, 64, 4, 3))]
        cases = [
            (torch.randn(1, 768), torch.randn(768, 2304)),
            (torch.randn(127, 255), torch.randn(255, 129)),
            (torch.randn(192, 5, 5), torch.randn(192, 5, 64)),
            (torch.randn(192, 7, 64), torch.randn(192, 7, 64).transpose(1, 2)),
            (torch.randn(64, 100).T, torch.randn(64, 50)),
        ]
        for candidate in candidates:
            for a, b in cases:
                a, b = a.cuda().half(), b.cuda().half()
                with self.subTest(candidate=candidate.name, a=tuple(a.shape), b=tuple(b.shape)):
                    reference = a.float() @ b.float()
                    torch.testing.assert_close(candidate.launch(a, b).float(), reference,
                                               rtol=1e-2, atol=5e-2)

    def test_supports_and_dispatch(self):
        from dietcode.triton_kernels import make_candidate

        torch = self.torch
        candidate = make_candidate(KernelConfig(32, 32, 32, 2, 2))
        self.assertTrue(candidate.supports(Problem("gemm", 8, 8, 8, dtype="float16"), "cuda:0", (8, 1), (8, 1)))
        self.assertFalse(candidate.supports(Problem("gemm", 8, 8, 8), "cuda:0", (8, 1), (8, 1)))
        self.assertFalse(candidate.supports(Problem("gemm", 8, 8, 8, dtype="float16"), "cpu", (8, 1), (8, 1)))
        a = torch.randn(33, 17, device="cuda", dtype=torch.float16)
        b = torch.randn(17, 9, device="cuda", dtype=torch.float16)
        torch.testing.assert_close(RuntimeDispatcher([candidate])(a, b).float(), a.float() @ b.float(),
                                   rtol=1e-2, atol=5e-2)


@unittest.skipUnless(_cuda_available(), "CUDA and Triton required")
class MeasureTests(unittest.TestCase):
    def test_measure_both_backends(self):
        import torch
        from dietcode.measure import make_inputs, measure_config

        problem = Problem("bmm", 33, 47, 70, batch=3, dtype="float16")
        inputs = make_inputs(torch, problem, torch.device("cuda"))
        config = KernelConfig(16, 64, 16, 4, 4)  # compiled by no other test, so resources are captured
        for backend in ("person1", "standin"):
            with self.subTest(backend=backend):
                record = measure_config(torch, config, problem, inputs, backend=backend, warmup=1, repeats=3)
                self.assertTrue(record["ok"], record)
                self.assertGreater(record["n_regs"], 0)
                self.assertGreater(record["kernel_us_median"], 0)
                self.assertEqual(len(record["call_us"]), 3)

    def test_rejected_config_is_recorded_not_raised(self):
        import torch
        from dietcode.measure import make_inputs, measure_config

        problem = Problem("gemm", 16, 16, 16, dtype="float16")
        inputs = make_inputs(torch, problem, torch.device("cuda"))
        record = measure_config(torch, KernelConfig(128, 128, 32, 4, 2), problem, inputs, backend="person1")
        self.assertFalse(record["ok"])
        self.assertEqual(record["error_type"], "Unsupported")


if __name__ == "__main__":
    unittest.main()
