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


if __name__ == "__main__":
    unittest.main()
