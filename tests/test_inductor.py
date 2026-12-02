import importlib.util
from pathlib import Path
import unittest

from dietcode.contracts import KernelConfig
from dietcode.cost_model import DietCodePredictor
from dietcode.dispatch import RuntimeDispatcher

MODEL = Path(__file__).resolve().parents[1] / "configs/models/h100-bert-seed0.json"


class ShortlistTests(unittest.TestCase):
    def test_uses_only_frozen_shortlist_in_saved_order(self):
        model = DietCodePredictor.load(MODEL)
        dispatcher = RuntimeDispatcher.from_predictor(model, model.metadata["gpu"])
        self.assertEqual([c.config for c in dispatcher.candidates],
                         [KernelConfig(**c) for c in model.metadata["kernel_set"]])

    def test_empty_shortlist_cannot_silently_switch_to_defaults(self):
        model = DietCodePredictor.load(MODEL)
        model.metadata["kernel_set"] = []
        with self.assertRaises(ValueError):
            RuntimeDispatcher.from_predictor(model, model.metadata["gpu"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class CompiledProjectionTests(unittest.TestCase):
    def test_packed_inference_snapshot_and_cpu_fallback(self):
        import torch
        from dietcode.inductor import DietCodeLinear

        predictor = DietCodePredictor.load(MODEL)
        for bias in (True, False):
            linear = torch.nn.Linear(5, 3, bias=bias)
            replacement = DietCodeLinear(linear, predictor)
            self.assertTrue(replacement.weight_kn.is_contiguous())
            xs = [torch.randn(5), torch.randn(3, 2, 5).transpose(0, 1), torch.empty(0, 2, 5)]
            expected = [linear(x).detach() for x in xs]
            with torch.no_grad():
                linear.weight.zero_()
                if bias:
                    linear.bias.zero_()
            for x, y in zip(xs, expected):
                torch.testing.assert_close(replacement(x), y)

    def test_custom_operator_schema_and_dynamic_fake_metadata(self):
        import torch
        from dietcode.inductor import DietCodeLinear, dietcode_mm

        if not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA H100 NVL":
            self.skipTest("requires the H100 for the saved model")
        model = DietCodePredictor.load(MODEL)
        layer = DietCodeLinear(torch.nn.Linear(32, 16, device='cuda', dtype=torch.float16), model)
        x = torch.randn(13, 32, device='cuda', dtype=torch.float16)
        torch.library.opcheck(dietcode_mm, (x, layer.weight_kn, layer.model_json))
        with torch.inference_mode():
            torch.testing.assert_close(layer(torch.empty_like(x)[:0]), x.new_empty((0, 16)))
