"""A frozen inference projection for use inside a torch.compile graph."""

from functools import lru_cache
import json

import torch
from torch import nn
from torch.nn import functional as F

from .cost_model import DietCodePredictor
from .dispatch import RuntimeDispatcher


@lru_cache(maxsize=16)
def _dispatcher(model_json: str, device: torch.device) -> RuntimeDispatcher:
    model = DietCodePredictor.from_dict(json.loads(model_json))
    return RuntimeDispatcher.from_predictor(model, torch.cuda.get_device_name(device))


def _check_mm(a, b):
    torch._check(a.ndim == 2 and b.ndim == 2)
    torch._check(a.shape[1] == b.shape[0])
    torch._check(a.device == b.device)
    torch._check(a.device.type == "cuda")
    torch._check(a.dtype == b.dtype == torch.float16)


@torch.library.custom_op("dietcode::mm", mutates_args=(), device_types="cuda")
def dietcode_mm(a: torch.Tensor, b: torch.Tensor, model_json: str) -> torch.Tensor:
    _check_mm(a, b)
    if a.numel() == 0 or b.numel() == 0:
        return torch.mm(a, b)
    return _dispatcher(model_json, a.device)(a, b)


@dietcode_mm.register_fake
def _fake_mm(a, b, model_json):
    _check_mm(a, b)
    return a.new_empty((a.shape[0], b.shape[1]))


class DietCodeLinear(nn.Module):
    """Snapshot an nn.Linear for inference, packing its frozen weight once."""

    def __init__(self, linear: nn.Linear, predictor: DietCodePredictor):
        super().__init__()
        self.register_buffer("weight_kn", linear.weight.detach().t().clone(memory_format=torch.contiguous_format))
        self.register_buffer("bias", linear.bias.detach().clone() if linear.bias is not None else None)
        # The graph carries its own immutable model. Two compiled modules can use
        # different shortlists without relying on paths or a mutable active model.
        self.model_json = json.dumps(predictor.to_dict(), separators=(",", ":"), sort_keys=True)

    def forward(self, x):
        if x.requires_grad:
            if torch.is_grad_enabled():
                raise ValueError("DietCodeLinear supports inference only")
            x = x.detach()
        if not x.is_cuda or x.dtype != torch.float16 or self.weight_kn.dtype != torch.float16:
            return F.linear(x, self.weight_kn.t(), self.bias)
        a = x.flatten(0, -2) if x.ndim > 1 else x.unsqueeze(0)
        y = dietcode_mm(a, self.weight_kn, self.model_json)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], self.weight_kn.shape[1])
