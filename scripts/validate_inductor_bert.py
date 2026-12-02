"""Compare one Hugging Face BERT-base encoder layer with and without DietCode query dispatch."""

import argparse
from copy import deepcopy
from functools import wraps
import hashlib
import json
from pathlib import Path
from statistics import geometric_mean, median
import time
from unittest.mock import patch

import torch
import transformers
import triton
from torch.profiler import profile, ProfilerActivity
from transformers import BertConfig
from transformers.models.bert.modeling_bert import BertLayer

from dietcode.contracts import Problem
from dietcode.cost_model import DietCodePredictor
from dietcode.dispatch import RuntimeDispatcher
from dietcode.inductor import DietCodeLinear
from dietcode.kernels import _triton

LENGTHS = (7, 1, 2, 15, 31, 48, 65, 96, 127)


def compile_layer(layer, graphs):
    inductor = torch._dynamo.lookup_backend("inductor")

    def capture(graph, inputs):
        count = sum(n.op == "call_function" and n.target in (torch.ops.dietcode.mm.default, torch.ops.dietcode.mm)
                    for n in graph.graph.nodes)
        graphs.append(count)
        return inductor(graph, inputs)

    return torch.compile(layer, backend=capture, dynamic=None, fullgraph=True)


def verify_launch(layer, x, expected):
    # Instrument the real Triton entry point during verification only.
    launches = []
    launch = _triton.launch

    @wraps(launch)
    def observed(config, problem, a, b):
        launches.append(config)
        return launch(config, problem, a, b)

    with patch.object(_triton, "launch", observed):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            layer(x)
            torch.cuda.synchronize()
        if not any(e.device_type == torch.autograd.DeviceType.CUDA and e.name == "_matmul"
                   for e in trace.events()):
            raise RuntimeError("Profiler did not see the project Triton kernel on the GPU")
    if launches != [expected.config]:
        raise RuntimeError(f"Expected one launch of {expected.name}, got {launches}")


def timed_calls(layer, x, calls):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(calls):
        layer(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e6 / calls


@torch.inference_mode()
def run(model_path):
    torch.manual_seed(521)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", torch.cuda.current_device())
    predictor = DietCodePredictor.load(model_path)
    dispatcher = RuntimeDispatcher.from_predictor(predictor, torch.cuda.get_device_name(device))
    config = BertConfig()
    config._attn_implementation = "sdpa"
    base = BertLayer(config).eval().to(device=device, dtype=torch.float16)
    reference = deepcopy(base).float()
    custom = deepcopy(base)
    custom.attention.self.query = DietCodeLinear(custom.attention.self.query, predictor).eval()
    graphs = {"inductor": [], "dietcode": []}
    layers = {k: compile_layer(m, graphs[k]) for k, m in (("inductor", base), ("dietcode", custom))}
    rows = []
    for i, t in enumerate(LENGTHS):
        x = torch.randn(16, t, 768, device=device, dtype=torch.float16)
        if t > 1:
            torch._dynamo.mark_dynamic(x, 1)
        ref = reference(x.float())[0]
        errors = {}
        for name, layer in layers.items():
            out = layer(x)[0].float()
            torch.testing.assert_close(out, ref, rtol=.01, atol=.01)
            errors[name] = (out - ref).abs().max().item()

        query = custom.attention.self.query
        flat = x.flatten(0, 1)
        candidate = dispatcher.select(Problem("gemm", 16*t, 768, 768, dtype="float16"),
                                      str(device), flat.stride(), query.weight_kn.stride())
        if candidate is None:
            raise RuntimeError(f"Unexpected query fallback at length {t}")
        verify_launch(layers["dietcode"], x, candidate)
        timings = {name: [] for name in layers}
        for layer in layers.values():
            for _ in range(5):
                layer(x)
        for j in range(10):
            for name in (layers if (i+j) % 2 == 0 else reversed(layers)):
                timings[name].append(timed_calls(layers[name], x, calls=10))
        row = dict(t=t, kernel=candidate.name, cuda_kernel="_matmul", max_abs_err=errors,
                   graphs_so_far={k: len(v) for k, v in graphs.items()},
                   median_us={k: median(v) for k, v in timings.items()}, samples_us=timings)
        rows.append(row)
        print(t, candidate.name, row["median_us"], flush=True)

    # Revisit the first length after the complete sweep and check graph reuse.
    before = {k: len(v) for k, v in graphs.items()}
    x = torch.randn(16, LENGTHS[0], 768, device=device, dtype=torch.float16)
    torch._dynamo.mark_dynamic(x, 1)
    ref = reference(x.float())[0]
    for name, layer in layers.items():
        torch.testing.assert_close(layer(x)[0].float(), ref, rtol=.01, atol=.01)
        if not graphs[name] or len(graphs[name]) != before[name] or any(n != int(name == "dietcode") for n in graphs[name]):
            raise RuntimeError(f"Unexpected graph capture for {name}: {graphs[name]}")
    if len({r["kernel"] for r in rows}) < 2:
        raise RuntimeError("Expected the frozen predictor to select multiple configurations")
    ratio = geometric_mean(r["median_us"]["dietcode"] / r["median_us"]["inductor"] for r in rows)
    return dict(gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), cuda=torch.version.cuda,
                triton=triton.__version__, transformers=transformers.__version__, seed=521, batch=16,
                precision="float16", model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                custom_ops_in_each_graph=graphs, geomean_dietcode_over_inductor=ratio, results=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("configs/models/h100-bert-seed0.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
