"""Validate and time the Triton candidates on the A100 training workloads."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dietcode.kernels import DEFAULT_CONFIGS  # noqa: E402
from dietcode.search_space import enumerate_configs  # noqa: E402
from dietcode.workloads import load_workloads  # noqa: E402


def measure(args):
    import torch

    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise RuntimeError("an NVIDIA A100 with CUDA is required")
    device = torch.device("cuda", torch.cuda.current_device())
    gpu = torch.cuda.get_device_name(device)
    if "A100" not in gpu:
        hint = ". For a T4 baseline, run python scripts/run_t4_smoke.py" if gpu.endswith(" T4") else ""
        raise RuntimeError(f"expected an A100 or A100 MIG device, found {gpu}{hint}")

    import triton

    from dietcode.measure import make_inputs, measure_config
    from dietcode.search_space import device_limits

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    limits = device_limits(device)
    workloads = load_workloads(args.workloads, dtype="float16", split="train")
    expanded = [c for c in enumerate_configs(limits) if c not in DEFAULT_CONFIGS]
    if args.limit is not None:
        # Spread a smoke run over the ordered space. The four defaults always run.
        count = min(len(expanded), args.limit)
        expanded = [expanded[i * len(expanded) // count] for i in range(count)]
    configs = [*DEFAULT_CONFIGS, *expanded]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "configs"],
                            capture_output=True, text=True)
    header = {
        "kind": "header", "gpu": gpu, "device": str(device), "limits": limits,
        "torch": str(torch.__version__), "triton": triton.__version__,
        "cuda_runtime": torch.version.cuda, "commit": commit.stdout.strip() or None,
        "source_dirty": bool(status.stdout) if status.returncode == 0 else None,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "workload_file": str(args.workloads), "workloads": [w.name for w in workloads],
        "seed": args.seed, "warmup": args.warmup, "repeats": args.repeats,
        "num_configs": len(configs),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"{gpu}: {len(configs)} configs × {len(workloads)} shapes", flush=True)
    with args.output.open("x") as file, torch.inference_mode():
        file.write(json.dumps(header) + "\n")
        for workload in workloads:
            inputs = make_inputs(torch, workload.problem, device)
            for i, config in enumerate(configs, start=1):
                record = measure_config(torch, config, workload.problem, inputs,
                                        warmup=args.warmup, repeats=args.repeats)
                record.update(kind="measurement", workload=workload.name, split=workload.split,
                              is_default=config in DEFAULT_CONFIGS)
                file.write(json.dumps(record) + "\n")
                if i % 25 == 0 or i == len(configs):
                    file.flush()
                    print(f"  {workload.name}: {i}/{len(configs)}", flush=True)


def summarize(path):
    with path.open() as file:
        header = json.loads(next(file, "{}"))
        if header.get("kind") != "header" or not header.get("workloads"):
            raise ValueError("expected an A100 kernel validation JSONL file")
        rows = [json.loads(line) for line in file]

    # Validate a candidate only if it passed and returned timings on every shape.
    by_config = defaultdict(dict)
    for row in rows:
        by_config[row["config_name"]][row["workload"]] = row
    shapes = header["workloads"]
    validated = {
        name: results for name, results in by_config.items()
        if all(shape in results and results[shape]["ok"] for shape in shapes)
    }

    def details(row):
        fields = ("config_name", "kernel_us_median", "call_us_median", "n_regs", "n_spills", "shared_bytes")
        return {field: row.get(field) for field in fields} if row else None

    comparisons = []
    for shape in shapes:
        ranked = sorted((results[shape] for results in validated.values()),
                        key=lambda row: row["kernel_us_median"])
        best_default = next((row for row in ranked if row["is_default"]), None)
        best = ranked[0] if ranked else None
        speedup = (best_default["kernel_us_median"] / best["kernel_us_median"]
                   if best_default and best["kernel_us_median"] > 0 else None)
        comparisons.append({"workload": shape, "best_default": details(best_default),
                            "best": details(best), "speedup": speedup,
                            "slowest_validated": details(ranked[-1]) if ranked else None})
        if speedup is not None:
            print(f"{shape}: {best_default['kernel_us_median']:.3f} → "
                  f"{best['kernel_us_median']:.3f} µs ({speedup:.3f}×), {best['config_name']}")

    summary = {
        "environment": header,
        "attempted_pairs": len(rows), "expected_pairs": header["num_configs"] * len(shapes),
        "failures": dict(Counter(row.get("error_type", "unknown") for row in rows if not row["ok"])),
        "validated_configs": {name: results[shapes[0]]["config"] for name, results in validated.items()},
        "comparisons": comparisons,
    }
    print(f"{len(validated)}/{header['num_configs']} configs passed on every training shape")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--output", type=Path, help="new JSONL path for an A100 measurement run")
    modes.add_argument("--summarize", type=Path, help="summarize an existing JSONL file without CUDA")
    parser.add_argument("--workloads", type=Path, default=Path("configs/workloads.json"))
    parser.add_argument("--limit", type=int, help="limit extra configs for a smoke run (0 = defaults only)")
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.repeats < 2 or (args.limit is not None and args.limit < 0):
        parser.error("warmup and limit must be nonnegative, and repeats must be at least 2")
    try:
        if args.output:
            measure(args)
        data = args.summarize or args.output
        summary = summarize(data)
        report = data.with_name(f"{data.stem}.summary.json")
        report.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Summary: {report}")
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
