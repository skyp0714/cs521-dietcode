"""Run the FP16 PyTorch eager baseline on Tesla T4 training shapes."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dietcode.benchmark import main as benchmark_main  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="default: results/gpu/t4-eager.json")
    parser.add_argument("--dry-run", action="store_true", help="list training shapes without CUDA")
    args = parser.parse_args(argv)
    benchmark_args = ["--backend", "eager", "--device", "cuda", "--dtype", "float16",
                      "--split", "train", "--workloads", str(ROOT / "configs/workloads.json")]
    if args.dry_run:
        benchmark_args.append("--dry-run")
    else:
        try:
            import torch
        except ImportError:
            parser.exit(1, "error: install CUDA-enabled PyTorch in this Python environment\n")
        if not torch.cuda.is_available() or torch.version.hip is not None:
            parser.exit(1, "error: NVIDIA CUDA is unavailable in this Python environment\n")
        gpu = torch.cuda.get_device_name()
        if gpu.split()[-1:] != ["T4"] or torch.cuda.get_device_capability() != (7, 5):
            parser.exit(1, f"error: expected a Tesla T4, found {gpu}\n")
        print(f"{gpu}: PyTorch eager FP16 on the training shapes", flush=True)
    output = args.output
    if output is None and not args.dry_run:
        output = Path("results/gpu/t4-eager.json")
    if output is not None:
        benchmark_args.extend(("--output", str(output)))
    return benchmark_main(benchmark_args)


if __name__ == "__main__":
    raise SystemExit(main())
