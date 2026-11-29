"""Fit the cost model on a measurement table and report leave-one-shape-out accuracy.

    python scripts/fit_cost_model.py results/tuning/space-check-laptop.jsonl \
        --limit max_threads_per_sm=1536 --output results/models/laptop.json

Reports, for the full model and each ablation, per-shape Spearman rank
correlation and top-1 regret (latency of predicted best / true best) with each
shape held out of training. Then fits the full model on all shapes and saves it.
"""

import argparse
from dataclasses import replace
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dietcode.cost_model import (  # noqa: E402
    ModelSpec, config_key, fit, leave_one_shape_out, load_samples,
)
from dietcode.search_space import H100_LIMITS, enumerate_configs  # noqa: E402

VARIANTS = {
    "full": ModelSpec(),
    "paper": ModelSpec(tile_overhead=False, alignment=False),  # one theta per kernel
    "no-overhead": ModelSpec(tile_overhead=False),
    "no-align": ModelSpec(alignment=False),
    "no-occ": ModelSpec(occupancy=False),
    "no-pad": ModelSpec(padding=False),
}


def shape_label(problem):
    return f"{problem.op} b{problem.batch} {problem.m}x{problem.n}x{problem.k}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--space", choices=["default", "all"], default="default",
                        help="restrict to the default search space (what dispatch will use)")
    parser.add_argument("--latency", choices=["kernel", "kernel-min", "call"], default="kernel-min")
    parser.add_argument("--limit", action="append", default=[], metavar="KEY=VALUE",
                        help="override a device limit, e.g. max_threads_per_sm=1536")
    parser.add_argument("--variants", default=",".join(VARIANTS),
                        help="comma-separated subset of: " + ", ".join(VARIANTS))
    parser.add_argument("--output", type=Path, help="save the full model fitted on all shapes")
    args = parser.parse_args(argv)

    samples, header = load_samples(args.data, args.latency)
    limits = dict(header.get("limits") or H100_LIMITS)
    for item in args.limit:
        key, value = item.split("=", 1)
        limits[key] = int(value)
    if args.space == "default":
        keep = {config_key(c) for c in enumerate_configs(limits)}
        samples = [s for s in samples if config_key(s.config) in keep]
    shapes = {s.problem for s in samples}
    configs = {config_key(s.config) for s in samples}
    print(f"{header.get('gpu')}: {len(samples)} samples, {len(configs)} configs, {len(shapes)} shapes, "
          f"{args.latency} latency")
    print(f"limits: {limits}\n")

    full_scores = None
    print(f"{'variant':<30} {'spearman':>9} {'regret geo':>11} {'regret max':>11}")
    for name in args.variants.split(","):
        scores = leave_one_shape_out(samples, limits, VARIANTS[name])
        if name == "full":
            full_scores = scores
        print(f"{name:<30} {statistics.mean(s.spearman for s in scores):>9.3f} "
              f"{statistics.geometric_mean(s.regret for s in scores):>11.3f} "
              f"{max(s.regret for s in scores):>11.3f}")

    if full_scores:
        print("\nfull model, per held-out shape:")
        print(f"  {'shape':<26} {'spearman':>8} {'regret':>7}  predicted best / true best")
        for s in sorted(full_scores, key=lambda s: (s.problem.op, s.problem.batch, s.problem.m, s.problem.k)):
            print(f"  {shape_label(s.problem):<26} {s.spearman:>8.3f} {s.regret:>7.3f}  "
                  f"{s.predicted_best} / {s.true_best}")

    if args.output:
        model = fit(samples, limits, VARIANTS["full"],
                    metadata={"source": str(args.data), "gpu": header.get("gpu"),
                              "triton": header.get("triton"), "torch": header.get("torch"),
                              "latency": args.latency, "space": args.space})
        model.save(args.output)
        print(f"\nkappa={model.kappa:.2f}, train rmse(log)={model.metadata['train_rmse_log']:.3f}; "
              f"saved {args.output}")


if __name__ == "__main__":
    main()
