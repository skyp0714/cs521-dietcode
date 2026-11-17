"""Check the search-space pruning policy against real kernels on the GPU.

Measures every config that passes only the hard limits (shared memory, threads)
on a few dynamic-sweep shapes, then reports:
1. compile failures, spills and shared-memory estimate error for configs in the default space;
2. per shape, whether the overall best config was pruned from the default space, and the regret.

    python scripts/check_search_space.py                      # team kernel (Person 1)
    python scripts/check_search_space.py --kernel standin     # every config (about 1 h on H100)
    python scripts/check_search_space.py --limit 40 --t-values 1,64   # quick smoke run

The team kernel currently rejects configs outside its own limits; those are
skipped (and counted). Use ``--kernel standin`` to measure the whole space.
    python scripts/check_search_space.py --summarize results/tuning/space-check-*.jsonl
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dietcode.contracts import KernelConfig, Problem  # noqa: E402
from dietcode.search_space import (  # noqa: E402
    DEFAULT_CHOICES, H100_LIMITS, SpacePolicy, enumerate_configs, rejection_reason, shared_memory_bytes,
)

WIDE_CHOICES = {"block_k": (16, 32, 64, 128), "num_stages": (2, 3, 4, 5)}
NO_ACC_RULES = SpacePolicy(max_acc_per_thread=10**9, min_acc_per_thread=0)


def sweep_problems(t_values, dtype="float16"):
    """The three paper workloads (BERT-base, batch 16, 12 heads) at each T."""
    problems = []
    for t in t_values:
        problems += [
            ("dense", t, Problem("gemm", 16 * t, 2304, 768, dtype=dtype)),
            ("bmm_nt", t, Problem("bmm", t, t, 64, batch=192, dtype=dtype)),
            ("bmm_nn", t, Problem("bmm", t, 64, t, batch=192, dtype=dtype)),
        ]
    return problems


def pruned_by(config, limits):
    """Why the default space excludes a config that passes the hard limits (None if kept)."""
    for field, values in DEFAULT_CHOICES.items():
        if getattr(config, field) not in values:
            return f"{field} not in defaults"
    return rejection_reason(config, limits)


def measure(args):
    import torch
    from dietcode.measure import get_backend, make_inputs, measure_config
    from dietcode.search_space import device_limits

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(args.seed)
    limits = device_limits(device)
    configs = enumerate_configs(limits, choices=WIDE_CHOICES, policy=NO_ACC_RULES)
    backend = get_backend(args.kernel)
    rejected = [c for c in configs if not backend.accepts(c)]
    configs = [c for c in configs if backend.accepts(c)]
    print(f"{args.kernel} kernel accepts {len(configs)} hard-limit configs, rejects {len(rejected)} "
          f"({sum(1 for c in rejected if pruned_by(c, limits) is None)} of them in the default space)")
    if args.limit:
        configs = configs[:: max(1, len(configs) // args.limit)][: args.limit]
    problems = sweep_problems(args.t_values)
    inputs = {id(p): make_inputs(torch, p, device) for _, _, p in problems}
    output = args.output or Path(
        f"results/tuning/space-check-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "kind": "header", "gpu": torch.cuda.get_device_name(device), "limits": limits,
        "torch": torch.__version__, "triton": __import__("triton").__version__,
        "t_values": args.t_values, "num_configs": len(configs), "kernel": args.kernel,
        "rejected_configs": len(rejected),
        "default_choices": DEFAULT_CHOICES, "default_policy": asdict(SpacePolicy()),
    }
    print(f"{len(configs)} configs x {len(problems)} shapes -> {output}", flush=True)
    start = time.perf_counter()
    with output.open("w") as f:
        f.write(json.dumps(header) + "\n")
        for i, config in enumerate(configs):
            reason = pruned_by(config, limits)
            for workload, t, problem in problems:
                record = measure_config(torch, config, problem, inputs[id(problem)], backend=args.kernel,
                                        warmup=args.warmup, repeats=args.repeats)
                record.update(kind="measurement", workload=workload, t=t,
                              in_default_space=reason is None, pruned_by=reason,
                              est_shared_bytes=shared_memory_bytes(config))
                f.write(json.dumps(record) + "\n")
                if record.get("error_type"):
                    break  # a config that fails to compile fails on every shape
            f.flush()
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(configs)} configs, {time.perf_counter() - start:.0f}s", flush=True)
    return output


def summarize(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    header = next((r for r in rows if r.get("kind") == "header"), {})
    rows = [r for r in rows if r.get("kind") == "measurement"]
    print(f"{header.get('gpu')}  torch {header.get('torch')}  triton {header.get('triton')}  "
          f"kernel {header.get('kernel', 'standin')}")
    if header.get("rejected_configs"):
        print(f"note: {header['rejected_configs']} configs were rejected by the kernel and not measured; "
              "'best (all)' covers measured configs only")
    print(f"limits: {header.get('limits')}")

    by_config = defaultdict(list)
    for r in rows:
        by_config[r["config_name"]].append(r)
    default = {n: rs for n, rs in by_config.items() if rs[0]["in_default_space"]}
    print(f"\nconfigs measured: {len(by_config)} (in default space: {len(default)})")

    print("\n[1] default-space configs")
    failed = {n: rs[0]["error_type"] for n, rs in default.items() if rs[0].get("error_type")}
    print(f"  compile/launch failures: {len(failed)} {dict(Counter(failed.values()))}")
    for n, e in sorted(failed.items())[:10]:
        print(f"    {n}: {e}")
    ok = [r for rs in default.values() for r in rs if "first_call_ms" in r]
    wrong = sorted({r["config_name"] for r in ok if not r["correct"]})
    print(f"  incorrect results: {len(wrong)} configs {wrong[:10]}")
    spills = sorted({r["config_name"] for r in ok if (r.get("n_spills") or 0) > 0})
    print(f"  configs with register spills: {len(spills)} {spills[:10]}")
    ratios = [r["shared_bytes"] / r["est_shared_bytes"] for r in ok if r.get("shared_bytes")]
    if ratios:
        print(f"  actual/estimated shared memory: min {min(ratios):.2f}  "
              f"median {statistics.median(ratios):.2f}  max {max(ratios):.2f}")
    limit = (header.get("limits") or H100_LIMITS)["max_shared_mem"]
    over = sorted({r["config_name"] for r in ok if (r.get("shared_bytes") or 0) > limit})
    print(f"  actual shared memory above limit: {len(over)} {over[:10]}")

    print("\n[2] best config per shape: all hard-limit configs vs default space")
    by_shape = defaultdict(list)
    for r in rows:
        if r.get("ok"):
            by_shape[(r["workload"], r["t"])].append(r)
    regrets, culprits = [], Counter()
    print(f"  {'shape':<12} {'best (all)':<26} {'us':>9} {'best (default)':<26} {'us':>9} {'regret':>7}  pruned by")
    for (workload, t), rs in sorted(by_shape.items()):
        best = min(rs, key=lambda r: r["kernel_us_median"])
        kept = [r for r in rs if r["in_default_space"]]
        best_kept = min(kept, key=lambda r: r["kernel_us_median"]) if kept else None
        regret = best_kept["kernel_us_median"] / best["kernel_us_median"] if best_kept else float("inf")
        regrets.append(regret)
        if not best["in_default_space"]:
            culprits[best["pruned_by"]] += 1
        print(f"  {workload + ' T=' + str(t):<12} {best['config_name']:<26} {best['kernel_us_median']:>9.2f} "
              f"{(best_kept or {}).get('config_name', '-'):<26} "
              f"{(best_kept or {}).get('kernel_us_median', float('nan')):>9.2f} {regret:>7.3f}  "
              f"{best['pruned_by'] or ''}")
    if regrets:
        print(f"\n  regret of default space: geomean {statistics.geometric_mean(regrets):.3f}, "
              f"max {max(regrets):.3f}")
        print(f"  rules that pruned a per-shape best: {dict(culprits) or 'none'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--t-values", type=lambda s: [int(v) for v in s.split(",")], default=[1, 16, 64, 128])
    parser.add_argument("--kernel", choices=["person1", "standin"], default="person1")
    parser.add_argument("--limit", type=int, help="measure an evenly spaced subset of configs")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=521)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summarize", type=Path, help="only summarize an existing JSONL file")
    args = parser.parse_args(argv)
    summarize(args.summarize or measure(args))


if __name__ == "__main__":
    main()
