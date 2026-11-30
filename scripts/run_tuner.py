"""Joint tuner vs. per-shape tuner, and the dispatcher's kernel set.

    # Offline simulation on a complete measurement table (no GPU): tuning curves,
    # cost vs. number of shapes, kernel-set size; plots into results/plots/tuner/
    python scripts/run_tuner.py simulate results/tuning/eval-a100-mig2g.jsonl

    # Produce a frozen model + kernel set for dispatch, from a table or on the GPU
    python scripts/run_tuner.py tune --table results/tuning/eval-a100-mig2g.jsonl --output results/models/a100.json
    python scripts/run_tuner.py tune --gpu --output results/models/h100.json

Simulation "measures" by looking up the table, so every result can be scored
against the true best config of each shape (regret = latency of pick / best).
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_search_space import sweep_problems  # noqa: E402
from dietcode.tuning import (  # noqa: E402
    GpuMeasurer, TableMeasurer, best_configs, joint_tune, per_shape_tune, select_kernel_set,
)

TRAIN_T = [1, 9, 16, 25, 33, 57, 64, 97, 128]
DISPATCH_T = range(1, 129)  # every T the dispatcher may see (paper: T in [1, 128])
SCALING_SIZES = [3, 6, 12, 24, 38]
TARGETS = [1.10, 1.05]

# Reference palette (dataviz skill, light mode).
JOINT, PER_SHAPE, JOINT_UNSEEN = "#2a78d6", "#eb6834", "#1baf7a"


def _configs(measurer):
    return sorted({c for (_, c) in measurer.samples}, key=lambda c: tuple(asdict(c).values()))


def _geo(values):
    return statistics.geometric_mean(values)


def _evenly(shapes, n):
    """n shapes spread over T and workloads."""
    ordered = sorted(shapes, key=lambda p: (p.m * p.n * p.k * p.batch, p.op, p.k))
    if n >= len(ordered):
        return ordered
    return [ordered[round(i * (len(ordered) - 1) / (n - 1))] for i in range(n)]


def tuner_kwargs(args):
    return dict(seed_per_config=args.seed_per_config, top_k=args.top_k, window=args.window,
                explore=args.explore, patience=args.patience)


def simulate(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval_predictor import GRID, INK, INK_2, SURFACE, _style

    tm, header, info = TableMeasurer.from_jsonl(args.tables, timing_seconds=args.timing_seconds)
    if args.compile_seconds is not None:
        tm.compile_seconds = args.compile_seconds
    limits = header["limits"]
    configs = _configs(tm)
    train = [p for p, i in info.items() if i["split"] == "train"]
    test = [p for p, i in info.items() if i["split"] == "test"]
    print(f"{header.get('gpu')}: {len(configs)} configs, {len(train)} train shapes, {len(test)} unseen-T "
          f"shapes; full grid on train = {len(configs) * len(train)} measurements; "
          f"cost per measurement {tm.timing_seconds}s + {tm.compile_seconds:.3f}s per new compile")

    def score(result, shapes):
        picks = best_configs(result.model, shapes, configs, result.excluded)
        regrets = [tm.regret(s, picks[s]) for s in shapes]
        return _geo(regrets), max(regrets)

    # ---- 1. tuning curves on the train shapes, several seeds
    joint_runs, per_shape_runs = [], []
    for seed in range(args.seeds):
        tm.reset()

        def on_round(_, r):
            (g, m), (gt, mt) = score(r, train), score(r, test)
            return {"train_geo": g, "train_max": m, "test_geo": gt, "test_max": mt}

        start = time.perf_counter()
        result = joint_tune(train, configs, tm, limits, budget=args.budget, rng_seed=seed,
                            on_round=on_round, **tuner_kwargs(args))
        result.rounds[-1]["cpu_seconds"] = time.perf_counter() - start
        joint_runs.append(result)
        tm.reset()

        def on_round_ps(_, picks, r):
            return {"train_geo": _geo(tm.regret(s, picks[s]) for s in train),
                    "train_max": max(tm.regret(s, picks[s]) for s in train)}

        _, ps = per_shape_tune(train, configs, tm, budget=len(configs) * len(train), rng_seed=seed,
                               on_round=on_round_ps)
        per_shape_runs.append(ps)

    print("\n[1] joint tuner on train shapes (final round of each seed)")
    print(f"  {'seed':>4} {'rounds':>6} {'measured':>8} {'% grid':>6} {'compiles':>8} {'gpu s':>6} "
          f"{'train geo/max':>14} {'unseen-T geo/max':>17}")
    for seed, r in enumerate(joint_runs):
        last = r.rounds[-1]
        print(f"  {seed:>4} {last['round']:>6} {last['measurements']:>8} "
              f"{100 * last['measurements'] / (len(configs) * len(train)):>5.1f}% {last['compiles']:>8} "
              f"{last['seconds']:>6.0f} {last['train_geo']:>7.3f}/{last['train_max']:<6.3f} "
              f"{last['test_geo']:>8.3f}/{last['test_max']:<6.3f}")
    print("  per-shape tuner with the same number of measurements (train geo/max): " + ", ".join(
        f"{_at(ps, r.rounds[-1]['measurements'], 'train_geo'):.3f}/{_at(ps, r.rounds[-1]['measurements'], 'train_max'):.3f}"
        for ps, r in zip(per_shape_runs, joint_runs)))

    # ---- 2. measurements to reach a target regret vs. number of shapes
    all_shapes = list(info)
    scaling = {t: {"joint": [], "per_shape": []} for t in TARGETS}
    for n in SCALING_SIZES:
        shapes = _evenly(all_shapes, n)
        reach = {t: {"joint": [], "per_shape": []} for t in TARGETS}
        for seed in range(args.seeds):
            tm.reset()

            def on_round_j(_, r, shapes=shapes):
                return {"geo": score(r, shapes)[0]}

            r = joint_tune(shapes, configs, tm, limits, budget=args.budget, rng_seed=seed,
                           on_round=on_round_j, **tuner_kwargs(args))
            tm.reset()

            def on_round_p(_, picks, res, shapes=shapes):
                return {"geo": _geo(tm.regret(s, picks[s]) for s in shapes)}

            _, ps = per_shape_tune(shapes, configs, tm, budget=len(configs) * n, rng_seed=seed,
                                   on_round=on_round_p)
            for t in TARGETS:
                reach[t]["joint"].append(_first(r.rounds, t))
                reach[t]["per_shape"].append(_first(ps.rounds, t))
        for t in TARGETS:
            for k in ("joint", "per_shape"):
                hits = [v for v in reach[t][k] if v is not None]
                scaling[t][k].append(statistics.mean(hits) if len(hits) == len(reach[t][k]) else None)

    print("\n[2] measurements until geomean regret <= target, on n shapes (mean over seeds; - = not reached)")
    print(f"  {'n shapes':>8} " + " ".join(f"{'joint ≤' + str(t):>12} {'per-shape ≤' + str(t):>15}" for t in TARGETS)
          + f" {'full grid':>10}")
    for i, n in enumerate(SCALING_SIZES):
        cells = []
        for t in TARGETS:
            for k in ("joint", "per_shape"):
                v = scaling[t][k][i]
                cells.append(f"{v:>{12 if k == 'joint' else 15}.0f}" if v is not None else f"{'-':>{12 if k == 'joint' else 15}}")
        print(f"  {n:>8} " + " ".join(cells) + f" {n * len(configs):>10}")

    # ---- 3. kernel set from the joint model of seed 0
    model, excluded = joint_runs[0].model, joint_runs[0].excluded
    dispatch_shapes = [p for _, _, p in sweep_problems(DISPATCH_T)]
    full_set = select_kernel_set(model, dispatch_shapes, configs, max_size=args.max_set, min_gain=0.0,
                                 excluded=excluded)
    auto_set = select_kernel_set(model, dispatch_shapes, configs, max_size=args.max_set,
                                 min_gain=args.min_gain, excluded=excluded)
    set_curve = []
    for size in range(1, len(full_set) + 1):
        subset = full_set[:size]
        picks = {s: min(subset, key=lambda c: model.predict_us(s, c)) for s in test}
        set_curve.append((_geo(tm.regret(s, picks[s]) for s in test), max(tm.regret(s, picks[s]) for s in test)))
    unrestricted = score(joint_runs[0], test)
    print(f"\n[3] kernel set (greedy over {len(dispatch_shapes)} dispatch shapes, T=1..128), "
          f"scored on unseen T")
    for size, (g, m) in enumerate(set_curve, 1):
        mark = "  <- auto stop (gain < {:.0%})".format(args.min_gain) if size == len(auto_set) else ""
        print(f"  {size} kernel(s): regret geo {g:.3f} max {m:.3f}   + {_name(full_set[size - 1])}{mark}")
    print(f"  all {len(configs) - len(excluded)} configs: regret geo {unrestricted[0]:.3f} max {unrestricted[1]:.3f}")

    # ---- plots
    out = args.plots
    out.mkdir(parents=True, exist_ok=True)
    grid_size = len(configs) * len(train)
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=SURFACE)
    _style(ax)
    for i, (r, ps) in enumerate(zip(joint_runs, per_shape_runs)):
        label = i == 0
        ax.plot([e["measurements"] for e in ps.rounds], [e["train_geo"] for e in ps.rounds], color=PER_SHAPE,
                linewidth=2, alpha=0.9 if label else 0.35, label="Per-shape tuner (train shapes)" if label else None)
        xs = [e["measurements"] for e in r.rounds]
        ax.plot(xs, [e["train_geo"] for e in r.rounds], color=JOINT, linewidth=2, alpha=0.9 if label else 0.35,
                marker="o", markersize=4, label="Joint tuner (train shapes)" if label else None)
        ax.plot(xs, [e["test_geo"] for e in r.rounds], color=JOINT_UNSEEN, linewidth=2,
                alpha=0.9 if label else 0.35, label="Joint tuner (unseen T, never measured)" if label else None)
    ax.axvline(grid_size, color=INK_2, linewidth=1, linestyle="--")
    ax.text(grid_size, 1.01, " full grid", color=INK_2, fontsize=9, va="bottom")
    ax.axhline(1, color=INK_2, linewidth=1)
    ax.set_xscale("log")
    ax.set_ylim(0.98, min(2.0, ax.get_ylim()[1]))
    ax.set_xlabel("measurements (log scale)", color=INK_2, fontsize=9)
    ax.set_ylabel("geomean latency / best  (1 = optimal)", color=INK_2, fontsize=9)
    ax.set_title(f"Tuning curves, {header.get('gpu')}  ({args.seeds} seeds)", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / "tuning_curve.png", dpi=160)

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(11, 4.3), facecolor=SURFACE, sharey=True)
    for ax, t in zip(axes, TARGETS):
        _style(ax)
        ax.plot(SCALING_SIZES, [n * len(configs) for n in SCALING_SIZES], color=INK_2, linewidth=1,
                linestyle="--", label="Measure every config on every shape")
        for k, color, label in (("per_shape", PER_SHAPE, "Per-shape tuner"), ("joint", JOINT, "Joint tuner")):
            pts = [(n, v) for n, v in zip(SCALING_SIZES, scaling[t][k]) if v is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=label)
        ax.set_yscale("log")
        ax.set_title(f"to reach geomean regret ≤ {t}", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("number of shapes tuned", color=INK_2, fontsize=9)
    axes[0].set_ylabel("measurements (log scale)", color=INK_2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Tuning cost vs. number of shapes (paper Table 1 / Fig. 9)", color=INK, fontsize=11,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "cost_vs_shapes.png", dpi=160)

    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=SURFACE)
    _style(ax)
    sizes = list(range(1, len(set_curve) + 1))
    ax.plot(sizes, [g for g, _ in set_curve], color=JOINT, linewidth=2, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=2, label="geomean")
    ax.plot(sizes, [m for _, m in set_curve], color=PER_SHAPE, linewidth=2, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=2, label="worst shape")
    ax.axhline(1, color=INK_2, linewidth=1)
    ax.axvline(len(auto_set), color=GRID, linewidth=6, zorder=0)
    ax.set_xlabel("kernels in the dispatch set  (shaded: automatic stop)", color=INK_2, fontsize=9)
    ax.set_ylabel("latency / best on unseen T", color=INK_2, fontsize=9)
    ax.set_title("How many kernels does the dispatcher need?", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / "kernel_set_size.png", dpi=160)
    summary = {"gpu": header.get("gpu"), "configs": len(configs), "train_shapes": len(train),
               "joint_final": [r.rounds[-1] for r in joint_runs], "scaling_sizes": SCALING_SIZES,
               "scaling": {str(t): v for t, v in scaling.items()},
               "kernel_set": [_name(c) for c in auto_set], "set_curve": set_curve,
               "args": {k: str(v) for k, v in vars(args).items()}}
    (out / "tuner_results.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"\nsaved plots and tuner_results.json to {out}/")


def _at(per_shape_result, measurements, key):
    """Per-shape metric at the last round with at most ``measurements`` measurements."""
    rounds = [e for e in per_shape_result.rounds if e["measurements"] <= measurements]
    return rounds[-1][key] if rounds else math.inf


def _first(rounds, target):
    for e in rounds:
        if e["geo"] <= target:
            return e["measurements"]
    return None


def _name(config):
    return f"bm{config.block_m}_bn{config.block_n}_bk{config.block_k}_w{config.num_warps}_s{config.num_stages}"


def tune(args):
    """Run the joint tuner once and save the model with its kernel set (for dispatch)."""
    if args.table:
        measurer, header, info = TableMeasurer.from_jsonl(args.table)
        limits, gpu = header["limits"], header.get("gpu")
        configs = _configs(measurer)
        shapes = [p for p, i in info.items() if i["split"] == "train"]
    else:
        import torch
        from dietcode.measure import kernel_accepts
        from dietcode.search_space import device_limits, enumerate_configs

        measurer = GpuMeasurer(repeats=args.repeats)
        limits = device_limits(measurer.device)
        gpu = torch.cuda.get_device_name(measurer.device)
        configs = [c for c in enumerate_configs(limits) if kernel_accepts(c)]
        shapes = [p for _, _, p in sweep_problems(args.train_t)]
    print(f"{gpu}: tuning {len(configs)} configs on {len(shapes)} shapes, budget {args.budget}", flush=True)

    def progress(i, r):
        print(f"  round {i}: {r.measurements} measurements, {r.seconds:.0f}s", flush=True)
        return {}

    result = joint_tune(shapes, configs, measurer, limits, budget=args.budget, rng_seed=args.seed,
                        on_round=progress, **tuner_kwargs(args))
    dispatch_shapes = [p for _, _, p in sweep_problems(DISPATCH_T)]
    kernel_set = select_kernel_set(result.model, dispatch_shapes, configs, max_size=args.max_set,
                                   min_gain=args.min_gain, excluded=result.excluded)
    model = result.model
    model.metadata.update({
        "gpu": gpu, "source": "joint_tune", "kernel_set": [asdict(c) for c in kernel_set],
        "tuning": {"measurements": result.measurements, "compiles": result.compiles,
                   "seconds": result.seconds, "rounds": len(result.rounds), "failures": result.failures,
                   "excluded_configs": len(result.excluded), **tuner_kwargs(args)},
    })
    model.save(args.output)
    if args.table is None:
        records = args.output.with_suffix(".measurements.jsonl")
        records.write_text("".join(json.dumps(r) + "\n" for r in measurer.records))
        print(f"measurements saved to {records}")
    print(f"{result.measurements} measurements ({result.compiles} compiles, {result.seconds:.0f}s GPU time); "
          f"kernel set: {', '.join(_name(c) for c in kernel_set)}; saved {args.output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--budget", type=int, default=10**9, help="max measurements (default: until converged)")
        p.add_argument("--seed-per-config", type=int, default=2)
        p.add_argument("--top-k", type=int, default=2)
        p.add_argument("--window", type=int, default=8)
        p.add_argument("--explore", type=float, default=0.1)
        p.add_argument("--patience", type=int, default=2)
        p.add_argument("--max-set", type=int, default=8)
        p.add_argument("--min-gain", type=float, default=0.01)

    s = sub.add_parser("simulate")
    s.add_argument("tables", type=Path, nargs="+")
    s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--timing-seconds", type=float, default=0.05)
    s.add_argument("--compile-seconds", type=float, help="override the table's median compile time")
    s.add_argument("--plots", type=Path, default=Path("results/plots/tuner"))
    common(s)
    t = sub.add_parser("tune")
    src = t.add_mutually_exclusive_group(required=True)
    src.add_argument("--table", type=Path, nargs="+")
    src.add_argument("--gpu", action="store_true")
    t.add_argument("--unlock-kernel-configs", action="store_true", help=argparse.SUPPRESS)  # no longer needed
    t.add_argument("--train-t", type=lambda v: [int(x) for x in v.split(",")], default=TRAIN_T)
    t.add_argument("--repeats", type=int, default=15)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--output", type=Path, required=True)
    common(t)
    args = parser.parse_args(argv)
    simulate(args) if args.command == "simulate" else tune(args)


if __name__ == "__main__":
    main()
