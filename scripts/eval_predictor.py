"""Train the cost model on some sequence lengths T and test it on unseen ones.

    # 1. measure train + test shapes (writes results/tuning/eval-*.jsonl)
    python scripts/eval_predictor.py measure --unlock-kernel-configs --config-stride 2
    # 2. fit on train T, score on test T, draw plots into results/plots/
    python scripts/eval_predictor.py analyze results/tuning/eval-....jsonl

``--unlock-kernel-configs`` TEMPORARILY bypasses Person 1's ``_validate_config``
inside this process only (their source is untouched), so configs outside its
current 16-64 tile / 4-8 warp / 2-4 stage limits can be measured.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_search_space import sweep_problems  # noqa: E402
from dietcode.search_space import enumerate_configs  # noqa: E402

# Odd T gives sizes that are not multiples of 16, which Triton compiles as a different
# kernel; train T must cover that case because every test T below is odd.
TRAIN_T = [1, 9, 16, 25, 33, 57, 64, 97, 128]
TEST_T = [5, 43, 81, 119]  # from the paper's evaluation points (Fig. 8/10)


def measure(args):
    import torch
    import triton
    from dietcode import kernels
    from dietcode.measure import kernel_accepts, make_inputs, measure_config
    from dietcode.search_space import device_limits

    if args.unlock_kernel_configs:
        kernels._validate_config = lambda config: None  # temporary, this process only
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(args.seed)
    limits = device_limits(device)
    configs = enumerate_configs(limits)[:: args.config_stride]
    configs = [c for c in configs if kernel_accepts(c)]
    problems = ([("train", *p) for p in sweep_problems(args.train_t)]
                + [("test", *p) for p in sweep_problems(args.test_t)])
    inputs = {id(p): make_inputs(torch, p, device) for *_, p in problems}
    output = args.output or Path(f"results/tuning/eval-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    header = {"kind": "header", "gpu": torch.cuda.get_device_name(device), "limits": limits,
              "torch": torch.__version__, "triton": triton.__version__, "kernel": "dietcode.kernels",
              "unlocked": args.unlock_kernel_configs, "config_stride": args.config_stride,
              "train_t": args.train_t, "test_t": args.test_t, "num_configs": len(configs)}
    print(f"{len(configs)} configs x {len(problems)} shapes -> {output}", flush=True)
    start = time.perf_counter()
    with output.open("w") as f:
        f.write(json.dumps(header) + "\n")
        for i, config in enumerate(configs):
            for split, workload, t, problem in problems:
                record = measure_config(torch, config, problem, inputs[id(problem)],
                                        warmup=args.warmup, repeats=args.repeats)
                record.update(kind="measurement", split=split, workload=workload, t=t)
                f.write(json.dumps(record) + "\n")
                if record.get("error_type"):
                    break
            f.flush()
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(configs)} configs, {time.perf_counter() - start:.0f}s", flush=True)
    print(f"done in {time.perf_counter() - start:.0f}s")


# Reference palette (dataviz skill, light mode): categorical slots 1-3, text, surface.
SERIES = {"full": "#2a78d6", "paper": "#eb6834", "static": "#1baf7a"}
LABELS = {"full": "DietCode model (full)", "paper": "Paper model (one θ per config)",
          "static": "Single best config (fixed)"}
INK, INK_2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
WORKLOADS = [("dense", "Dense  [16T,768]×[768,2304]"), ("bmm_nt", "BMM-NT  [192,T,64]×[192,64,T]"),
             ("bmm_nn", "BMM-NN  [192,T,T]×[192,T,64]")]


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)


def _remeasure(header, by_shape, models, static, top=3):
    """Re-time each method's pick and the `top` fastest configs per shape; keep the faster timing.

    One slow outlier (clock dip, background load) can make a good pick look bad or a
    bad config look best; timing the decisive configs twice removes most of that.
    """
    import torch
    from dietcode import kernels
    from dietcode.measure import make_inputs, measure_config

    if header.get("unlocked"):
        kernels._validate_config = lambda config: None  # temporary, this process only
    device = torch.device("cuda", torch.cuda.current_device())
    changed = 0
    for rs in by_shape.values():
        problem = rs[0]["sample"].problem
        decisive = {r["config_name"] for r in sorted(rs, key=lambda r: r["latency"])[:top]} | {static}
        for model in models.values():
            usable = [r for r in rs if model.knows(r["sample"].config)]
            decisive.add(min(usable, key=lambda r: model.predict_us(problem, r["sample"].config))["config_name"])
        inputs = make_inputs(torch, problem, device)
        for r in rs:
            if r["config_name"] in decisive:
                again = measure_config(torch, r["sample"].config, problem, inputs, repeats=15)
                if again.get("ok") and min(again["kernel_us"]) < r["latency"] * 0.9:
                    changed += 1
                r["latency"] = min(r["latency"], min(again["kernel_us"]) if again.get("ok") else r["latency"])
    print(f"remeasured decisive configs; {changed} timings dropped by more than 10%\n")


def analyze(args):
    import math
    import statistics
    from collections import defaultdict

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dietcode.contracts import KernelConfig, Problem
    from dietcode.cost_model import ModelSpec, Sample, config_key, fit, spearman

    field = {"kernel": "kernel_us_median", "kernel-min": "kernel_us"}[args.latency]
    header, unique = {}, {}
    for path in args.data:  # several files can be combined, e.g. extra train T measured later
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("kind") == "header":
                if header and header.get("gpu") != row.get("gpu"):
                    raise SystemExit(f"{path} was measured on {row.get('gpu')}, not {header.get('gpu')}")
                header = header or row
            elif row.get("ok"):
                value = row[field]
                row["latency"] = min(value) if isinstance(value, list) else value
                key = (row["split"], row["workload"], row["t"], row["config_name"])
                if key not in unique or row["latency"] < unique[key]["latency"]:
                    unique[key] = row
    rows = list(unique.values())
    for row in rows:
        row["sample"] = Sample(Problem(**row["problem"]), KernelConfig(**row["config"]), row["latency"],
                               row.get("n_regs"), row.get("shared_bytes"))
    limits = header["limits"]
    train_t = sorted({r["t"] for r in rows if r["split"] == "train"})
    test_t = sorted({r["t"] for r in rows if r["split"] == "test"})

    # Configs whose compiled kernel spills registers on a train shape are dropped from the
    # candidates (decided from train data only). They are slow and badly predicted.
    spilling = {r["config_name"] for r in rows if r["split"] == "train" and (r.get("n_spills") or 0) > 0}
    oracle = defaultdict(lambda: float("inf"))  # best over ALL measured configs, spilling or not
    for r in rows:
        oracle[(r["split"], r["workload"], r["t"])] = min(oracle[(r["split"], r["workload"], r["t"])],
                                                           r["latency"])
    if not args.keep_spilling:
        rows = [r for r in rows if r["config_name"] not in spilling]
    by_shape = defaultdict(list)  # (split, workload, t) -> rows
    for r in rows:
        by_shape[(r["split"], r["workload"], r["t"])].append(r)
    train = [r["sample"] for r in rows if r["split"] == "train"]
    models = {"full": fit(train, limits, ModelSpec()),
              "paper": fit(train, limits, ModelSpec(tile_overhead=False, alignment=False))}

    # Static baseline: the config with the lowest geomean slowdown over train shapes.
    slowdowns = defaultdict(list)
    for (split, _, _), rs in by_shape.items():
        if split == "train":
            best = min(r["latency"] for r in rs)
            for r in rs:
                slowdowns[r["config_name"]].append(r["latency"] / best)
    n_train_shapes = sum(1 for k in by_shape if k[0] == "train")
    static = min((n for n, v in slowdowns.items() if len(v) == n_train_shapes),
                 key=lambda n: statistics.geometric_mean(slowdowns[n]))

    if args.remeasure:
        _remeasure(header, by_shape, models, static)

    results = []  # one dict per shape
    scatter = defaultdict(list)  # workload -> (measured, predicted) on test shapes
    for (split, workload, t), rs in sorted(by_shape.items(), key=lambda kv: (kv[0][1], kv[0][2])):
        best = min(rs, key=lambda r: r["latency"])
        best_us = min(best["latency"], oracle[(split, workload, t)])
        entry = {"split": split, "workload": workload, "t": t, "best_us": best_us,
                 "best": best["config_name"]}
        for name, model in models.items():
            usable = [r for r in rs if model.knows(r["sample"].config)]
            pred = [model.predict_us(r["sample"].problem, r["sample"].config) for r in usable]
            meas = [r["latency"] for r in usable]
            pick = min(range(len(usable)), key=pred.__getitem__)
            entry[f"{name}_regret"] = meas[pick] / best_us
            entry[f"{name}_spearman"] = spearman(pred, meas)
            entry[f"{name}_pick"] = usable[pick]["config_name"]
            entry[f"{name}_logerr"] = statistics.median(abs(math.log(p / m)) for p, m in zip(pred, meas))
            if name == "full" and split == "test":
                scatter[workload] += list(zip(meas, pred))
        static_rows = [r for r in rs if r["config_name"] == static]
        entry["static_regret"] = static_rows[0]["latency"] / best_us if static_rows else float("nan")
        results.append(entry)

    # ---- text summary
    print(f"{header['gpu']}  triton {header['triton']}  kernel {header['kernel']}  "
          f"unlocked={header['unlocked']}  configs={header['num_configs']}")
    print(f"train T={train_t}  test T={test_t}  latency={args.latency}  "
          f"spilling configs {'kept' if args.keep_spilling else 'dropped'}: {len(spilling)}")
    print(f"fit: full kappa={models['full'].kappa:.2f} rmse(log)={models['full'].metadata['train_rmse_log']:.3f}; "
          f"paper kappa={models['paper'].kappa:.2f} rmse(log)={models['paper'].metadata['train_rmse_log']:.3f}; "
          f"static config={static}\n")
    print(f"{'split':<6}{'shape':<14}{'best us':>9}  {'spearman':>8} {'|log err|':>9}  "
          f"{'regret: full':>12} {'paper':>6} {'static':>7}   full pick / true best")
    for e in results:
        print(f"{e['split']:<6}{e['workload'] + ' T=' + str(e['t']):<14}{e['best_us']:>9.2f}  "
              f"{e['full_spearman']:>8.3f} {e['full_logerr']:>9.3f}  {e['full_regret']:>12.3f} "
              f"{e['paper_regret']:>6.3f} {e['static_regret']:>7.3f}   {e['full_pick']} / {e['best']}")
    for split in ("train", "test"):
        es = [e for e in results if e["split"] == split]
        print(f"\n{split} ({len(es)} shapes): " + "  ".join(
            f"{n}: regret geo {statistics.geometric_mean(e[f'{n}_regret'] for e in es):.3f} "
            f"max {max(e[f'{n}_regret'] for e in es):.3f}" for n in ("full", "paper", "static")),
            end="")
        print(f"  | full spearman mean {statistics.mean(e['full_spearman'] for e in es):.3f}")

    # ---- figure 1: predicted vs measured on test shapes, one panel per workload
    args.plots.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), facecolor=SURFACE)
    for ax, (workload, title) in zip(axes, WORKLOADS):
        _style(ax)
        pts = scatter[workload]
        meas, pred = [p[0] for p in pts], [p[1] for p in pts]
        lo, hi = min(meas + pred) * 0.8, max(meas + pred) * 1.25
        ax.fill_between([lo, hi], [lo / 2, hi / 2], [lo * 2, hi * 2], color=GRID, alpha=0.6, linewidth=0)
        ax.plot([lo, hi], [lo, hi], color=INK_2, linewidth=1, linestyle="--")
        ax.scatter(meas, pred, s=9, color=SERIES["full"], alpha=0.45, linewidths=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        rho = statistics.mean(e["full_spearman"] for e in results
                              if e["split"] == "test" and e["workload"] == workload)
        ax.set_title(f"{title}\nmean Spearman {rho:.2f} (test T={test_t})",
                     fontsize=10, color=INK, loc="left")
        ax.set_xlabel("measured kernel time (µs)", color=INK_2, fontsize=9)
    axes[0].set_ylabel("predicted (µs)", color=INK_2, fontsize=9)
    fig.suptitle("Predicted vs measured latency, every config on unseen T  (dashed: exact; band: within 2×)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.plots / "pred_vs_measured.png", dpi=160)

    # ---- figure 2: slowdown of the chosen config vs the oracle, across T
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), facecolor=SURFACE, sharey=True)
    ymax = max(max(e[f"{n}_regret"] for n in SERIES if not math.isnan(e[f"{n}_regret"])) for e in results)
    for ax, (workload, title) in zip(axes, WORKLOADS):
        _style(ax)
        es = [e for e in results if e["workload"] == workload]
        for t in test_t:
            ax.axvspan(t - 2.5, t + 2.5, color=GRID, alpha=0.7, linewidth=0)
        for name, color in SERIES.items():
            ts = [e["t"] for e in es]
            ys = [e[f"{name}_regret"] for e in es]
            ax.plot(ts, ys, color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=LABELS[name])
        ax.axhline(1, color=INK_2, linewidth=1)
        ax.set_ylim(0.95, ymax * 1.08)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("sequence length T  (shaded: unseen test T)", color=INK_2, fontsize=9)
    axes[0].set_ylabel("chosen latency / best measured  (1 = optimal)", color=INK_2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.suptitle("How much slower is the config each method picks than the best config?",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.plots / "regret_vs_T.png", dpi=160)

    # ---- figure 3: absolute latency, oracle vs model pick
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), facecolor=SURFACE)
    for ax, (workload, title) in zip(axes, WORKLOADS):
        _style(ax)
        es = [e for e in results if e["workload"] == workload]
        ts = [e["t"] for e in es]
        ax.plot(ts, [e["best_us"] for e in es], color=INK_2, linewidth=1, linestyle="--",
                label="best measured config (oracle)")
        ax.plot(ts, [e["best_us"] * e["full_regret"] for e in es], color=SERIES["full"], linewidth=2,
                marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, label=LABELS["full"])
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("sequence length T", color=INK_2, fontsize=9)
    axes[0].set_ylabel("kernel time (µs)", color=INK_2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.suptitle("Latency of the model's pick vs the best measured config", color=INK, fontsize=11,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.plots / "latency_vs_T.png", dpi=160)
    (args.plots / "eval_results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"\nsaved plots and eval_results.json to {args.plots}/")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--unlock-kernel-configs", action="store_true")
    m.add_argument("--config-stride", type=int, default=1, help="measure every n-th default config")
    m.add_argument("--train-t", type=lambda s: [int(v) for v in s.split(",") if v], default=TRAIN_T)
    m.add_argument("--test-t", type=lambda s: [int(v) for v in s.split(",") if v], default=TEST_T)
    m.add_argument("--warmup", type=int, default=5)
    m.add_argument("--repeats", type=int, default=15)
    m.add_argument("--seed", type=int, default=521)
    m.add_argument("--output", type=Path)
    a = sub.add_parser("analyze")
    a.add_argument("data", type=Path, nargs="+", help="one or more measurement files from the same GPU")
    a.add_argument("--keep-spilling", action="store_true",
                   help="keep configs that spill registers on a train shape (dropped by default)")
    a.add_argument("--latency", choices=["kernel", "kernel-min"], default="kernel-min")
    a.add_argument("--plots", type=Path, default=Path("results/plots"))
    a.add_argument("--remeasure", action="store_true",
                   help="re-time each method's pick and the fastest configs on the GPU (min of both)")
    args = parser.parse_args(argv)
    if args.command == "measure":
        measure(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
