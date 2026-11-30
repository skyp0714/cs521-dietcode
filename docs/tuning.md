# Joint tuner, per-shape baseline and kernel set

**Input:** train shapes, the config search space, a way to measure a (shape, config) pair.
**Output:** a frozen cost model JSON whose `metadata.kernel_set` lists the ≤ 8 configs the
dispatcher should load, plus the tuning cost (measurements, compiles, GPU seconds).
Code: [tuning.py](../src/dietcode/tuning.py), [run_tuner.py](../scripts/run_tuner.py).
Paper: §3.3 (joint learning), Table 1 and Fig. 9 (tuning cost), §4.3 (dispatch).

## Why

Measuring every config on every shape works but costs `configs × shapes` measurements
(356 × 26 = 9,256 for the A100 train shapes). Tuning each shape separately (Ansor, Triton
autotune) still grows with the number of shapes. DietCode's claim is that if all shapes share
**one** search space and **one** cost model, tuning cost stays roughly flat as shapes are added.

What is shared: our model learns `(α, β)` per config, and those do not depend on the shape.
So measuring config `c` on shape A improves the prediction of `c` on every other shape.

## Joint tuner (`joint_tune`)

```
1. Seed     measure every config on 2 shapes (with different K-step counts, so α can
            be fitted), spread evenly over the shapes; fit the model.
2. Round    for every shape: rank configs by predicted latency; measure the top 2
            not yet measured on that shape, looking only at the 8 best-ranked;
            plus 10% extra random (shape, config) pairs; refit.
3. Stop     budget spent; or the predicted best config of every shape has not
            changed for 2 rounds and nothing in the top 8 is left to measure
            (or 4 rounds unchanged).
4. Select   the kernel set (below).
```

- **Seeding is the fixed cost** (2 × configs = 712 on the A100), and it does not depend on the
  number of shapes. Our model cannot predict a config it has never measured, so every config is
  measured at least once. A feature-based model (XGBoost) could skip part of this; see
  [cost-model.md](cost-model.md).
- **Top-k per shape** spends measurements where they decide the answer: on the configs each
  shape is about to pick. A config predicted too fast gets measured and drops; one predicted too
  slow can only be found by the random 10%.
- **Configs that fail or spill registers** are dropped after their first such measurement.
- The early rounds are noisy: after seeding, many configs have 2 measurements and
  borrow parameters for alignment patterns they were not measured on. Picks settle within
  about 20–30 rounds.

Parameters: `--seed-per-config 2 --top-k 2 --window 8 --explore 0.1 --patience 2`.

## Per-shape tuner (`per_shape_tune`)

The Ansor / Triton-autotune analogue, with the same measurement function and configs. Each
shape measures configs in its own random order, round-robin so every shape gets an equal share
of the budget; its pick is the fastest config it measured. Random order is the fair search
here: our model learns per config, so a model fitted on one shape cannot rank configs that
shape has not measured. With an unlimited budget it is exhaustive (Triton autotune).

## Kernel set (`select_kernel_set`)

The dispatcher should load a few kernels, not all 730: each config is a separate Triton
compile per alignment pattern, and the dispatcher scores every candidate on a new shape.

```
shapes = every shape the dispatcher may see: T = 1..128 × {dense, BMM-NT, BMM-NN} (384)
repeat while the set has < 8 configs:
    add the config c minimizing  Σ_shapes log( min predicted latency over set ∪ {c} / best predicted )
    stop if the geomean slowdown improves by < 1%
```

- Predictions only: no shape needs to be measured, so this covers every T, not just train T.
- Log ratios, so a 2× loss on a 2 µs BMM counts as much as on a 200 µs GEMM.
- "Best in the set" uses predictions, exactly as `RuntimeDispatcher` picks.
- The first pick is the best single config; later picks cover the shapes the set handles worst.

## Results (offline simulation)

`run_tuner.py simulate` replays a complete table: "measuring" is a lookup, so every pick can
be scored against the true best. Regret = latency of the pick / best latency. Three seeds.

**A100 MIG 2g.20gb** (28 SMs), 356 configs, train T = 1, 9, 16, 25, 33, 57, 64, 97, 128 (26 shapes):

| | measurements | train regret (geo / worst) | unseen T regret (geo / worst) |
| --- | --- | --- | --- |
| Joint tuner, at its own stop | 1,522–1,582 (16–17% of the grid) | 1.04–1.05 / 1.18–1.26 | 1.04–1.09 / 1.15–1.52 |
| Per-shape tuner, same number of measurements | same | 1.08–1.09 / 1.24–1.42 | — (would have to tune each new T) |
| Model fitted on the full grid | 9,256 | — | 1.042 / 1.112 |

Measurements until geomean regret ≤ target, on n shapes (mean of 3 seeds):

| shapes | joint ≤ 1.10 | per-shape ≤ 1.10 | joint ≤ 1.05 | per-shape ≤ 1.05 | full grid |
| --- | --- | --- | --- | --- | --- |
| 3 | 837 | 191 | 842 | 506 | 1,068 |
| 6 | 727 | 250 | 886 | 710 | 2,136 |
| 12 | 1,113 | 640 | — (1 seed missed) | 1,288 | 4,272 |
| 24 | 1,419 | 1,208 | 1,538 | 2,704 | 8,544 |
| 38 | 1,785 | 2,267 | 1,890 | 3,952 | 13,528 |

- Joint cost grows slowly (seeding dominates); per-shape cost grows linearly. They cross at about
  10 shapes (≤ 1.05) or 30 shapes (≤ 1.10). The full dynamic range is 384 shapes (T = 1..128 ×
  3 workloads): per-shape tuning extrapolates to about 40,000 measurements at ≤ 1.05, while the
  joint tuner needs no extra measurements for unseen T at all.
- For a handful of shapes, per-shape tuning is cheaper. This is the paper's trade-off
  (Table 1: O(1) vs O(|S|)), with our crossover point.

Kernel set on unseen T (from the seed-0 joint model):

| kernels | 1 | 2 | 3 | 4 | 5 | **6 (auto stop)** | 7 | 8 | all 303 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| geomean | 1.43 | 1.28 | 1.24 | 1.17 | 1.13 | **1.12** | 1.12 | 1.12 | 1.07 |
| worst | 2.83 | 2.23 | 2.23 | 1.48 | 1.32 | **1.26** | 1.26 | 1.30 | 1.20 |

One kernel is the "fixed config" baseline. Six kernels close most of the gap; the set costs
about 5% against choosing from all configs.

**RTX 5060 laptop** (26 SMs), 328 configs, same train T (`eval-laptop.jsonl` + `eval-laptop-odd.jsonl`):

- Joint tuner stops at 1,383–1,471 measurements (16–17% of the grid): train regret 1.03–1.06;
  per-shape tuner with the same measurements 1.06–1.09.
- Unseen T: 1.05–1.14 geomean. The worst case of 2.32 in two seeds is BMM-NN T = 43, where the
  table holds a known glitched timing (12.8 µs, re-measured at 5.5 µs; see experiments.md):
  the simulation trusts the table, so that pick is scored against a wrong number.
- Measurements to reach ≤ 1.05 on 3 / 12 / 24 / 38 shapes: joint 753 / 1,037 / 1,396 / 1,797,
  per-shape 317 / 1,488 / 2,032 / 3,483. Same crossover as the A100 (about 10 shapes). At ≤ 1.10
  per-shape stays cheaper up to 38 shapes on this GPU.
- Kernel set: 6 kernels (auto stop), unseen-T regret 1.063 vs. 1.051 choosing from all 290
  usable configs; one fixed config 1.230.

Plots: `results/plots/tuner/<gpu>/` — `tuning_curve.png`, `cost_vs_shapes.png`,
`kernel_set_size.png` (`results/` is not committed).

**Caveats.** GPU seconds in the simulation use the table's compile time, which came from a warm
Triton disk cache (0.03 s); a real run on the laptop took about 0.33 s per measurement, mostly
compiling. Count measurements and compiles, not simulated seconds. A100 numbers are from a MIG
slice; rerun on the H100.

## Running

```bash
# offline simulation (no GPU), any complete eval table(s)
python scripts/run_tuner.py simulate results/tuning/eval-a100-mig2g.jsonl --plots results/plots/tuner/a100

# real tuning on the GPU -> model + kernel set for dispatch (+ .measurements.jsonl log)
python scripts/run_tuner.py tune --gpu --output results/models/h100-tuned.json
```

A real run measures about 2 × configs + a few hundred pairs: roughly 1,500–2,000 measurements,
about 10 minutes at 0.3 s each.

## Dispatch integration (not done yet)

The tuned model stores its kernel set in `metadata.kernel_set` (a list of `KernelConfig` fields).
`benchmark.load_dispatcher` still builds candidates from Person 1's 4 `DEFAULT_CONFIGS`; it
should use `make_candidates([KernelConfig(**c) for c in metadata["kernel_set"]])` when present.
Person 1's kernel now accepts every config in the search space (`DEFAULT_CHOICES`), so any
tuned set can be built.
