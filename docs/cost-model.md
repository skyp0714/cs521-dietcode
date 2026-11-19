# Cost model: our implementation vs. the DietCode paper

**Input:** a problem `P = (batch, m, n, k)` and a kernel config `M = (BM, BN, BK, warps, stages)`.
**Output:** `DietCodePredictor.predict_us(P, M)`, the predicted kernel time in µs.
Code: [cost_model.py](../src/dietcode/cost_model.py). Paper: Zheng et al., MLSys 2022, §3.2 and §4.2.
How to run the experiments: [experiments.md](experiments.md).

## How it works

A Triton matmul kernel splits the output `C` into `BM × BN` tiles. Each tile is one
thread block, which loops over K in steps of `BK`. The GPU runs as many blocks at once
as it has room for (`slots`); the rest wait for the next *wave*. So kernel time is
roughly **number of waves × time of one wave**, and the model predicts exactly that:

```
tiles      = batch · ⌈m/BM⌉ · ⌈n/BN⌉            how many blocks the kernel launches
k_steps    = ⌈k/BK⌉                             loop iterations per block
slots      = num_SMs · blocks_per_SM(M)         blocks that fit on the GPU at once
f_occ      = κ · tiles / ceil_by(tiles, slots) + (1 − κ)
latency_us = (tiles / slots) / f_occ  ·  (α_M + β_M · k_steps)
             └──── number of waves ───┘  └──── time of one wave ──┘
```

The two halves come from different places:

- **Shape-dependent, computed (no learning).** `tiles`, `k_steps` and the wave count
  depend only on the shape and the tile sizes. The ceilings (`⌈m/BM⌉` …) are the
  *padding* penalty: for m = 80 and BM = 64 the kernel computes 2 tiles = 128 rows,
  so 37.5% of the work is wasted. `f_occ` is the *occupancy* penalty: with κ = 1,
  `(tiles/slots)/f_occ` equals `⌈tiles/slots⌉`, so 220 tiles on 216 slots cost 2 full
  waves, not 1.02. κ < 1 softens that step; κ is fitted once for the whole GPU.
- **Shape-generic, learned (per config).** `α_M + β_M · k_steps` is how long one wave
  of this config takes: `α_M` is the fixed cost of a tile (launch, prologue, writing the
  output), `β_M` the cost of each K step. These two numbers depend on the config but
  **not** on the shape, which is what lets one set of measurements serve every shape.

`blocks_per_SM(M)` is the smallest of three limits per SM: threads (`32 · warps`),
registers (from the compiled kernel's `n_regs`) and shared memory (from the compiled
kernel's `shared`). The measurement harness records `n_regs` and `shared` per config.

**Example** (A100, 108 SMs). Dense at T = 5 is `m = 80, n = 2304, k = 768`. Config
`BM=64, BN=128, BK=32` gives `tiles = 2 · 18 = 36` and `k_steps = 24`. If 2 blocks
fit per SM, `slots = 216`, so all 36 tiles run in a single, mostly empty wave
(with κ = 1: 1 wave). Predicted latency ≈ `α_M + 24 β_M`. A config with BM = 16
would avoid padding (80 = 5 · 16) but launch 2.5× more, smaller tiles; the model trades these off
using each config's measured `α, β`.

**Fitting.** Given kernel-only measurements of configs on train shapes, `fit()`:
1. computes `blocks_per_SM` for each config from its measured registers and shared memory;
2. for each κ in {0, 0.05, …, 1}: computes each sample's wave count, then fits each
   config's `(α_M, β_M)` by weighted least squares on `latency / waves = α + β · k_steps`
   (weights make it a relative-error fit), clamping both to be ≥ 0;
3. keeps the κ with the lowest squared error of log latency.

A config needs measurements at two or more different `k_steps` to learn `α`;
otherwise `α = 0`. With `alignment` on, each config gets separate `(α, β)` for three
groups of shapes, because Triton compiles a different kernel for each: some dimension
is 1 (`"1"`), m, n and k all multiples of 16 (`"a"`), and the rest (`"u"`). A group
with no measurements borrows a neighbouring group's numbers unchanged.

**The training shapes must cover every group the test shapes fall in.** In the BERT
sweeps, dense is always aligned (m = 16T), but BMM at odd T is unaligned. Training with
only one odd T left unaligned BMM almost unlearned: on the A100, BMM predictions were off
by up to 10× for slow configs. Adding odd train T (9, 25, 57, 97) halved the BMM error
on the laptop (median log error 0.13–0.31 → 0.07–0.12).

**Using it.** `DietCodePredictor` stores κ, the device limits and each config's
`(α, β, blocks_per_SM)` in JSON. `predict_us` is a few lines of pure Python, so
`RuntimeDispatcher` can call it for every candidate the first time it sees a shape,
then cache the choice. A model is only valid for the GPU it was measured on.

## The paper's model (Eq. 3)

```
Cost_M(P) = f_MK(FeatureExtractor(M)) · f_OCC(P/M) · f_pad(P, M)      (cost = throughput, higher is better)

f_OCC(P/M) = k · (P/M) / ceil_by(P/M, NumCores) + (1 − k)              (k learned; b = 1 − k)
f_pad(P,M) = pad_by(P, M) / P                                          (padded vs. real program size)
```

- `f_MK` is the only learned, shape-generic part: XGBoost over program features of the
  micro-kernel (loop structure, memory access), trained on hardware measurements
  during an evolutionary search.
- `f_OCC` and `f_pad` are computed from the shape. `P/M` is the number of times the
  micro-kernel runs, and each run is assumed to occupy one hardware core.
- After tuning, every shape votes for its best kernel (argmax of `Cost`). A decision
  tree trained on those votes is exported as C code for runtime dispatch.

## Our model

```
tiles      = batch · ⌈m/BM⌉ · ⌈n/BN⌉                    # padded tiles      (f_pad)
k_steps    = ⌈k/BK⌉                                     # padded K loop     (f_pad)
slots      = num_SMs · blocks_per_SM(M)                 # resident blocks
f_occ      = κ · tiles / ceil_by(tiles, slots) + (1 − κ)
latency_us = (tiles / slots) / f_occ · (α_M + β_M · k_steps)
```

`α_M + β_M · k_steps` is the time of one full wave of tiles. It is the learned,
shape-generic part (our `f_MK`). Everything else is computed from the shape.

## Differences

| | Paper | Ours | Why |
| --- | --- | --- | --- |
| Output | Throughput, pick the argmax | Latency in µs, pick the argmin | The team's `Predictor` contract asks for µs. Same ranking: latency = FLOPs / throughput. |
| Learned part `f_MK` | XGBoost over program features: generalizes to kernels never measured | A lookup table: `(α_M, β_M)` per config, fitted from that config's own measurements | Our space is a finite list of Triton configs (730), not TVM schedules, so measuring every config is affordable. Cannot predict an unmeasured config; a feature-based regressor is the planned "Stage B". |
| Shape of `f_MK` | One constant per kernel | `α_M + β_M · k_steps`: a fixed per-tile cost plus a cost per K step | Our sweeps mix K = 64 (BMM-NT), K = 768 (dense) and K = T (BMM-NN). With small K, prologue/epilogue cost is a large share of the tile. Setting `α_M = 0` gives the paper's form. |
| Occupancy `f_OCC` | Same formula. Divides by `NumCores` | Same formula. Divides by `slots = num_SMs × blocks_per_SM(M)` | A GPU SM runs several blocks at once. `blocks_per_SM` comes from the compiled kernel's registers and shared memory (threads, registers, shared-memory limits per SM). |
| Padding `f_pad` | One ratio of padded to real program size | Built into the counts: padded tiles in M, N and padded K steps | Equivalent when `α_M = 0` (latency ∝ padded FLOPs). With `α_M`, K padding only scales the per-step term. |
| Alignment | Not modelled (TVM uses local padding) | Separate `(α, β)` for three groups: a dimension equal to 1, all of m, n, k multiples of 16, and the rest | Triton compiles a different variant for each: unaligned sizes use up to 2× the registers and less shared memory, so the same config behaves like a different kernel. |
| Spilling configs | — | Configs whose compiled kernel spills registers on a train shape are left out of the candidates (`eval_predictor.py`; `--keep-spilling` keeps them) | They are slow (up to about 1 ms for a small BMM) and badly predicted, and were never the best config. |
| Training | Online, during evolutionary search; XGBoost and `k` updated as measurements arrive | Offline batch fit: closed-form weighted least squares per config (relative error ≈ log error), grid search over κ ∈ {0, 0.05, …, 1} | Pure Python, no numpy, deterministic, and fast (seconds). The joint tuner (measure, refit, repeat) is not built yet. |
| What is measured | Program runtime from TVM's measurer | Kernel-only time: CUDA-graph replay, launch overhead removed | Fitting on per-call time (with the ~50 µs Python/WSL launch gap on the laptop) dropped Spearman from 0.92 to 0.24. |
| Runtime dispatch | Decision tree over shapes, exported as C | `argmin predict_us` over the candidates, cached per shape by `RuntimeDispatcher` | Prediction is pure Python and cheap; Person 3 owns dispatch. A decision tree remains an option. |
| Micro-kernel boundary handling | Local padding: checks only at load and store, none in compute | Person 1's kernel masks loads on every K step and masks stores | Masks are inside the kernel, so their cost is part of what `α_M, β_M` learn. |

Both additions can be switched off with `ModelSpec(tile_overhead=False, alignment=False)`,
which gives the paper-style model with one throughput θ per config. Scripts call that
variant `paper`.

## How the two compare so far

Laptop GPU (RTX 5060, Triton 3.9), Person 1's kernel with its config limits bypassed,
328 configs, spilling configs dropped. Trained on T = 1, 9, 16, 25, 33, 57, 64, 97, 128;
tested on unseen T = 5, 43, 81, 119 for dense, BMM-NT and BMM-NN
([eval_predictor.py](../scripts/eval_predictor.py), without `--remeasure`).
Regret = latency of the picked config / best measured latency (over all configs).

| | Fit error (RMSE of log latency, train) | Regret, test geomean | Regret, test worst | Regret, train geomean |
| --- | --- | --- | --- | --- |
| Ours (full) | 0.15 | 1.074 | 1.259 | 1.059 |
| Paper-style | 0.38 | 1.094 | 1.511 | 1.088 |
| One fixed config for all shapes | — | 1.272 | 2.315 | 1.259 |

- Both models choose far better than a single fixed config, which is the paper's main claim.
- Ours fits the measurements more than twice as closely and is better on both average
  and worst case. (With only one odd train T, the paper-style model had been slightly
  better on average: the extra parameters need data from each alignment group.)
- Dense is predicted within 1–5% of the best config at every T. The remaining errors
  are in small BMMs, and in configs that spill heavily (up to 1,246 spilled registers,
  about 1 ms), which are never picked.
- These are laptop numbers with 12 test shapes. Decide between the two variants on
  the H100 data, and report both as an ablation.

## Not yet implemented from the paper

- **Feature-based `f_MK` (Stage B):** predicting configs that were never measured.
- **Joint tuner:** measure, refit, and choose the next measurements, with all shapes
  sharing one model (§3.3). The current fit uses an exhaustive table.
- **Decision-tree dispatch** (§4.3).
