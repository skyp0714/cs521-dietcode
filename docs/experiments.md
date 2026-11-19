# Running the cost-model experiments

**Input:** a CUDA GPU (SM80+, e.g. A100 or H100) with PyTorch and Triton, and this repo.
**Output:** measurement tables in `results/tuning/*.jsonl`, fitted models in
`results/models/*.json`, and plots in `results/plots/*.png`.
How the model works: [cost-model.md](cost-model.md).

All scripts run from the repository root. The search space, SM count and shared-memory
limits are read from the GPU at run time, so the same commands work on any device.
A fitted model is only valid for the GPU it was measured on.

## 1. Set up

On a server that already has a GPU environment (see [gpu-setup.md](gpu-setup.md)),
add the plotting dependency:

```bash
.venv-gpu/bin/python -m pip install -e '.[plot]'     # matplotlib, for eval plots
```

For a fresh machine, create the environment first as in [gpu-setup.md](gpu-setup.md),
installing `'.[plot]'` instead of `.`. Then check the GPU and run the tests:

```bash
PY=.venv-gpu/bin/python
$PY -c 'import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_name())'
PYTHONPATH=src $PY -m unittest discover -s tests       # GPU tests run when CUDA is available
```

Use `tmux` (or `nohup … &`) for the long runs below so a dropped browser
session does not kill them.

## 2. Main experiment: predictor accuracy on unseen T

[eval_predictor.py](../scripts/eval_predictor.py) measures the three paper workloads
(dense, BMM-NT, BMM-NN) on train T = 1, 9, 16, 25, 33, 57, 64, 97, 128 and unseen test
T = 5, 43, 81, 119; fits the model on train T only; and scores its picks on test T.
Configs that spill registers on a train shape are dropped from the candidates
(`--keep-spilling` keeps them).

```bash
# a. smoke test, about 1 minute
$PY scripts/eval_predictor.py measure --unlock-kernel-configs --config-stride 100 \
    --train-t 1,33 --test-t 5 --repeats 3 --output results/tuning/eval-smoke.jsonl
$PY scripts/eval_predictor.py analyze results/tuning/eval-smoke.jsonl --plots results/plots/smoke

# b. full run: every 2nd default config (356 on A100) x 39 shapes, about 60-90 min
$PY scripts/eval_predictor.py measure --unlock-kernel-configs --config-stride 2 \
    --output results/tuning/eval-a100.jsonl

# c. fit, score and plot (--remeasure re-times the decisive configs; a few minutes)
$PY scripts/eval_predictor.py analyze results/tuning/eval-a100.jsonl --remeasure \
    --plots results/plots/a100 | tee results/plots/a100-summary.txt
```

| Option | Meaning |
| --- | --- |
| `--unlock-kernel-configs` | Temporarily bypasses Person 1's config limits (tiles 16–64, 4/8 warps, 2–4 stages) inside this process. Their source is not changed. Without it, only configs their kernel accepts are measured. |
| `--config-stride N` | Measure every N-th config of the default search space. `1` = all of them (about twice as long). |
| `--train-t`, `--test-t` | Comma-separated sequence lengths. Keep them disjoint. |
| `--repeats` | CUDA-graph replays per measurement (default 15). |
| several files (analyze) | `analyze a.jsonl b.jsonl` combines measurements from the same GPU, e.g. extra train T measured later with `--test-t ""`. |
| `--remeasure` (analyze) | Re-times each method's pick and the 3 fastest configs per shape and keeps the faster time. One slow outlier otherwise distorts regret. |
| `--latency` (analyze) | `kernel-min` (default, minimum replay time) or `kernel` (median). |

**Outputs of `analyze`** (in the `--plots` directory):

| File | Shows |
| --- | --- |
| `regret_vs_T.png` | For each workload and T: latency of the config each method picks ÷ the best measured. Methods: our model, the paper-style model, one fixed config. |
| `pred_vs_measured.png` | Predicted vs measured latency of every config on the test T (log–log; band = within 2×). |
| `latency_vs_T.png` | Latency of our model's pick vs the best measured config. |
| `eval_results.json` | The numbers behind the plots, one entry per shape. |

The printed table gives, per shape: best latency, Spearman rank correlation between
predicted and measured latency, median |log error|, and regret for each method.
The last lines give geomean and worst regret on train and on test shapes.

## 3. Other experiments

**Search-space policy check:** what the default search space loses against every config
that fits the hardware limits, plus compile failures, register spills and
shared-memory estimate error.

```bash
$PY scripts/check_search_space.py --output results/tuning/space-check-a100.jsonl
$PY scripts/check_search_space.py --summarize results/tuning/space-check-a100.jsonl
```

It uses Person 1's kernel and skips configs it rejects (they are counted in the report).

**Leave-one-shape-out accuracy and ablations:** fits on all shapes but one, scores the
held-out shape, and repeats for the full model and each ablation (`paper`,
`no-overhead`, `no-align`, `no-occ`, `no-pad`). Also saves a model fitted on all shapes.

```bash
$PY scripts/fit_cost_model.py results/tuning/eval-a100.jsonl --output results/models/a100.json
$PY scripts/fit_cost_model.py results/tuning/eval-a100.jsonl --latency call   # launch-inclusive ablation
```

`--space default` (the default) keeps only configs in the default search space.
`--limit KEY=VALUE` overrides a device limit read from the file header.

## 4. Bring results back

`results/` is ignored by Git. Download the folders from the remote VS Code file explorer
(right-click → Download), or pack them first:

```bash
tar czf results-a100.tgz results/tuning/eval-a100.jsonl results/plots/a100 results/models
```

Keep the `.jsonl` files: `analyze` and `fit_cost_model.py` can rerun on them without a
GPU (except `--remeasure`).

## Notes

- **Noise.** Run on an otherwise idle GPU. Check with `nvidia-smi` that no other process
  is using it, especially on shared servers.
- **Triton versions.** Register and shared-memory counts are read from Triton's JIT cache,
  whose layout differs between Triton 3.1 and 3.2+. Both are handled. If a record shows
  `n_regs: null`, the model falls back to an estimate for that config.
- **Duplicate shapes.** BMM-NT and BMM-NN at T = 64 are the same problem (192×64×64×64).
  They are scored separately.
- **Laptop reference numbers** (RTX 5060, 328 configs): test regret geomean 1.071 (ours),
  1.045 (paper-style), 1.228 (one fixed config). See [cost-model.md](cost-model.md).

## Adding train T to an existing run

A run made before the odd train T were added (train T = 1, 16, 33, 64, 128) predicts
unaligned BMM poorly. Measure only the missing T, with the same `--config-stride` on the
same GPU, and analyze both files together:

```bash
$PY scripts/eval_predictor.py measure --unlock-kernel-configs --config-stride 2 \
    --train-t 9,25,57,97 --test-t "" --output results/tuning/eval-a100-odd.jsonl
$PY scripts/eval_predictor.py analyze results/tuning/eval-a100.jsonl results/tuning/eval-a100-odd.jsonl \
    --remeasure --plots results/plots/a100-odd | tee results/plots/a100-odd-summary.txt
```
