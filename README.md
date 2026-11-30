# CS 521 — DietCode-inspired Dynamic Tensor Optimization

Team: Yi-Shiun Chou, Ambika Sharan, Haneul Park.

Apply DietCode's shared kernel search space, cost model, and runtime selection
ideas to dynamic GEMM/BMM in PyTorch/TorchInductor.

- **Input:** matrices `A`, `B` with varying shapes; benchmark shapes and dtype.
- **Output:** `C = A @ B`; JSON results with correctness, latency, and environment.
- **Current status:** the H100 benchmark runs three PyTorch baselines and the shared predictor
  with the four default Triton kernels. [H100 dispatch measurements](docs/figures/h100-dispatch.csv)

## Files and data flow

```text
configs/workloads.json → workloads.py → benchmark.py → results/*.json
```

| File | Input → output / role |
| --- | --- |
| [configs/workloads.json](configs/workloads.json) | GEMM/BMM shapes, separated into train and unseen sets. |
| [workloads.py](src/dietcode/workloads.py) | Workload settings → validated problems. |
| [contracts.py](src/dietcode/contracts.py) | Shared definitions for problems, kernel candidates, and the predictor interface. |
| [kernels/](src/dietcode/kernels/) | Configurable FP16 Triton GEMM/BMM candidates with masked edge handling. |
| [benchmark.py](src/dietcode/benchmark.py) | Problems → generated tensors → baseline execution, correctness checks, timing JSON. |
| [search_space.py](src/dietcode/search_space.py) | GPU limits → shape-generic kernel configs (730 on H100, 712 on A100). |
| [measure.py](src/dietcode/measure.py) | Config + problem → correctness, compile time, registers/shared memory, kernel-only latency. |
| [cost_model.py](src/dietcode/cost_model.py) | Measurements → fitted `DietCodePredictor` (`predict_us`). See [cost model](docs/cost-model.md). |
| [tuning.py](src/dietcode/tuning.py) | Joint tuner, per-shape baseline and kernel-set selection → model JSON with `kernel_set`. See [joint tuner](docs/tuning.md). |
| [dispatch.py](src/dietcode/dispatch.py) | Tensors + candidates + predictor → selected kernel → result tensor. Currently falls back to PyTorch without candidates. |
| [eval_predictor.py](scripts/eval_predictor.py) | Measure train/test shapes → fit → regret table and plots. See [experiments](docs/experiments.md). |
| [run_gpu_baselines.sh](scripts/run_gpu_baselines.sh) | Runs all three GPU baselines and saves results plus environment records. |

## TODO — connect the components

- [x] **Person 1:** implement initial Triton GEMM/BMM candidates with irregular-shape
  support through `contracts.py`. See [kernel usage and scope](docs/kernels.md).
- [x] **Person 1:** validate the four default candidates on H100 train and edge shapes.
- [x] **Person 2:** collect train-shape candidate timings with `measure.py` and fit the shared predictor.
- [x] **Person 3:** load the fitted predictor in the benchmark, dispatch to measured candidates,
  and verify the selected GEMM/BMM kernels on H100. [Figure](docs/figures/h100-dispatch.png)
- [x] **Person 1:** enable the expanded search space through the Triton candidate factory.
- [ ] **Person 1:** [validate and time the expanded candidate set on A100](docs/kernels.md#expanded-candidate-validation-on-a100).
- [ ] **Person 2:** simulate joint and per-shape tuning on the measured table, then time both tuners and export a shortlist.
- [ ] **Person 3:** integrate kernel selection with TorchInductor and verify the
  selected team kernels actually execute in compiled graphs.
- [ ] **Team:** expand `workloads.json`; compare tuning cost and latency against
  the baselines and a per-shape Triton tuner on frozen unseen shapes, then report results.

To run the frozen H100 model on the three unseen shapes:

```bash
.venv-gpu/bin/python -m dietcode --backend dietcode --model docs/figures/h100-dispatch-model.json --device cuda --dtype float16 --split unseen --output results/gpu/dispatch.json
```

[GPU setup / running](docs/gpu-setup.md) · [Interface details](docs/interfaces.md) ·
[Evaluation plan](docs/evaluation.md) · [Week 1–2 kernels](docs/kernels.md) ·
[Cost model](docs/cost-model.md) · [Cost-model experiments](docs/experiments.md) ·
[Joint tuner](docs/tuning.md)

AI assistance: OpenAI Codex helped create the initial scaffold, tests, and documentation.
