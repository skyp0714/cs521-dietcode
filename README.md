# CS 521 — DietCode-inspired Dynamic Tensor Optimization

Team: Yi-Shiun Chou, Ambika Sharan, Haneul Park.

Apply DietCode's shared kernel search space, cost model, and runtime selection
ideas to dynamic GEMM/BMM in PyTorch/TorchInductor.

- **Input:** matrices `A`, `B` with varying shapes; benchmark shapes and dtype.
- **Output:** `C = A @ B`; JSON results with correctness, latency, and environment.
- **Progress:** Joint tuning on H100 covered 128 BERT sequence lengths in 48.8 s versus 263.4 s for per-shape tuning, with comparable kernel latency. [Tuner measurements](docs/figures/h100-joint-tuning/) · [Compiled BERT layer on H100](docs/inductor.md)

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
| [inductor.py](src/dietcode/inductor.py) | Frozen linear weights and a predictor → a custom matrix multiplication in a compiled BERT layer. |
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
- [x] **Person 1:** lift configuration limits and validate the 32 candidates used in the H100 comparison.
- [x] **Person 2:** simulate joint and per-shape tuning, time both on H100 and export a frozen shortlist. [Simulation](docs/tuning.md) · [H100 results](docs/figures/h100-joint-tuning/)
- [x] **Team:** compare tuning cost and unseen kernel latency over the BERT length sweep.
- [x] **Person 3:** integrate the BERT query projection with TorchInductor and verify GPU kernel execution and whole-layer latency on H100. [Integration and results](docs/inductor.md)
- [ ] **Team:** expand the general benchmark workload file and complete the final model-level comparison and report.

To run the frozen H100 model on the three unseen shapes:

```bash
.venv-gpu/bin/python -m dietcode --backend dietcode --model docs/figures/h100-dispatch-model.json --device cuda --dtype float16 --split unseen --output results/gpu/dispatch.json
```

[GPU setup / running](docs/gpu-setup.md) · [Interface details](docs/interfaces.md) ·
[Evaluation plan](docs/evaluation.md) · [Week 1–2 kernels](docs/kernels.md) ·
[Cost model](docs/cost-model.md) · [Cost-model experiments](docs/experiments.md) ·
[Joint tuner](docs/tuning.md)

AI assistance: OpenAI Codex helped create the initial scaffold, tests, and documentation.
