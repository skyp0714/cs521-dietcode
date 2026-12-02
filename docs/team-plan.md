# Team plan

**Goal:** connect shape-generic kernels, a shared cost model, and runtime selection
into one measured GEMM/BMM implementation.

| Owner | Input → output | Connection |
| --- | --- | --- |
| Person 1 | Problems + configurations → correct Triton kernels | Expose `KernelCandidate` from `contracts.py`. |
| Person 2 | Train-shape kernel timings → shared predictor + joint tuner | Supply `Predictor.predict_us`. |
| Person 3 | Kernels + predictor → dispatch, Inductor integration, comparisons | Connect `dispatch.py` and `benchmark.py`. |

## TODO — integration order

- [x] Agree on `contracts.py`, GPU/software versions, and measurement format.
- [x] Connect one GEMM candidate to dispatch and correctness/timing checks.
- [x] Add the predictor, irregular shapes, and BMM.
- [x] Add joint tuning and a per-shape tuner over the same candidates.
- [x] Integrate selection with TorchInductor at one BERT query projection and verify its GPU launches. [H100 results](inductor.md)
- [x] Freeze the operator test shapes and compare the two tuners on H100. [Results](figures/h100-joint-tuning/)
- [ ] Complete the model-level comparison and final report.

Progress meeting: **November 13–19, 2026**, with a one-page report beforehand.
Final report/code: **December 9, 2026*** in the assignment; confirm course updates.
Submit working code, data, run instructions, and a report of up to five two-column
pages excluding references/appendix. Acknowledge AI assistance.
