# Triton kernel work plan for Weeks 3 and 4

**Owner:** Ambika Sharan (Person 1)

## Completed on A100

- [x] Implemented FP16 GEMM and batched GEMM, including irregular shapes.
- [x] Ran all six kernel tests on A100. All passed in 4.633 seconds with no skips. The tests covered all four default configurations, invalid inputs, and dispatcher behavior.

## Ready for the A100 sweep

- [x] Use A100 as the target for new kernel experiments. The sweep accepts A100 and A100 MIG devices. Record the exact GPU name and SM count and keep measurements from different device profiles separate.
- [x] Enable the wider search space through `make_candidates()`. The four defaults remain available for comparison, and the harness queries the A100's resource limits to select the broader set.
- [x] Use the five `train` workloads in `configs/workloads.json` for the first comparison. The sweep checks each result against PyTorch and keeps timing and resource records. If Person 2 chooses a different training set, pass that file with `--workloads`. Keep the frozen `unseen` shapes for final evaluation.
- [ ] Run the smoke sweep and then the full sweep from this branch on the A100 server. Save `nvidia-smi` output with the JSONL and summary files. Reuse earlier timings only if the device, workloads, kernel revision, and timing settings match.

Run from the repository root on the GPU server:

```bash
mkdir -p results/tuning
nvidia-smi > results/tuning/a100-environment.txt
python scripts/validate_a100_kernels.py --limit 8 --repeats 3 \
  --output results/tuning/a100-kernels-smoke.jsonl
python scripts/validate_a100_kernels.py --output results/tuning/a100-kernels.jsonl
```

## Week 3 — Measure and validate configurations

1. **Establish a reference.** Time the four defaults on every agreed training shape. For the five shapes in `workloads.json`, that is 20 candidate–shape pairs. Record the complete configuration as `(block_m, block_n, block_k, warps, stages)` so the timing reflects all settings.
2. **Measure the larger search space.** Enumerate candidates with the A100's queried limits, then filter to configurations the kernel factory accepts. Log how many candidates were generated, accepted, and measured. Record compilation failures and correctness failures alongside successful runs.
3. **Compare the two sets.** For each shape, show the fastest default, the fastest validated configuration from the larger set, and their median latencies. Use `best default latency / best expanded latency` for speedup. Use the same inputs, precision, and timing settings for both sets. Repeat close or noisy comparisons.
4. **Validate additions.** Test promising configurations on regular and irregular GEMM and BMM. Include partial tiles along `M`, `N`, and `K`. If useful candidates are outside the current kernel limits, agree with Person 2 on which settings are worth adding, then run direct correctness checks before adding them to the shared list.

`validate_a100_kernels.py` runs both sets on the same input tensors. Use `--limit 0` for a run with just the four defaults. The JSONL is compatible with `fit_cost_model.py` and records both median CUDA-graph kernel latency and median per-call latency. The summary compares candidates that passed on every training shape. Check that `attempted_pairs` equals `expected_pairs` before reporting the full comparison.

**Week 3 deliverables:** raw timing JSONL, a short table of winners per training shape, and the validated candidate list. Report wins, ties, and failures so the team can decide whether the wider search is worth it.

## Week 4 — Profile, fix, and hand off

1. **Pick one or two cases to investigate.** Start with a slow or surprising result from Week 3, such as a small BMM or an irregular GEMM where a larger tile loses.
2. **Find the likely cause.** Compare the slow configuration and the winner on the same input. Check tile count and padding first. Use register counts, spills, and shared-memory usage from the measurement harness where available. Use GPU profiling if the timing and resource data leave the cause unclear.
3. **Test one change at a time.** Adjust the relevant tile or launch setting, or fix a kernel issue if one is found. Rerun the same timing and correctness checks and record the before-and-after result. If a change offers no repeatable improvement, document the finding and retain the measured winner.
4. **Hand off what the team needs.** Give Person 2 the measurement file, settings, and valid candidates for model fitting. Give Person 3 the validated candidate list, FP16 and layout requirements, and a reproducible GPU test command. Help reproduce kernel failures found during integration.

**Week 4 deliverables:** a short profiling note with the shapes and configurations investigated, before-and-after latency where a change was tested, correctness results, and any limits the team should account for in the final report.

[Project overview](README.md) · [Kernel usage](docs/kernels.md) · [Team responsibilities](docs/team-plan.md) · [A100 validation script](scripts/validate_a100_kernels.py)
