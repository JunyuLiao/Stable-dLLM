# Execute the remaining GraphWalks experiment

Use this entry point after the repaired corrected FULL, PIECEWISE and all-kept controls have independently scored, source-bound audit and clean records on both development graphs. The controlling [restart handoff](RESTART_ALLKEPT.md) defines acceptance. The [study handoff](WORKER_HANDOFF.md) defines the endpoints and splits.

Launch from the `multi-models` repository root after the upstream owner hands over the held reservation. Check the actual control directory against its acceptance receipt, the worker process list and the holder's current lease. The example uses qualification and reservation attempt002 and the first downstream campaign attempt. Substitute the accepted control attempt and the next unused campaign attempt when they differ.

```bash
study=results/diffusiongemma_graphwalks_global_20261121
py=/home/exouser/miniconda3/envs/ljy_dlm/bin/python
export PYTHONPATH=/home/exouser/dyh/v31_env_20261005/lib/python3.12/site-packages:$PWD
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=fork
umask 077
"$py" -u -m experiments.diffusiongemma_graphwalks_20261121.campaign \
  "$study/attempt001" "$study/preparation/attempt002/rendered" \
  "$study/reservation/attempt002" "$study/qualification/attempt002"
```

The coordinator recomputes the three-control acceptance receipt, compares it byte-for-value with the sealed result, and verifies every bound execution source. It qualifies the sparse kernel on heterogeneous and thin supports against direct FP64 attention, including partial pages and changed live values on a held map. It runs all four sparse families on both qualification graphs, collects a separate sampled native attention profile, compares candidate refresh outputs and support, and promotes each candidate only on native parity and a clean timing improvement in each length bin.

The coordinator then count-calibrates on the disjoint calibration split, determines mild and stressed budgets using baseline development outcomes, freezes the graph list and analyses, and executes the held-out panel. The official decoder/scorer and clean counter checks run per shard. The publication audit revisits the frozen schedule and primary records before issuing the final receipt and releasing the reservation. CPU reporting, phase logs and private traces stay outside measured clean W. Preserve the H100 lease between workers and report progress and remaining work from the active stage.

For an interrupted coordinator, leave its run and private logs intact. Launch the same command with a **fresh** campaign root and add `--resume-from "$study/attempt001"`. Repeat that argument when recovering multiple partial attempts. Source, runtime, preparation, control acceptance and reservation identity must match. The coordinator imports complete, checksum-verified leaves by reference and can recover individually sealed count-calibration trials. A changed deployment requires a fresh qualification binding and new timings. Release verification distinguishes reservation wall time, monitored downstream worker allocation and sampled utilization. Keep raw profiles and private scores or generations out of the hand-back.
