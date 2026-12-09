# Gate 1.5 tail compensation diagnostic

Status: **blocked before GPU execution** on 2026-12-02 UTC.

Stage 0 CPU verification passed 12 tests covering exact softmax merging, empty and all-kept limits, BOS token-0 alias splitting, query-drift convexity, and synthetic Hoeffding bounds. The pinned overlay imported vLLM 0.30.0 and Torch 2.13.0+cu130, but its CUDA probe returned `available=False, count=0`. `nvidia-smi -L` failed with `NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.`

The FA4 source audit confirms that the forward API accepts `softmax_scale`, returns an FP32 `lse`, and keeps an `lse_log2` tensor in the backward path. Numeric ln-versus-log2 and scale-absorption parity remain **unverified** because no CUDA kernel ran.

Filter 1 and Filter 2 were not started. No exposed prompts, graphs, model states, raw completions, Gate 2 reserves, or GPU reservation were touched. The five machine-readable diagnostic tables contain `not_run` rows and no fabricated measurements. The GPU release receipt records `not_acquired`, so it does not claim a release verification that could not be performed.

The pivot cannot be advanced or rejected from this attempt. Resume from Stage 0 FA4 numeric parity after restoring CUDA visibility, then acquire the prescribed reservation before any Filter 1 work.
