# LLaDA value-aware kernel optimization — validation pending

The implemented candidate preserves online current-first V2-CTI, native
C-gate row protection, four-call reuse, thresholds and native sampling.
It caches committed projected values, computes QK/softmax/projected PV once,
executes full PV only for kept tiles, overlaps bounded producer/consumer
windows, and reuses compact retained-tile indices without count readbacks.
The selected projection uses reference FP32 CUBLAS; arithmetic gates have not
been relaxed.

Two native validation failures are preserved. Attempt001 rejected the scaled
mass recurrence after one128K C-gate tile changed. Attempt002 stopped at the
projection tolerance on2 of16.7million values. Neither ran clean native
latency arms. Earlier independent GPU qualification passed144 finite
selector/FP32-consumer cases,4 cache lifecycle cases and6 nonfinite cases;
the final FP32 cache revision still needs its queued CUDA gates.

Native attempt003 and the independent follow-up probes are frozen and
waiting for an idle H100. The other project started another protected Qwen
training worker. Automatic health checks run every900seconds, with one own
worker at a time. No faster-than-dense refresh or native end-to-end win has
been established. Do not treat this directory as a completed benchmark.

- Protocol and six-case native pilot: native/attempt003/protocol.json.
- Independent packed-discovery, producer-mass, C-gate and FA4 probes:
  followups/attempt001/protocol.json.
- Method/data flow and precision cost: dataflow_analysis/README.md.
- Continuation details: AGENT_PROGRESS.md.
- Latest preserved status: status_20261107_2230.json.

Public receipts contain numeric work, hashes and sanitized identities. Raw
activations, prompts, answers, token IDs and generations remain private.
Historical result files and unrelated worktree edits are preserved. The
pending scheduling question quotes AGENTS.md's protection of groupmate work;
no protected process has been interrupted.
