# Persistent GPU reservation for iterative experiments

User authorization,2026-11-08: reserve the H100 for this task through coding,
compilation, calibration, validation, generation and reporting gaps; release
only after the entire task finishes. This replaces treating0% utilization
between workers as permission to share the device.

The implementation is `scripts/gpu_reservation.py`. It takes a UUID-specific
host advisory lock, sets NVIDIA `EXCLUSIVE_PROCESS` mode, and holds a private
MPS service with a sleeping CUDA client. There is no GPU busy loop or memory
filling. A short private socket path is created under `/tmp`; task receipts
and private logs remain under `results/`. No system-wide MPS daemon or peer
environment is modified. The holder restores the saved compute mode on
release. NVIDIA describes the supported exclusive-process/MPS ownership
relationship in its [MPS documentation](https://docs.nvidia.com/deploy/mps/when-to-use-mps.html).

Acquire only after checking live process identity and letting existing
authorized workers finish. Never kill protected peer processes to take a
reservation. The driver setting blocks new direct CUDA contexts; a file lock
alone would only coordinate participating launchers. This is operational
reservation, not a security boundary against root or users deliberately
connecting to the same private service.

Use the pinned project interpreter, with host CUDA access:

```bash
python scripts/gpu_reservation.py hold results/<study>/reservation/attempt001
python scripts/gpu_reservation.py exec results/<study>/reservation/attempt001 -- python <worker.py>
python scripts/gpu_reservation.py status results/<study>/reservation/attempt001
```

The holder is a separate long-lived process. It stays running when an
individual worker exits. Keep one computational worker active at a time.
The active reservation is recorded in `lease.json`; a shared UUID lock under
`/tmp/dllm_gpu_GPU-<uuid>.lock` identifies its owner. Other launchers using
this tool fail immediately if the reservation is held.

For a coordinator launching many children, load `environment(reservation)`
from this module and pass the returned MPS environment to every worker.
Clear `CUDA_VISIBLE_DEVICES` in client environments because the private
daemon has already selected/remapped the GPU. Validate actual MPS client
identity before each worker. Preserve receipts for denied unrelated CUDA
initialization, authorized client success, and continued ownership after a
client exits. Health checks run every900seconds.

All compared arms must use the same reservation/MPS configuration. A change
from direct CUDA to MPS is a new runtime identity: preserve earlier results,
bind a fresh attempt, replay all-kept outputs/counts, and do not pool latency
measurements across the transition. The reservation does not alter native
sampling, thresholds, masks or output limits.

After the task's experiments, final audits and reporting have finished:

```bash
python scripts/gpu_reservation.py release results/<study>/reservation/attempt001
```

Release waits for computational clients to exit, stops the owned idle client
and private service, restores the saved mode, and writes `released.json`.
Verify that receipt and a fresh `nvidia-smi` before reporting that resources
were freed. Do not release at an individual calibration/arm boundary or at
an intermediate assistant response. Graceful SIGTERM/SIGINT to the holder
uses the same cleanup path. Do not use SIGKILL as normal cleanup.

First deployment: `results/llada_value_kernel_20261108/reservation/attempt002/`.
The failed first startup is preserved separately; its UNIX socket pathname
was too long. The deployed version uses a short `/tmp` path and passed CPU
lifecycle tests plus actual driver enforcement checks. The keeper consumes
context memory but executes no compute while waiting.
