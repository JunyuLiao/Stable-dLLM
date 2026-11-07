# Amendment001: pin native SDPA as well as RMSNorm

Attempt004 is a preserved negative: fixed RMSNorm gives5/5 exact full
all-kept trajectories, but0/5 exact native-dense trajectories across process
histories. The replay gate stopped it before benchmark generation. Do not
reuse it as a complete control panel.

The second cause is an import side effect. Importing the existing FA4 loader
loads `vllm.platforms.cuda`, which executes
`torch.backends.cuda.enable_cudnn_sdp(False)`. Before import, PyTorch selects
cuDNN SDPA for this TraDo decode shape; afterward, it selects FlashAttention.
On identical saved first-layer Q/K/V, that import alone changes239 BF16
output values (max0.00048828125; relative L2=0.0003241435). Same-process
repeats within either backend are exact. This is import-order dependence, not
evidence of inherently random arithmetic in either consumer.

New runtime `trado_rmsnorm_w4_sdpa_flash_fixed_v2` retains RMSNorm's fixed
launch and holds the public `sdpa_kernel(FLASH_ATTENTION)` context for the
entire worker. Verify that Flash is the only enabled SDPA backend and that no
implementation override is registered before/after every native request.
Record this numerical backend change explicitly. It matches the native SDPA
backend selected after the old qualification/FA4 import; it does not make
previous unrecorded backend/launch choices recoverable.

Everything else follows the committed original correction protocol: same
model/snapshot/prompts/sampler/cap/scorer, same two fresh-process ten-cell
trajectory gate, then180 new control requests, no historical overwrites or
sparse reruns. Add a same-Q/K/V import intervention and an explicit-backend
FP32 reference check to the CUDA gate. Use a new attempt; freeze source/spec/
input/model/scorer and protected historical/failed evidence before launch.
