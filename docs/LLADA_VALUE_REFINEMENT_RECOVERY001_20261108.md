# Preserve the qualified capture and correct diagnostic API use

Attempt001 completed80CPU/CUDA/FP32 kernel checks, four native all-kept
replay/repeat controls, and six full native diagnostic requests with114private
layer snapshots. CPU analysis failed before writing records because installed
Torch requires `argsort(dim=-1,descending=True,stable=True)` with keyword dim.
Zero full benchmark requests ran. Keep attempt001 immutable.

Source change is the diagnostic keyword argument only. Newattempt002 binds
updated diagnostic source plus recovery runner; reuse qualified kernels and
complete captures only after verifying their original receipts/source hashes.
All variants, thresholds/calibration, controls, scorers and native runtime are
unchanged. Run CPU analysis, then full nine-arm HumanEval/AIME campaign. The
same task reservation remains held throughout; no GPU reacquisition or release.
