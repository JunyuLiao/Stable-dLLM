# Exclude padded queries in the CPU mass-ranking control

The first completed CPU diagnostic's mass_rank_blasst_count control reduced
NaNs from all-invalid padded query rows. Its reported mask/error/mass numbers
are invalid. Native selectors, actual-policy count matching, and all other
diagnostic arms already exclude invalid rows and are unaffected. No GPU
generation source, threshold, or result changes.

Preserve diagnostic/analysis/attempt001. A separate source-bound CPU runner
zeros probabilities on invalid rows before the tile maximum and writes
diagnostic/analysis/attempt003. First check a two-tile adversarial padding case.
Use only the corrected mass-ranking control in reporting; verify every other
arm's numeric records are identical across diagnostic attempts. No new model
forwards. The full native evaluation continues under its original source pins.

The initial corrected CPU invocation stopped before processing any frame:
its outer sandbox could not see the host reservation PID. Preserve its binding
and failure receipt. Run the new numbered attempt in host context with CUDA
devices hidden; it verifies the same live reservation but uses CPU only.
