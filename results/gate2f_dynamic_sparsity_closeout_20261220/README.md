# Gate 2F (D-085): dynamic-sparsity closing study

Exploratory closing study on Gate 2E's exposed dev cohorts only (no sealed or unseen material). Verdict: **ABANDON
dynamic sparsity in high confidence; pivot to dynamic refresh (Path A).** Read `final_report/attempt001/summary.md`
first.

Handoff: `Global_Supervisor/GATE2F_DYNAMIC_SPARSITY_AUTOPSY_HANDOFF.md`. Frozen protocol:
`protocol/gate2f_protocol.json`; dated addenda `protocol/addendum_NNN.json` were written before the runs they govern.

| Directory | Content |
|---|---|
| `protocol/` | Frozen protocol + addenda. |
| `reservation/attempt001` | H100 lease (UUID lock, exclusive-process, private MPS); release receipt. |
| `smoke/attempt001` | Harness smokes: SDAR / LLaDA custom loops reproduce Gate 2E outputs bit for bit (all-kept, fix@95, instrumented fix@95, fused-probe `hmmx@97:c2`); DG runner. |
| `ws12_sdar/attempt001`, `attempt002` | WS1/WS2 SDAR (attempt001 stopped at RULER-32K item 12 on a CPU memory leak, `STOPPED.md`; attempt002 = items 12–25): Canvas 1 Call 1 audit (`c1t1.jsonl`), instrumented `fix@95+sh` (dense + fix@85 shadow forwards on every state, single-layer autopsy at the first flip), `native_dense`. |
| `ws12_llada/attempt002` | WS1/WS2 LLaDA (attempt001 stopped after 2 items, same leak, `STOPPED.md`): all-kept (KL reference), Canvas 1 Call 1 arms (`c1@*`), instrumented `fix@95`, `native_dense`. |
| `ws_dg/attempt001` | DG LongBench v1: fixed tiers, same-process repeat `fix@95#r2`, `dense_piecewise`, live H-MMX over the 5 GLOBAL layers. |
| `ws_dg/attempt002` | DG LongBench v2 (addendum 001): fix@95/97, `hmmx@97:c2:uni:live`, `hmmx@97:c2:call1`. |
| `ws1b/attempt001` | WS1 bifurcation arms (`pert@<e>:s<k>`) and SDAR splices, per addendum 001. |
| `ws3_acc/attempt00N` | WS3 accuracy runs with the fused probe (wave 1, wave 2), with per-item probe parity (`parity.jsonl`). |
| `ws3_e2e/attempt001` | WS3 fused probe / live re-solve bench at 1755 MHz (valid); the first decode-step suites failed before timing (retained, path-scrubbed). |
| `ws3_e2e/attempt002` | Gate 2E's frozen decode-step suite at 1755 MHz, relaunched per addendum 003. |
| `receipts/` | Per-run binding receipts (git identity, cohort render hashes, read-only check). |
| `final_report/attempt001` | Sanitized deliverables. |
| `private/` (mode 0700, never committed) | Per-step arrays, tokens, logs, queue scripts. |

Arm names: `fix@NN` = frozen `geo:2:disc=fast` at NN% skip (higher NN = sparser); `hmmx@NN:c<c>[:rob][:live][:uni]`
= budget-neutral per-layer split at NN% (`:rob` mean-unit residual curves, `:live` re-solve at every refresh round from
the decode discovery, `:uni` start uniform); `pert@<e>:s<k>` = all-kept FA4 + seeded noise of relative RMS `e`;
`splice@c` = dense canvases `< c` then fix@95; `head@2` = fix@95 on canvas 1 only.
