# Gate 2K run notes (deviations and failed attempts)

- 2026-12-24T00:05Z: the first launch of queue 1 stopped at worker start-up in all six jobs, before any measurement.
  Gate 3's frozen-input check compares with the last commit, and `Global_Supervisor/` had uncommitted edits by the
  supervisor before this gate began (listed in `receipts/read_only_baseline.json`). Gate 2K now binds its own check at
  run time, as earlier gates did: any change to frozen code or an earlier result since the baseline stops the worker; a
  new edit to a supervisor or paper document (never read by a runner) is recorded instead. No frozen file was edited.
- 2026-12-24, live decode, SDAR 8 x 32K: this cell took 1.0 h instead of 0.2 h. No idle gap up to 60 ms kept the whole
  decode at 1755 MHz: single passes of the fused and all-kept arms draw enough power for the board to lower the clock for a
  few milliseconds. The runner therefore repeated those decodes up to four times each. The dips are short (mean clock of
  every affected run 1748.8 MHz or higher, at most 0.4% below the lock), but such runs do not satisfy the frozen
  "minimum clock = 1755" rule. The table reports the runs that do (dense_std 12 of 12, fix@95 12, dense_fused 5, locked 3,
  allkept_fa4 0) and, next to them, all runs. The single-pass step costs of this cell were all measured at 1755 MHz.
- 2026-12-24, live decode, LLaDA 8 x 32K: the locked arm's live / composed ratio was 1.062, above the frozen 1.05 bar. A
  diagnostic rerun (`live_llada_32k_split.json`, not read by the verdict) timed the host-side sampler separately. Without
  it the ratio is 0.978 to 1.000 in all 24 decodes. The excess is LLaDA's official anti-loop resampling, which copies
  full-vocabulary logit rows to the CPU when a block repeats itself; it runs in every arm and is not attention work.
- 2026-12-24, DiffusionGemma factorial: the first launch stopped at the parity check. The cell "uniform, BF16 keys, no BOS
  rule" was compared with `em:2`, but the two have different budgets: `em:2` keeps twice the 95%-skip budget, which is 5
  tiles per head fewer than the 90% budget used by `geo@90` (16 vs 20 tiles at 15K tokens, 88 vs 93 at 62K). The recorded
  65% vs 45% comparison was therefore not fully budget-matched. Relaunch: parity is checked at `em:2`'s own budget, the
  eight cells keep the common 90% budget as frozen, and `em:2` runs as a ninth, reference arm.
- 2026-12-24, DiffusionGemma GW-45K closed loop: a second sampler seed was added for all three arms **after** the first
  seed had been read (beta = 0 52.2, beta = 1/2 43.0, BF16 keys 40.6; 15 items). It cannot rescue the claim "beta = 1/2 is
  optimal": the frozen rule is judged on seed 0 as planned, and the two-seed average is reported beside it.
- 2026-12-24, roofline: in the "few heads" (8 KV heads) and DiffusionGemma (2 and 16 KV heads, D = 512) parts every
  operation chose one native split, because FlashAttention-4's own split count does not help on this path. With few heads
  that leaves most of the GPU idle, and production avoids it with a separate split kernel. Those cells therefore overstate
  the gain from fusion and must not be quoted. A supplementary part (`best`) repeats them, and the 12 main-grid cells with
  G b <= 128, letting each operation choose between the native and the split kernels (outputs checked against native).
  The C1 verdict uses the 30 main cells of the frozen run only.
- 2026-12-24T04:55Z, DiffusionGemma beta ablation: seed 1 reversed seed 0 (beta = 0 minus beta = 1/2: +9.2 points on seed
  0, about -38 on seed 1; average -14.6 [-28.5, -0.9]). One seed on 15 items is far too noisy. Declared now, before
  running them: exactly two more seeds (2 and 3) for these two arms, none after that, and all four are reported whatever
  they show. The frozen check stays on seed 0.
- 2026-12-24T05:03Z, roofline `best` part finished (38 cells, every kernel's output checked against native, worst row cosine
  above 0.9999, all at 1755 MHz). The 2x values of the "few heads" and DiffusionGemma parts were an artifact of the slow
  native kernel: with the fastest kernel per operation they fall to 1.02-1.17 for G b >= 256, as the formula says.
  This part was added after seeing the first results, so it is supplementary; the C1 verdict still uses the frozen cells.
- 2026-12-24T06:42Z, DiffusionGemma seeds 2 and 3 done. beta = 0 minus beta = 1/2 by seed: +9.2, -38.5, -7.2, -22.1. All four
  seeds: -14.6 [-27.4, -2.3]. The two seeds declared in advance, alone: -14.7 [-34.5, +4.1]. The frozen check (seed 0) stays failed.
- 2026-12-24T06:43Z, release: 6.64 lease hours; Default, 0 MiB, 0%, 0 apps, 0 ECC. The first automatic check said "not verified"
  because the four live-decode receipts were written just before their clock lock was released and so hold no reset record.
  The final `-rgc` ran after all of them and returned 0, and the SM clock read 1980 MHz right after it. `gate2k_release.py recheck`
  records this; the first result is kept in the file.
