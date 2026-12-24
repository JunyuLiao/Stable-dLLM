# Gate 2S-4 (D-070) summary — DG LongBench-v2 `dg_lbv2_strat60` completion

Verdict: **NO-GO on C2 only.** C1, C3 and C4 pass, and C5 passes at the local commit.

| part | coverage |
|---|---|
| Dense and in-house audit arms | 60/60 |
| SOTA arms (stopped by the 9.25 h item guard) | 57/60: items 0..56, 19 short / 19 medium / 19 long |
| Clean live timing at locked 1755 MHz | 30/30 × 5 arms |
| 5-GLOBAL H100 E2E | 15 arms × 3 cells |

The H100 was released and verified at 9.18 h. The cohort is previously examined, so all results are descriptive.

Key results:

- **Accuracy, 57 common items:** dense 50.88%; em:2 56.14 (+5.26 [−5.26, +15.79]); geo@95 45.61 (−5.26
  [−15.79, +5.26]); geo@90 42.11 (−8.77 [−17.54, 0.00]). Best SOTA arms: step_dllm@paper_d4 50.88 and mage@nom95 49.12.
  Worst: risa@paper_def 35.09 (−15.79 [−28.07, −3.51]).
- **Accuracy, 60/60:**
  - geo@90 −10.00 [−18.33, −1.67] vs dense;
  - geo@95 −6.67 [−16.67, +3.33] vs dense, including −20 pp on short items;
  - geo@90 −13.33 [−25.00, −3.33] vs em:2.
- **Live W, clean30:**
  - vs FULL: geo@95 0.815 [0.635, 1.084], em:2 0.830 [0.681, 1.022]; no CI is below 1;
  - vs PIECEWISE: geo@95 0.730 [0.564, 0.977];
  - geo@95 vs em:2: 0.982 [0.804, 1.178].
- **5-GLOBAL step, geo@95:**
  - vs dense: 0.204 / 0.191 / 0.175;
  - vs em:2: 0.850 / 0.811 / 0.749 (all CIs < 1).
- **EffKV vs 5G ms correlation:** Spearman 0.97–0.98.
- **Pareto:** geo@95 is dominated by `sota:mage@nom95` in every cell: higher accuracy, lower EffKV, lower emulated
  5G ms. The SOTA ms is a lower bound with zero selection cost.

Details: `final_report/attempt001/summary.md`, `master_dg_lbv2_strat60_fair.md`, `summary_tables.md`,
`exploration_log.md` and `go_no_go.json`.
