# Gate 0 Baseline Lock, SOTA Reproduction, and Defect Discovery

**Campaign:** `gate0_baseline_defect_20261123`  
**Branch and source:** `multi-models`, `b5c2d60836e5e12b73068c2255d5e5b78e8f712d`  
**Hardware:** one NVIDIA H100 80GB under the host-level persistent MPS lease in `reservation/attempt002`

## Status

Gate 0A and the Gate 0C shared-state diagnostic completed with verified H100 and sealed-snapshot receipts. Gate 0B completed control replay and plugin contract tests. Native generation for the four newly named external plugins, `SparseD`, `MAGE`, `RISA-read-plan`, and `Step-dLLM`, remains pending because the pinned production adapters expose the existing dense, all-kept, Mass, BLASST, and V2 arms only. The report keeps those cells unscored and does not promote them to reproduced results.

The unseen GraphWalks reserve and fresh Gate 2 RULER splits were not opened.

## 1. Model portfolio and H100 roofline

DiffusionGemma-26B-A4B loaded with the recovered vLLM 0.30.0 overlay, FlashAttention-4, `FIX_51994=1`, and the campaign-local `FA4_LOCAL_FIX` source copy. The same exposed 45K BFS item ran through corrected FULL, PIECEWISE, and repaired all-kept controls.

| Arm | Clean W (s) | Denoising N | Canvases C | N/C | S/N (ms) | GLOBAL work | LOCAL work | Timed captures |
|---|---:|---:|---:|---:|---:|---|---|---:|
| corrected FULL | 26.179 | 682 | 51 | 13.373 | 38.386 | 89,232,640 / 89,232,640 | dense | 0 |
| PIECEWISE | 29.431 | 682 | 51 | 13.373 | 43.154 | dense | dense | 0 |
| all-kept FA4 | 34.036 | 682 | 51 | 13.373 | 49.907 | 89,232,640 / 89,232,640 | dense | 0 |

The all-kept wrapper is 1.300× corrected FULL W on this item. The corrected FULL and all-kept trajectories have identical N, C, and output length. The roofline table is in [`roofline.csv`](../../gate0a_roofline/attempt001/roofline.csv). LLaDA2.2-mini has the largest all-global headroom in the imported FULL-graph measurements, reaching 33.8% prefix attention share at 122K and 55.2% at batch 4. DiffusionGemma remains the D=512 and hybrid-architecture vehicle. Its measured 45K GLOBAL share is 18.6% and LOCAL share is 21.5% with the fix active.

LLaDA2.2-mini loaded and completed a short native 32-token smoke on the H100. A 120K RULER smoke was preserved as an OOM probe because the native expansion required 63.69 GiB while the model process already held 32.33 GiB. The host has no `sglang` module, so the FULL-graph SGLang path is imported from the pinned status document and is not claimed as a fresh host run. No local weights or config for DreamReasoner-8B or Fast-dLLM v2-7B were found within the 0.5-day screen. Both are deferred to Gate 2.

The CUDA-graph microbench measured 112 operator shapes across 4K, 32K, 64K, and 128K for D=128 and D=512. Balanced fixed-count consumers were faster than unbalanced counts at the same mean skip in the aggregate. The full measurements are in [`microbench_v_proj.csv`](../../gate0a_roofline/attempt001/microbench_v_proj.csv). The mean latencies over lengths were 43.14 microseconds for D=128 Full-D, 34.94 microseconds for balanced sparse, and 69.42 microseconds for unbalanced sparse. For D=512 they were 72.26, 41.76, and 83.85 microseconds. Centroid scoring was 24.88/24.95/25.58 microseconds at ranks 16/32/64 for D=128 and 29.47/28.90/30.52 microseconds for D=512. These are operator measurements, not end-to-end speed claims.

## 2. Reused baseline matrix and plugin contract

Verified sealed LLaDA RULER4K130 curves and the 50-graph GraphWalks BFS sweep are listed in [`baseline_matrix.csv`](../../gate0b_sota/attempt001/baseline_matrix.csv). Representative sealed LLaDA scores are:

| Target skip | Mass | BLASST-CTI | V2-CTI | Cumulative D128 |
|---:|---:|---:|---:|---:|
| 95.5% | 66.71 | 79.64 | 79.55 | 77.32 |
| 96% | 51.12 | 71.03 | 76.28 | 68.44 |
| 97% | 33.87 | 26.92 | 52.77 | 58.00 |

The sealed GraphWalks BFS result led at B=512 with V2-CTI F1 0.5270 at 42.03% GLOBAL skip. At B=64, V2-CTI exceeded BLASST-CTI by 0.1342 F1 on all 50 graphs with a 0.365 percentage-point sparsity difference. The untouched subset interval included zero, so this is development evidence rather than a held-out claim.

The unified plugin harness passes control parity, mandatory current-tile preservation, and fixed output shape tests for `sparse_d`, `mage`, `risa_plan`, `step_dllm`, `exact_mass`, `blasst_cti`, `v2_cti`, and `cumulative_full_d`. The native missing-arm boundary and test receipts are in [`selector_plugin_receipt.json`](../../gate0b_sota/attempt001/selector_plugin_receipt.json). The historical SparseD and MAGE cells remain attributed imports. RISA and Step-dLLM have no native score rows in this campaign.

## 3. Defect findings supported by Gate 0 evidence

The sealed high-sparsity LLaDA curves reproduce a value-blind collapse for Mass and BLASST relative to Cumulative D128 and V2-CTI. Mass falls from 66.71 to 33.87 between 95.5% and 97% skip. Cumulative D128 remains 58.00 at 97%. The existing trajectory studies also establish that stale support reuse and native stopping can inflate N/C or produce early EOS. Those studies are cited in `Global_Supervisor/PROJECT_STATE_SYNTHESIS.md` and remain historical evidence.

The H100 microbench gives a direct systems defect. Unbalanced CTA work is about 1.99× balanced work for D=128 and 2.01× for D=512 in the aggregate operator screen. The fresh DiffusionGemma control shows a 30.0% all-kept wrapper tax over corrected FULL. The old online projected-V refresh remains retired by the pinned project decision because its measured refresh cost exceeded a complete mass cycle at long context.

The four newly named external SOTA methods do not yet have native Gate 0 score rows. No stale-seed, trajectory, or accuracy defect is assigned to them from the plugin contract alone.

## 4. Full-D BF16 versus projected-V

The shared-state diagnostic uses 22 sealed snapshots and 3,520 aggregate rows. It compares Full-D omission ranking with random projection at ranks 16, 32, and 64 plus bounded shortlist scoring.

| Model | Representation | Rank | Mean mask IoU | Mean needle recall |
|---|---|---:|---:|---:|
| LLaDA2.2-mini | centroid | 16 | 0.910 | 0.911 |
| LLaDA2.2-mini | centroid | 64 | 0.969 | 0.970 |
| LLaDA2.2-mini | shortlist 2B | 32 | 0.939 | 0.942 |
| DiffusionGemma | centroid | 16 | 0.744 | 0.759 |
| DiffusionGemma | centroid | 64 | 0.607 | 0.621 |
| DiffusionGemma | shortlist 2B | 32 | 0.941 | 0.942 |

The diagnostic favors Full-D or a bounded attention-weighted shortlist for D=512. The D=128 centroid ranks are close to the Full-D mask in this snapshot set, while the CUDA microbench provides no end-to-end advantage for projection by itself. Gate 1 should use Full-D BF16 committed-prefix centroids as the default and retain rank 32 only as an explicitly measured ablation on D=128.

## 5. Gate 1 recommendation

Lock LLaDA2.2-mini and DiffusionGemma-26B-A4B as the two-model portfolio. Use balanced fixed optional budgets, mandatory current-tile support, progress-triggered refresh, and a two-phase budget only if a fresh timing receipt shows a benefit. Use Full-D BF16 centroids for DiffusionGemma. Use a 2B boundary shortlist with rank 32 as the first value-complement candidate. Keep all native trajectory rules unchanged and require N/C parity before any quality or speed claim.

Gate 2 must first connect and run the four missing native plugins on the fast stratified slices, then independently score the external arms before opening any unseen confirmation split.

## Provenance and limitations

All outputs under this campaign are sanitized. Raw prompts, token IDs, generated text, and Q/K/V snapshots remain in prior private result directories and are not copied into this campaign. `reservation/attempt001` is preserved as the sandbox failure. `reservation/attempt002` is the host-level lease used for the real H100 workers. The report is a verified partial Gate 0 closeout because the four new external SOTA native generations and a fresh SGLang FULL-graph run remain pending.
