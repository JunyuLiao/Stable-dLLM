# Gate 0 Attempt 002

Status is **verified partial closeout**. The H100 runtime, corrected FA4 local binding, full-layer operator measurements, and shared-state Full-D versus Projected-V audit completed. Native external selector coverage remains incomplete and therefore this attempt does not claim Gate 0 sign-off.

## Q1. Runtime and model portfolio

The two-model Gate 0 portfolio is LLaDA2.2-mini and DiffusionGemma-26B-A4B. The optional third dense model remains deferred. The DiffusionGemma receipt asserts `FIX_51994=1`, `FA4_LOCAL_FIX=1`, and the imported `flash_fwd_sm90.py` path inside the campaign-local patch directory before the vLLM model import. The corrected FULL, PIECEWISE, and all-kept controls completed on exposed `gw-611` and `gw-664`, with zero captures inside clean requests.

The local window probe measured 0.0587 ms per LOCAL layer at the 45K shape and 0.0580 ms at the 90K shape, or 1.47 ms and 1.45 ms across 25 LOCAL layers. These are the native window-limited FA4 block-map measurements. They are separate from end-to-end request time.

## Q2. H100 roofline and operator results

`gate0a_roofline/attempt005/roofline.csv` contains the imported LLaDA historical rows and fresh DiffusionGemma rows. Fresh FULL clean wall time was 20.760 s on `gw-611` and 35.265 s on `gw-664`. PIECEWISE was 24.458 s and 37.447 s. All-kept was 30.025 s and 49.362 s. GLOBAL and LOCAL physical work counts, per-request `N`, `C`, `T`, `S/N`, and capture counts are recorded per row.

`microbench_v_proj.csv` contains 416 replay-only CUDA-graph rows. It uses the full model geometries, native SM90 FA4 dense and sparse consumers, balanced and head-variable CTA maps, Full-D BF16 centroid scoring, projected ranks 16/32/64, bounded 2B/4B shortlist scoring, and all four requested lengths and skip levels. The 128K DiffusionGemma scoring cases emitted allocator warnings during the run but all rows were measured and the receipt is complete.

## Q3. External baselines

`experiments/gate0_sota_selectors.py` and `experiments/gate0_sota_diffusiongemma_runtime.py` implement and unit-test the four schedules. A native LLaDA SparseD one-item smoke completed. A native DiffusionGemma SparseD audit-only smoke completed with the patched FA4 runtime. The support replay exposed a selector parity defect in the first full smoke and is preserved as an immutable failed leaf. The remaining full RULER and GraphWalks cells for SparseD, MAGE, RISA, and Step-dLLM are marked pending in `baseline_matrix.csv`.

## Q4. Shared-state Full-D versus Projected-V audit

The corrected audit uses exact native scales, all 32 LLaDA and 256 DiffusionGemma live rows, worst-row max reduction, skips 70/90/95/97%, one full-prefix Full-D attention-weighted omission oracle, centroid ranks 16/32/64, 2B/4B attention-weighted boundary shortlists, and Core+Value alpha values 0.0/0.3/0.5/0.7. It covers 30 private refresh snapshots and publishes only hashed source IDs and aggregates. `projection_summary.csv` is the aggregate table. The representation verdict is diagnostic. Full-D BF16 is the fidelity reference. Projected-V is a latency candidate whose error depends on model, rank, skip regime, and shortlist.

## Defect decomposition

The stale-seed defect is fixed by the pre-import FA4 binding receipt. CTA skew is exposed by the balanced versus head-variable full-layer rows. Value-blind needle loss and trajectory distortion are quantified in the shared-state audit and native smoke records. A complete paired correctness and timing decomposition is pending the four full external selector families.

## Closeout state

Attempt 001 is preserved unchanged. Attempt 002 artifacts are sanitized. Private prompts, completions, and token records remain under mode-restricted campaign leaves and are excluded from commits. This report must not be promoted to a complete Gate 0 claim until the pending native external cells are run and independently checked.
