# Gate 3 systems readiness

## DiffusionGemma

The current GLOBAL selector consumer reads the live KV cache by page-table alias.
`fa4_layout` maps retained logical KV64 tiles to native pages.
`consume_paged_fa4` then packs the query by head and query block. For the
native interleaved cache it dispatches one attention call per KV-head group
and concatenates the results before copying them back to the model layout.
The cu-seqlens and per-unit retained lengths bind the selected page table to
the pinned dynamic-bidirectional FA4 reduction. Gate 1 binds both
`FIX_51994=1` and `FA4_LOCAL_FIX=1`. The sparse native runner initializes
PIECEWISE, and the dense FULL control has its own initialization path.
[Consumer](../../../../experiments/diffusiongemma_longbench_20261117/kernels.py) · [Native runner](../../../../experiments/diffusiongemma_graphwalks_20261121/runner.py)

The resident single-launch path needs support for per-head retained-page lists
over the interleaved KV layout, direct reads from the native query layout,
direct writes to the native output, and graph-stable buffers for the support
and real lengths. Qualification needs the native SplitKV reduction topology,
bitwise same-state all-kept parity including partial pages, replay across
denoise and commit transitions, and synchronized FULL timing under both fixes.
The Gate 0 defect report recorded a wrapper tax of 49.36 s versus 35.26 s
dense FULL on the 90K probe. Those timings are historical.
[Gate 0 report](../../../../Global_Supervisor/GATE0_DEFECT_REPORT.md)

The D=512 shortlist scorer launches eight 16-row parts for each Q128
query tile. Each part loads the same shortlisted K and V tile. The
128K D=512 scorer took 3,512.687 µs in the sealed replay microbench.
For Gate 3, test whether a fused implementation can reuse resident
K/V across row parts while preserving the selected support and replay
parity. Measure physical HBM reads separately from the repeated logical
loads because parts may reuse cache lines.
[Shortlist kernel](../../../../experiments/gate1_bvsa_kernels.py) · [Microbench summary](microbench_summary.csv)

## LLaDA2.2-mini

The host environment contains SGLang 0.5.16, FlashInfer 0.6.14, sgl-kernel
0.3.20 and Torch 2.11.0 before the separate vLLM package overlay. Package
metadata and the installed source expose a LLaDA2 model registration,
dLLM-aware decode graph runner, FlashInfer graph metadata initialization,
and a dLLM server override that selects FlashInfer for graph execution.
The server CLI help exited successfully with CUDA hidden and advertised
both the dLLM algorithm and FlashInfer attention backend. Runtime qualification
at batch 1, 4 and 8 and 64K–122K remains pending. The serving path needs a
frozen native-sampler parity check, one capture per planned graph shape,
and an audit that the graph consumes the pinned sparse page schedule on replay.
