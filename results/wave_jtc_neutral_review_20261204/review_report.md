# Independent neutral review of Wave-JTC

**Review date:** 2026-12-04 UTC  
**Scope:** Wave-JTC, implemented as `wave_static_bos0` plus `dg_gqa_exact_discovery`, and the established Gates 0 through 1.6B evidence.  
**Reviewer posture:** External, read-only, CPU-only review. I read `AGENTS.md`, `Global_Supervisor/REVIEW_HANDOFF_WAVE_JTC.md`, and `Global_Supervisor/WAVE_JTC_METHOD_SPEC.md` in the required order. I inspected the specified source files and the requested result artifacts. I did not run a GPU workload, acquire a reservation, inspect `private/` contents, or open Gate 2 data.

## Executive verdict

**Verdict: Proceed conditionally after targeted revisions. Do not open Gate 2 or begin Gate 3 as if the method were already validated.**

Wave-JTC is an executable, carefully instrumented integration that addresses real block-dLLM failure modes. The strongest contributions are the native adaptive-stopping audit, the worst-row support rule aligned with Q128/KV64 execution units, the BOS-0 separation in mixed tiles, the grouped D512 GQA discovery path, and a useful exact-real-arithmetic explanation of mean-key damping. The operator receipts are credible and the method is materially better than several exposed pure-pruning controls on selected cells.

The current record does not establish a clean SOTA win or a publication-ready end-to-end result. The frozen report itself is **CI-not-cleared**. Only 2 of 6 criteria are CI-supported, the GW-45K B=256 point criterion fails, LLaDA 32K is below all-kept at the 95% target, HumanEval is statistically inconclusive against both all-kept and BLASST-CTI, and no fresh matched end-to-end serving speedup is shown. The nearest 2026 literature now contains direct periodic-refresh dLLM methods and direct omitted-tail compensation methods. Wave-JTC therefore needs a sharper novelty claim and direct, source-matched comparisons before the sealed confirmation stage.

The frozen artifact should be treated as a **credible development candidate with unresolved quality, numerical-certification, novelty, and serving gaps**, rather than as a proven SOTA method.

## Readiness scorecard

| Area | Finding | Readiness |
| --- | --- | --- |
| Reproducibility and provenance | Frozen method, source identities, receipts, completion markers, exposed-only status, and H100 release are documented. Some freeze cells are imported from an earlier attempt. | Conditional pass |
| Mathematical propositions | Propositions 2 and 3 are valid in exact real arithmetic under stated assumptions. Their implementation-level claims need finite-precision qualification. | Revise |
| Selector and discovery code | The main shape, masking, BOS exclusion, GQA grouping, and cap logic are coherent. There are dangerous defaults and workspace/spec mismatches. | Revise and test |
| Quality evidence | Mixed. Strong wins against `exact_mass_b` on some cells, but uncertain or negative comparisons against all-kept and `exact_mass_2b`. | Not proven |
| Operator evidence | Good isolated and four-call-cycle measurements. These are not end-to-end serving speedups. | Partial pass |
| Literature novelty | A technically interesting combination, but direct collision risk is high with FlashBlock, ResKV, CompKV, PulseCol, Step-dLLM, LoSA, MAGE, and RISA. | High novelty risk |
| Gate 2 | Unseen data remain sealed. Opening before correcting the above would make the primary claim ambiguous. | Do not open yet |
| Gate 3 | No demonstrated clean request or serving speedup under resident sparse FA4 and realistic scheduling. | Defer |

## 1. What is established and what is not

### Already established

1. The exact-real arithmetic identity
   \[
   \gamma_{ij} =
   \frac{n_j\exp(sq^\top\bar{k}_j)}
        {\sum_{\tau\in T_j^-}\exp(sq^\top k_\tau)}
   = \exp[-D_{\mathrm{KL}}(u\|w_{ij})]
   \]
   is correct for finite logits, \(n_j\geq 1\), and exact means.

2. The Pinsker-based local value-centroid inequality is a valid consequence of that identity. It is a conditional tile-level statement, not a bound on the full attention output or the adaptive sampler trajectory.

3. The exact-real convexity statements for
   \(f(q)=\operatorname{LSE}_j(\log n_j+s q^\top\bar{k}_j)\) are correct. The tangent is a lower bound and Jensen gives an upper bound for exact tile means.

4. The Wave selector has a coherent algorithmic contract. It normalizes refresh log-masses, ranks optional tiles by worst live-row mass, enforces an optional cap, and expands one unit support to satisfy the hardest row. Mandatory active-canvas tiles are explicitly separated.

5. The D512 grouped discovery kernel has the intended GQA grouping and masks padded rows and partial KV tiles. The receipts show numerical agreement at the reported tolerances and substantial isolated speed improvement.

6. The H100 operator evidence is real at its stated level. The freeze receipt reports Wave to `Exact Mass @2B` ratios of 0.696 for LLaDA 128K, 0.846 for DiffusionGemma 46K with GQA discovery, and 0.889 for DiffusionGemma 128K with GQA discovery. These are operator or four-call-cycle measurements with discovery, tail, merge, and wrapper accounting.

7. Gate 1.6B did not hide its outcome. The final marker says **NOT CLEARED**, with five point-level criteria passing and only two of six criteria supported under the paired-CI reading. H100 release and privacy checks passed.

### Not established

1. No clean, statistically supported Wave-JTC win over all-kept dense attention across the exposed panels.

2. No clean, statistically supported win over `Exact Mass @2B` across models and lengths.

3. No Wave-JTC versus Wave-QK conclusion at 32K. The exposed rows are near-ties or Wave-JTC losses, and the sample is only 26 requests per RULER32K cell.

4. No claim that RULER4K 97% quality is preserved relative to the dense/all-kept baseline. Wave is 67.29% versus all-kept 81.63%, with delta \(-14.33\) percentage points and CI \([-19.78,-9.00]\).

5. No claim that the GW-45K B=256 cell is solved. Wave is 46.80% versus all-kept 53.05%, delta \(-6.25\) points with CI \([-40.12,+27.26]\), and versus `Exact Mass @2B` delta \(-0.65\) with CI \([-20.12,+18.99]\).

6. No per-length, zero-calibration \(\varepsilon\) guarantee. The freeze helper uses archived full-panel anchors and a HumanEval subset fit to extrapolate skip, and the specification itself disclaims a universal length-invariant fixed epsilon.

7. No live end-to-end serving speedup. Operator cycle ratios, clean \(S/N\), or isolated discovery speed do not establish request latency, throughput, batching behavior, or concurrency gains.

## 2. Literature and novelty audit

### Search method

I searched primary papers and proceedings live on 2026-12-04 UTC across arXiv, OpenReview, PMLR, ICML, ICLR, NeurIPS, and systems-facing venues. I searched both sparse dLLM attention and autoregressive omitted-tail, mean-key, centroid, normalizer-reuse, KV merging, and serving literature. The following list is not a claim that every paper in the field was exhaustively enumerated. It is the collision set a rigorous reviewer is likely to use.

### Closest collision set

| Work | Authors, date, venue or identifier | Directly overlapping mechanism | Assessment for Wave-JTC |
| --- | --- | --- | --- |
| **FlashBlock: Attention Caching for Efficient Long-Context Block Diffusion** | Zhuokun Chen, Jianfei Cai, Bohan Zhuang, ICML 2026, PMLR 306, 13603–13619. [PMLR](https://proceedings.mlr.press/v306/chen26g.html), [arXiv:2602.05305](https://arxiv.org/abs/2602.05305) | Reuses block-external attention outputs and log-normalizers across diffusion steps while refreshing sparse-selected keys. | This is the closest tail and cross-step precedent. Wave’s mean-key tail, exact-LSE partition merge, BOS fold, and refresh rule may be viewed as a dLLM-specific refinement rather than a new problem formulation. |
| **SparseD: Sparse Attention for Diffusion Language Models** | Zeqing Wang et al., ICLR 2026. [OpenReview PDF](https://openreview.net/pdf?id=dwbrZtYP04) | Sparse dLLM attention, denoising-step similarity, and dLLM-specific support construction. | Establishes the direct dLLM baseline and the claim that AR sparse methods do not transfer unchanged. |
| **MAGE: All-[MASK] Block Already Knows Where to Look in Diffusion LLM** | Omin Kwon et al., arXiv:2602.14209, ICML 2026 Workshop AdaptFM. [arXiv](https://arxiv.org/abs/2602.14209), [OpenReview PDF](https://openreview.net/attachment?id=PXJSgLXgEr&name=pdf) | One exact all-mask step, support reuse for later denoising steps, and asynchronous selection. | Direct collision on shared support and cross-step reuse. Wave adds refresh and tail compensation, but that difference must be isolated experimentally. |
| **Step-dLLM: Adaptive Step-aware Sparse Attention for Efficient Diffusion LLM Inference** | Zhichen Zeng et al., arXiv:2611.01320, 2026. [arXiv](https://arxiv.org/abs/2611.01320) | Periodic anchor refresh, step-aware budgets, and dLLM sparse attention. | Direct collision on periodic refresh. The claimed 2.78x end-to-end result makes matched source and trajectory comparisons essential. |
| **LoSA: Locality Aware Sparse Attention for Block-Wise Diffusion Language Models** | Haocheng Xi et al., arXiv:2604.12056, 2026. [arXiv](https://arxiv.org/abs/2604.12056) | Reuses cached prefix attention contributions for stable tokens and sparsifies active context. | Direct collision on reuse plus sparse current attention. |
| **PulseCol: Periodically Refreshed Column-Sparse Attention for Accelerating Diffusion Language Models** | Yanyi Lyu et al., arXiv:2605.20813, 2026. [arXiv](https://arxiv.org/abs/2605.20813) | Periodical support refresh and reuse in dLLM decoding. | Direct collision on the r=4 refresh concept and reported end-to-end claims. |
| **RISA: Recoverable Sparse Attention for Block-Diffusion Language Models** | Xinrui Zhong, Fanjiang Ye, Yuke Wang, arXiv:2611.22191, 17 Nov 2026. [arXiv](https://arxiv.org/abs/2611.22191) | Shared bounded read plans reused across a block, fresh-query recomputation, and recoverable history tiers. | Very recent direct SOTA comparator. It separates support reuse from stale output reuse, which is a critical comparison to Wave’s static tail. |
| **ResKV: Reconstructing Omitted Attention Contributions for Fixed-Budget KV Cache Compression** | Yuhang Zhan, Lisi Chen, Shuo Shang, arXiv:2607.29591, 2026. [arXiv](https://arxiv.org/abs/2607.29591) | Exact selected entries plus residual entries represented with mean key/value, count or gate terms, and a shared softmax. | Strong direct collision with Wave’s omitted-tail reconstruction. The reverse-KL derivation alone does not distinguish Wave from this family. |
| **CompKV: Compensation-Aware KV Selection for Long-Context LLM Inference** | 2026 arXiv preprint, arXiv:2609.26300. [arXiv](https://arxiv.org/abs/2609.26300) | Joint sparse selection and coarse tail compensation using mean key/value, grouped variance, and a common normalizer. | The closest AR analogue. A reviewer can characterize Wave as adapting compensation-aware selection to dLLM trajectories and Hopper waves. Direct comparison is mandatory. |
| **KeepKV: Eliminating Output Perturbation in KV Cache Compression** | 2025 arXiv preprint, arXiv:2504.09936. [arXiv](https://arxiv.org/abs/2504.09936) | KV merging and compensation intended to remove output perturbation. | Prior art against a novelty claim based only on reconstructing omitted values. |
| **Beyond Sparse Weights: When Is Attention Compressible?** | Chiwun Yang, Xiaoyu Li, arXiv:2608.21541, 2026. [arXiv](https://arxiv.org/abs/2608.21541) | Tail-summary slots, value dispersion, and conditions for attention compressibility. | Supports the reviewer objection that mass coverage and a sparse map are insufficient without value-dispersion analysis. |
| **Fast-dLLM v2: Efficient Block-Diffusion LLM** | 2025 arXiv preprint, arXiv:2509.26328. [arXiv](https://arxiv.org/abs/2509.26328) | Hierarchical block and sub-block KV caching for dLLM inference. | Adjacent dLLM cache/reuse prior. |
| **dKV-Cache: The Cache for Diffusion Language Models** | 2025 arXiv preprint, arXiv:2505.15781. [arXiv](https://arxiv.org/abs/2505.15781) | Delayed conditioned caching in diffusion language model inference. | Adjacent cache reuse baseline. |
| **HERALD: High-Throughput Block Diffusion LLM Serving via CPU-GPU Cooperative KV Cache Retrieval** | Omin Kwon et al., arXiv:2606.21633, 2026. [arXiv](https://arxiv.org/abs/2606.21633) | CPU selection, GPU denoising, and serving co-design for block dLLMs. | A Gate 3 comparator. Wave has no equivalent serving result. |
| **Epoch: Compiling Diffusion Blocks for Sparse MoE Serving** | 2026 arXiv preprint, arXiv:2609.09748. [arXiv](https://arxiv.org/abs/2609.09748) | Compilation and serving co-design for diffusion blocks and sparse MoE execution. | Raises the bar for a systems paper. |
| **Sangam: Efficiently Serving Diffusion LLMs with the AR Stack** | 2026 arXiv preprint, arXiv:2607.04206. [arXiv](https://arxiv.org/abs/2607.04206) | Scheduling and serving architecture for cached dLLM requests. | Relevant systems comparator even though it is not the same sparse selector. |
| **Focus-dLLM** | 2026 arXiv preprint, arXiv:2602.02159. [arXiv](https://arxiv.org/abs/2602.02159) | Confidence-guided, sink-aware context focusing. | Collision on confidence-guided pruning and sink protection. |
| **Structured Sparse Attention for Accelerating Long-Context Diffusion Language Models** | 2026 Frontiers in Artificial Intelligence. [Article](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1993541/full) | Structured dLLM sparse attention with reported end-to-end acceleration. | Secondary venue evidence, useful for reviewer expectations but should not be treated as a primary algorithmic comparator. |

### General sparse-attention and tail-compensation precedents

| Work | Authors, date, venue or identifier | Relevance |
| --- | --- | --- |
| **ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference** | Hanshi Sun, Li-Wen Chang, Wenlei Bao, Size Zheng, Ningxin Zheng, Xin Liu, Harry Dong, Yuejie Chi, Beidi Chen, ICML 2025, PMLR 267. [PMLR](https://proceedings.mlr.press/v267/sun25b.html), [arXiv:2410.21465](https://arxiv.org/abs/2410.21465) | Training-free KV selection and sparse KV reconstruction for serving. It is an AR system, but it raises the baseline for practical selection overhead and throughput. |
| **BLASST: Dynamic BLocked Attention Sparsity via Softmax Thresholding** | Jiayi Yuan, Cameron Shinn, Kai Xu, Jingze Cui, George Klimiashvili, Guangxuan Xiao, Perkz Zheng, Bo Li, Yuxin Zhou, Zhouhai Ye, Weijie You, Tian Zheng, Dominic Brown, Pengbo Wang, Richard Cai, Julien Demouth, John D. Owens, Xia Hu, Song Han, Timmy Liu, Huizi Mao, arXiv:2512.12087, 12 Dec 2025. [arXiv](https://arxiv.org/abs/2512.12087) | Training-free online softmax thresholding with block skipping and an explicit calibration procedure. Wave-JTC already uses BLASST-CTI as a local comparator, but the paper is also direct prior art for dynamic block selection. |
| **Structured Sparse Attention for Accelerating Long-Context Diffusion Language Models** | Pengyi Chen, Feng Hong, Haoyun Jiang, Xu Chen, Yicheng Fu, Ziyi Tang, Xinmu Ge, Xiaofeng Cao, Xiangtao Li, Bo Han, Jiangchao Yao, Frontiers in Artificial Intelligence 2026. [Primary article](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1993541/full) | Training-free structured pattern reuse with active-region protection for dLLMs and a reported approximately 2x end-to-end speedup at 128K. This is the relevant SSA dLLM comparator. |
| **Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference** | Janghoon Tang et al., ICML 2024, PMLR 235. [PMLR](https://proceedings.mlr.press/v235/tang24l.html) | Query-aware page envelopes and top-K selection. Wave’s query-aware exact mass selection is a more precise block-level descendant. |
| **FlexPrefill: A Context-Aware Sparse Attention Mechanism for Efficient Long-Sequence Inference** | 2025 arXiv preprint, arXiv:2502.20766. [arXiv](https://arxiv.org/abs/2502.20766) | Context-aware selection, Jensen-Shannon scoring, and cumulative-attention targeting. |
| **Tactic: Adaptive Sparse Attention with Clustering and Distribution Fitting for Long-Context LLMs** | 2025 arXiv preprint, arXiv:2502.12216. [arXiv](https://arxiv.org/abs/2502.12216) | Calibration-free cumulative-attention targets and adaptive budgets. |
| **Twilight: Adaptive Attention Sparsity with Hierarchical Top-p Pruning** | 2025 arXiv preprint, arXiv:2502.02770. [arXiv](https://arxiv.org/abs/2502.02770) | Hierarchical top-p pruning and adaptive budgets. This overlaps directly with \(\varepsilon\)-mass support selection. |
| **SpargeAttn: Accurate Sparse Attention Accelerating Any Model Inference** | 2025 arXiv preprint, arXiv:2502.18137. [arXiv](https://arxiv.org/abs/2502.18137) | Online two-stage sparse filtering. |
| **XAttention: Block Sparse Attention with Antidiagonal Scoring** | 2025 arXiv preprint. [Primary PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xu25ag/xu25ag.pdf) | Block scoring and hardware-oriented sparse attention. |
| **SeerAttention: Learning Intrinsic Sparse Attention in Your LLMs** | 2024 arXiv preprint, arXiv:2410.13276. [arXiv](https://arxiv.org/abs/2410.13276) | Learned sparse attention. It is not training-free, but a reviewer may use it as a quality and speed reference. |
| **StreamingLLM: Efficient Streaming Language Models with Attention Sinks** | Guangxuan Xiao et al., ICLR 2024. [ICLR](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5e5fd18f863cbe6d8ae392a93fd271c9-Abstract-Conference.html) | Initial sink tokens and a retained local window. Wave’s exact BOS singleton separation is technically different, but “keep the sink” is not novel by itself. |
| **RetrievalAttention: Accelerating Long-Context LLM Inference via Vector Retrieval** | 2025 NeurIPS. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/file/4e36d4049fb0fea195a8267c8dcd0824-Abstract-Conference.html), [arXiv:2409.10516](https://arxiv.org/abs/2409.10516) | Training-free retrieval-based attention selection. |
| **ClusterKV: Manipulating LLM KV Cache in Semantic Space for Recallable Compression** | 2025 DAC. [IEEE](https://ieeexplore.ieee.org/abstract/document/11132479/), [arXiv:2412.03213](https://arxiv.org/abs/2412.03213) | Semantic KV clustering and recallable compression. |
| **Stratified Sparse Attention: Reducing the Sparse-to-Dense Gap at Extreme Sparsity** | 2026 arXiv preprint, arXiv:2610.28441. [arXiv](https://arxiv.org/abs/2610.28441) | Deterministic retrieval plus score-guided sampling and inclusion correction. |
| **Sparsity Frontier** | ACL Findings 2026. [ACL Anthology PDF](https://aclanthology.org/2026.findings-acl.1926.pdf) | Empirical warning that sparse estimation and kernels often fail to translate into wall-clock savings. |

### Novelty judgment

The exact combination is technically nontrivial. In particular, the combination of a native adaptive sampler, a worst-row Q128 wave cap, BOS-0 singleton extraction, a grouped D512 discovery kernel, and an exact-LSE merge is not a verbatim copy of one cited method.

The novelty bar is nevertheless high. The individual mechanisms are largely present in the literature:

- periodic support refresh is present in Step-dLLM and PulseCol
- cross-step support reuse is present in MAGE, FlashBlock, LoSA, and RISA
- cumulative mass or top-p selection is present in Tactic and Twilight
- mean-key/value or residual-tail compensation is present in FlashBlock, ResKV, CompKV, and KeepKV
- sink retention is present in StreamingLLM and dLLM variants
- block-aware hardware selection is present in Quest, XAttention, SpargeAttn, and related systems

The strongest defensible novelty claim is therefore **a sampler-native, hardware-constrained integration with a specific reverse-KL interpretation and a grouped implementation**, rather than a new general principle of sparse attention or tail compensation. That can be sufficient for ICML only if the unseen evidence shows a robust quality-efficiency Pareto and direct comparisons remove the collision concern. It is not sufficient to claim broad SOTA novelty from the exposed results.

### Venue fit

- **MLSys** is the best fit if Gate 3 produces resident paged FA4, clean request latency, throughput under batching, refresh overhead, and an honest comparison against FlashBlock, RISA, Step-dLLM, and serving systems. The current work lacks those measurements.
- **ICML** is plausible only after a stronger algorithmic story, repaired finite-precision claims, direct compensation baselines, and statistically supported multi-model quality-efficiency improvements.
- **ICLR** is plausible if the paper is reframed around the native dLLM trajectory and the empirical diagnosis of why AR sparse attention fails. The current method alone still faces the same incrementalism objection.

## 3. Mathematical verification

### Proposition 1

The uncapped mass-retention statement follows directly from the definition of the smallest prefix. The cap statement is a construction-level work bound.

The hardware ratio language is conditional, not a universal \(2\times\) theorem. The code caps optional tiles by \(\max(3,2B_{\mathrm{ref}})\), adds mandatory active-canvas tiles, and expands each unit to the hardest live row. Therefore:

- mandatory tiles can make the total active set exceed \(2B_{\mathrm{ref}}\)
- a mean optional count far below \(B_{\mathrm{ref}}\) can make the worst-to-mean ratio exceed \(2\)
- \(\max(3,2B_{\mathrm{ref}})\) is not a strict \(2B_{\mathrm{ref}}\) bound when \(B_{\mathrm{ref}}=0\) or \(1\)
- the cap does not prove a wall-clock bound because CTA waves, packing, sparse-FA4 behavior, and wrapper overhead still matter

The statement should say “limits the optional support to a reference-dependent cap” and reserve the \(2\times\) interpretation for measured geometries where the denominator is specified.

### Proposition 2

The reverse-KL identity is correct. My CPU calculation reproduced the identity to floating-point roundoff on random finite logits. The Pinsker step and the value-centroid inequality are also correct.

The following qualifications are required.

1. The proof is exact only for exact \(\bar{k}_j\), exact \(Z_{ij}\), and exact logits. The implementation in `gate1_5b_jdtc_kernels.py` stores metadata key and value centroids in BF16 and computes BF16-input grouped matrix products. The implementation therefore does not preserve the strict equality or strict Jensen inequality numerically without an explicit rounding envelope.

2. \(r_{v,j}\) is a maximum within-tile value deviation. It is not computed or certified in the production path. The inequality is explanatory, not an operational error certificate.

3. The bound is local to one omitted tile’s conditional output. It does not bound the error after weighting multiple omitted tiles, merging them with kept FA4 output, or feeding the result through a native adaptive denoising trajectory.

4. The statement \(\gamma\to 0\) for a spiky tile assumes finite logits and positive softmax weights. The BOS singleton case is exact because \(n_j=0\) after BOS exclusion and the singleton is folded directly.

5. A claim that the mean-key surrogate is better than exact-LSE is empirical, not implied by the identity. The identity says the surrogate is damped by reverse KL. It does not say the resulting output is closer to the exact tail than another approximation.

### Proposition 3

For exact tile means, \(f(q)\) is a log-sum-exp of affine functions and is convex. The tangent lower bound and Jensen upper bound are valid. My CPU test confirms both inequalities in exact-real arithmetic up to numerical roundoff.

The code and specification differ in ways that matter to the theorem’s interpretation.

- The implementation uses BF16 metadata, BF16 query storage in the workspace, and FP32 accumulation. Rounding can violate the strict ordering \(z_{\mathrm{drift}}\leq\hat{z}\leq z_{\mathrm{exact}}\) even when the exact arithmetic ordering holds.
- The diagnostic `exact_omitted_log_z` includes BOS when tile zero is omitted, while the static tail log normalizer excludes BOS and folds it later. The comparison is valid only after the same BOS fold is applied.
- The final method retires drift, but the diagnostic reports one graph and a small held-call probe. Its conclusion that drift is harmful is not a population estimate.
- The convexity result does not imply that a static tail remains accurate for all held calls. The reported drift file has substantial static log-normalizer error, with median absolute errors around 1.26 to 1.75 nats and a held-call p99 absolute drift error around 3.28 in the reported probe.

The paper should state these as exact-real identities and finite-precision implementation hypotheses, then report numerical slack or interval checks.

## 4. Code audit

### `experiments/gate1_6_wave_selector.py`

The selector’s CPU fallback and Triton contract are internally coherent for normal inputs. It validates a nonempty contiguous mandatory interval, finite epsilon range, FP32 contiguous log masses, and a nonnegative cap. It handles partial rows and all-optional-empty cases.

Issues requiring attention:

- all-padding rows have total mass \(-\infty\) and are assigned a mandatory mass of 1 in the CPU normalization logic. That is safe only if such rows are never allowed to influence the unit maximum or the live-row support decision. Add an explicit live-row mask and tests for fully padded Q128 blocks.
- the cap-zero path returns mandatory tiles, while the GPU path still initializes workspace state. This should be tested for stale buffers and graph replay.
- tie ordering uses float bitcasts and must be tested for zero, signed zero, subnormals, and equal scores across CPU and Triton.
- the claimed “zero dynamic allocation” and “45/45 tests” are receipt claims. The source review cannot independently establish that no caller allocates or captures during graph replay.

### `experiments/gate1_5b_jdtc_kernels.py`

The BOS exclusion in `_update_tiles` is explicit at line 123. Partial final tiles and shared per-KV-head counts are handled correctly.

The most important mismatch is at lines 60–77 and 180–196.

- `TailWorkspace.allocate` always allocates `anchor` and `mean_k`.
- `bf16_tail_summary` always copies the query into `anchor` at line 186.
- `mean_k` is computed only when `drift=True`, but the default is `drift=True`.
- `fused_drift_bos_merge` also defaults to `drift=True` at line 311.

The finalized specification requires production `drift=False` and says the production workspace omits both buffers. The prototype file does not implement that memory/FLOP contract. A caller that omits the keyword silently runs the retired drift path. This is a concrete correctness and reproducibility risk, even if the frozen callsite currently passes `False`.

The metadata centroids and `mean_v` use BF16 storage. The code has no outward rounding bound or post-quantization check. That is acceptable for an empirical method, but not for an unqualified strict Jensen claim.

The page-table BOS lookup uses the first page entry. That is correct when the page table is in logical token order, and the input contract must state that assumption.

### `experiments/gate1_6_dg_gqa_discovery.py`

The kernel groups eight query heads per KV head, loads each KV tile once per KV head, computes D512 dot products in chunks, masks invalid rows and keys, and writes a unique output row. The shape checks are appropriately strict.

The specification calls this “bit-exact,” but the receipt reports maximum absolute errors of \(1.43\times10^{-5}\) versus an FP32 reference and \(9.54\times10^{-7}\) versus legacy. That is numerically close, not bit-exact. Rename the claim or provide a bitwise-equivalence definition that actually holds.

The kernel supports only the enumerated row and chunk geometries. That is fine for the frozen models, but it must be reported as a model-specific implementation contract.

### `experiments/gate1_6b_freeze.py`

The BOS fold and exact omitted log-normalizer functions mirror the intended decomposition.

The `predict_full_skip` helper is a development diagnostic. It fits one interpolation parameter from a subset, permits extrapolation over \([-1,2]\), and uses tile counts rather than scores. It must not be described as independent per-length calibration or held-out validation. The current evidence does not establish that a single \(\varepsilon\) transfers across lengths.

## 5. Empirical SOTA proof audit

### Freeze result

The authoritative freeze files are:

- [freeze summary](</home/exouser/ljy/dlm/results/gate1_6b_wave_jtc_freeze_20261204/final_report/attempt001/summary.md>)
- [freeze receipt](</home/exouser/ljy/dlm/results/gate1_6b_wave_jtc_freeze_20261204/final_report/attempt001/receipt.json>)
- [paired comparisons](</home/exouser/ljy/dlm/results/gate1_6b_wave_jtc_freeze_20261204/final_report/attempt001/paired_comparisons.json>)
- [development matrix](</home/exouser/ljy/dlm/results/gate1_6b_wave_jtc_freeze_20261204/final_report/attempt001/wave_jtc_dev_matrix.csv>)

The receipt contains 10,000-draw paired stratified bootstrap intervals and records the CI verdict as **NOT CLEARED**.

| Cell | Wave-JTC result | Comparison | Interpretation |
| --- | --- | --- | --- |
| LLaDA RULER4K 95%, n=130 | 80.46%, 95.27% skip, \(N/C=3.821\) | all-kept 81.63%, delta \(-1.17\), CI \([-3.62,+1.22]\); Exact Mass @2B delta \(+0.18\), CI \([-2.44,+2.78]\) | Not a CI-supported quality-preserving win |
| LLaDA RULER4K 97%, n=130 | 67.29%, 97.05% skip, \(N/C=4.944\) | all-kept delta \(-14.33\), CI \([-19.78,-9.00]\); Exact Mass @2B delta \(-5.18\), CI \([-10.26,-0.27]\) | Strongly below dense and below Exact Mass @2B |
| LLaDA HumanEval50, n=164 | 79.88%, 49.84% skip, \(N/C=3.363\) | all-kept delta \(-4.27\), CI \([-9.76,+0.61]\); BLASST-CTI delta \(+1.83\), CI \([-3.66,+7.32]\) | Inconclusive, not a strict win |
| LLaDA RULER32K 95%, n=26 | 87.95%, 94.90% skip, \(N/C=3.860\) | all-kept delta \(-2.31\), CI \([-3.85,-0.77]\); Exact Mass @2B delta \(-2.31\), CI \([-4.62,0.00]\) | Wave is worse than all-kept and near the specified loss boundary |
| LLaDA RULER32K 97%, n=26 | 88.72%, 97.51% skip, \(N/C=4.059\) | Exact Mass @2B delta \(+1.15\), CI \([-2.31,+4.62]\) | Compatible with a tie, not a proven win; Wave-QK is 88.72% and is not separated |
| DiffusionGemma GW-45K B=64, n=15 | 55.87%, 94.28% skip, \(N/C=11.229\) | all-kept delta \(+2.82\), CI \([-23.95,+29.04]\); Exact Mass @2B delta \(+7.75\), CI \([-12.46,+29.69]\) | Point estimate is encouraging, interval is uninformative |
| DiffusionGemma GW-45K B=256, n=15 | 46.80%, 68.40% skip, \(N/C=9.698\) | all-kept delta \(-6.25\), CI \([-40.12,+27.26]\); Exact Mass @2B delta \(-0.65\), CI \([-20.12,+18.99]\) | Freeze point criterion fails and no quality conclusion is possible |

Two additional provenance points matter.

- The RULER4K97 and GW-45K B=64 Wave cells are imported from attempt002 and re-verified, while the remaining freeze cells are new. This is documented and not itself a defect, but it weakens a simple claim that all cells are one fresh matched campaign.
- GraphWalks comparisons are based on only 15 graphs. The very wide intervals are expected. A point estimate near dense cannot support a quality claim.

### Tail and BOS diagnostics

The tail diagnostic under [`gate1_5_tail_diag_20261202`](</home/exouser/ljy/dlm/results/gate1_5_tail_diag_20261202>) is explicitly a no-go diagnostic, not a confirmation study. It reports projected L2 errors around 14 to 15 for mean-key tails, tile-level standard deviations around 8.2 for LLaDA and 19.7 for DiffusionGemma, and vacuous Hoeffding gaps near 1. These values do not falsify the method because they are projected same-state diagnostics, but they make an unconditional tail-accuracy claim untenable.

The drift probe is one GraphWalks graph with held calls. It reports static log-normalizer median absolute errors around 1.26 to 1.75 nats and drift errors around 1.28 to 1.94 nats. The result supports retiring drift for that probe. It does not prove that static tails are accurate across tasks, lengths, or refresh cycles.

### Operator evidence versus end-to-end evidence

The Stage 1 operator CSV reports Wave-to-Exact-Mass-@2B ratios of 0.696 at LLaDA 128K, 0.846 at DiffusionGemma 46K with GQA discovery, and 0.889 at DiffusionGemma 128K with GQA discovery. The Stage 4 ablation gives a more realistic warning. On the DG B64 GraphWalks profile, GQA discovery falls from about 4.10 seconds to 0.793 seconds, but the full measured wall time falls only from about 38.49 seconds to 33.55 seconds because sparse FA4, wrappers, tail, and merge remain substantial. This is useful implementation evidence, but it is not a clean serving speedup against a matched dense request path. The report must keep operator, attention-module, clean generation (S), and request (W) as separate claims.

The search found no directly overlapping OSDI or SOSP paper in the searched set. That absence is not evidence of novelty, and the systems bar is set by the serving papers listed above.

The BOS ablation is mechanistically informative but statistically weak.

- DiffusionGemma B=64 drops from 55.87% with BOS to 33.63% without BOS, a point delta of \(-22.24\) points with CI \([-49.12,+4.49]\). The same ablation changes \(N/C\) and clean wall time, so it is not a clean isolated quality proof.
- LLaDA RULER4K97 changes by \(-0.94\) points with CI \([-6.03,+4.29]\). The \(N/C\) and wall-time ratio intervals suggest a trajectory effect, but not a statistically decisive score effect.

### Gate 0 and Gate 1 baselines

The requested Gate 0 and BVSA artifacts are useful historical controls but should not be presented as fresh Wave-JTC matched comparisons.

- Gate 0 exposed SOTA rows show that several dLLM baselines fail badly under native adaptive stopping or pure pruning. This supports the problem diagnosis.
- Gate 1 BVSA shows that raw-KV value reranking did not produce a universal solution and that matched-work results remain mixed. This supports the decision to avoid claiming that Wave wins because it is simply more value-aware.
- Some external baselines use different output caps, sessions, or archived controls. The Gate 0 summaries themselves mark these caveats. They should be used as context and failure evidence, not as a single pooled SOTA leaderboard.

## 6. Strongest likely rejection arguments

1. **Incremental combination argument.** A reviewer can decompose Wave-JTC into periodic support reuse, cumulative-mass selection, mean-key/value tail compensation, sink retention, and GQA-aware implementation, each of which has close prior art. The reverse-KL identity is mathematically elegant but does not by itself establish a new algorithmic class.

2. **No robust quality-efficiency Pareto.** The frozen matrix contains a large RULER4K97 loss relative to all-kept, a significant LLaDA32K95 loss relative to all-kept, an unqualified GW-45K B=256 failure, and broad intervals on GraphWalks. A reviewer can reasonably conclude that the method is a development heuristic with unstable quality.

3. **Theorems do not certify the implemented approximation.** The propositions are exact-real statements, while centroids, values, and grouped matrix products are BF16. The value radius is not measured. The bound is local to a tile and does not cover multi-tile merging or sampler trajectories.

4. **Operator speed is not serving speed.** Discovery ratios and four-call-cycle measurements omit the full request path, batching, resident cache behavior, support packing under concurrency, scheduler effects, and end-to-end quality-adjusted throughput. A systems reviewer can reject the speed claim as unproven.

5. **Unfair or incomplete nearest-baseline comparison.** Direct matched comparisons against FlashBlock, ResKV, CompKV, Step-dLLM, PulseCol, LoSA, and RISA are absent. Archived controls and imported cells make it difficult to attribute gains specifically to Wave selection, BOS, static tail compensation, or grouped discovery.

## 7. Minimal high-leverage actions before opening Gate 2

These are the smallest revisions that materially improve the evidentiary position.

1. **Repair the frozen implementation contract.** Make `drift=False` the only production default, remove or separately allocate `anchor` and `mean_k` in static mode, and add CPU tests for padded rows, cap zero, empty optional sets, all-equal scores, partial tiles, BOS-only omission, page-table ordering, and finite-precision Jensen ordering. Replace “bit-exact” with the measured numerical claim.

2. **Pre-register a Gate 2 primary matrix and decision rule.** Keep the all-kept dense control, matched `Exact Mass @2B`, Wave-QK, and a direct tail-compensation comparator. Specify per-cell quality and \(W\) criteria, paired bootstrap construction, the minimum GraphWalks sample or a precision target, and whether imported cells are disallowed. Do not open sealed data until the rule is immutable.

3. **Add direct collision baselines on the same runtime and cohorts.** At minimum include a FlashBlock-style residual cache, a periodic-refresh dLLM baseline such as Step-dLLM or PulseCol, and a compensation-aware AR analogue such as ResKV or CompKV adapted to the same legal prefix. Report equal physical work, \(N/C\), output length, clean \(S\), and request \(W\) separately.

4. **Measure the tail rather than infer it.** On held prompts and lengths, compare exact omitted-token output and normalizer against static mean-key/value tail, BOS-folded tail, and any drift variant. Report BF16 rounding error, value dispersion, \(\gamma\), merge-weight error, and trajectory changes. A local bound should be accompanied by an empirical error envelope.

5. **Require a serving gate before Gate 3.** Demonstrate resident sparse FA4 with no hidden graph capture or compile cost, clean request latency and throughput under batching, support-packing overhead, refresh overhead, and a quality-adjusted comparison against dense and the strongest direct baselines. An operator-only speed ratio is insufficient.

If the first three actions produce a pre-registered matrix with no quality regressions and a direct baseline win, Gate 2 is justified. If they do not, the method should be redesigned around a stronger compensation model or a narrower claim.

## 8. Final assessment

Wave-JTC is a serious and technically competent development candidate. Its diagnostics identify real dLLM-specific failure modes, and its operator implementation has credible ingredients for a systems contribution. The current evidence does **not** prove that it beats existing SOTAs cleanly, and it does **not** justify opening sealed confirmation data or starting serving engineering under a success assumption.

The appropriate decision is **Proceed conditionally after targeted revisions**. Gate 2 should remain sealed until the implementation defaults, theorem scope, direct collision baselines, statistical decision rule, and tail-error measurement are fixed. Gate 3 should wait for a clean end-to-end serving result.

## Audited local materials

Primary local materials read or cross-checked:

- `/home/exouser/ljy/dlm/AGENTS.md`
- `/home/exouser/ljy/dlm/Global_Supervisor/REVIEW_HANDOFF_WAVE_JTC.md`
- `/home/exouser/ljy/dlm/Global_Supervisor/WAVE_JTC_METHOD_SPEC.md`
- `/home/exouser/ljy/dlm/experiments/gate1_6_wave_selector.py`
- `/home/exouser/ljy/dlm/experiments/gate1_5b_jdtc_kernels.py`
- `/home/exouser/ljy/dlm/experiments/gate1_6_dg_gqa_discovery.py`
- `/home/exouser/ljy/dlm/experiments/gate1_6b_freeze.py`
- `/home/exouser/ljy/dlm/results/gate1_6b_wave_jtc_freeze_20261204/final_report/attempt001/`
- `/home/exouser/ljy/dlm/results/gate1_6_wave_jdtc_20261203/`
- `/home/exouser/ljy/dlm/results/gate1_5_tail_diag_20261202/`
- `/home/exouser/ljy/dlm/results/gate1_5b_jdtc_val_20261203/`
- `/home/exouser/ljy/dlm/results/gate1_bvsa_poc_20261128/`
- `/home/exouser/ljy/dlm/results/gate0_baseline_defect_20261123/`
- `/home/exouser/ljy/dlm/Global_Supervisor/LITERATURE_REVIEW.md`
- `/home/exouser/ljy/dlm/results/besa_design_review_20261201/review_opinion.md`


