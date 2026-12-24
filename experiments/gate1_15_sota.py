"""Gate 1.15 faithful re-implementations of the external block-dLLM sparse-attention baselines (D-049).

Every method is a model-agnostic *attention route* over one denoising layer call of a block-diffusion LLM:

* ``q`` ``[H, R, D]``: the live canvas rows of the active block (all query heads),
* ``k``, ``v`` ``[KV, L, D]``: the committed prefix ``[0, start)`` followed by the canvas ``[start, L)``,
* ``scale``: the model's softmax scale (``1/sqrt(D)`` for LLaDA2.2-mini / SDAR, ``1.0`` for DiffusionGemma).

Each method decides *which KV rows each query reads* (its read set, exactly as its paper / official code defines it)
and the output is computed by one exact consumer (``exact_attention``): FP32 softmax over exactly the read rows
(TF32 tensor-core products of the BF16-exact inputs, FP32 accumulation), so all baselines share identical numerics
and differ only in their read sets / reuse rules. This is an *algorithmic emulation*: the accuracy, ``N/C``, ``T`` and
physical read accounting are those of the method; its wall time is NOT a kernel-speed claim (each paper ships its own
kernel). The FlashBlock residual cache and the LoSA row reuse merge partial softmax states by exact log-sum-exp
(FlashBlock Eq. 9).

Paper-equation traceability (details and every deviation: ``stage1_sota_audit/attempt001/sota_fidelity_audit.md``):

* ``SparseD`` (arXiv 2509.24014, ICLR'26; github.com/INV-WZQ/SparseD ``SparseD_utils.create_attention_block_mask``,
  ``modeling_llada.py`` L739-771): post-softmax scores ``A = softmax(QK^T/sqrt(d))`` (Eq. 1), block avg-pool over
  ``(qb x kb)`` blocks (Eq. 6), keep ``max(1, int(n_kv * rho) + 1)`` blocks per query block over all key blocks, then the
  generation key blocks are cleared and re-selected with their own softmax / quota (isolated selection, Eq. 5). Block
  dLLM schedule: FlashBlock App. D (full attention at the first step of each block; mask reused within the block).
* ``FlashBlock`` (arXiv 2602.05305, ICML'26): Eq. 3-9 block-internal/external decomposition; external
  ``(A_out, log Z_out)`` cached and merged by Eq. 9; reuse iff the number of updated block tokens ``M < tau`` (tau = 2).
  ``FlashBlock + SparseD``: App. D (residual over the unselected keys cached at the first step of the block).
* ``MAGE`` (arXiv 2602.14209; github.com/SNU-ARC/MAGE): Eq. 5 / Algorithm 1: step 1 dense; per KV head the prefix-only
  softmax averaged over the ``G`` query heads and ``B`` block positions, top-``k`` prefix tokens, reused for steps 2..T.
* ``Step-dLLM`` (arXiv 2611.01320): Algorithm 1 / Eq. 3-5: dense anchor steps every ``Delta`` steps with max-pooled
  scaled logits ``M_pq^(h)``; per query block a global top-``K`` (``K = H * floor((1-rho) N_b)``) over heads x key
  blocks, ``k_{h,p} = max(c_h(p), k_min)`` with ``k_min = 1``, attention block ``b = 16``.
* ``BLASST`` (arXiv 2512.12087, MLSys'26): Algorithm 1: forward KV-block loop, running row max ``m^(j)`` including the
  current block, skip block ``j`` iff ``rowmax(S_ij) - m^(j) < ln(lambda)`` for every row of the tile (warp VOTE +
  block ATOMIC); QK^T is computed for every block, softmax / V load / PV are skipped. Calibration: Algorithm 2 /
  Eq. 3, ``lambda * L = alpha * exp(beta * s)``.
* ``RISA`` (arXiv 2611.22191), training-free mass-only admission: G = 8 block grace window, ``pi = log(1 + w)`` (Eq. 2)
  from executed attention, running-quantile HOT admission (8/32, clamp [2, 24], reservoir of min(n, 24) blocks),
  16-slot pages, seed step over full HOT + mandatory + top-q COLD pages, max-after-dot page scores summed over the
  block queries and mapped heads, protected first-4 / last-8 sealed HOT pages, ``k_b = round(rho |E_b|)`` clipped to
  the cap and >= 1, one shared softmax (Eq. 1).
* ``DUET`` (arXiv 2611.09239) prefix-KV sparsity (Sec. 3.2, Eq. 5-6): dense first step, layers ``l > l_Q`` select one
  block- and head-shared prefix subset (per-row top-``m`` candidates, ``r_j = max_{i,h} <q, k>``, fill / trim to
  ``min(B_P, P)``). The early query-sparsity component (Sec. 3.3) changes the native per-step update set and is not
  ported (native decoding is fixed in this study).
* ``LoSA`` (arXiv 2604.12056): Eq. 1 locality score on Q, top-5 active rows recompute prefix attention with per-query
  page (QUEST, 16-token) selection, stable rows reuse cached ``(o_p, L_p)``, suffix dense, online-softmax merge.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch

TILE = 64
NEG = float("-inf")
METHODS = ("allkept_exact", "sparse_d", "flashblock", "flashblock_sparsed", "mage", "step_dllm", "blasst",
           "risa", "duet", "losa")


# ---------------------------------------------------------------------------------------------- exact consumer
@contextmanager
def full_fp32():
    """Disable TF32 for products of non-BF16-valued FP32 operands (softmax probabilities), whatever the harness's
    global setting."""
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


@contextmanager
def tf32():
    """TF32 tensor-core matmuls for the exact consumer only (BF16 inputs are exactly representable in TF32, so
    ``QK^T`` keeps FP32 accuracy); the global flag is restored so the model's own FP32 math (e.g. the LLaDA FP32
    router) is untouched."""
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def kv_logits(q, k, scale, g):
    """Scaled logits ``[G, R, L]`` (FP32) of the query heads mapped to KV head ``g`` (callers enable TF32, which is
    exact here because both operands are BF16-valued; the probability-weighted ``p.V`` product never uses TF32)."""
    G = q.shape[0] // k.shape[0]
    return torch.matmul(q[g * G:(g + 1) * G].float(), k[g].float().transpose(0, 1)) * scale


def expand_rows(mask, R, qblock):
    """``[G, P, L]`` per-query-block masks -> ``[G, R, L]`` per-row masks."""
    if mask.shape[1] == R and qblock == 1:
        return mask
    rows = torch.arange(R, device=mask.device) // qblock
    return mask.index_select(1, rows)


def exact_attention(q, k, v, scale, keep=None, qblock=128, rows=None, colsum=None):
    """Exact softmax attention restricted to ``keep``.

    ``keep``: None (dense) or bool ``[H, P, L]`` (one read set per query head and ``qblock``-row query block;
    ``qblock = 1`` gives per-row read sets). ``rows``: optional LongTensor of the query rows to compute (others are
    returned as zeros / -inf). ``colsum``: optional ``(lo, hi)``; also returns, per KV head, the probability mass that
    the computed rows of its mapped heads put on keys ``[lo, hi)`` (``[KV, hi - lo]``).
    Returns ``(out [H, R, D] fp32, lse [H, R] fp32 natural log, colsum or None)``.
    """
    H, R, D = q.shape
    KV, L, _ = k.shape
    G = H // KV
    out = torch.zeros((H, R, v.shape[-1]), device=q.device, dtype=torch.float32)
    lse = torch.full((H, R), NEG, device=q.device, dtype=torch.float32)
    cs = [] if colsum is not None else None
    qq = q if rows is None else q.index_select(1, rows)
    Rq = qq.shape[1]
    if True:                                    # TF32 only for the BF16-exact logits; p.V is full FP32
        for g in range(KV):
            with tf32():
                s = kv_logits(qq, k, scale, g)                                        # [G, Rq, L]
            if keep is not None:
                kg = keep[g * G:(g + 1) * G]
                if rows is not None:
                    idx = rows // qblock if not (qblock == 1 and kg.shape[1] == R) else rows
                    m = kg.index_select(1, idx)
                else:
                    m = expand_rows(kg, R, qblock)
                s = s.masked_fill(~m, NEG)
            l_ = torch.logsumexp(s, -1)
            safe = torch.where(torch.isfinite(l_), l_, torch.zeros_like(l_))
            p = torch.exp(s - safe[..., None])
            with full_fp32():
                o = torch.matmul(p, v[g].float())
            if rows is None:
                out[g * G:(g + 1) * G] = o
                lse[g * G:(g + 1) * G] = l_
            else:
                out[g * G:(g + 1) * G, rows] = o
                lse[g * G:(g + 1) * G, rows] = l_
            if cs is not None:
                cs.append(p[..., colsum[0]:colsum[1]].sum((0, 1)))
            del s, p
    return out, lse, (torch.stack(cs) if cs is not None else None)


def merge_lse(o1, l1, o2, l2):
    """FlashBlock Eq. 8-9 / online-softmax merge of two disjoint partial attentions (natural-log normalizers)."""
    m = torch.maximum(l1, l2)
    safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    w1, w2 = torch.exp(l1 - safe), torch.exp(l2 - safe)
    den = w1 + w2
    out = (w1[..., None] * o1 + w2[..., None] * o2) / torch.where(den > 0, den, torch.ones_like(den))[..., None]
    return out, safe + torch.log(den)


def rows_from_blocks(block_mask, size, L):
    """``[..., nb]`` block mask -> ``[..., L]`` row mask (block ``j`` covers rows ``[j*size, (j+1)*size)``)."""
    return block_mask.repeat_interleave(size, dim=-1)[..., :L] if block_mask.shape[-1] * size >= L else torch.cat(
        [block_mask.repeat_interleave(size, dim=-1),
         torch.zeros(block_mask.shape[:-1] + (L - block_mask.shape[-1] * size,), dtype=torch.bool,
                     device=block_mask.device)], -1)


def stable_topk_mask(scores, k, dim=-1):
    """Boolean mask of the ``k`` largest entries along ``dim`` with deterministic tie-break (lower index first)."""
    order = torch.argsort(scores, dim=dim, descending=True, stable=True)
    ranks = torch.empty_like(order)
    ar = torch.arange(scores.shape[dim], device=scores.device).view(
        [-1 if i == (dim % scores.dim()) else 1 for i in range(scores.dim())]).expand_as(order)
    ranks.scatter_(dim, order, ar)
    if isinstance(k, torch.Tensor):
        return ranks < k.unsqueeze(dim)
    return ranks < k


# ---------------------------------------------------------------------------------------------- call context
@dataclass
class Ctx:
    layer: int
    call: int                    # 1-based denoising call within the canvas
    start: int                   # canvas start (prefix = [0, start))
    q: torch.Tensor              # [H, R, D]
    k: torch.Tensor              # [KV, L, D]
    v: torch.Tensor              # [KV, L, D]
    scale: float
    budget_tiles: int            # per-unit optional KV64 budget B (protocol budget point)
    changed: int                 # canvas tokens updated since the previous call (layer-0 keys), R on call 1
    gen_start: int               # first canvas start of the request (generation region begins here)
    prompt_len: int | None = None

    @property
    def L(self):
        return self.k.shape[1]

    @property
    def H(self):
        return self.q.shape[0]

    @property
    def R(self):
        return self.q.shape[1]

    @property
    def KV(self):
        return self.k.shape[0]

    @property
    def G(self):
        return self.H // self.KV


def canvas_rows(ctx, shape):
    m = torch.zeros(shape + (ctx.L,), dtype=torch.bool, device=ctx.q.device)
    m[..., ctx.start:] = True
    return m


def dense_result(ctx, kind="dense"):
    out, lse, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale)
    return out, lse, kind, None, None          # read masks None == every row read


class Method:
    """Base: ``call(ctx) -> (out fp32 [H,R,D], lse, kind, read_k, read_v)``; ``read_*`` are bool ``[H, P, L]``
    (``P`` query blocks of ``self.qblock`` rows) or ``[H, 1, L]`` or None (= all rows read)."""

    name = "base"
    qblock = 128
    dense_layers = ()

    def new_request(self, prompt_len=None):
        self.prompt_len = prompt_len

    def new_canvas(self, start, end):
        pass

    def describe(self):
        return {}

    def call(self, ctx):
        raise NotImplementedError


class AllKept(Method):
    """Dense exact control (same consumer as every SOTA): the consumer-numerics all-kept reference."""

    name = "allkept_exact"

    def call(self, ctx):
        return dense_result(ctx, "dense")


# ---------------------------------------------------------------------------------------------- SparseD
class SparseD(Method):
    """SparseD isolated block selection (official ``create_attention_block_mask`` + Eq. 5-6) under the FlashBlock
    App. D block-dLLM schedule (full attention at the first step of each block; selected mask reused after)."""

    name = "sparse_d"

    def __init__(self, rho, block=128):
        self.rho, self.block = float(rho), int(block)
        self.qblock = self.block
        self.masks = {}

    def describe(self):
        return dict(select_ratio=self.rho, block_size=self.block, keep_per_q="max(1, int(n_kv * rho) + 1)",
                    schedule="dense first call of each canvas (selection from its full attention), reuse after",
                    score="avgpool(|softmax(QK^T * scale)|) over (block x block), zero padded (official)",
                    isolated_selection="global top-k over all key blocks, generation blocks cleared and re-selected "
                                       "with their own softmax and int(n_gen * rho) + 1 quota (official)")

    def new_canvas(self, start, end):
        self.masks = {}

    def _pool_select(self, s, ctx, lo):
        """``s`` [G, R, L'] logits over keys ``[lo, L)``; returns block mask [G, P, nb] (blocks of the L' keys)."""
        G, R, Lp = s.shape
        b = self.block
        A = torch.softmax(s, -1)                                                  # post-softmax scores (Eq. 1)
        P, nb = -(-R // b), -(-Lp // b)
        A = torch.nn.functional.pad(A, (0, nb * b - Lp, 0, P * b - R))
        imp = A.view(G, P, b, nb, b).abs().mean(dim=(2, 4))                       # avgpool (Eq. 6)
        keep_n = max(1, int(nb * self.rho) + 1)
        return stable_topk_mask(imp, min(keep_n, nb))

    def select(self, ctx):
        H, R, L, b = ctx.H, ctx.R, ctx.L, self.block
        boundary = ctx.prompt_len if ctx.prompt_len is not None else ctx.gen_start
        gb = -(-boundary // b)              # official ``self.last``: first key block at or after the prompt end
        P = -(-R // b)
        mask = torch.zeros((H, P, L), dtype=torch.bool, device=ctx.q.device)
        with tf32():
            for g in range(ctx.KV):
                s = kv_logits(ctx.q, ctx.k, ctx.scale, g)
                first = self._pool_select(s, ctx, 0)                              # [G, P, nb]
                first[..., gb:] = False
                rows = rows_from_blocks(first, b, L)
                if gb * b < L:
                    second = self._pool_select(s[..., gb * b:], ctx, gb * b)      # separate softmax over gen keys
                    rows[..., gb * b:] |= rows_from_blocks(second, b, L - gb * b)
                mask[g * ctx.G:(g + 1) * ctx.G] = rows
                del s
        mask[..., ctx.start:] = True                                              # protocol: canvas always read
        return mask

    def call(self, ctx):
        if ctx.call == 1:
            self.masks[ctx.layer] = self.select(ctx)
            return dense_result(ctx, "dense_select")
        mask = self.masks[ctx.layer]
        out, lse, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=mask, qblock=self.qblock)
        return out, lse, "sparse", mask, mask


class FlashBlockSparseD(SparseD):
    """FlashBlock + SparseD (App. D): at the first step the residual over the unselected keys J_out is cached as
    ``(A_out, log Z_out)`` (Eq. 6); later steps recompute sparse attention over J_in and merge by Eq. 9."""

    name = "flashblock_sparsed"

    def new_canvas(self, start, end):
        self.masks, self.cache = {}, {}

    def describe(self):
        return dict(super().describe(), residual="J_out = complement of the SparseD mask; (A_out, logZ_out) cached at "
                    "the first call of each canvas (full attention pass) and merged by FlashBlock Eq. 9 on later calls")

    def call(self, ctx):
        if ctx.call == 1:
            mask = self.masks[ctx.layer] = self.select(ctx)
            o_out, l_out, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=~mask, qblock=self.qblock)
            self.cache[ctx.layer] = (o_out, l_out)
            return dense_result(ctx, "dense_select")
        mask = self.masks[ctx.layer]
        o_in, l_in, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=mask, qblock=self.qblock)
        out, lse = merge_lse(o_in, l_in, *self.cache[ctx.layer])
        return out, lse, "sparse_merge", mask, mask


# ---------------------------------------------------------------------------------------------- FlashBlock
class FlashBlock(Method):
    """Pure FlashBlock (Sec. 4.2-4.3): block-internal = canvas keys ``[start, L)`` always recomputed; block-external
    (prefix) ``(A_out, log Z_out)`` cached and reused while the number of updated canvas tokens ``M < tau``."""

    name = "flashblock"

    def __init__(self, tau=2):
        self.tau = int(tau)
        self.cache = {}

    def describe(self):
        return dict(tau=self.tau, internal="canvas keys [start, L)", external="prefix keys [0, start)",
                    reuse_rule="reuse cached external iff M < tau, M = canvas tokens updated since the previous call",
                    reuse_aware_distillation="not applicable (training)")

    def new_canvas(self, start, end):
        self.cache = {}

    def call(self, ctx):
        H, L = ctx.H, ctx.L
        internal = canvas_rows(ctx, (H, 1))
        o_in, l_in, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=internal)
        reuse = ctx.call > 1 and ctx.layer in self.cache and ctx.changed < self.tau
        if reuse:
            o_out, l_out = self.cache[ctx.layer]
            out, lse = merge_lse(o_in, l_in, o_out, l_out)
            return out, lse, "reuse", internal, internal
        o_out, l_out, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=~internal)
        self.cache[ctx.layer] = (o_out, l_out)
        out, lse = merge_lse(o_in, l_in, o_out, l_out)
        return out, lse, "dense_first" if ctx.call == 1 else "recompute", None, None


# ---------------------------------------------------------------------------------------------- MAGE
class Mage(Method):
    """MAGE Algorithm 1: step 1 dense; per KV head the prefix-only softmax summed over the G mapped heads and the B
    block rows (Eq. 5), token-level top-k, shared by the mapped heads, reused for steps 2..T."""

    name = "mage"

    def __init__(self, k_tokens=None):
        self.k_tokens = k_tokens                  # None: budget_tiles * 64 (protocol budget point)
        self.masks = {}

    def describe(self):
        return dict(k="budget_tiles * 64 tokens per KV head" if self.k_tokens is None else self.k_tokens,
                    selection="prefix-only softmax averaged over G heads x B rows (Eq. 5), token top-k per KV head",
                    schedule="first call dense (all-[MASK] step), reuse for calls 2..", dense_layers="none")

    def new_canvas(self, start, end):
        self.masks = {}

    def select(self, ctx):
        k = self.k_tokens or ctx.budget_tiles * TILE
        start = ctx.start
        mask = torch.zeros((ctx.KV, ctx.L), dtype=torch.bool, device=ctx.q.device)
        mask[:, start:] = True
        if start == 0:
            return mask
        with tf32():
            for g in range(ctx.KV):
                s = kv_logits(ctx.q, ctx.k[:, :start], ctx.scale, g)
                imp = torch.softmax(s, -1).sum((0, 1))                              # [start]
                mask[g, :start] = stable_topk_mask(imp, min(k, start))
                del s
        return mask

    def call(self, ctx):
        if ctx.call == 1:
            m = self.select(ctx)
            self.masks[ctx.layer] = m.repeat_interleave(ctx.G, 0)[:, None, :]
            return dense_result(ctx, "dense_select")
        mask = self.masks[ctx.layer]
        out, lse, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=mask, qblock=ctx.R)
        return out, lse, "sparse", mask, mask


# ---------------------------------------------------------------------------------------------- Step-dLLM
class StepDLLM(Method):
    """Step-dLLM Algorithm 1: dense anchors at calls 1, 1 + Delta, ...; max-pooled scaled logits (Eq. 3); per query
    block global top-K over heads x key blocks (Eq. 4) with ``k_min = 1``; per-head top-k_h masks (Eq. 5)."""

    name = "step_dllm"

    def __init__(self, rho, delta, block=16, k_min=1):
        self.rho, self.delta, self.block, self.k_min = float(rho), int(delta), int(block), int(k_min)
        self.qblock = self.block
        self.masks = {}

    def describe(self):
        return dict(sparsity=self.rho, anchor_interval=self.delta, attention_block=self.block, k_min=self.k_min,
                    anchor="dense attention + block max-pooled scaled logits (Eq. 3)",
                    budget="K = H * floor((1 - rho) * N_b) per query block over the prefix key blocks; "
                           "k_{h,p} = max(c_h(p), k_min)")

    def new_canvas(self, start, end):
        self.masks = {}

    def anchor(self, ctx):
        H, R, L, b = ctx.H, ctx.R, ctx.L, self.block
        nkb = -(-ctx.start // b)                       # prefix key blocks; a partial last block is scored on its rows
        P = -(-R // b)
        mask = torch.zeros((H, P, L), dtype=torch.bool, device=ctx.q.device)
        mask[..., ctx.start:] = True
        if nkb == 0:
            return mask
        sal = torch.empty((H, P, nkb), device=ctx.q.device, dtype=torch.float32)
        with tf32():
            for g in range(ctx.KV):
                s = kv_logits(ctx.q, ctx.k[:, :ctx.start], ctx.scale, g)          # [G, R, start]
                s = torch.nn.functional.pad(s, (0, nkb * b - ctx.start, 0, P * b - R), value=NEG)
                sal[g * ctx.G:(g + 1) * ctx.G] = s.view(ctx.G, P, b, nkb, b).amax(dim=(2, 4))
                del s
        K = H * math.floor((1 - self.rho) * nkb)
        for p in range(P):
            flat = sal[:, p, :].reshape(-1)
            win = torch.zeros(H, dtype=torch.long, device=flat.device)
            if K > 0:
                order = torch.argsort(flat, descending=True, stable=True)[:K]
                win = torch.bincount(order // nkb, minlength=H)
            kh = torch.clamp(torch.maximum(win, torch.full_like(win, self.k_min)), max=nkb)
            sel = stable_topk_mask(sal[:, p, :], kh)                                # [H, nkb]
            mask[:, p, :ctx.start] = sel.repeat_interleave(b, -1)[:, :ctx.start]
        return mask

    def call(self, ctx):
        if (ctx.call - 1) % self.delta == 0 or ctx.layer not in self.masks:
            self.masks[ctx.layer] = self.anchor(ctx)
            return dense_result(ctx, "dense_anchor")
        mask = self.masks[ctx.layer]
        out, lse, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=mask, qblock=self.qblock)
        return out, lse, "sparse", mask, mask


# ---------------------------------------------------------------------------------------------- BLASST
def blasst_block_max(ctx):
    """Row-wise local maxima ``rowmax(S_ij)`` per KV tile: ``[H, R, J]`` (FP32, -inf padded)."""
    H, R, L = ctx.H, ctx.R, ctx.L
    J = -(-L // TILE)
    bm = torch.empty((H, R, J), device=ctx.q.device, dtype=torch.float32)
    with tf32():
        for g in range(ctx.KV):
            s = kv_logits(ctx.q, ctx.k, ctx.scale, g)
            s = torch.nn.functional.pad(s, (0, J * TILE - L), value=NEG)
            bm[g * ctx.G:(g + 1) * ctx.G] = s.view(ctx.G, R, J, TILE).amax(-1)
            del s
    return bm


def log_lambda(c, L):
    """``ln(lambda)`` with ``lambda = c / L`` clamped to <= 1 (lambda > 1 would skip the tile holding the running
    max, i.e. every tile; Algorithm 1 thresholds are < 1 by construction)."""
    return min(0., math.log(c / L))


def blasst_skip(bm, log_lambda, unit_rows=128, order="forward"):
    """Algorithm 1 lines 7-10 over KV tiles in kernel order; returns skipped-tile mask ``[H, P, J]``.

    ``m^(j) = max(m^(j-1), rowmax(S_ij))`` (running max includes the current block); a tile is skipped for a unit
    (query head x ``unit_rows`` rows: one softmax warpgroup tile) iff every row satisfies
    ``rowmax(S_ij) - m^(j) < ln(lambda)`` (warp VOTE + block-level ATOMIC)."""
    H, R, J = bm.shape
    x = bm if order == "forward" else bm.flip(-1)
    run = torch.cummax(x, -1).values
    cond = (x - run) < log_lambda                                                  # [H, R, J]
    if order != "forward":
        cond = cond.flip(-1)
    P = -(-R // unit_rows)
    cond = torch.nn.functional.pad(cond, (0, 0, 0, P * unit_rows - R), value=True)
    return cond.view(H, P, unit_rows, J).all(2)


class Blasst(Method):
    """Vanilla BLASST: per call and layer, dynamic softmax-threshold block skipping with ``lambda = c / L``,
    ``c = alpha * exp(beta * S)`` from the Algorithm-2 calibration (``calibrate=True`` records sparsity per c on a
    dense trajectory and returns dense outputs)."""

    name = "blasst"

    def __init__(self, c=None, *, calibrate=False, grid=None, order="forward", unit_rows=128):
        self.c, self.calibrate, self.order, self.unit_rows = c, calibrate, order, unit_rows
        self.grid = list(grid) if grid is not None else [10 ** (x / 8) for x in range(-24, 33)]   # c = lambda * L
        self.cal_skipped = torch.zeros(len(self.grid), dtype=torch.float64)
        self.cal_total = 0.

    def describe(self):
        return dict(scale_c=self.c, lambda_rule="lambda = c / L (Eq. 3); c = alpha * exp(beta * S_target)",
                    kv_order=self.order, decision_unit=f"query head x {self.unit_rows} rows (all rows vote)",
                    skipped="softmax, V load and PV for skipped tiles; QK^T computed for every tile",
                    calibrate=self.calibrate)

    def call(self, ctx):
        bm = blasst_block_max(ctx)
        J = bm.shape[-1]
        if self.calibrate:
            for i, c in enumerate(self.grid):
                sk = blasst_skip(bm, log_lambda(c, ctx.L), self.unit_rows, self.order)
                self.cal_skipped[i] += float(sk.sum())
            self.cal_total += bm.shape[0] * (-(-ctx.R // self.unit_rows)) * J
            return dense_result(ctx, "dense_calibration")
        skip = blasst_skip(bm, log_lambda(self.c, ctx.L), self.unit_rows, self.order)    # [H, P, J]
        keep = rows_from_blocks(~skip, TILE, ctx.L)                                       # [H, P, L]
        out, lse, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=keep, qblock=self.unit_rows)
        return out, lse, "dynamic", None, keep


def blasst_fit(points, s_min=0.05, s_max=0.995):
    """Algorithm 2 line 12: least-squares fit of ``log(lambda * L) = log(alpha) + beta * s`` over the calibration
    points ``(c, s)`` with ``s_min <= s <= s_max``; returns ``(alpha, beta, n_points)``."""
    pts = [(math.log(c), s) for c, s in points if s_min <= s <= s_max and c > 0]
    if len(pts) < 2:
        raise ValueError("BLASST calibration has fewer than two points inside the sparsity bounds")
    n = len(pts)
    ms = sum(s for _, s in pts) / n
    mc = sum(c for c, _ in pts) / n
    var = sum((s - ms) ** 2 for _, s in pts)
    beta = sum((s - ms) * (c - mc) for c, s in pts) / var
    alpha = math.exp(mc - beta * ms)
    return alpha, beta, n


# ---------------------------------------------------------------------------------------------- RISA
class _RisaLayer:
    """Per-layer RISA storage state (per KV head: HOT / COLD token lists, grace observations, score reservoir)."""

    def __init__(self, KV, device):
        self.hot = [torch.empty(0, dtype=torch.long, device=device) for _ in range(KV)]
        self.cold = [torch.empty(0, dtype=torch.long, device=device) for _ in range(KV)]
        self.new_hot = [torch.empty(0, dtype=torch.long, device=device) for _ in range(KV)]
        self.reservoir = [[] for _ in range(KV)]          # list of per-block score tensors (most recent last)
        self.w = {}                                        # block index -> [KV, block_len] accumulated mass
        self.plan = None                                   # [KV, L] read rows for calls >= 2 of this block
        self.seen_blocks = 0


class Risa(Method):
    """RISA (training-free mass-only admission; Sec. 4 + App. B), per layer and KV head."""

    name = "risa"

    def __init__(self, rho, block, *, grace=8, page=16, cap_pages=512, cold_pages=128, protect=(4, 8),
                 admit=8 / 32, admit_min=2 / 32, admit_max=24 / 32, reservoir_blocks=24, dense_below=512):
        self.rho, self.block, self.grace, self.page = float(rho), int(block), int(grace), int(page)
        self.cap_pages, self.cold_pages, self.protect = cap_pages, cold_pages, protect
        self.admit, self.admit_min, self.admit_max = admit, admit_min, admit_max
        self.reservoir_blocks, self.dense_below = reservoir_blocks, dense_below
        self.layers = {}
        self.blocks = []                                   # committed generated block starts, oldest first
        self.prompt_end = None

    def describe(self):
        return dict(rho=self.rho, grace_blocks=self.grace, page_slots=self.page, hot_cap_pages=self.cap_pages,
                    cold_quota_pages=self.cold_pages, protected_hot_pages=list(self.protect),
                    admission="pi = log(1 + w) (Eq. 2); top 8/32 without history, else above the (1 - 8/32) quantile "
                              "of the previous min(n, 24) blocks' scores, clamped to [2, 24] per 32 tokens",
                    page_score="sum over block rows and mapped heads of max(q.kmin, q.kmax) (max-after-dot)",
                    dense_below_prefix=self.dense_below, learned_admission="not used (training-free variant)",
                    block_tokens=self.block)

    def new_request(self, prompt_len=None):
        self.layers, self.blocks, self.prompt_end, self.prompt_len = {}, [], None, prompt_len

    def new_canvas(self, start, end):
        if self.prompt_end is None:
            self.prompt_end = start                        # prompt KV (all prefilled rows) starts in HOT
        elif not self.blocks or self.blocks[-1] != start - self.block:
            self.blocks.append(start - self.block)         # the previous canvas is now committed
        self.canvas = (start, end)
        for st in self.layers.values():
            st.plan = None

    # ---- storage helpers
    def _state(self, ctx):
        st = self.layers.get(ctx.layer)
        if st is None:
            st = self.layers[ctx.layer] = _RisaLayer(ctx.KV, ctx.q.device)
            prompt = torch.arange(self.prompt_end, device=ctx.q.device)
            st.hot = [prompt.clone() for _ in range(ctx.KV)]
        return st

    def _grace_blocks(self):
        return self.blocks[-self.grace:]

    def _pages(self, idx):
        """Sealed 16-slot pages of an ordered token list -> (``[n_pages, page]`` positions, partial-tail rows)."""
        n = idx.numel() // self.page
        return idx[:n * self.page].view(n, self.page), idx[n * self.page:]

    def _page_scores(self, ctx, g, pages):
        """Max-after-dot page scores ``u = sum_{rows, mapped heads} max(q.kmin, q.kmax)`` (``[n_pages]``)."""
        if pages.numel() == 0:
            return torch.empty(0, device=ctx.q.device)
        kp = ctx.k[g].float()[pages]                                               # [n, page, D]
        kmin, kmax = kp.amin(1), kp.amax(1)
        qg = ctx.q[g * ctx.G:(g + 1) * ctx.G].float().reshape(-1, ctx.q.shape[-1])   # [G*R, D]
        with tf32():
            return torch.maximum(qg @ kmin.T, qg @ kmax.T).sum(0)

    def _admit(self, st, ctx, block_start):
        """Admission of the source block leaving the grace window (App. B allocator)."""
        n = self.block
        w = st.w.pop(block_start, None)
        rows = torch.arange(block_start, block_start + n, device=ctx.q.device)
        for g in range(ctx.KV):
            pi = torch.log1p(w[g]) if w is not None else torch.zeros(n, device=ctx.q.device)
            hist = st.reservoir[g][-self.reservoir_blocks:]
            lo, hi = max(1, round(self.admit_min * n)), round(self.admit_max * n)
            if not hist:
                count = round(self.admit * n)
            else:
                thr = torch.quantile(torch.cat(hist), 1 - self.admit)
                count = int((pi > thr).sum())
                count = min(max(count, lo), hi)
            sel = stable_topk_mask(pi, count)
            if self.prompt_len is not None and block_start < self.prompt_len:       # last partial prompt block
                sel |= rows < self.prompt_len
            st.hot[g] = torch.cat([st.hot[g], rows[sel]])
            st.new_hot[g] = torch.cat([st.new_hot[g], rows[sel]])
            st.cold[g] = torch.cat([st.cold[g], rows[~sel]])
            st.reservoir[g].append(pi)
            st.reservoir[g] = st.reservoir[g][-self.reservoir_blocks:]

    def _support(self, ctx, st, *, seed):
        """Read rows ``[KV, L]``: seed = full HOT + mandatory + top-q COLD; plan = Eq. 1."""
        KV, L, start = ctx.KV, ctx.L, ctx.start
        cap = self.cap_pages if self.cap_pages is not None else 4 * max(1, ctx.budget_tiles)
        quota = self.cold_pages if self.cold_pages is not None else max(1, cap // 4)
        mask = torch.zeros((KV, L), dtype=torch.bool, device=ctx.q.device)
        mask[:, start:] = True                                                      # current block
        for b in self._window(seed):
            mask[:, b:b + self.block] = True
        for g in range(KV):
            hot_pages, hot_tail = self._pages(st.hot[g])
            cold_pages, cold_tail = self._pages(st.cold[g])
            mask[g, hot_tail] = True                                                # partial-page rows
            mask[g, cold_tail] = True
            if st.new_hot[g].numel():
                mask[g, st.new_hot[g]] = True                                       # newly admitted HOT rows
            if cold_pages.shape[0]:
                u = self._page_scores(ctx, g, cold_pages)
                mask[g, cold_pages[stable_topk_mask(u, min(quota, u.numel()))].reshape(-1)] = True
            n = hot_pages.shape[0]
            if seed:
                mask[g, hot_pages.reshape(-1)] = True                               # seed reads full HOT
                continue
            first, last = self.protect
            prot = torch.zeros(n, dtype=torch.bool, device=ctx.q.device)
            prot[:min(first, n)] = True
            prot[max(0, n - last):] = True
            mask[g, hot_pages[prot].reshape(-1)] = True
            elig = (~prot).nonzero().flatten()
            if elig.numel():
                kb = min(max(1, round(self.rho * elig.numel())), cap, elig.numel())
                u = self._page_scores(ctx, g, hot_pages[elig])
                mask[g, hot_pages[elig[stable_topk_mask(u, kb)]].reshape(-1)] = True
        return mask

    def _window(self, seed):
        """Grace blocks read in full: the seed reads (and observes) all G; after admission of the outgoing G-th block,
        later steps read the G - 1 more recent blocks (Sec. 4: 'the seed observes the outgoing eighth block before
        admission. Later steps read the seven more recent blocks')."""
        grace = self._grace_blocks()
        return grace if seed or len(grace) < self.grace else grace[1:]

    def _observe(self, st, ctx, colsum, lo, seed):
        """Accumulate the executed attention mass received by grace-window tokens (Eq. 2, ``w_i``)."""
        for b in self._window(seed):
            if b - lo < 0 or b + self.block > ctx.start:
                continue
            seg = colsum[:, b - lo:b - lo + self.block]
            st.w[b] = st.w.get(b, torch.zeros_like(seg)) + seg

    def call(self, ctx):
        st = self._state(ctx)
        grace = self._grace_blocks()
        lo = grace[0] if grace else ctx.start
        if ctx.start < self.dense_below:
            out, lse, cs = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, colsum=(lo, ctx.start))
            self._observe(st, ctx, cs, lo, seed=ctx.call == 1)
            if ctx.call == 1:
                self._age(st, ctx)
            return out, lse, "dense_short_prefix", None, None
        if ctx.call == 1:
            for g in range(ctx.KV):
                st.new_hot[g] = st.new_hot[g][:0]
            mask = self._support(ctx, st, seed=True)
            keep = mask.repeat_interleave(ctx.G, 0)[:, None, :]
            out, lse, cs = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=keep, qblock=ctx.R,
                                           colsum=(lo, ctx.start))
            self._observe(st, ctx, cs, lo, seed=True)
            self._age(st, ctx)
            st.plan = self._support(ctx, st, seed=False).repeat_interleave(ctx.G, 0)[:, None, :]
            return out, lse, "seed", keep, keep
        keep = st.plan
        out, lse, cs = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=keep, qblock=ctx.R,
                                       colsum=(lo, ctx.start))
        self._observe(st, ctx, cs, lo, seed=False)
        return out, lse, "plan", keep, keep

    def _age(self, st, ctx):
        """After the seed's observations: admit the outgoing G-th block (and any older unadmitted block)."""
        old = self.blocks[:len(self.blocks) - self.grace + 1] if len(self.blocks) >= self.grace else []
        for b in old[st.seen_blocks:]:
            self._admit(st, ctx, b)
        st.seen_blocks = len(old)


# ---------------------------------------------------------------------------------------------- DUET
class Duet(Method):
    """DUET prefix-KV sparsity (Sec. 3.2): dense first step; for layers ``l > l_Q`` one prefix subset shared across
    the block and all query heads (Eq. 5-6), reused within the block. Early query sparsity (Sec. 3.3) not ported."""

    name = "duet"

    def __init__(self, l_q, budget_tokens=None):
        self.l_q, self.budget_tokens = int(l_q), budget_tokens
        self.masks = {}

    def describe(self):
        return dict(l_Q=self.l_q, B_P="budget_tiles * 64 tokens" if self.budget_tokens is None else self.budget_tokens,
                    score="r_j = max_{i,h} <q_{h,i}, k_{g(h),j}> (unscaled, Eq. 6)",
                    candidates="per query-head row top-m, m = max(1, ceil(B_P / (B * H_q))); fill / trim to "
                               "min(B_P, P) by r_j",
                    query_sparsity="not ported: changes the native per-step update set (native decoding fixed)")

    def new_canvas(self, start, end):
        self.masks = {}

    def select(self, ctx):
        P_ = ctx.start
        BP = self.budget_tokens or ctx.budget_tiles * TILE
        mask = torch.zeros(ctx.L, dtype=torch.bool, device=ctx.q.device)
        mask[ctx.start:] = True
        if P_ == 0:
            return mask
        target = min(BP, P_)
        m = max(1, math.ceil(BP / (ctx.R * ctx.H)))
        r = torch.full((P_,), NEG, device=ctx.q.device)
        cand = torch.zeros(P_, dtype=torch.bool, device=ctx.q.device)
        with tf32():
            for g in range(ctx.KV):
                a = kv_logits(ctx.q, ctx.k[:, :P_], 1.0, g).reshape(-1, P_)             # unscaled dot products
                r = torch.maximum(r, a.amax(0))
                cand[torch.topk(a, min(m, P_), dim=-1).indices.reshape(-1)] = True
                del a
        if int(cand.sum()) < target:
            extra = stable_topk_mask(torch.where(cand, torch.full_like(r, NEG), r), target - int(cand.sum()))
            cand |= extra
        elif int(cand.sum()) > target:
            cand = stable_topk_mask(torch.where(cand, r, torch.full_like(r, NEG)), target)
        mask[:P_] = cand
        return mask

    def call(self, ctx):
        if ctx.layer <= self.l_q:
            return dense_result(ctx, "dense_layer")
        if ctx.call == 1:
            self.masks[ctx.layer] = self.select(ctx)[None, None, :].expand(ctx.H, 1, ctx.L)
            return dense_result(ctx, "dense_select")
        mask = self.masks[ctx.layer]
        out, lse, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=mask, qblock=ctx.R)
        return out, lse, "sparse", mask, mask


# ---------------------------------------------------------------------------------------------- LoSA
class Losa(Method):
    """LoSA (Sec. 4): locality score on Q (Eq. 1), top-``n_active`` rows recompute prefix attention with per-query
    QUEST page selection; stable rows reuse cached prefix ``(o_p, L_p)``; suffix (canvas) dense; online-softmax merge."""

    name = "losa"

    def __init__(self, n_active=5, page=16, budget_tokens=None):
        self.n_active, self.page, self.budget_tokens = int(n_active), int(page), budget_tokens
        self.cache = {}
        self.qblock = 1

    def describe(self):
        return dict(active_queries=self.n_active, locality="per-row MSE of Q between consecutive steps (Eq. 1)",
                    prefix_sparse="QUEST per query and head: page score sum_d max(q_d kmin_d, q_d kmax_d), "
                                  "top budget/16 pages",
                    page_slots=self.page, budget="budget_tiles * 64 tokens per query" if self.budget_tokens is None
                    else self.budget_tokens, first_call="dense prefix attention initializes the (o_p, L_p) cache")

    def new_canvas(self, start, end):
        self.cache = {}

    def _quest_mask(self, ctx, rows):
        """Per (head, active row) prefix page selection -> bool ``[H, n_rows, L]``."""
        start, pg = ctx.start, self.page
        npg = -(-start // pg)
        mask = torch.zeros((ctx.H, rows.numel(), ctx.L), dtype=torch.bool, device=ctx.q.device)
        if npg == 0:
            return mask
        kpages = (self.budget_tokens or ctx.budget_tiles * TILE) // pg
        kpages = max(1, min(npg, kpages))
        with tf32():
            for g in range(ctx.KV):
                kp = torch.nn.functional.pad(ctx.k[g, :start].float(), (0, 0, 0, npg * pg - start))
                valid = torch.zeros(npg * pg, dtype=torch.bool, device=ctx.q.device)
                valid[:start] = True
                kp = kp.view(npg, pg, -1)
                vv = valid.view(npg, pg, 1)
                kmin = torch.where(vv, kp, torch.full_like(kp, float("inf"))).amin(1)
                kmax = torch.where(vv, kp, torch.full_like(kp, NEG)).amax(1)
                qg = ctx.q[g * ctx.G:(g + 1) * ctx.G, rows].float()                   # [G, n, D]
                # sum_d max(q_d kmin_d, q_d kmax_d) == q+ . kmax + q- . kmin (exact, kmin <= kmax)
                sc = qg.clamp(min=0) @ kmax.T + qg.clamp(max=0) @ kmin.T              # [G, n, npg]
                sel = stable_topk_mask(sc, kpages)
                mask[g * ctx.G:(g + 1) * ctx.G, :, :npg * pg] = sel.repeat_interleave(pg, -1)[..., :npg * pg]
        mask[..., start:] = False
        return mask

    def call(self, ctx):
        H, R, L, start = ctx.H, ctx.R, ctx.L, ctx.start
        suffix = canvas_rows(ctx, (H, 1))
        o_b, l_b, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=suffix)
        prev = self.cache.get(ctx.layer)
        if prev is None or ctx.call == 1:
            o_p, l_p, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=~suffix)   # dense prefix
            self.cache[ctx.layer] = dict(q=ctx.q.float().clone(), o=o_p, l=l_p)
            out, lse = merge_lse(o_p, l_p, o_b, l_b)
            return out, lse, "dense_first", None, None
        delta = ((ctx.q.float() - prev["q"]) ** 2).mean(-1).mean(0)                      # Eq. 1 on Q, [R]
        active = torch.sort(torch.argsort(delta, descending=True, stable=True)[:min(self.n_active, R)]).values
        o_p, l_p = prev["o"].clone(), prev["l"].clone()
        full = suffix.expand(H, R, L).clone()
        if start:
            full[:, active] = self._quest_mask(ctx, active)
            oa, la, _ = exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=full, qblock=1, rows=active)
            o_p[:, active], l_p[:, active] = oa[:, active], la[:, active]
        self.cache[ctx.layer] = dict(q=ctx.q.float().clone(), o=o_p, l=l_p)              # Eq. 1: previous step
        out, lse = merge_lse(o_p, l_p, o_b, l_b)
        full[:, active, start:] = True
        return out, lse, "locality", full, full


# ---------------------------------------------------------------------------------------------- route + accounting
class Stats:
    """Physical read accounting per request (device accumulators; one sync in ``summary``).

    Units are (query head x 128-row query block), the FA4 CTA granularity shared with ``geo`` / ``em``: a unit reads a
    KV row iff any of its query rows reads it (method sub-units are OR-ed). Dense / anchor / seed / calibration calls
    read every row (0 % skip). A KV64 tile is physically skipped only if the unit reads neither its K nor its V rows
    (headline ``skip_tiles``); BLASST computes QK^T for every tile, so its headline tile skip is 0 and its softmax /
    V-load / PV skip is reported separately (``skip_pv_tiles``)."""

    KEYS = ("read_k", "read_v", "read_opt_v", "tiles", "opt_tiles", "pv_tiles", "opt_pv_tiles")

    def __init__(self, device):
        self.device = device
        self.reset()

    def reset(self):
        self.acc = {k: torch.zeros((), dtype=torch.float64, device=self.device) for k in self.KEYS}
        self.elig = dict(rows=0., opt_rows=0., tiles=0., opt_tiles=0.)
        self.layer_calls = self.dense_layer_calls = 0
        self.events = {}

    def add(self, kind, H, PU, L, start, read_k=None, read_v=None):
        """``read_k`` / ``read_v``: bool ``[H, PU, L]`` unit read masks or None (= every row read)."""
        J, m0, units = -(-L // TILE), start // TILE, H * PU
        self.layer_calls += 1
        self.events[kind] = self.events.get(kind, 0) + 1
        for k, x in (("rows", L), ("opt_rows", start), ("tiles", J), ("opt_tiles", m0)):
            self.elig[k] += units * x
        a = self.acc
        if read_v is None and read_k is None:
            self.dense_layer_calls += 1
            for k, x in (("read_k", L), ("read_v", L), ("read_opt_v", start), ("tiles", J), ("opt_tiles", m0),
                         ("pv_tiles", J), ("opt_pv_tiles", m0)):
                a[k] += units * x
            return
        a["read_v"] += read_v.sum(dtype=torch.float64)
        a["read_opt_v"] += read_v[..., :start].sum(dtype=torch.float64)
        a["read_k"] += units * L if read_k is None else read_k.sum(dtype=torch.float64)
        pv = touched_tiles(read_v, L)
        a["pv_tiles"] += pv.sum(dtype=torch.float64)
        a["opt_pv_tiles"] += pv[:, :m0].sum(dtype=torch.float64)
        if read_k is None:
            a["tiles"] += units * J
            a["opt_tiles"] += units * m0
        else:
            t = touched_tiles(read_k | read_v, L)
            a["tiles"] += t.sum(dtype=torch.float64)
            a["opt_tiles"] += t[:, :m0].sum(dtype=torch.float64)

    def summary(self):
        a = {k: float(v) for k, v in self.acc.items()}
        e = self.elig
        frac = lambda x, y: 1 - x / y if y else 0.
        return dict(events=dict(self.events), layer_calls=self.layer_calls, dense_layer_calls=self.dense_layer_calls,
                    dense_layer_call_fraction=self.dense_layer_calls / max(1, self.layer_calls),
                    eligible_rows=e["rows"], eligible_optional_rows=e["opt_rows"], eligible_tiles=e["tiles"],
                    eligible_optional_tiles=e["opt_tiles"], read_k_rows=a["read_k"], read_v_rows=a["read_v"],
                    read_optional_v_rows=a["read_opt_v"], touched_tiles=a["tiles"],
                    touched_optional_tiles=a["opt_tiles"], pv_tiles=a["pv_tiles"],
                    skip_tiles=frac(a["tiles"], e["tiles"]), optional_skip_tiles=frac(a["opt_tiles"], e["opt_tiles"]),
                    skip_pv_tiles=frac(a["pv_tiles"], e["tiles"]),
                    optional_skip_pv_tiles=frac(a["opt_pv_tiles"], e["opt_tiles"]),
                    skip_v_rows=frac(a["read_v"], e["rows"]), skip_k_rows=frac(a["read_k"], e["rows"]),
                    optional_skip_v_rows=frac(a["read_opt_v"], e["opt_rows"]))


def to_units(read, R, qblock, unit_rows=128):
    """``[H, P, L]`` method read masks (query blocks of ``qblock`` rows, ``P == 1`` = shared) -> ``[H, PU, L]``."""
    H, P, L = read.shape
    PU = -(-R // unit_rows)
    if P == PU and (qblock == unit_rows or P == 1):
        return read
    if P == 1:
        return read.expand(H, PU, L)
    rows = torch.arange(P, device=read.device) * qblock // unit_rows                # sub-block -> unit
    out = torch.zeros((H, PU, L), dtype=torch.bool, device=read.device)
    for u in range(PU):
        out[:, u] = read[:, rows == u].any(1)
    return out


def touched_tiles(read_units, L):
    H, PU, _ = read_units.shape
    J = -(-L // TILE)
    x = torch.nn.functional.pad(read_units, (0, J * TILE - L))
    return x.view(H * PU, J, TILE).any(-1)


class SotaRoute:
    """Model-agnostic denoising-attention route for one SOTA method.

    ``budget_fn(tiles, mandatory_tiles) -> B`` is the panel's optional-tile budget rule (identical to the in-house
    arms). Call protocol: ``new_request()``, ``new_canvas(start, end)``, ``begin_call(call)``, then
    ``__call__(layer, q [H,R,D], k [KV,L,D], v)`` per layer -> ``[H, R, D]`` in ``q.dtype``. ``observe_layer0`` (called
    automatically for layer 0, or by the runtime) counts the canvas tokens changed since the previous call."""

    def __init__(self, method, *, budget_fn, scale, layer0=0, audit=True, unit_rows=128):
        self.method, self.budget_fn, self.scale, self.layer0 = method, budget_fn, scale, layer0
        self.audit, self.unit_rows = audit, unit_rows
        self.stats = None
        self.prev0, self.changed = None, 0
        self.gen_start = None
        self.prompt_len = None
        self.nonfinite = 0

    def new_request(self, prompt_len=None):
        self.prompt_len = prompt_len
        self.method.new_request(prompt_len=prompt_len)
        if self.stats is not None:
            self.stats.reset()
        self.gen_start = None
        self.prev0 = None
        self.nonfinite = 0

    def new_canvas(self, start, end):
        if self.gen_start is None:
            self.gen_start = start
        self.start, self.end = start, end
        self.prev0 = None
        self.method.new_canvas(start, end)

    def begin_call(self, call):
        self.call = call

    def observe_layer0(self, k_canvas):
        if self.prev0 is None or self.prev0.shape != k_canvas.shape:
            self.changed = k_canvas.shape[-2]
        else:
            self.changed = int((self.prev0 != k_canvas).any(-1).any(0).sum())
        self.prev0 = k_canvas.clone()

    def __call__(self, layer, q, k, v):
        L = k.shape[1]
        assert L == self.end, (L, self.start, self.end)
        if layer == self.layer0:
            self.observe_layer0(k[:, self.start:L])
        tiles = -(-L // TILE)
        mand = tiles - self.start // TILE
        ctx = Ctx(layer=layer, call=self.call, start=self.start, q=q, k=k, v=v, scale=self.scale,
                  budget_tiles=self.budget_fn(tiles, mand), changed=self.changed, gen_start=self.gen_start,
                  prompt_len=self.prompt_len)
        out, lse, kind, read_k, read_v = self.method.call(ctx)
        if self.audit:
            if self.stats is None:
                self.stats = Stats(q.device)
            H, R = q.shape[:2]
            PU = -(-R // self.unit_rows)
            qb = getattr(self.method, "qblock", 128)
            if read_v is None:
                self.stats.add(kind, H, PU, L, self.start)
                self.last_touched = torch.ones((H * PU, tiles), dtype=torch.bool, device=q.device)
            else:
                rv = to_units(read_v, R, qb if read_v.shape[1] > 1 else R, self.unit_rows)
                rk = None if read_k is None else to_units(read_k, R, qb if read_k.shape[1] > 1 else R,
                                                          self.unit_rows)
                self.stats.add(kind, H, PU, L, self.start, rk, rv)
                self.last_touched = touched_tiles(rv if rk is None else rk | rv, L) if rk is not None else \
                    torch.ones((H * PU, tiles), dtype=torch.bool, device=q.device)
            if not bool(torch.isfinite(out).all()):
                self.nonfinite += 1
        self.last_kind = kind
        return out.to(q.dtype)

    def summary(self):
        s = self.stats.summary() if self.stats is not None else {}
        s.update(nonfinite_layer_calls=self.nonfinite, method=self.method.name)
        return s


# ---------------------------------------------------------------------------------------------- arm registry
ARMS = {
    # name: (method, description)
    "allkept_exact": "dense exact consumer control (all rows read)",
    "sparse_d": "SparseD (rho = 1 - target skip, block 128) under the FlashBlock App. D block schedule",
    "flashblock": "pure FlashBlock block-external caching, tau = 2",
    "flashblock_sparsed": "FlashBlock + SparseD residual reuse (App. D)",
    "mage": "MAGE token top-k per KV head (k = B * 64)",
    "step_dllm": "Step-dLLM k_min = 1, dense anchors every Delta = round(0.2 * S_nominal) calls, b = 16",
    "blasst": "vanilla BLASST, lambda = c / L with Algorithm-2 calibrated c",
    "risa": "RISA training-free, G = 8, budget-scaled HOT cap (4B pages) and COLD quota (cap / 4)",
    "duet": "DUET prefix-KV sparsity (l_Q model-specific), B_P = B * 64",
    "losa": "LoSA top-5 active rows, QUEST 16-token pages, budget B * 64 tokens per query",
}


def build(name, *, model, skip, block, steps_nominal, blasst_c=None, blasst_calibrate=False):
    """Pre-registered Gate 1.15 parameterization of each faithful SOTA for ``model`` in {llada, sdar, dg}."""
    if name == "allkept_exact":
        return AllKept()
    if name == "sparse_d":
        return SparseD(rho=1 - skip, block=128)
    if name == "flashblock_sparsed":
        return FlashBlockSparseD(rho=1 - skip, block=128)
    if name == "flashblock":
        return FlashBlock(tau=2)
    if name == "mage":
        return Mage()
    if name == "step_dllm":
        return StepDLLM(rho=skip, delta=max(1, round(0.2 * steps_nominal)), block=16, k_min=1)
    if name == "blasst":
        return Blasst(c=blasst_c, calibrate=blasst_calibrate)
    if name == "risa":
        rho = 1.0 if model == "sdar" else 0.5
        return Risa(rho=rho, block=block, cap_pages=None, cold_pages=None)
    if name == "duet":
        return Duet(l_q={"llada": 1, "sdar": 5, "dg": 1}[model])
    if name == "losa":
        return Losa(n_active=5, page=16)
    raise KeyError(f"unknown Gate 1.15 SOTA arm {name}")
