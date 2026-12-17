"""Gate 2M (D-072) M4: unified single-axis component ablation of the frozen ``R1-Geo + fast_lse + FoldedSparse`` stack.

Every arm runs the SAME frozen pieces (imported read-only, never modified):

* discovery: ``Policy3.principled_discovery`` = the frozen Gate 3 ``gate3_kernels.fast_lse`` all-row native-FP8 lse
  discovery (identical for every arm; ``ablate_row_qprobe`` scores only its 8 strided rows downstream of it);
* selection: the frozen Gate 1.13 per-unit ranking kernels (``_normalize_v2`` / ``_rank_v2`` / ``_bos_fix`` /
  ``_principled_tail``) and the frozen top-K commit (``gate3_kernels.select_principled_fast`` for the geo form;
  ``gate1_13_kernels.select_principled`` for ``form = "r1"``; ``select_pow_row`` below = launch-for-launch replica of
  ``select_principled`` with an explicit ``beta`` for ``beta = 1``); the uniform allocator is the frozen fast-lse
  Sub-EM ``gate1_11_kernels.select_floored_fast(fixed = ceil(B))``;
* consumer: SDAR ``gate1_8_kernels.FoldedSparse`` / LLaDA ``llada_fa4`` + exact BOS-0 merge (``bos = False`` /
  pure-pruning ``llada_fa4(..., False)`` only for ``ablate_geo_nobos``);
* budget: ``prefix_budget(tiles, 1, 0.95)`` per layer, cap ``2B``, total ``K = U * ceil(B)``.

Exactly one axis differs from ``geo_full`` per arm (``SPEC``). ``geo_full`` reproduces the frozen
``geo:2:disc=fast@95`` route bit-for-bit (same kernels, same arguments); this is asserted on synthetic inputs in
``tests/test_gate2m.py`` and on every M4 item in the run (``geo_frozen_ref`` parity arm).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import math

import torch
import triton

from experiments import gate1_7_dllm_kernels as g7
from experiments import gate1_9_kernels as k9
from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10
from experiments import gate1_11_kernels as k11
from experiments import gate1_12_kernels as k12
from experiments import gate1_13_kernels as k13
from experiments import gate1_13_policy as p13
from experiments import gate3_kernels as k3

PRIMAL = "geo:2:disc=fast"
SKIP = 0.95
M4_ARMS = ("allkept_fa4", "geo_full", "ablate_r_inf", "ablate_r_1", "ablate_row_mean", "ablate_row_qprobe",
           "ablate_uniform_em", "ablate_raw_r1", "ablate_rel_r1", "ablate_geo_nobos")
PARITY_ARM = "geo_frozen_ref"                     # the frozen geo:2:disc=fast@95 route (parity reference only)
BASE = dict(refresh_r=4, row="max", beta=0.5, alloc="geo", bos=True, fold=True)
SPEC = {
    "geo_full": dict(BASE),
    "ablate_r_inf": dict(BASE, refresh_r=0),
    "ablate_r_1": dict(BASE, refresh_r=1),
    "ablate_row_mean": dict(BASE, row="mean"),
    "ablate_row_qprobe": dict(BASE, row="qprobe"),
    "ablate_uniform_em": dict(BASE, alloc="uniform"),
    "ablate_raw_r1": dict(BASE, beta=0.0),
    "ablate_rel_r1": dict(BASE, beta=1.0),
    "ablate_geo_nobos": dict(BASE, bos=False, fold=False),
}
AXIS = {"allkept_fa4": "control", "geo_full": "reference", "ablate_r_inf": "refresh_cadence",
        "ablate_r_1": "refresh_cadence", "ablate_row_mean": "row_aggregation", "ablate_row_qprobe": "row_aggregation",
        "ablate_uniform_em": "cross_head_allocator", "ablate_raw_r1": "normalization_beta",
        "ablate_rel_r1": "normalization_beta", "ablate_geo_nobos": "bos0_separation"}
DESCRIPTION = {
    "allkept_fa4": "dense FA4 control (FoldedSparse / llada_fa4 consumer, every tile kept)",
    "geo_full": "R1-Geo max_i R_{i,r}/sqrt(max(R_{i,0},1e-6)) + bos_subtract + BOS-0 fold + all-row max + r=4 + cap 2B",
    "ablate_r_inf": "r = inf: Call-1 discovery only, map held for the whole canvas",
    "ablate_r_1": "r = 1: discovery + selection at every denoising call",
    "ablate_row_mean": "mean-row pooling of the 32 canvas rows' (BOS-subtracted) tile probabilities before R1-Geo",
    "ablate_row_qprobe": "Q_probe = 8: R1-Geo over the stride-4 rows {0, 4, ..., 28} only",
    "ablate_uniform_em": "uniform per-head budget ceil(B) (fast-lse Sub-EM, max-row key, bos_subtract, r = 4)",
    "ablate_raw_r1": "beta = 0: unnormalized minimax residual max_i R_{i,r}",
    "ablate_rel_r1": "beta = 1: fully relative max_i R_{i,r}/max(R_{i,0},1e-6)",
    "ablate_geo_nobos": "bos_subtract off AND consumer BOS-0 fold off (tile 0 an ordinary optional tile)",
}
_pow2 = k13._pow2


@dataclass(frozen=True)
class Arm2M(p13.Arm113):
    """Frozen Gate 1.13 ``geo:2:disc=fast`` arm with the Gate 2M ablation toggles."""

    refresh_r: int = 4            # 4 (frozen) | 1 (every call) | 0 (= inf: Call 1 only)
    row: str = "max"              # max (frozen) | mean | qprobe
    beta: float = 0.5             # 0.5 (frozen R1-Geo) | 0.0 (raw R1) | 1.0 (relative)
    alloc: str = "geo"            # geo (dynamic global top-K) | uniform (ceil(B) per unit)
    fold: bool = True             # consumer exact BOS-0 fold
    label: str = "geo_full"

    def is_refresh(self, call):
        if self.refresh_r == 0:
            return call == 1
        return call == 1 or (call - 1) % self.refresh_r == 0

    def event(self, call, carried=False):
        return "full" if self.is_refresh(call) else None

    @property
    def needs_tail(self):
        return self.fold

    def describe(self):
        return dict(label=self.label, axis=AXIS.get(self.label), description=DESCRIPTION.get(self.label),
                    refresh_r="inf" if self.refresh_r == 0 else self.refresh_r, row=self.row, beta=self.beta,
                    alloc=self.alloc, bos_subtract=self.bos, bos0_fold=self.fold, cap=self.cap, disc=self.disc,
                    budget_rule="prefix_budget(tiles, 1, 0.95); K = U * ceil(B); cap = min(m0, max(3, ceil(2B)))")


def make_arm(label):
    spec = SPEC[label]
    base = p13.parse_arm113(f"{PRIMAL}:bos={int(spec['bos'])}")
    d = asdict(base)
    d["name"] = label
    return Arm2M(**d, refresh_r=spec["refresh_r"], row=spec["row"], beta=spec["beta"], alloc=spec["alloc"],
                 fold=spec["fold"], label=label)


# ================================================================================================ selectors
def pow_row_reference(log_mass, mandatory_cols, cap, total, *, beta, tiles, mandatory_tiles, batch=1, bos=False,
                      q=None, k=None, scale=1., units_per_kv=4):
    """CPU / FP64 reference of ``select_pow_row`` (= ``k13.principled_reference`` with an explicit beta)."""
    cap = max(0, min(cap, log_mass.shape[1] - len(mandatory_cols)))
    units = log_mass.shape[0]
    bos_logit = k12.bos_logit_reference(q, k, scale, units_per_kv) if bos else None
    if cap <= 0:
        ids = torch.zeros((units, 0), dtype=torch.int64, device=log_mass.device)
        val = log_mass.new_zeros((units, 0))
    else:
        inter = k13.principled_intermediates(log_mass, mandatory_cols, cap, bos_logit=bos_logit)
        val = (inter["res"] / inter["r0"].clamp_min(k13.R0_FLOOR) ** beta).amax(-1).clamp_min(0)
        val = torch.nan_to_num(val, nan=0.).clamp_min(0).float()
        ids = inter["ids"]
    return k12.commit_reference(ids, val, units, tiles, mandatory_tiles, total, batch=batch, floor=0)


def select_pow_row(log_mass, mandatory_cols, cap, total, *, beta, tiles, mandatory_tiles, batch=1, bos=False, q=None,
                   k=None, scale=1., units_per_kv=4, workspace=None):
    """Launch-for-launch replica of the frozen ``k13.select_principled`` (mode ``r1_pow_row``) with an explicit
    ``beta`` (the frozen ``FORMS`` table fixes beta per form name; ``beta = 0.5`` == ``r1_geo_row`` bitwise)."""
    units, width, rows = log_mass.shape
    if not log_mass.is_contiguous() or log_mass.dtype != torch.float32:
        raise ValueError("Expected contiguous FP32 log masses")
    if units % batch or mandatory_cols.stop != width or width > 4096:
        raise ValueError("Unsupported principled geometry")
    cap = max(0, min(cap, width - len(mandatory_cols)))
    if not log_mass.is_cuda and not k13.INTERPRET:
        return pow_row_reference(log_mass, mandatory_cols, cap, total, beta=beta, tiles=tiles,
                                 mandatory_tiles=mandatory_tiles, batch=batch, bos=bos, q=q, k=k, scale=scale,
                                 units_per_kv=units_per_kv)
    work = workspace or k10.FloorWorkspace(units, width, rows, cap, tiles, log_mass.device)
    m0, m1 = mandatory_cols.start, mandatory_cols.stop
    g7._normalize_v2[(units, triton.cdiv(rows, 4))](log_mass, work.total, work.mand, width, rows, m0, m1,
                                                     _pow2(width), 4)
    g7._rank_v2[(units, triton.cdiv(width, 16))](log_mass, work.total, work.scores, width, rows, m0, m1, 16,
                                                 _pow2(rows))
    if bos:
        k9._bos_fix[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, q, k, width, rows, m0,
                              q.stride(0), q.stride(1), k.stride(0), units_per_kv, float(scale), _pow2(rows),
                              q.shape[-1], num_warps=4)
    k13._principled_tail[(units,)](log_mass, work.total, work.mand, work.scores, work.pbos, work.sorted, work.rmat,
                                   work.ids, width, rows, cap, 0, float(beta), 0.1, 0.05, work.bw, work.bc,
                                   _pow2(rows), 4 if rows <= 32 else 8, bos, k13.M_POW_ROW, 0,
                                   num_warps=4 if width <= 256 else 8)
    per = units // batch
    if _pow2(per) * work.bc > 4096:
        return k10._floor_commit_torch(work, per, batch, cap, total, None, 0, mandatory_tiles, False)
    sort = _pow2(per) * work.bc <= k10.SORT_LIMIT
    k10._floor_commit[(batch,)](work.rmat, work.ids, work.sorted, work.keep, per, cap, int(total), tiles,
                                mandatory_tiles.start, mandatory_tiles.stop, -1, 0, work.bw, work.bc, _pow2(per),
                                min(256, _pow2(tiles)), bool(sort), False,
                                num_warps=4 if _pow2(per) * work.bc <= 1024 else 8)
    return work.keep


def select_beta(log_mass, mandatory_cols, cap, total, *, beta, tiles, mandatory_tiles, bos, q, k, scale, units_per_kv,
                workspace=None, floor=0):
    """Frozen selector of the minimax family at ``beta``: 0.5 -> ``k3.select_principled_fast(form="r1_geo_row")``
    (the production call), 0 -> ``k13.select_principled(form="r1")``, otherwise ``select_pow_row``."""
    kw = dict(tiles=tiles, mandatory_tiles=mandatory_tiles, bos=bos, q=q, k=k, scale=scale, units_per_kv=units_per_kv,
              workspace=workspace)
    if beta == 0.5:
        if log_mass.is_cuda:
            return k3.select_principled_fast(log_mass, mandatory_cols, cap, total, form="r1_geo_row", floor=floor, **kw)
        return k13.select_principled(log_mass, mandatory_cols, cap, total, form="r1_geo_row", floor=floor, **kw)
    if beta == 0.0:
        return k13.select_principled(log_mass, mandatory_cols, cap, total, form="r1", floor=floor, **kw)
    return select_pow_row(log_mass, mandatory_cols, cap, total, beta=beta, **kw)


def pooled_log_mass(log_mass, q, k, scale, mandatory, *, bos, units_per_kv):
    """Mean-row pooling: per unit, the mean over the R rows of the row-normalized tile probabilities (tile 0 minus the
    exact token-0 probability when ``bos``), as log masses broadcast to all R rows; with ``bos`` the pooled token-0
    mass is appended as a mandatory phantom column (DiffusionGemma layout). Returns (``ext [U, W, R]`` FP32
    contiguous, mandatory columns ``range(m0, W)``); the selector then runs with ``bos = False``."""
    U, T, R = log_mass.shape
    lm = log_mass.double()
    total = lm.logsumexp(1, keepdim=True)
    live = total.isfinite()
    p = torch.where(live, (lm - total.masked_fill(~live, 0)).exp(), torch.zeros_like(lm))
    if bos:
        bl = k12.bos_logit_reference(q, k, scale, units_per_kv).double()
        pb = torch.where(live[:, 0], (bl - total[:, 0].masked_fill(~live[:, 0], 0)).exp(), torch.zeros_like(bl))
        p[:, 0] = (p[:, 0] - pb).clamp_min(0)
        pooled = torch.cat([p.mean(2), pb.mean(1, keepdim=True)], 1)
    else:
        pooled = p.mean(2)
    ext = torch.log(pooled).float()[:, :, None].expand(-1, -1, R).contiguous()
    return ext, range(mandatory.start, ext.shape[1])


def ablation_select(arm, log_mass, q, k, scale, mandatory, cap, quota, tiles, floor=0):
    """Keep map ``[U, tiles]`` of one Gate 2M arm from the frozen discovery log masses ``[U, tiles, R]``."""
    units, _, rows = log_mass.shape
    upk = units // k.shape[0]
    if arm.alloc == "uniform":
        assert arm.row == "max" and arm.beta == 0.5
        work = k10.FloorWorkspace(units, tiles, rows, cap, tiles, q.device)
        return k11.select_floored_fast(log_mass, mandatory, cap, 0, floor=0, tiles=tiles, mandatory_tiles=mandatory,
                                       bos=arm.bos, q=q, k=k, scale=scale, units_per_kv=upk, fixed=quota,
                                       rank="residual", workspace=work)
    lm, qq, cols, bos = log_mass, q, mandatory, arm.bos
    if arm.row == "qprobe":
        stride = rows // 8
        lm = log_mass[:, :, ::stride].contiguous()
        qq = q[:, ::stride, :]
    elif arm.row == "mean":
        lm, cols = pooled_log_mass(log_mass, q, k, scale, mandatory, bos=arm.bos, units_per_kv=upk)
        bos = False
    elif arm.row != "max":
        raise ValueError(arm.row)
    work = k10.FloorWorkspace(units, lm.shape[1], lm.shape[2], cap, tiles, q.device) if q.is_cuda else None
    return select_beta(lm, cols, cap, units * quota, beta=arm.beta, tiles=tiles, mandatory_tiles=mandatory, bos=bos,
                       q=qq, k=k, scale=scale, units_per_kv=upk, workspace=work, floor=floor)


def plan(arm, budget, optional):
    """(quota, cap, floor) of one refresh (frozen ``p10.plan``; the uniform allocator plans as Sub-EM)."""
    if arm.alloc == "uniform":
        return p10.plan(replace(arm, select="sem"), budget, optional)
    return p13.plan(arm, budget, optional)


def make_policy_class(base_cls):
    """``base_cls`` = the frozen ``Policy3`` (``gate2a1_longbench_runner.make_policy3()``): same fast-lse discovery,
    same FP8 key cache, same ``_record`` accounting; only ``refresh19``'s selection call is generalized."""

    class AblationPolicy(base_cls):
        def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                      instrument=True):
            arm = self.arm
            units = q.shape[0]
            tiles = k10.tile_count(length)
            m0 = mandatory.start
            quota, cap, floor = plan(arm, budget, m0)
            if m0 == 0:
                keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
                keep[:, mandatory.start:mandatory.stop] = True
                cap = 0
            else:
                log_mass = self.principled_discovery(layer, q, k, length, m0, scale)
                keep = ablation_select(arm, log_mass, q, k, scale, mandatory, cap, quota, tiles, floor).clone()
            p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
            return keep

    return AblationPolicy


# ================================================================================================ routes
def sdar_route(arm, policy_cls, *, skip=SKIP, audit=True):
    """``gate1_14_policy.SparseRoute`` (frozen) with the arm's policy and a ``FoldedSparse(bos=arm.fold)`` consumer."""
    from experiments import gate1_14_policy as p14
    from experiments.gate1_8_kernels import FoldedSparse

    class SdarAblationRoute(p14.SparseRoute):
        def _consumer(self, keep, tiles, device):
            c = FoldedSparse(p14.HQ, tiles, self.splits, p14.SCALE, device, bos=self.fold)
            c.pack(keep.contiguous())
            return c

    r = SdarAblationRoute(PRIMAL, skip, audit=audit)
    r.fold = bool(arm.fold)
    r.arm = arm
    r.policy = policy_cls(arm, kv_heads=p14.HKV)
    return r


def llada_route_class(r8):
    """Gate 1.13 ``Route113`` (``gate1_13_llada_runner.make_route``) replicated with the BOS-0 fold toggle; every
    in-forward dependency is bound at construction (the inherited harness rebinds ``experiments`` during forwards)."""

    class LladaAblationRoute:
        def __init__(self, harness, runtime, arm, skip, fa4, policy_cls):
            import llada as inherited
            from experiments.gate1_5b_jdtc_kernels import KVCache
            from experiments.gate1_8_kernels import llada_gqa_exact_discovery
            from experiments.gate1_bvsa_selectors import prefix_budget
            self.KVCache, self.discovery, self.prefix_budget = KVCache, llada_gqa_exact_discovery, prefix_budget
            self.h, self.rt, self.arm, self.skip, self.eps = harness, runtime, arm, skip, None
            self.fa4, self.tail = fa4, inherited.tail
            self.policy = policy_cls(arm, kv_heads=4, record_masks=0)
            self.packed, self.buffers, self.events = {}, {}, defaultdict(int)
            self.launch = r8.disc_launch

        def buffer(self, name, shape):
            size = math.prod(shape)
            storage = self.buffers.get(name)
            if storage is None or storage.numel() < size:
                storage = self.buffers[name] = torch.empty(size, device="cuda", dtype=torch.float32)
            return storage[:size].view(shape)

        def route(self, q, k, v, layer, scale, instrument):
            qh, kh, vh = q[0], k[0], v[0]
            length = kh.shape[1]
            assert qh.shape[1] == 32 and length == self.rt.block_end
            tiles = (length + 63) // 64
            must = range(self.rt.block_start // 64, tiles)
            assert len(must) == 1
            budget = self.prefix_budget(tiles, 1, self.skip)
            cache = self.KVCache(kh, vh)
            call = self.rt.call_in_block
            kind = self.policy.event(layer, call)
            if kind is not None:
                cfg, pool_cfg = self.launch(tiles), self.launch(tiles, pool=True)
                disc = self.discovery
                discover = lambda: disc(qh, kh, scale, out=self.buffer("lm", (16, tiles, 32)), **cfg)  # noqa: E731
                pool_discover = lambda idx: disc(qh, kh, scale, pool_idx=idx,                         # noqa: E731
                                                 out=self.buffer("lm_pool", (16, idx.shape[1], 32)), **pool_cfg)
                keep = self.policy.refresh19(layer, qh, kh, length, must, budget, scale, discover=discover,
                                             pool_discover=pool_discover, instrument=instrument)
                self.packed[layer] = self.fa4.block_sparse_tensors(keep[None, :, None])
                if instrument:
                    self.events[self.policy.cycle[layer]["kind"]] += 1
            keep = self.policy.cycle[layer]["keep"]
            if self.arm.fold:
                kept = self.tail.llada_fa4(qh, kh, vh, self.packed[layer], scale, True)
                out = self.policy.merge(layer, qh, cache, kept.value, kept.log_z, scale)
            else:
                out = self.tail.llada_fa4(qh, kh, vh, self.packed[layer], scale, False)
            return out.transpose(0, 1)[None], kind, keep

    return LladaAblationRoute
