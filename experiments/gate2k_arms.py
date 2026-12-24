"""Gate 2K (D-099) selection variants on SDAR-8B-Chat-b32 and LLaDA2.2-mini.

Every variant is the production selector with one thing changed; the production selector itself is untouched:

* ``geo_fp8``            production: priority ``max_i R_{i,r} / sqrt(R_{i,0})``, FP8 key discovery, r = 4, cap 2B
* ``geo_bf16``           same allocator, exact BF16 keys in discovery
* ``fm_fp8``             Ada-KV-style priority: global top-K of the per-head marginal tile mass; same FP8 discovery, cap,
                         BOS handling, refresh period and budget
* ``raw_fp8``            beta = 0: no division by ``sqrt(R_{i,0})``
* ``*_r1``               discovery and selection at every denoising call
* ``*_masked``           rows that are already committed are left out of the max over rows

``select`` is the single selection entry point; the closed-loop policy, the same-state replay and the unit tests use it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import torch  # noqa: E402
# bound at import time: the inherited LLaDA harness swaps the ``experiments`` package during forwards
from experiments import gate1_10_kernels as k10  # noqa: E402
from experiments import gate1_10_policy as p10  # noqa: E402
from experiments import gate1_11_kernels as k11  # noqa: E402
from experiments import gate1_13_policy as p13  # noqa: E402
from experiments import gate2m_ablation as ab  # noqa: E402

PRIMAL = "geo:2:disc=fast"
SPEC = {
    "geo_fp8": {}, "geo_bf16": dict(keys="bf16"), "fm_fp8": dict(rank_by="marginal"), "raw_fp8": dict(beta=0.),
    "geo_fp8_r1": dict(refresh_r=1), "geo_bf16_r1": dict(keys="bf16", refresh_r=1),
    "geo_fp8_masked": dict(pool="masked"), "geo_fp8_r1_masked": dict(refresh_r=1, pool="masked"),
}


@dataclass(frozen=True)
class Arm2K(ab.Arm2M):
    keys: str = "fp8"             # fp8 (production discovery) | bf16 (exact keys)
    rank_by: str = "geo"          # geo (production) | marginal (Ada-KV-style global top-K)
    pool: str = "all"             # all rows (production) | masked (rows still undecided)

    def describe(self):
        return dict(label=self.label, keys=self.keys, rank_by=self.rank_by, pool=self.pool, beta=self.beta,
                    refresh_r=self.refresh_r, cap=self.cap, bos0_fold=self.fold)


def make_arm(name):
    base = asdict(p13.parse_arm113(PRIMAL))
    base["name"] = name
    return Arm2K(**base, **SPEC[name], label=name)


def masked_only(log_mass, q, masked):
    """Copy a still-masked row over every committed row, so that the max over rows sees undecided rows only."""
    if masked is None or bool(masked.all()) or not bool(masked.any()):
        return log_mass, q
    idx = torch.arange(masked.numel(), device=q.device)
    idx = torch.where(masked.to(q.device), idx, idx[masked.to(q.device)][0])
    return log_mass.index_select(2, idx).contiguous(), q.index_select(1, idx).contiguous()


def select(arm, log_mass, q, k, scale, mandatory, cap, quota, tiles, masked=None):
    """Keep map ``[U, tiles]`` of ``arm`` from per-(head, tile, row) log masses ``[U, tiles, R]``."""
    units, _, rows = log_mass.shape
    if arm.pool == "masked":
        log_mass, q = masked_only(log_mass, q, masked)
    upk = units // k.shape[0]
    work = k10.FloorWorkspace(units, tiles, rows, cap, tiles, q.device) if q.is_cuda else None
    if arm.rank_by == "marginal":
        return k11.select_floored_fast(log_mass, mandatory, cap, units * quota, floor=0, tiles=tiles, mandatory_tiles=mandatory,
                                       bos=arm.bos, q=q, k=k, scale=scale, units_per_kv=upk, rank="marginal", workspace=work)
    return ab.select_beta(log_mass, mandatory, cap, units * quota, beta=arm.beta, tiles=tiles, mandatory_tiles=mandatory,
                          bos=arm.bos, q=q, k=k, scale=scale, units_per_kv=upk, workspace=work)


def make_policy_class(base_cls):
    """``base_cls`` = the production ``Policy3``. ``mask_fn`` (set by the route) returns the still-masked row flags."""

    class Policy2K(base_cls):
        mask_fn = None

        def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None, instrument=True):
            arm, units, tiles, m0 = self.arm, q.shape[0], k10.tile_count(length), mandatory.start
            quota, cap, floor = p13.plan(arm, budget, m0)
            if m0 == 0:
                keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
                keep[:, mandatory.start:mandatory.stop] = True
                cap = 0
            else:
                lm = discover() if arm.keys == "bf16" else self.principled_discovery(layer, q, k, length, m0, scale)
                masked = self.mask_fn() if arm.pool == "masked" and self.mask_fn is not None else None
                keep = select(arm, lm, q, k, scale, mandatory, cap, quota, tiles, masked).clone()
            p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
            return keep
    return Policy2K


def optional_counts(keep, m0):
    return keep[:, :m0].sum(1)


def cap_of(multiple, budget, m0):
    """Per-head cap ``min(m0, max(3, ceil(multiple * B)))``; ``inf`` = no cap; multiple 1 = the uniform quota."""
    if multiple == math.inf:
        return m0
    if multiple == 1:
        return min(m0, math.ceil(budget - 1e-9))
    return min(m0, max(3, math.ceil(multiple * budget)))


def with_cap(arm, multiple):
    return replace(arm, cap=float(multiple))


# ================================================================================================ routes (GPU)
def build_route(h, name, skip, *, audit=True):
    """Route of variant ``name`` at prefix skip ``skip`` on a Gate 2M harness; ``<name>_stale`` = selected at call 1 only.
    Returns ``(route, arm)``; the policy's ``mask_fn`` must be bound by the caller for the ``masked`` variants."""
    from experiments import gate2a2_ruler_runner as r22
    from experiments import gate2m_runner as gr
    stale = name.endswith("_stale")
    arm = make_arm(name[:-6] if stale else name)
    if stale:
        arm = replace(arm, refresh_r=0, label=name)
    pol = gr.STATE.setdefault("gate2k_policy", make_policy_class(h.Policy3))
    if h.model == "sdar":
        return r22.count_sdar(ab.sdar_route(arm, pol, skip=skip, audit=audit)), arm
    cls = gr.STATE.setdefault("llada_abl_route", ab.llada_route_class(h.r8))
    r = r22.count_llada(cls(h.h, h.a.rt, arm, skip, h.a.base.v27_fa4, pol))
    rt, hh = h.a.rt, h.h
    r.policy.mask_fn = lambda: hh.current_x[0, rt.block_start:rt.block_end] == 156895
    return r, arm
