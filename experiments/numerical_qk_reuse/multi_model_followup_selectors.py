"""Order-explicit BLASST-CTI and native C-gated V2-CTI selectors.

Both are new variants over the pinned online BLASST/V2 kernels. The original
methods and their historical results remain unchanged.
"""
from __future__ import annotations

import math

import torch


BLASST_CTI_ARM = "blasst_aggressive_current_tile_init_inverse_length_reuse_r4"
CGATE_V2_CTI_ARM = "value_v2_current_tile_init_cgate_gaussian32_reuse_r4"


def blasst_cti_reference(maxima, log_lambda, mandatory):
    """Sequential oracle: seed from mandatory current tiles, then scan tile IDs."""
    if not math.isfinite(log_lambda):
        raise ValueError("log_lambda must be finite")
    if maxima.ndim != 3 or mandatory.shape != maxima.shape[:2]:
        raise ValueError("expected maxima [unit,tile,row] and mandatory [unit,tile]")
    bad = (torch.isnan(maxima) | torch.isposinf(maxima)).any((1, 2))
    active = torch.isfinite(maxima)
    keep = torch.zeros_like(mandatory)
    units, tiles, _ = maxima.shape
    for unit in range(units):
        current = torch.where(mandatory[unit, :, None], maxima[unit], -math.inf)
        seen = current.amax(0)
        for tile in range(tiles):
            row_max = maxima[unit, tile]
            live = torch.isfinite(row_max)
            if bool(mandatory[unit, tile]):
                keep[unit, tile] = bool(live.any())
            elif bool(live.any()):
                risk = torch.where(live & torch.isfinite(seen), row_max - seen,
                                   torch.where(live, math.inf, -math.inf))
                keep[unit, tile] = bool((risk >= log_lambda).any())
            seen = torch.maximum(seen, row_max)
    keep[bad] = True
    return keep


def blasst_cti_select(maxima, log_lambda, mandatory):
    """Vectorized CTI order; all skipped prefix tiles still update seen-max."""
    if not math.isfinite(log_lambda):
        raise ValueError("log_lambda must be finite")
    if maxima.ndim != 3 or mandatory.shape != maxima.shape[:2]:
        raise ValueError("expected maxima [unit,tile,row] and mandatory [unit,tile]")
    bad = (torch.isnan(maxima) | torch.isposinf(maxima)).any((1, 2))
    active = torch.isfinite(maxima)
    eligible = active.any(-1)
    current_seed = maxima.masked_fill(~mandatory[..., None], -math.inf).amax(1)
    prefix = maxima.masked_fill(mandatory[..., None], -math.inf)
    inclusive = torch.cummax(prefix, dim=1).values
    before = torch.cat((torch.full_like(inclusive[:, :1], -math.inf), inclusive[:, :-1]), dim=1)
    seen = torch.maximum(current_seed[:, None, :], before)
    risk = torch.where(active & torch.isfinite(seen), maxima - seen,
                       torch.where(active, math.inf, -math.inf))
    keep = eligible & (mandatory | (risk >= log_lambda).any(-1))
    keep[bad] = True
    return keep


def cgate_row_weights(q, r, u, accepted, top1_flip, *, beta=3.0, tau=2.5,
                      gamma_q=0.65, first_call=False):
    """C-gate weights for the next call from prior-call sampler observations."""
    if beta != 3.0 or tau != 2.5 or gamma_q != 0.65:
        raise ValueError("the frozen native C-gate constants are beta=3, tau=2.5, gamma_q=.65")
    if first_call:
        if q is not None or r is not None or u is not None or accepted is not None or top1_flip is not None:
            raise ValueError("first-call C-gate must have no prior history")
        return torch.full((1, 1), 1.0 + beta)
    if any(x is None for x in (q, r, u, accepted)):
        raise ValueError("C-gate update requires causal prior-call state and acceptance")
    if q.shape != r.shape or q.shape != u.shape or q.shape != accepted.shape:
        raise ValueError("C-gate per-position states must have identical shape")
    q_next = gamma_q * q + (1.0 - gamma_q) * (~accepted).to(q.dtype)
    stay = (r + 1.0) * accepted.to(r.dtype)
    r_next = stay if top1_flip is None else torch.where(top1_flip, torch.zeros_like(r), stay)
    g = 1.0 - torch.exp(-r_next / tau)
    weight = (1.0 + beta * (1.0 - g * (1.0 - q_next) * (1.0 - u))).clamp(1.0, 1.0 + beta)
    return q_next, r_next, weight


def current_tile_cgate_reference(stats, threshold, mandatory, row_weight):
    """CPU oracle for preserve-mass V2 recurrence with C-gate row risk weights."""
    if math.isnan(threshold) or threshold < 0:
        raise ValueError("threshold must be nonnegative")
    if not bool(mandatory[:, -1].all()) or bool(mandatory[:, :-1].any()):
        raise ValueError("V2-CTI requires exactly the last tile mandatory")
    if row_weight.shape != stats.nu.shape or bool((row_weight < 1).any()) or bool((row_weight > 4).any()):
        raise ValueError("C-gate weights must be U,Q values in [1,4]")
    units, tiles, _ = stats.log_mass.shape
    keep = torch.zeros_like(mandatory)
    lm = torch.full_like(stats.log_mass[:, 0], -math.inf)
    state = torch.zeros_like(stats.mean[:, 0])
    support = torch.zeros_like(stats.rows)
    risks = torch.full((units, tiles), -math.inf, dtype=stats.log_mass.dtype, device=lm.device)
    bad = stats.invalid.any((1, 2)) | (~torch.isfinite(stats.mean) & stats.valid[..., None]).any((1, 2, 3))
    for tile in [tiles - 1, *range(tiles - 1)]:
        block = stats.log_mass[:, tile]
        active = torch.isfinite(block)
        combined = torch.logaddexp(lm, block)
        eta = torch.where(active, torch.exp(block - torch.where(torch.isfinite(combined), combined, 0.)), 0.)
        rho = eta * (stats.mean[:, tile] - state).norm(dim=-1) / stats.nu.clamp_min(1e-12)
        weighted = torch.where(active & (row_weight > 0), (rho * row_weight).log(), -math.inf)
        risk = weighted.amax(-1)
        take = active.any(-1) & (mandatory[:, tile] | (active & ~support).any(-1) | bad |
                                 (risk >= (math.log(threshold) if threshold else -math.inf)))
        keep[:, tile] = take
        risks[:, tile] = risk
        state = torch.where(take[:, None, None], (1.0 - eta[..., None]) * state + eta[..., None] * stats.mean[:, tile], state)
        lm = combined
        support |= active & take[:, None]
    keep[bad] = True
    return keep, state, lm, risks


def current_tile_cgate_cuda(stats, threshold, mandatory, held, row_weight):
    """SM90 CTI recurrence; uses the frozen V2 preserve-mass kernel with row weights."""
    from experiments.numerical_qk_reuse.v31_value_kernels import _online_chunk

    if math.isnan(threshold) or threshold < 0:
        raise ValueError("threshold must be nonnegative")
    if not bool(mandatory[:, -1].all()) or bool(mandatory[:, :-1].any()):
        raise ValueError("V2-CTI requires exactly the last tile mandatory")
    if row_weight.shape != stats.nu.shape:
        raise ValueError("C-gate row weights must match online softmax rows")
    torch._assert_async(((row_weight >= 1.0) & (row_weight <= 4.0)).all(), "C-gate weight range")
    units, tiles, queries = stats.log_mass.shape
    if queries != 128:
        raise ValueError("C-gated CUDA recurrence requires Q128 padding")
    keep = torch.zeros((units, tiles), dtype=torch.bool, device=stats.log_mass.device)
    keep[:, -1] = True
    lm = stats.log_mass[:, -1].contiguous().clone()
    state = stats.mean[:, -1].contiguous().clone()
    support = torch.isfinite(lm)
    state.masked_fill_(~support[..., None], 0.0)
    risk = torch.full((units, tiles), -math.inf, dtype=torch.float32, device=lm.device)
    weighted = torch.where(support, state.norm(dim=-1) * row_weight /
                           stats.nu.clamp_min(1e-12), 0.0)
    risk[:, -1] = weighted.amax(-1).clamp_min(1e-30).log()
    for start in range(0, tiles - 1, 128):
        _online_chunk[(units,)](stats.log_mass, stats.mean, stats.nu, stats.invalid,
            mandatory, held, row_weight.contiguous(), keep, lm, state, support, risk, tiles, start,
            min(128, tiles - 1 - start), math.log(threshold) if threshold else -math.inf,
            True, 0.0, num_warps=8)
    keep |= stats.invalid.any((1, 2))[:, None]
    return keep, state, lm, risk
