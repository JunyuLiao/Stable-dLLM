"""Distinct online refinement variants; historical selectors remain immutable."""
import math
import torch


def reference(stats, threshold, mandatory, *, preserve=True, maxima=None,
              hybrid_beta=1.0, hybrid_cap=2.0, row_weight=None):
    """Independent CPU recurrence, arbitrary value dimension, padded/invalid rows."""
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError('finite nonnegative threshold required')
    if not bool(mandatory[:, -1].all()) or bool(mandatory[:, :-1].any()):
        raise ValueError('exactly the last tile is mandatory')
    lm, mu = stats.log_mass, stats.mean
    active = torch.isfinite(lm)
    bad = stats.invalid.any((1, 2)) | ((~torch.isfinite(mu)) & active[..., None]).any((1, 2, 3))
    if maxima is not None:
        bad |= (torch.isnan(maxima) | torch.isposinf(maxima)).any((1, 2))
    keep = torch.zeros_like(mandatory)
    state = torch.zeros_like(mu[:, 0])
    mass = torch.full_like(lm[:, 0], -math.inf)
    seen = torch.full_like(mass, -math.inf)
    support = torch.zeros_like(mass, dtype=torch.bool)
    risk = torch.full_like(lm[:, :, 0], -math.inf)
    weight = torch.ones_like(mass) if row_weight is None else row_weight
    log_threshold = math.log(threshold) if threshold else -math.inf
    for tile in [lm.shape[1]-1, *range(lm.shape[1]-1)]:
        live = active[:, tile]
        combined = torch.logaddexp(mass, lm[:, tile])
        eta = torch.where(live, (lm[:, tile]-torch.where(torch.isfinite(combined), combined, 0)).exp(), 0.)
        d = (mu[:, tile]-state).norm(dim=-1)/stats.nu.clamp_min(1e-12)
        if maxima is None:
            row_risk = (eta*d*weight).log()
        else:
            gap = torch.where(live & torch.isfinite(seen), maxima[:, tile]-seen,
                              torch.where(live, math.inf, -math.inf))
            row_risk = gap + torch.log1p(hybrid_beta*d.clamp(max=hybrid_cap))
        value = torch.where(live, row_risk, -math.inf).amax(-1)
        take = live.any(-1) & (mandatory[:, tile] | (live & ~support).any(-1) | bad | (value >= log_threshold))
        keep[:, tile] = take
        risk[:, tile] = value
        state = torch.where(take[:, None, None], (1-eta[..., None])*state+eta[..., None]*mu[:, tile], state)
        mass = combined if preserve and maxima is None else torch.where(take[:, None], combined, mass)
        support |= live & take[:, None]
        if maxima is not None:
            seen = torch.maximum(seen, maxima[:, tile])
    keep[bad] = active.any(-1)[bad]
    return keep, state, mass, risk


def length_threshold(theta, valid_keys):
    if valid_keys <= 0 or theta < 0:
        raise ValueError('invalid threshold/length')
    return theta*256.0/valid_keys


def needs_refresh(call, age_since_reset, missing, early2=False):
    return missing or (call-1) % 4 == 0 or (early2 and age_since_reset == 2)


def retained_cuda(stats, threshold, mandatory, row_weight=None):
    """Use the frozen FP32 recurrence with PRESERVE=False, seeded by current tile."""
    from experiments.numerical_qk_reuse.v31_value_kernels import _online_chunk
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError('finite nonnegative threshold required')
    torch._assert_async(mandatory[:, -1].all() & ~mandatory[:, :-1].any(), 'one current tile')
    u, jt, q = stats.log_mass.shape
    assert q == 128
    keep = torch.zeros_like(mandatory); keep[:, -1] = True
    mass = stats.log_mass[:, -1].contiguous().clone()
    state = stats.mean[:, -1].contiguous().clone()
    support = torch.isfinite(mass); state.masked_fill_(~support[..., None], 0.)
    risk = torch.full((u, jt), -math.inf, device=mass.device)
    weight = torch.ones_like(stats.nu) if row_weight is None else row_weight.contiguous()
    risk[:, -1] = torch.where(support, state.norm(dim=-1)*weight/stats.nu.clamp_min(1e-12), 0.).amax(-1).log()
    for start in range(0, jt-1, 128):
        _online_chunk[(u,)](stats.log_mass, stats.mean, stats.nu, stats.invalid,
            mandatory, torch.zeros_like(mandatory), weight, keep, mass, state, support, risk,
            jt, start, min(128, jt-1-start), math.log(threshold) if threshold else -math.inf,
            False, 0., num_warps=8)
    keep |= stats.invalid.any((1, 2))[:, None]
    return keep, state, mass, risk


def hybrid_cuda(stats, maxima, log_lambda, mandatory, beta=1.0, cap=2.0):
    from llada_refinement_hybrid_kernel import run
    return run(stats, maxima, log_lambda, mandatory, beta, cap)
