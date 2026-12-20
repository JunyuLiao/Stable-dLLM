"""Gate 2F (D-085) Workstream 3: GPU-fused / vectorized H-MMX budget curves and prefill probe.

Gate 2E's probe spent 71-191 ms per request, almost all of it in ``gate2e_spectrum.lam_at`` (one ``torch.topk`` per
candidate budget per layer, ~50 x 36 launches) plus the full support statistics of ``spectrum`` and a host sync per
layer. Here the only quantity the H-MMX solve needs -- the capped minimax residual ``lam_l(b)`` at every candidate
budget of every layer -- is computed in one pass:

* ``scores``: the frozen ``r1_geo_row`` priorities ``S [U, m0]`` (``gate2e_spectrum.probabilities`` +
  ``minimax_scores``), batched over layers by stacking them on the unit axis (each unit is independent);
* ``lam_curves``: for each layer one descending sort of the flattened ``S`` (value + column), then for every budget
  ``b`` (``quota = min(m0, ceil b)``, ``cap = min(m0, max(3, ceil 2b))``, ``k = U quota``) the ``(k+1)``-th largest
  value among the entries with column ``< cap`` = the value at the first sorted position where the running count of
  such entries reaches ``k + 1`` (one ``[layers, budgets, U m0]`` cumsum + ``searchsorted``). This is the same order
  statistic ``lam_at`` takes with ``topk``, so the values are identical given the same ``S``;
* ``robust`` curve (``:rob`` arms): the mean over units of each unit's first unselected priority
  ``r_u(b) = S[u, n_u]``, ``n_u = min(cap, #{r: S[u, r] > lam(b)})`` (``0`` if every tile is kept) -- the typical
  head's residual instead of the worst head's (``lam = max_u r_u``).

``FusedProbe`` has the ``gate2e_policy.Probe`` interface: during the shared prefill it runs the frozen FP8 ``fast_lse``
discovery of the last prompt block per layer (probe-private FP8 key copy, no host sync) and keeps the log-masses on
the device; ``finish()`` computes every layer's curves in the batched pass with one device -> host copy.
"""
from __future__ import annotations

import math
import time

import torch

from experiments import gate2e_spectrum as sp

BLOCK = 32
PROBE_LEVELS = (0.95, 0.97)          # Gate 2E probe ladder (parity)
EXTRA_LEVELS = (0.98,)               # Gate 2F 98% arms: the H-MMX multiplier ladder around b_nom(0.98) as well
MEM_CAP = 256 * 2 ** 20              # bytes of the [layers, budgets, N] count tensor per chunk


def plan_vec(budgets, m0):
    """``(quota, cap, k_per_unit)`` lists of the frozen ``geo:2`` plan for every budget."""
    quota = [min(m0, math.ceil(b - 1e-9)) for b in budgets]
    cap = [min(m0, max(3, math.ceil(2.0 * b - 1e-9))) for b in budgets]
    return quota, cap


def probe_budgets(tiles, m0, levels=PROBE_LEVELS):
    out = set(sp.candidate_budgets(tiles, m0, None))
    for lv in levels:
        out |= set(sp.candidate_budgets(tiles, m0, lv))
    return sorted(out)


def scores(log_mass, mandatory_cols, m0, bos_logit=None):
    """Frozen priorities ``S [U, m0]`` (non-increasing in rank up to rounding) of a stacked ``[U, W, R]`` log-mass."""
    p, mand, live = sp.probabilities(log_mass, mandatory_cols, bos_logit)
    s, _ = sp.minimax_scores(p, mand, live, m0)
    return s


def lam_curves(s, budgets, m0, *, robust=False):
    """``lam [L, nb]`` (and the robust mean-unit curve) at ``budgets`` for ``s [L, U, m0]`` (or ``[U, m0]``)."""
    squeeze = s.dim() == 2
    if squeeze:
        s = s[None]
    L, U, M = s.shape
    assert M == m0, (M, m0)
    dev = s.device
    nb = len(budgets)
    quota, cap = plan_vec(budgets, m0)
    full = torch.tensor([q >= m0 for q in quota], device=dev)
    capt = torch.tensor(cap, device=dev, dtype=torch.int64)
    kt = torch.tensor([U * q for q in quota], device=dev, dtype=torch.int64)
    N = U * M
    flat = s.reshape(L, N)
    vals, order = flat.sort(dim=1, descending=True, stable=True)
    cols = (order % M).to(torch.int32)                                          # [L, N] column of each sorted entry
    lam = torch.empty((L, nb), device=dev, dtype=s.dtype)
    per_layer = nb * N * 4
    step = max(1, MEM_CAP // max(per_layer, 1))
    for lo in range(0, L, step):
        hi = min(L, lo + step)
        cnt = (cols[lo:hi, None, :] < capt[None, :, None].to(torch.int32)).to(torch.int32).cumsum(-1)  # [l, nb, N]
        tgt = (kt + 1).to(torch.int32)[None, :, None].expand(hi - lo, nb, 1).contiguous()
        pos = torch.searchsorted(cnt, tgt).squeeze(-1)                           # first position with count >= k+1
        avail = cnt[..., -1]                                                     # entries with column < cap
        ok = pos < N
        v = vals[lo:hi].gather(1, pos.clamp_max(N - 1))
        # k >= #entries (never reached by the frozen plan with cap >= quota + 1; kept for exactness)
        over = ~ok | (avail <= kt[None, :])
        if bool(over.any()):
            pad = torch.cat([s[lo:hi], s.new_zeros((hi - lo, U, 1))], dim=2)
            capv = pad.gather(2, capt.clamp_max(M)[None, None, :].expand(hi - lo, U, nb)).amax(1)
            capv = torch.where(capt[None, :] < M, capv, torch.zeros_like(capv))
            v = torch.where(over, capv, v)
        lam[lo:hi] = v
    lam = torch.where(full[None, :], torch.zeros_like(lam), lam)
    out = dict(lam=lam[0] if squeeze else lam)
    if robust:
        mono = torch.cummin(s, dim=2).values                                     # guard ulp-level non-monotonicity
        neg = (-mono).contiguous()                                               # ascending rows
        thr = (-lam)[:, None, :].expand(L, U, nb).contiguous()
        n = torch.searchsorted(neg, thr, side="left")                            # #{r : S[u, r] > lam(b)}
        n = torch.minimum(n, capt[None, None, :])
        pad = torch.cat([mono, mono.new_zeros((L, U, 1))], dim=2)
        r = pad.gather(2, n.clamp_max(M))                                         # [L, U, nb]
        rob = r.mean(1)
        rob = torch.where(full[None, :], torch.zeros_like(rob), rob)
        out["lam_mean"] = rob[0] if squeeze else rob
    return out


def curves_from_masses(masses, mandatory_cols, m0, tiles, budgets, *, bos=None, robust=True):
    """Batched curves of several layers sharing one geometry: ``masses`` list of ``[U, W, R]`` log-masses (and BOS
    logits ``[U, R]``). Returns host lists ``lam[l]`` / ``lam_mean[l]``."""
    L = len(masses)
    U = masses[0].shape[0]
    lm = torch.cat(masses, 0)
    bl = torch.cat(bos, 0) if bos is not None and bos[0] is not None else None
    s = scores(lm, mandatory_cols, m0, bl).reshape(L, U, m0)
    out = lam_curves(s, budgets, m0, robust=robust)
    host = torch.cat([out["lam"].float()] + ([out["lam_mean"].float()] if robust else []), 1).cpu()
    nb = len(budgets)
    lam = host[:, :nb].tolist()
    rob = host[:, nb:].tolist() if robust else None
    return lam, rob


def reference_curve(log_mass, mandatory_cols, m0, tiles, budgets, bos_logit=None):
    """Gate 2E reference ``lam(b)`` (``gate2e_spectrum.lam_at`` per budget) of one layer, host list."""
    p, mand, live = sp.probabilities(log_mass, mandatory_cols, bos_logit)
    s, _ = sp.minimax_scores(p, mand, live, m0)
    return sp.lam_at(s, list(budgets), m0).float().cpu().tolist()


# ================================================================================================ prefill probe
class FusedProbe:
    """``gate2e_policy.Probe`` interface; discovery per layer during the prefill (no sync), curves in one pass."""

    def __init__(self, scale, bos=True, robust=True, levels=PROBE_LEVELS + EXTRA_LEVELS):
        self.scale, self.bos, self.robust, self.levels = scale, bos, robust, levels
        self.f8_cache = None
        self.reset(0)

    def reset(self, p0):
        self.p0, self._specs, self.opt_tiles, self.seconds, self._layer, self._start = p0, None, 0, 0.0, 0, None
        self._lm, self._bos, self.geom = {}, {}, None
        self.disc_seconds = self.curve_seconds = 0.0

    def on_chunk_layer(self, q, k, start, n):
        if start != self._start:
            self._start, self._layer = start, 0
        layer = self._layer
        self._layer += 1
        if start + n != self.p0 or self.p0 < 2 * 64:
            return
        from experiments import gate1_10_kernels as k10
        from experiments import gate1_12_kernels as k12
        from experiments import gate3_kernels as k3
        q_last = q[:, n - BLOCK:n].contiguous()
        kk = k[:, :self.p0]
        length = self.p0
        units, kv = q_last.shape[0], kk.shape[0]
        tiles = k10.tile_count(length)
        m0 = (length - BLOCK) // 64
        if m0 == 0:
            return
        if self.f8_cache is not None and layer in self.f8_cache:      # timing: keys already quantized (shared)
            f8 = self.f8_cache[layer]
        else:
            f8 = k10.FP8Keys(kv, length + 64, kk.shape[2], kk.device).extend(kk, 64 * m0)
        lm = torch.empty((units, tiles, 32), device=q_last.device)
        self._lm[layer] = k3.fast_lse(q_last, kk, f8.buf, f8.chan, self.scale, m0, length, out=lm)
        self._bos[layer] = k12.bos_logit_reference(q_last, kk, self.scale, units // kv) if self.bos else None
        self.geom = (tiles, m0, units)
        self.opt_tiles += units * m0

    def finish(self):
        if self._specs is not None:
            return self._specs
        self._specs = {}
        if not self._lm:
            return self._specs
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tiles, m0, units = self.geom
        layers = sorted(self._lm)
        budgets = probe_budgets(tiles, m0, self.levels)
        b2e = set(probe_budgets(tiles, m0, PROBE_LEVELS))
        lam, rob = curves_from_masses([self._lm[l] for l in layers], range(m0, tiles), m0, tiles, budgets,
                                      bos=[self._bos[l] for l in layers] if self.bos else None, robust=self.robust)
        self.curve_seconds = time.perf_counter() - t0
        self.seconds += self.curve_seconds
        for i, l in enumerate(layers):
            spec = dict(m0=m0, tiles=tiles, units=units, curve_b_all=list(budgets), curve_lam_all=lam[i],
                        curve_b=[b for b in budgets if b in b2e], curve_lam=[v for b, v in zip(budgets, lam[i])
                                                                             if b in b2e])
            if rob is not None:
                spec["curve_lam_mean_all"] = rob[i]
                spec["curve_lam_mean"] = [v for b, v in zip(budgets, rob[i]) if b in b2e]
            self._specs[l] = spec
        return self._specs

    @property
    def specs(self):
        return self.finish()

    def drop(self):
        self._lm, self._bos = {}, {}


def specs_public(specs):
    """Compact public summary (no curves)."""
    return {str(l): dict(m0=s.get("m0"), tiles=s.get("tiles")) for l, s in sorted(specs.items())}
