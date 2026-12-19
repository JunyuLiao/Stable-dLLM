"""Gate 2E (D-083) policies and the zero-extra-pass prefill probe.

``make_policy`` / ``make_policy_dg`` follow ``gate2d_policy`` (frozen discovery once per refresh, frozen
``select_principled_fast`` with ``quota, cap, floor = gate1_13_policy.plan(arm, B, m0)``) with the Gate 2E spectrum
(fixed effective support; the budget curve ``lam(b)`` is evaluated only when the controller asks for it). With a fixed
controller the keep maps equal ``geo:2:disc=fast@s`` bit for bit (the route's own budget is asserted equal).

``Probe``: during the shared prefill (SDAR ``Engine._prefill_attention`` / LLaDA ``multi_model_attention.dense_block``,
wrapped only while the prefill runs) the final chunk's last ``32`` query rows of every layer (the last prompt block)
and the full committed key prefix ``[0, P0)`` are passed through the frozen FP8 ``fast_lse`` discovery (a probe-private
FP8 key copy; the policy's own FP8 state is untouched), and their spectrum is kept per layer. Cost: one discovery of
one block per layer per request (charged as ``probe_opt_tiles``); no extra forward pass.
"""
from __future__ import annotations

import math
import time

import torch

from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10
from experiments import gate1_12_kernels as k12
from experiments import gate1_13_policy as p13
from experiments import gate3_kernels as k3
from experiments import gate2e_spectrum as sp

BLOCK = 32
PROBE_LEVELS = (0.95, 0.97)


def _wants(ctl):
    return bool(getattr(ctl, "wants_curve", lambda: False)())


def _budgets(ctl, tiles, m0):
    return ctl.budgets(tiles, m0) if _wants(ctl) else None


def _log(pol, ctl, layer, tier, b, quota, cap, keep, m0, spec):
    pol.g2d_log.append(dict(c=ctl.canvas, t=ctl.call, l=layer, tier=tier, B=int(b), quota=int(quota), cap=int(cap),
                            forced=bool(getattr(pol, "g2d_force_now", False)), kept_opt=int(keep[:, :m0].sum()),
                            spec=spec))


def make_policy(base_cls, ctrl, layers, *, log=True):
    """SDAR / LLaDA (``refresh19`` contract)."""

    class DynPolicy(base_cls):
        g2d_ctrl = ctrl
        g2d_first = min(layers)

        def reset_request(self):
            super().reset_request()
            self.g2d_ctrl.reset_request()
            self.g2d_log, self.g2d_forced_calls, self.g2d_vetoed = [], 0, 0

        def new_canvas(self):
            super().new_canvas()
            self.g2d_ctrl.new_canvas()

        def event(self, layer, call):
            kind = super().event(layer, call)
            if layer == self.g2d_first:
                self.g2d_ctrl.begin_call(call)
            self.g2d_force_now = False
            return kind

        def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                      instrument=True):
            arm = self.arm
            assert getattr(arm, "is_principled", False) and arm.rank == "r1_geo_row" and arm.disc == "fast"
            units = q.shape[0]
            tiles = k10.tile_count(length)
            m0 = mandatory.start
            ctl = self.g2d_ctrl
            if m0 == 0:
                keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
                keep[:, mandatory.start:mandatory.stop] = True
                p10._record(self, layer, length, m0, budget, 0, keep, "full", units, instrument, 0)
                return keep
            log_mass = self.principled_discovery(layer, q, k, length, m0, scale)
            bos = k12.bos_logit_reference(q, k, scale, units // k.shape[0]) if arm.bos else None
            spec = sp.spectrum(log_mass, mandatory, m0, tiles=tiles, bos_logit=bos, budgets=_budgets(ctl, tiles, m0))
            tier, b = ctl.choose(layer, tiles, m0, spec)
            if ctl.family == "fixed":
                assert b == budget, (b, budget, tiles, m0)
            quota, cap, floor = p13.plan(arm, b, m0)
            kw = dict(form=arm.rank, tiles=tiles, mandatory_tiles=mandatory, bos=arm.bos, q=q, k=k, scale=scale,
                      units_per_kv=units // k.shape[0], floor=floor)
            work = k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device)
            keep = k3.select_principled_fast(log_mass, mandatory, cap, units * quota, workspace=work, **kw).clone()
            if log:
                _log(self, ctl, layer, tier, b, quota, cap, keep, m0, spec)
            p10._record(self, layer, length, m0, b, cap, keep, "full", units, instrument, floor)
            return keep

    DynPolicy.__name__ = DynPolicy.__qualname__ = f"G2EPolicy_{ctrl.name}"
    return DynPolicy


def make_policy_dg(base_cls, ctrl, layers, *, log=True):
    """DiffusionGemma (``refresh`` contract; units = 16 heads x Q128 blocks, BOS phantom column)."""

    class DynPolicyDG(base_cls):
        g2d_ctrl = ctrl
        g2d_first = min(layers)

        def reset_request(self):
            super().reset_request()
            self.g2d_ctrl.reset_request()
            self.g2d_log, self.g2d_forced_calls, self.g2d_vetoed = [], 0, 0

        def new_canvas(self):
            super().new_canvas()
            self.g2d_ctrl.new_canvas()

        def event(self, layer, call):
            kind = super().event(layer, call)
            if layer == self.g2d_first:
                self.g2d_ctrl.begin_call(call)
            self.g2d_force_now = False
            return kind

        def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                    pool_discover=None, group_discover=None, instrument=True):
            arm = self.arm
            assert getattr(arm, "is_principled", False) and not getattr(arm, "is_fsem", False)
            heads, rows = q.shape[:2]
            units = heads * ((rows + 127) // 128)
            tiles = k10.tile_count(length)
            m0 = mandatory.start
            ctl = self.g2d_ctrl
            if m0 == 0:
                keep = torch.ones((units, tiles), dtype=torch.bool, device=q.device)
                p10._record(self, layer, length, m0, budget, 0, keep, "full", units, instrument, 0)
                return keep
            log_mass, cols = self.principled_discovery(layer, q, length, mandatory, discover)
            spec = sp.spectrum(log_mass, cols, m0, tiles=tiles, budgets=_budgets(ctl, tiles, m0))
            tier, b = ctl.choose(layer, tiles, m0, spec)
            if ctl.family == "fixed":
                assert b == budget, (b, budget, tiles, m0)
            quota, cap, floor = p13.plan(arm, b, m0)
            work = k10.FloorWorkspace(units, log_mass.shape[1], 128, cap, tiles, q.device)
            keep = k3.select_principled_fast(log_mass, cols, cap, units * quota, form=arm.rank, tiles=tiles,
                                             mandatory_tiles=mandatory, workspace=work, floor=floor).clone()
            if log:
                _log(self, ctl, layer, tier, b, quota, cap, keep, m0, spec)
            p10._record(self, layer, length, m0, b, cap, keep, "full", units, instrument, floor)
            return keep

    DynPolicyDG.__name__ = DynPolicyDG.__qualname__ = f"G2EPolicyDG_{ctrl.name}"
    return DynPolicyDG


# ================================================================================================ prefill probe
def probe_budgets(tiles, m0):
    out = set(sp.candidate_budgets(tiles, m0, None))
    for lv in PROBE_LEVELS:
        out |= set(sp.candidate_budgets(tiles, m0, lv))
    return sorted(out)


def probe_layer(q_last, k, length, scale, *, bos=True):
    """Spectrum of the last prompt block ``q_last [H, 32, D]`` against the committed prefix ``k [KV, length, D]``
    (``length = P0``, a multiple of 32) through the frozen FP8 ``fast_lse`` discovery. Returns (spec, opt tiles)."""
    units, kv = q_last.shape[0], k.shape[0]
    tiles = k10.tile_count(length)
    m0 = (length - BLOCK) // 64
    mandatory = range(m0, tiles)
    assert len(mandatory) == 1, (length, m0, tiles)
    if m0 == 0:
        return dict(m0=0, tiles=tiles, units=units), 0
    f8 = k10.FP8Keys(kv, length + 64, k.shape[2], k.device).extend(k, 64 * m0)
    lm = torch.empty((units, tiles, 32), device=q_last.device)
    log_mass = k3.fast_lse(q_last, k, f8.buf, f8.chan, scale, m0, length, out=lm)
    bl = k12.bos_logit_reference(q_last, k, scale, units // kv) if bos else None
    spec = sp.spectrum(log_mass, mandatory, m0, tiles=tiles, bos_logit=bl, budgets=probe_budgets(tiles, m0))
    return spec, units * m0


class Probe:
    """Collects ``{layer: spec}`` for one request during its shared prefill (see module docstring)."""

    def __init__(self, scale, bos=True):
        self.scale, self.bos = scale, bos
        self.reset(0)

    def reset(self, p0):
        self.p0, self.specs, self.opt_tiles, self.seconds, self._layer, self._start = p0, {}, 0, 0.0, 0, None

    def on_chunk_layer(self, q, k, start, n):
        """``q [H, n, D]`` rows ``[start, start + n)``; ``k [KV, >= start + n, D]``. Layers arrive in order per chunk."""
        if start != self._start:
            self._start, self._layer = start, 0
        layer = self._layer
        self._layer += 1
        if start + n != self.p0 or self.p0 < 2 * 64:
            return
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        spec, opt = probe_layer(q[:, n - BLOCK:n].contiguous(), k[:, :self.p0], self.p0, self.scale, bos=self.bos)
        torch.cuda.synchronize()
        self.seconds += time.perf_counter() - t0
        self.specs[layer] = spec
        self.opt_tiles += opt


def install_sdar_probe(engine, probe):
    """Wrap ``Engine._prefill_attention`` (instance attribute) to feed ``probe``; returns an uninstall callable."""
    orig = engine._prefill_attention

    def wrapped(q, k, v, start):
        out = orig(q, k, v, start)
        probe.on_chunk_layer(q, k, start, q.shape[1])
        return out
    engine._prefill_attention = wrapped
    return lambda: setattr(engine, "_prefill_attention", orig)


def install_llada_probe(base_module, probe):
    """Wrap ``multi_model_attention.dense_block`` (module attribute, prefill only) to feed ``probe``."""
    orig = base_module.dense_block

    def wrapped(q, k, v, offset, block_size, scale):
        out = orig(q, k, v, offset, block_size, scale)
        probe.on_chunk_layer(q[0], k[0], offset, q.shape[2])
        return out
    base_module.dense_block = wrapped
    return lambda: setattr(base_module, "dense_block", orig)


def probe_public(specs):
    """Compact public summary of the probe (per-layer effective support / residuals; no curves)."""
    keys = ("m0", "tiles", "ess_r2_wmean", "ess_sh_wmean", "k90_wmean", "lamcap@95", "lamcap@97", "lamcap@90",
            "valid_frac", "frac_units_local")
    return {str(l): {k: s.get(k) for k in keys} for l, s in sorted(specs.items())}


def math_ok(x):
    return x is not None and math.isfinite(x)
