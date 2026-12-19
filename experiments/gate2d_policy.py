"""Gate 2D (D-081) dynamic-budget policies on top of the frozen ``Stable-dLLM`` serving policies.

``make_policy(base_cls, ctrl)`` subclasses the Gate 2A-1 ``Policy3`` (SDAR / LLaDA: ``gate1_13_policy.Policy113`` with
the frozen Gate 3 ``fast_lse`` discovery + ``select_principled_fast``); ``make_policy_dg(base_cls, ctrl)`` subclasses
the Gate 3 ``Policy3DG``. Each refresh runs the frozen discovery ONCE, computes the zero-extra-pass spectrum of its
log-masses (``gate2d_spectrum.spectrum``), asks the controller for the per-unit budget ``B`` and then calls the frozen
selector exactly as ``Policy3.refresh19`` / ``Policy3DG.refresh`` do (``quota, cap, floor = gate1_13_policy.plan(arm, B,
m0)``; layer total ``K = U quota``; ``cap = min(m0, max(3, ceil(2B)))``). ``event`` adds controller-forced refreshes
(escalation) to the frozen ``r = 4`` schedule. With ``Fixed(s)`` the keep maps equal the frozen ``geo:2:disc=fast@s``
ones bit-for-bit (the route's own budget is asserted equal).

Per refresh the policy logs (``g2d_log``): canvas, call, layer, m0, tiles, chosen tier / B, forced flag, the spectrum
summary and, for within-canvas refreshes, the value of the refresh (stale vs fresh realized residuals and Jaccard).
"""
from __future__ import annotations

import torch

from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10
from experiments import gate1_12_kernels as k12
from experiments import gate1_13_policy as p13
from experiments import gate3_kernels as k3
from experiments import gate2d_spectrum as sp

SPEC_KEYS_LIGHT = None          # all spectrum keys are logged


def _refresh_value(tens, prev, keep, m0, canvas):
    if prev is None or prev[0] != canvas or prev[1].shape[1] != m0:
        return None
    return sp.refresh_value(tens["popt"], tens["r0"], tens["live"], prev[1], keep[:, :m0])


def _spec_tensors(log_mass, mandatory, m0, bos):
    p, mand, live = sp.probabilities(log_mass, mandatory, bos)
    return dict(popt=p[:, :m0], r0=(1 - mand).clamp_min(0), live=live.float())


def make_policy(base_cls, ctrl, layers, *, log=True):
    """SDAR / LLaDA dynamic policy (``refresh19`` contract of ``gate2a1_longbench_runner.make_policy3``)."""

    class DynPolicy(base_cls):
        g2d_ctrl = ctrl
        g2d_first = min(layers)

        def reset_request(self):
            super().reset_request()
            self.g2d_ctrl.reset_request()
            self.g2d_log, self.g2d_prev, self.g2d_forced_calls, self.g2d_vetoed = [], {}, 0, 0

        def new_canvas(self):
            super().new_canvas()
            self.g2d_ctrl.new_canvas()

        def event(self, layer, call):
            kind = super().event(layer, call)
            if layer == self.g2d_first:
                self.g2d_ctrl.begin_call(call)
            if self.g2d_ctrl.force_refresh(layer, call, scheduled=kind is not None):
                self.g2d_forced_calls += 1
                self.g2d_force_now = True
                return "full"
            self.g2d_force_now = False
            if kind is not None and self.g2d_ctrl.veto(layer, call, self.g2d_first):
                self.g2d_vetoed += 1
                return None                                    # hold the layer's current map (no discovery)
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
            spec = sp.spectrum(log_mass, mandatory, m0, tiles=tiles, bos_logit=bos)
            tier, b = ctl.choose(layer, tiles, m0, spec)
            if ctl.family == "fixed":
                assert b == budget, (b, budget, tiles, m0)
            quota, cap, floor = p13.plan(arm, b, m0)
            kw = dict(form=arm.rank, tiles=tiles, mandatory_tiles=mandatory, bos=arm.bos, q=q, k=k, scale=scale,
                      units_per_kv=units // k.shape[0], floor=floor)
            work = k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device)
            keep = k3.select_principled_fast(log_mass, mandatory, cap, units * quota, workspace=work, **kw).clone()
            if log:
                val = None
                if ctl.call > 1:
                    val = _refresh_value(_spec_tensors(log_mass, mandatory, m0, bos), self.g2d_prev.get(layer), keep,
                                         m0, ctl.canvas)
                self.g2d_log.append(dict(c=ctl.canvas, t=ctl.call, l=layer, tier=tier, B=int(b), quota=int(quota),
                                         cap=int(cap), forced=bool(getattr(self, "g2d_force_now", False)),
                                         kept_opt=int(keep[:, :m0].sum()), spec=spec, value=val))
                if ctl.canary and layer == self.g2d_first and ctl.call > 1:
                    ctl.on_canary(val["jaccard"] if val else None)
                self.g2d_prev[layer] = (ctl.canvas, keep[:, :m0].clone())
            p10._record(self, layer, length, m0, b, cap, keep, "full", units, instrument, floor)
            return keep

    DynPolicy.__name__ = DynPolicy.__qualname__ = f"G2DPolicy_{ctrl.name}"
    return DynPolicy


def make_policy_dg(base_cls, ctrl, layers, *, log=True):
    """DiffusionGemma dynamic policy (``refresh`` contract of ``gate3_dg_e2e.fast_policy_class``: units = 16 heads x
    Q128 blocks, BOS phantom column inside the mandatory columns)."""

    class DynPolicyDG(base_cls):
        g2d_ctrl = ctrl
        g2d_first = min(layers)

        def reset_request(self):
            super().reset_request()
            self.g2d_ctrl.reset_request()
            self.g2d_log, self.g2d_prev, self.g2d_forced_calls, self.g2d_vetoed = [], {}, 0, 0

        def new_canvas(self):
            super().new_canvas()
            self.g2d_ctrl.new_canvas()

        def event(self, layer, call):
            kind = super().event(layer, call)
            if layer == self.g2d_first:
                self.g2d_ctrl.begin_call(call)
            if self.g2d_ctrl.force_refresh(layer, call, scheduled=kind is not None):
                self.g2d_forced_calls += 1
                self.g2d_force_now = True
                return "full"
            self.g2d_force_now = False
            if kind is not None and self.g2d_ctrl.veto(layer, call, self.g2d_first):
                self.g2d_vetoed += 1
                return None                                    # hold the layer's current map (no discovery)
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
            spec = sp.spectrum(log_mass, cols, m0, tiles=tiles)
            tier, b = ctl.choose(layer, tiles, m0, spec)
            if ctl.family == "fixed":
                assert b == budget, (b, budget, tiles, m0)
            quota, cap, floor = p13.plan(arm, b, m0)
            work = k10.FloorWorkspace(units, log_mass.shape[1], 128, cap, tiles, q.device)
            keep = k3.select_principled_fast(log_mass, cols, cap, units * quota, form=arm.rank, tiles=tiles,
                                             mandatory_tiles=mandatory, workspace=work, floor=floor).clone()
            if log:
                val = None
                if ctl.call > 1:
                    val = _refresh_value(_spec_tensors(log_mass, cols, m0, None), self.g2d_prev.get(layer), keep, m0,
                                         ctl.canvas)
                self.g2d_log.append(dict(c=ctl.canvas, t=ctl.call, l=layer, tier=tier, B=int(b), quota=int(quota),
                                         cap=int(cap), forced=bool(getattr(self, "g2d_force_now", False)),
                                         kept_opt=int(keep[:, :m0].sum()), spec=spec, value=val))
                if ctl.canary and layer == self.g2d_first and ctl.call > 1:
                    ctl.on_canary(val["jaccard"] if val else None)
                self.g2d_prev[layer] = (ctl.canvas, keep[:, :m0].clone())
            p10._record(self, layer, length, m0, b, cap, keep, "full", units, instrument, floor)
            return keep

    DynPolicyDG.__name__ = DynPolicyDG.__qualname__ = f"G2DPolicyDG_{ctrl.name}"
    return DynPolicyDG
