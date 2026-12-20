"""Gate 2F (D-085) policies: the Gate 2E contract (``gate2e_policy.make_policy`` / ``make_policy_dg``: frozen
discovery once per refresh, frozen ``select_principled_fast`` with ``quota, cap, floor = gate1_13_policy.plan(arm, B,
m0)``), with two changes that never alter a keep map for a given budget:

* the budget curve a controller asks for (``wants_curve``) is evaluated by the fused evaluator
  (``gate2f_fused.curves_from_masses``) on the refresh's own discovery log-mass -- the full Gate 2E spectrum (support
  statistics) is not computed;
* optional WS1 capture (``capture = {}`` on the policy instance): per refresh, the deployable residual estimate of the
  chosen map from the discovery masses (``est_max`` / ``est_mean``: the FP8-estimated attention mass of the optional
  tiles left out, max / mean over live (unit, row)) and the keep map itself (kept on the device for the exact WS1
  instrumentation of later calls).

With a fixed controller the maps equal ``geo:2:disc=fast@s`` bit for bit (the route's own budget is asserted equal).
"""
from __future__ import annotations

import torch

from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10
from experiments import gate1_12_kernels as k12
from experiments import gate1_13_policy as p13
from experiments import gate3_kernels as k3
from experiments import gate2e_spectrum as sp
from experiments import gate2f_fused as fz


def _wants(ctl):
    return bool(getattr(ctl, "wants_curve", lambda: False)())


def curve_spec(ctl, log_mass, mandatory, m0, tiles, units, bos):
    budgets = ctl.budgets(tiles, m0)
    rob = bool(getattr(ctl, "robust", False))
    lam, lam_mean = fz.curves_from_masses([log_mass], mandatory, m0, tiles, budgets,
                                          bos=[bos] if bos is not None else None, robust=rob)
    spec = dict(m0=int(m0), tiles=int(tiles), units=int(units), curve_b=list(budgets), curve_lam=lam[0])
    if rob:
        spec["curve_lam_mean"] = lam_mean[0]
    return spec


def residual_estimate(log_mass, mandatory, m0, keep, bos):
    """FP8-estimated optional mass left out by ``keep`` per live (unit, row): (max, mean) device scalars."""
    p, mand, live = sp.probabilities(log_mass, mandatory, bos)
    miss = (p[:, :m0] * (~keep[:, :m0])[..., None]).sum(1)                    # [U, R]
    livef = live.float()
    mx = (miss * livef).amax()
    mean = (miss * livef).sum() / livef.sum().clamp_min(1)
    return mx, mean


def _log(pol, ctl, layer, tier, b, quota, cap, keep, m0):
    pol.g2d_log.append(dict(c=ctl.canvas, t=ctl.call, l=layer, tier=tier, B=int(b), quota=int(quota), cap=int(cap),
                            kept_opt=int(keep[:, :m0].sum())))


def make_policy(base_cls, ctrl, layers, *, log=True):
    """SDAR / LLaDA (``refresh19`` contract)."""

    class DynPolicy(base_cls):
        g2d_ctrl = ctrl
        g2d_first = min(layers)
        capture = None

        def reset_request(self):
            super().reset_request()
            self.g2d_ctrl.reset_request()
            self.g2d_log = []

        def new_canvas(self):
            super().new_canvas()
            self.g2d_ctrl.new_canvas()

        def event(self, layer, call):
            kind = super().event(layer, call)
            if layer == self.g2d_first:
                self.g2d_ctrl.begin_call(call)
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
            need_bos = arm.bos and (_wants(ctl) or self.capture is not None)
            bos = k12.bos_logit_reference(q, k, scale, units // k.shape[0]) if need_bos else None
            spec = curve_spec(ctl, log_mass, mandatory, m0, tiles, units, bos) if _wants(ctl) else None
            tier, b = ctl.choose(layer, tiles, m0, spec)
            if ctl.family == "fixed":
                assert b == budget, (b, budget, tiles, m0)
            quota, cap, floor = p13.plan(arm, b, m0)
            kw = dict(form=arm.rank, tiles=tiles, mandatory_tiles=mandatory, bos=arm.bos, q=q, k=k, scale=scale,
                      units_per_kv=units // k.shape[0], floor=floor)
            work = k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device)
            keep = k3.select_principled_fast(log_mass, mandatory, cap, units * quota, workspace=work, **kw).clone()
            if self.capture is not None:
                mx, mean = residual_estimate(log_mass, mandatory, m0, keep, bos)
                self.capture[layer] = dict(est_max=mx, est_mean=mean, keep=keep, m0=m0, tiles=tiles, B=int(b),
                                           c=ctl.canvas, t=ctl.call)
            if log:
                _log(self, ctl, layer, tier, b, quota, cap, keep, m0)
            p10._record(self, layer, length, m0, b, cap, keep, "full", units, instrument, floor)
            return keep

    DynPolicy.__name__ = DynPolicy.__qualname__ = f"G2FPolicy_{ctrl.name}"
    return DynPolicy


def make_policy_dg(base_cls, ctrl, layers, *, log=True):
    """DiffusionGemma (``refresh`` contract; units = 16 heads x Q128 blocks, BOS phantom column)."""

    class DynPolicyDG(base_cls):
        g2d_ctrl = ctrl
        g2d_first = min(layers)

        def reset_request(self):
            super().reset_request()
            self.g2d_ctrl.reset_request()
            self.g2d_log = []

        def new_canvas(self):
            super().new_canvas()
            self.g2d_ctrl.new_canvas()

        def event(self, layer, call):
            kind = super().event(layer, call)
            if layer == self.g2d_first:
                self.g2d_ctrl.begin_call(call)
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
            spec = curve_spec(ctl, log_mass, cols, m0, tiles, units, None) if _wants(ctl) else None
            tier, b = ctl.choose(layer, tiles, m0, spec)
            if ctl.family == "fixed":
                assert b == budget, (b, budget, tiles, m0)
            quota, cap, floor = p13.plan(arm, b, m0)
            work = k10.FloorWorkspace(units, log_mass.shape[1], 128, cap, tiles, q.device)
            keep = k3.select_principled_fast(log_mass, cols, cap, units * quota, form=arm.rank, tiles=tiles,
                                             mandatory_tiles=mandatory, workspace=work, floor=floor).clone()
            if log:
                _log(self, ctl, layer, tier, b, quota, cap, keep, m0)
            p10._record(self, layer, length, m0, b, cap, keep, "full", units, instrument, floor)
            return keep

    DynPolicyDG.__name__ = DynPolicyDG.__qualname__ = f"G2FPolicyDG_{ctrl.name}"
    return DynPolicyDG
