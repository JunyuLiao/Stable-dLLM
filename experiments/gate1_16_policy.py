"""Gate 1.16 policies: Dual-Mode ``R1-Geo(lambda, cap)`` arms on the frozen ``fast_lse`` discovery, one rule for
LLaDA2.2-mini, SDAR-8B-Chat-b32 and DiffusionGemma-26B-A4B.

Arm grammar ``dual:<mode>:<lambda>:<cap law>[:bos=0|1]``:

* ``<mode>`` in ``geo`` (``geo_thr``), ``georen`` (``georen_thr``), ``l4`` (``geo_l4_thr``), ``rms`` (``geo_rms_thr``),
  ``naive`` (``naive_topp``, beta = 0 control), ``rel`` (``rel_topp``, beta = 1 control);
* ``<lambda>`` the explicit threshold (budget-free: the panel's prefix budget is ignored);
* ``<cap law>`` in ``c64``, ``c128``, ``sq4``, ``f15`` (``gate1_16_kernels.cap_of``).

Everything else is the frozen Primal ``geo:2:disc=fast`` path: all-row native-FP8 ``fast_lse`` discovery
(``Policy113.principled_discovery`` / ``Policy113DG.principled_discovery``), exact ``bos_subtract`` (LLaDA / SDAR) or
the bos phantom column (DG), refresh at calls 1, 5, 9, ... (r = 4, inherited from Yuhan's V31 baseline), the
inherited consumer with the exact BOS-0 fold. Only the selector differs: ``gate1_16_kernels.select_threshold``
(per-unit threshold commit, zero ``_floor_commit``) instead of ``select_principled`` (global top-``K``).

In audit (instrumented) mode the policy also logs, per refresh, the layer, canvas, call, optional tiles, kept
optional tiles, cap hits and zero-tile units, aggregated per request into per-layer and per-call skip profiles.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass

import torch

from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10
from experiments import gate1_13_kernels as k13
from experiments import gate1_13_policy as p13
from experiments import gate1_16_kernels as k16

CAP_LAWS = k16.CAP_LAWS
MODE_OF = dict(k16.SHORT)


@dataclass(frozen=True)
class Arm116(p13.Arm113):
    mode: str = "geo_thr"
    lam: float = 0.3
    caplaw: str = "c128"

    @property
    def is_dual(self):
        return self.select == "dual"

    @property
    def is_principled(self):
        return False

    @property
    def is_fsem(self):
        return False

    @property
    def rank(self):
        return self.mode

    def describe(self):
        return dict(asdict(self), gate="1.16", epsilon_used=False, rank=self.mode, budget_free=True,
                    selector="gate1_16_kernels.select_threshold (per-unit threshold commit, zero _floor_commit)",
                    discovery="all-row native FP8 e4m3, single launch, Gate 1.13 fast lse (frozen 146f1750)",
                    query_subsampling=False, cummin_used=False, floor_used=0,
                    refresh="calls 1, 5, 9, ... of each canvas (r = 4)")


def parse_arm116(name):
    """``dual:<mode>:<lambda>:<cap law>[:bos=0|1]``."""
    parts = name.split(":")
    if parts[0] != "dual":
        raise KeyError(f"not a Gate 1.16 dual arm: {name}")
    pos = [p for p in parts[1:] if "=" not in p]
    if len(pos) != 3:
        raise KeyError(f"dual arm needs dual:<mode>:<lambda>:<cap law>, got {name}")
    mode, lam, law = pos
    if mode not in MODE_OF:
        raise KeyError(f"Unknown dual mode {mode}; allowed {sorted(MODE_OF)}")
    if law not in CAP_LAWS:
        raise KeyError(f"Unknown cap law {law}; allowed {CAP_LAWS}")
    extra = dict(disc="fast", floor="0")
    for p in parts[1:]:
        if "=" not in p:
            continue
        key, value = p.split("=", 1)
        if key == "bos":
            extra["bos"] = bool(int(value))
        else:
            raise KeyError(f"Unknown Gate 1.16 arm option {key}")
    lam = float(lam)
    if not (0. <= lam < 100.):
        raise KeyError(f"lambda out of range: {lam}")
    return Arm116(name, select="dual", mode=MODE_OF[mode], lam=lam, caplaw=law, **extra)


def is_dual(name):
    return isinstance(name, str) and name.startswith("dual:")


def parse_any(name):
    """Gate 1.16 dual arms, else the Gate 1.13 grammar (``geo:2:disc=fast`` etc.)."""
    return parse_arm116(name) if is_dual(name) else p13.parse_arm113(name)


def _profile_summary(log):
    """Per-request per-layer / per-call aggregates of the instrumented refresh log."""
    by_layer = defaultdict(lambda: [0., 0., 0, 0, 0])            # kept_opt, opt, cap_hits, zero_units, units
    by_call = defaultdict(lambda: [0., 0., 0, 0, 0])
    for layer, canvas, call, m0, kept, units, hits, zero in log:
        bucket = "c1" if call <= 1 else "c5" if call <= 5 else "c9+"
        for d, key in ((by_layer, str(layer)), (by_call, bucket)):
            s = d[key]
            s[0] += kept
            s[1] += units * m0
            s[2] += hits
            s[3] += zero
            s[4] += units
    fmt = lambda d: {k: dict(optional_skip=1 - v[0] / v[1] if v[1] else 0., kept_optional=v[0], optional=v[1],
                             cap_hit_rate=v[2] / max(v[4], 1), zero_unit_rate=v[3] / max(v[4], 1), units=v[4])
                     for k, v in sorted(d.items())}
    return dict(layer_profile=fmt(by_layer), call_profile=fmt(by_call))


def _instrument(policy, layer, m0, cap, keep, units):
    if m0 <= 0:
        return
    kopt = keep[:, :m0].sum(1)
    policy.dual_log.append((int(layer), int(policy.dual_canvas), int(getattr(policy, "dual_call", 1)), int(m0),
                            float(kopt.sum()), int(units), int((kopt >= cap).sum()) if cap else 0,
                            int((kopt == 0).sum())))


class _DualMixin:
    def reset_request(self):
        super().reset_request()
        self.dual_log = []
        self.dual_canvas = 0
        summary = self.stats.summary
        self.stats.summary = lambda: dict(summary(), **(_profile_summary(self.dual_log) if self.dual_log else {}))

    def new_canvas(self):
        super().new_canvas()
        self.dual_canvas += 1

    def event(self, layer, call):
        self.dual_call = call
        return super().event(layer, call)


class Policy116(_DualMixin, p13.Policy113):
    """LLaDA2.2-mini / SDAR-8B-Chat-b32 Gate 1.16 policy (H query heads x 32 rows; units_per_kv from the shapes)."""

    def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                  instrument=True):
        arm = self.arm
        if not getattr(arm, "is_dual", False):
            keep = super().refresh19(layer, q, k, length, mandatory, budget, scale, discover=discover,
                                     pool_discover=pool_discover, instrument=instrument)
            if instrument:
                _instrument(self, layer, mandatory.start, p13.plan(arm, budget, mandatory.start)[1], keep, q.shape[0])
            return keep
        units = q.shape[0]
        tiles = k10.tile_count(length)
        m0 = mandatory.start
        cap = k16.cap_of(arm.caplaw, m0)
        if m0 == 0:
            keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
            keep[:, mandatory.start:mandatory.stop] = True
            cap = 0
        else:
            log_mass = self.principled_discovery(layer, q, k, length, m0, scale)
            work = self._work(("thr", units, tiles), lambda: k16.ThresholdWorkspace(units, tiles, 32, tiles,
                                                                                   q.device))
            keep = k16.select_threshold(log_mass, mandatory, cap, arm.lam, mode=arm.mode, tiles=tiles,
                                        mandatory_tiles=mandatory, bos=arm.bos, q=q, k=k, scale=scale,
                                        units_per_kv=units // k.shape[0], workspace=work).clone()
        p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, 0)
        if instrument:
            _instrument(self, layer, m0, cap, keep, units)
        return keep


class Policy116DG(_DualMixin, p13.Policy113DG):
    """DiffusionGemma Gate 1.16 policy (units = 16 heads x Q128 blocks, 2 KV heads, bos phantom column)."""

    def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                pool_discover=None, group_discover=None, instrument=True):
        arm = self.arm
        self.dual_call = call
        heads, rows = q.shape[:2]
        units = heads * ((rows + 127) // 128)
        if not getattr(arm, "is_dual", False):
            keep = super().refresh(layer, q, length, mandatory, budget, kind=kind, call=call, eps=eps,
                                   discover=discover, pool_discover=pool_discover, group_discover=group_discover,
                                   instrument=instrument)
            if instrument and getattr(arm, "is_principled", False):
                _instrument(self, layer, mandatory.start, p13.plan(arm, budget, mandatory.start)[1], keep, units)
            return keep
        tiles = k10.tile_count(length)
        m0 = mandatory.start
        cap = k16.cap_of(arm.caplaw, m0)
        if m0 == 0:
            keep = torch.ones((units, tiles), dtype=torch.bool, device=q.device)
            cap = 0
        else:
            log_mass, cols = self.principled_discovery(layer, q, length, mandatory, discover)
            width = log_mass.shape[1]
            if cols.stop != width:                       # bos=0: identity columns end at the tile count
                log_mass = log_mass[:, :cols.stop].contiguous()
                width = cols.stop
            work = self.work.get(("thr", units, width, tiles))
            if work is None:
                work = self.work[("thr", units, width, tiles)] = k16.ThresholdWorkspace(units, width, 128, tiles,
                                                                                        q.device)
            keep = k16.select_threshold(log_mass, cols, cap, arm.lam, mode=arm.mode, tiles=tiles,
                                        mandatory_tiles=mandatory, workspace=work).clone()
        p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, 0)
        if instrument:
            _instrument(self, layer, m0, cap, keep, units)
        return keep
