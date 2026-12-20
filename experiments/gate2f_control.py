"""Gate 2F (D-085) Workstream 3 controllers: shift-fixed H-MMX on top of Gate 2E's ``HMMX`` (``gate2e_control``).

Grammar (``build``)::

    hmmx@<level>[:c<c>][:probe|:call1|:uni][:rob][:live|:live<pct>][:shuf]

* ``probe`` (default): split solved from the fused prefill probe (``gate2f_fused.FusedProbe``), active from Call 1.
  ``uni``: start at the uniform tier (no probe; DG). ``call1``: Gate 2E timing (solve after Call 1, apply from Call 5).
* ``c<c>``: per-layer bounds ``[b_nom / c, c b_nom]`` (Gate 2E default ``c2``; ``c1.5`` = the tighter, damped split).
* ``rob``: the solver equalizes each layer's mean-unit residual curve (``curve_lam_mean``: the typical head's first
  unselected priority) instead of the worst unit's (``curve_lam`` = Gate 2E).
* ``live``: live refresh-time reallocation. Every refresh round (all layers refresh at Call 1, 5, 9, ... of a canvas;
  ``r = 4``) the policy evaluates each layer's curve on that refresh's own discovery log-mass (no extra discovery);
  when the round is complete the split is re-solved from those decode curves and applied from the next round
  (one-round lag, budget-neutral at every geometry). ``live<pct>``: log-space damping, ``mult = prev^(1-a) new^a``
  with ``a = pct / 100`` (``live`` = ``live100``).
* ``shuf``: Gate 2E placebo (solved budgets dealt to random layers).

Levels 0.95 / 0.97 use exactly Gate 2E's probe budget ladder (allocation parity); 0.98 adds the multiplier ladder
around ``b_nom(0.98)`` (``curve_b_all``). Fixed tiers ``fix@NN`` are the plain Gate 2D controller (no curves; maps
bit-exact with ``geo:2:disc=fast@NN``).
"""
from __future__ import annotations

import math

from experiments import gate2d_control as g2d
from experiments import gate2e_control as e2
from experiments import gate2e_spectrum as sp

PARITY_LEVELS = (0.95, 0.97)


class HMMXF(e2.HMMX):
    family = "hmmx"

    def __init__(self, level=0.97, c_layer=2.0, act="probe", name=None, model=None, shuffle=False, robust=False,
                 live=0.0):
        self.robust, self.live = bool(robust), float(live)
        super().__init__(level=level, c_layer=c_layer, act=act, name=name, model=model, shuffle=shuffle)

    # ---------------------------------------------------------------- curves
    def _keys(self, s):
        alls = self.level not in PARITY_LEVELS and s.get("curve_b_all")
        b = s["curve_b_all"] if alls else s["curve_b"]
        if self.robust:
            lam = s.get("curve_lam_mean_all") if alls else s.get("curve_lam_mean")
        else:
            lam = s["curve_lam_all"] if alls else s["curve_lam"]
        return b, lam

    def reset_request(self):
        self.round_curves, self.live_solves, self.live_shift = {}, 0, []
        super().reset_request()

    def solve(self, specs):
        specs = {l: s for l, s in specs.items() if s.get("curve_b")}
        if not specs:
            return
        curves = {}
        for l, s in specs.items():
            b, lam = self._keys(s)
            if lam is None:
                raise RuntimeError(f"{self.name}: layer {l} spec lacks the robust curve")
            curves[l] = (b, lam)
        lo, hi, total = self.bounds(specs)
        alloc, lam_max, spent = sp.solve_minimax(curves, total, lo, hi)
        if self.shuffle:
            solved = lam_max
            alloc = e2.shuffle_split(alloc, lo, hi)
            lam_max = max(sp.lam_of(curves[l], alloc[l]) for l in curves)
            self._finish(specs, curves, alloc, lam_max, sum(alloc.values()), total, lam_solved=solved, shuffled=True)
            return
        self._finish(specs, curves, alloc, lam_max, spent, total)

    def budgets(self, tiles, m0):
        return sp.candidate_budgets(tiles, m0, self.level)

    # ---------------------------------------------------------------- live reallocation
    def wants_curve(self):
        return self.live > 0 or self.collecting()

    def target(self, layer, tiles, m0, spec):
        if self.live > 0 and spec and spec.get("curve_b"):
            self.round_curves[layer] = spec
        return super().target(layer, tiles, m0, spec)

    def begin_call(self, call):
        if self.live > 0 and self.round_curves:
            need = set(self.alloc0) if self.alloc0 else set(self.round_curves)
            if need <= set(self.round_curves):
                self.live_solve(self.round_curves)
                self.round_curves = {}
        super().begin_call(call)

    def live_solve(self, specs):
        prev_alloc, prev_geo = self.alloc0, self.geo0
        self.solve(specs)
        if self.alloc0 is None:
            return
        self.live_solves += 1
        if prev_alloc is None:
            return
        # previous split mapped to this round's geometry (budget-neutral), for the damping and the shift statistic
        geo = {l: (int(specs[l]["tiles"]), int(specs[l]["m0"])) for l in self.alloc0}
        mapped = {g: e2.map_split(prev_alloc, prev_geo, g[0], g[1], self.level) for g in set(geo.values())}
        prev = {l: mapped[g][l] for l, g in geo.items() if l in prev_alloc}
        if prev:
            self.live_shift.append(sum(abs(math.log(max(self.alloc0[l], 1) / max(prev[l], 1))) for l in prev)
                                   / len(prev))
        if self.live < 1.0 and prev:
            a = self.live
            x = {l: math.exp((1 - a) * math.log(max(prev[l], 1)) + a * math.log(max(self.alloc0[l], 1)))
                 for l in self.alloc0}
            lo, hi, total = self.bounds(specs)
            z = total / sum(x.values())
            x = {l: min(max(v * z, lo[l]), hi[l]) for l, v in x.items()}
            alloc = e2.largest_remainder(x, 1, max(int(specs[l]["m0"]) for l in specs))
            self._store(specs, alloc)

    def end_request(self):
        out = super().end_request()
        if self.live > 0:
            out["live_solves"] = self.live_solves
            out["live_shift_mean"] = (sum(self.live_shift) / len(self.live_shift)) if self.live_shift else None
        return out

    def describe(self):
        return dict(super().describe(), robust=self.robust, live=self.live)


def build(name, model, layers):
    if name.startswith("fix@") and ":" not in name:
        return g2d.Controller(int(name[4:].split("#")[0]) / 100, name=name)
    if name.startswith("hmmx@"):
        parts = name.split(":")
        kw = dict(level=int(parts[0][5:]) / 100)
        for p in parts[1:]:
            if p.startswith("c") and p[1:].replace(".", "", 1).isdigit():
                kw["c_layer"] = float(p[1:])
            elif p in ("call1", "probe", "uni"):
                kw["act"] = p
            elif p == "shuf":
                kw["shuffle"] = True
            elif p == "rob":
                kw["robust"] = True
            elif p.startswith("live"):
                kw["live"] = 1.0 if p == "live" else int(p[4:]) / 100
            else:
                raise KeyError(name)
        if kw.get("act") == "uni" and not kw.get("live"):
            raise KeyError(f"{name}: uni start needs :live (otherwise it is fix@)")
        return HMMXF(name=name, model=model, **kw)
    return e2.build(name, model, layers)
