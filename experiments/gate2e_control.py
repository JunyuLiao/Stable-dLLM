"""Gate 2E (D-083) budget controllers: hierarchical cross-layer minimax (``H-MMX``) with fine bounded layer budgets and
zero-calibration automatic working sparsity (``Auto-H-MMX``), on top of the frozen ``Stable-dLLM`` allocator.

Every controller keeps the Gate 2D contract (``gate2d_control.Controller``: ``choose`` -> ``(tag, B)`` per refresh of
each GLOBAL layer, ``on_step`` after each denoising call). Within a layer the frozen balanced ``cap = 2B`` allocator is
untouched; only the per-layer budget ``B_l`` moves, once per request.

* ``HMMX(level, c_layer, act)``: per request, solve ``min max_l lam_l(b_l)`` s.t. ``sum_l b_l <= sum_l b_nom(level)``
  and ``b_l in [b_nom / c, c b_nom]`` over each layer's evaluated budget curve (``gate2e_spectrum.solve_minimax``).
  ``act = probe``: curves from the prefill probe (the last prompt block's queries against the committed prefix,
  captured during the shared prefill; no extra forward pass), so the split applies from Call 1. ``act = call1``: the
  Gate 2D timing (curves from Call 1 of canvas 1, applied from the next scheduled refresh = Call 5).
* ``Auto(rule, split, c_layer, act)``: no user sparsity level. The rule turns each layer's probe spectrum into a
  per-unit budget target ``t_l`` (``r2``: Renyi-2 effective support ``N_eff^(2)``; ``sh``: Shannon perplexity; ``k90``:
  tiles for 90% of the row's prefix mass; ``lam=<x>``: smallest total with ``Lambda*(K) <= x``). ``split = mmx``
  re-splits the total ``sum_l t_l`` by the H-MMX minimax; ``flat`` uses ``t_l`` per layer directly; ``uni`` gives
  every layer the mean.

The solved per-layer budget is stored as a per-layer equivalent skip ``sigma_l`` (``b_l = prefix_budget(tiles, mand,
sigma_l)`` at the solve geometry) and re-applied at every later refresh, so the per-layer working sparsity is fixed per
request while the context grows.
"""
from __future__ import annotations

import math
import random
import zlib

from experiments import gate2d_control as g2d
from experiments import gate2e_spectrum as sp

SKIP_MIN, SKIP_MAX = 0.50, 0.995          # hardware clamp of any per-layer working sparsity (not a tuned constant)
AUTO_RULES = ("r2", "r2u", "sh", "k90", "k80", "knee", "lknee")


def equiv_skip(b, tiles, m0):
    """Skip ``sigma`` with ``prefix_budget(tiles, tiles - m0, sigma) == b`` at this geometry."""
    return max(0.0, min(0.999999, 1 - (b + (tiles - m0)) / tiles))


def budget_of(sigma, tiles, m0):
    return max(1, min(m0, sp.prefix_budget(tiles, tiles - m0, min(max(sigma, 0.0), 0.999999))))


# Per-model layer profiles for ``hmmx@..:prof`` (``{model: {"sigma": {layer: mean equivalent skip}, "source": str}}``),
# set by the runner from a profile file before a cohort runs (no accuracy labels: mean of Call-1-solved H-MMX splits
# of OTHER cohorts' requests).
PROFILES = {}
PROF_REF = (4097, 4096)                                        # reference geometry of a stored profile split


def set_profile(model, sigma, source):
    PROFILES[model] = dict(sigma={int(k): float(v) for k, v in sigma.items()}, source=source)


def load_profile(path, model, cohort):
    """Set ``model``'s profile from a profile file (``{model: {cohort: {"sigma": .., "items": n, "from": [..]}}}``):
    the entry for ``cohort`` (leave-cohort-out) or, if absent, the model's ``"all"`` entry."""
    import json
    from pathlib import Path as _P
    doc = json.loads(_P(path).read_text())[model]
    key = cohort if cohort in doc else "all"
    set_profile(model, doc[key]["sigma"], f"{_P(path).name}:{model}:{key}")
    return key


def profile_split(sigma, level, c_layer, ref=PROF_REF):
    """Budget-neutral integer split at the reference geometry: multipliers ``budget_of(sigma_l) / mean`` clamped to
    ``[1/c, c]``, scaled to ``L * b_nom(level)``, largest-remainder rounded."""
    tiles, m0 = ref
    bn = sp.prefix_budget(tiles, tiles - m0, level)
    raw = {l: float(budget_of(s_, tiles, m0)) for l, s_ in sigma.items()}
    mean = sum(raw.values()) / len(raw)
    mult = {l: min(max(v / mean, 1 / c_layer), c_layer) for l, v in raw.items()}
    for _ in range(50):                                      # renormalize the clamped multipliers to mean 1
        z = sum(mult.values()) / len(mult)
        mult = {l: min(max(v / z, 1 / c_layer), c_layer) for l, v in mult.items()}
        if abs(sum(mult.values()) / len(mult) - 1) < 1e-9:
            break
    return largest_remainder({l: bn * m for l, m in mult.items()}, 1, m0)


def largest_remainder(x, lo, hi):
    """Integer budgets ``{l: b_l}`` with ``sum b_l = round(sum x_l)`` (floors, then +1 to the largest fractional parts;
    ties -> lower layer), each clamped to ``[lo, hi]``."""
    target = int(round(sum(x.values())))
    fl = {l: math.floor(v + 1e-9) for l, v in x.items()}
    rem = target - sum(fl.values())
    for l in sorted(x, key=lambda l: (-(x[l] - fl[l]), l))[:max(rem, 0)]:
        fl[l] += 1
    out = {l: int(min(max(v, lo), hi)) for l, v in fl.items()}
    excess = sum(out.values()) - max(target, len(out) * lo)
    while excess > 0:                                      # a lower clamp added tiles: take them from the largest
        l = max((l for l in out if out[l] > lo), key=lambda l: (out[l], -l), default=None)
        if l is None:
            break
        out[l] -= 1
        excess -= 1
    return out


def map_split(alloc0, geo0, tiles, m0, level=None):
    """Budgets of a split solved at geometry ``geo0[l] = (tiles0, m00)`` re-applied at ``(tiles, m0)``.

    With a nominal ``level`` (H-MMX): ``x_l = (b_l0 / b_nom(geo0_l)) * b_nom(tiles, m0)``, so the per-refresh total
    never exceeds the fixed tier's (``sum_l b_l0 <= sum_l b_nom(geo0_l)``). Without (auto): proportional to the optional
    tile count, ``x_l = b_l0 * m0 / m00``. Largest-remainder rounding keeps the total; a ceil round trip through an
    equivalent skip would inflate small budgets (e.g. 3 -> 4 tiles at 8K)."""
    if level is not None:
        bn = sp.prefix_budget(tiles, tiles - m0, level)
        x = {l: alloc0[l] / sp.prefix_budget(g[0], g[0] - g[1], level) * bn for l, g in geo0.items()}
    else:
        x = {l: alloc0[l] * m0 / g[1] for l, g in geo0.items()}
    return largest_remainder(x, 1, m0)


def rule_target(rule, spec):
    """Per-unit budget target of one layer's spectrum under an auto rule (activity-weighted over rows and units)."""
    key = {"r2": "ess_r2_wmean", "r2u": "ess_r2_umax_wmean", "sh": "ess_sh_wmean", "k90": "k90_wmean",
           "k80": "k80_wmean", "knee": "knee_B"}[rule]
    return float(spec[key])


def shuffle_split(alloc, lo, hi):
    """Placebo for the minimax targeting: the solved per-layer budgets dealt to the layers in a random order (seeded by
    the split itself, so a re-run is identical). Keeps the total and the spread of budgets; only which layer gets which
    budget changes. Per-layer bounds are re-applied (all layers of one request share a geometry, so they normally
    bind nowhere); a clamp can only lower the total."""
    layers = sorted(alloc)
    vals = [alloc[l] for l in layers]
    random.Random(zlib.crc32(repr(sorted(alloc.items())).encode())).shuffle(vals)
    return {l: int(min(max(v, math.ceil(lo[l] - 1e-9)), math.floor(hi[l] + 1e-9))) for l, v in zip(layers, vals)}


class HMMX(g2d.Controller):
    family = "hmmx"
    shuffle = False

    def __init__(self, level=0.95, c_layer=2.0, act="probe", name=None, model=None, shuffle=False):
        self.level, self.c_layer, self.act, self.model, self.shuffle = level, float(c_layer), act, model, bool(shuffle)
        super().__init__(tier=level, name=name or f"hmmx@{int(round(level * 100))}:c{c_layer:g}:{act}")

    # ---------------------------------------------------------------- lifecycle
    def reset_request(self):
        """New request: the probe spectra (set before ``generate`` by ``set_probe``) survive the reset and are solved
        here, so a probe-activated split is in place before Call 1."""
        super().reset_request()
        self.curves, self.sigma, self.solve_info, self.alloc0, self.geo0, self._bcache = {}, None, None, None, None, {}
        specs = getattr(self, "probe_specs", None)
        if self.act == "probe" and specs:
            self.solve(specs)
        elif self.act == "prof":
            prof = PROFILES.get(self.model)
            if prof is None:
                raise RuntimeError(f"{self.name}: no layer profile set for {self.model}")
            alloc = profile_split(prof["sigma"], self.level, self.c_layer)
            self.alloc0, self.geo0, self._bcache = alloc, {l: PROF_REF for l in alloc}, {}
            self.sigma = {l: equiv_skip(alloc[l], *PROF_REF) for l in alloc}
            self.solve_info = dict(source=prof["source"], spent=sum(alloc.values()), n_layers=len(alloc),
                                   mult_min=min(alloc.values()) / (sum(alloc.values()) / len(alloc)),
                                   mult_max=max(alloc.values()) / (sum(alloc.values()) / len(alloc)),
                                   sigma_mean=sum(self.sigma.values()) / len(self.sigma), canvas=0, call=0)

    def collecting(self):
        return self.act == "call1" and self.canvas == 1 and self.call == 1 and self.sigma is None

    def wants_curve(self):
        return self.collecting()

    def budgets(self, tiles, m0):
        return sp.candidate_budgets(tiles, m0, self.level)

    # ---------------------------------------------------------------- solve
    def nominal(self, tiles, m0):
        return sp.prefix_budget(tiles, tiles - m0, self.level)

    def bounds(self, specs):
        lo, hi, total = {}, {}, 0.0
        for l, s in specs.items():
            bn = self.nominal(s["tiles"], s["m0"])
            lo[l] = max(1.0, bn / self.c_layer, sp.prefix_budget(s["tiles"], s["tiles"] - s["m0"], SKIP_MAX))
            hi[l] = min(float(s["m0"]), self.c_layer * bn)
            total += bn
        return lo, hi, total

    def solve(self, specs):
        specs = {l: s for l, s in specs.items() if s.get("curve_b")}
        if not specs:
            return
        curves = {l: (s["curve_b"], s["curve_lam"]) for l, s in specs.items()}
        lo, hi, total = self.bounds(specs)
        alloc, lam_max, spent = sp.solve_minimax(curves, total, lo, hi)
        if self.shuffle:
            solved = lam_max
            alloc = shuffle_split(alloc, lo, hi)
            lam_max = max(sp.lam_of(curves[l], alloc[l]) for l in curves)
            self._finish(specs, curves, alloc, lam_max, sum(alloc.values()), total, lam_solved=solved, shuffled=True)
            return
        self._finish(specs, curves, alloc, lam_max, spent, total)

    def mapped(self, tiles, m0):
        key = (tiles, m0)
        if key not in self._bcache:
            self._bcache[key] = map_split(self.alloc0, self.geo0, tiles, m0, self.map_level())
        return self._bcache[key]

    def map_level(self):
        return self.level

    def _store(self, specs, alloc):
        self.alloc0 = {l: int(alloc[l]) for l in alloc}
        self.geo0 = {l: (int(specs[l]["tiles"]), int(specs[l]["m0"])) for l in alloc}
        self._bcache = {}
        self.sigma = {l: equiv_skip(alloc[l], specs[l]["tiles"], specs[l]["m0"]) for l in alloc}

    def _finish(self, specs, curves, alloc, lam_max, spent, total, **extra):
        self._store(specs, alloc)
        ref = {l: self.nominal(specs[l]["tiles"], specs[l]["m0"]) for l in specs}
        uni = max(sp.lam_of(curves[l], ref[l]) for l in curves)
        self.solve_info = dict(lam_max=lam_max, lam_uniform=uni, spent=spent, total=total,
                               budget_ratio=spent / total if total else None, n_layers=len(alloc),
                               mult_min=min(alloc[l] / ref[l] for l in alloc),
                               mult_max=max(alloc[l] / ref[l] for l in alloc),
                               sigma_mean=sum(self.sigma.values()) / len(self.sigma), canvas=self.canvas,
                               call=self.call, **extra)

    def set_probe(self, specs):
        """Prefill-probe spectra ``{layer: spec}`` (geometry of the last prompt block)."""
        self.probe_specs = dict(specs)
        if self.act == "probe":
            self.solve(self.probe_specs)

    # ---------------------------------------------------------------- per refresh
    def target(self, layer, tiles, m0, spec):
        if self.collecting() and spec and spec.get("curve_b"):
            self.curves[layer] = spec
        if self.alloc0 is not None and layer in self.alloc0:
            return round(self.sigma[layer], 5), self.mapped(tiles, m0)[layer]
        return self.level, None

    def on_step(self, st):
        if self.collecting() and self.curves:
            self.solve(self.curves)
        super().on_step(st)

    def end_request(self):
        out = dict(super().end_request(), solve=self.solve_info)
        if self.sigma:
            out["sigma"] = {str(l): round(v, 5) for l, v in sorted(self.sigma.items())}
        return out

    def describe(self):
        return dict(super().describe(), level=self.level, c_layer=self.c_layer, act=self.act, shuffle=self.shuffle)


class Auto(HMMX):
    """Zero-calibration automatic working sparsity: total from ``rule``, split by ``split``."""
    family = "auto"

    def __init__(self, rule="r2", split="mmx", c_layer=2.0, act="probe", lam=None, name=None):
        self.rule, self.split, self.lam_target = rule, split, lam
        super().__init__(level=0.95, c_layer=c_layer, act=act,
                         name=name or f"auto:{rule}:{split}:c{c_layer:g}:{act}")

    def budgets(self, tiles, m0):
        return sp.candidate_budgets(tiles, m0, None)

    def solve(self, specs):
        specs = {l: s for l, s in specs.items() if s.get("curve_b")}
        if not specs:
            return
        curves = {l: (s["curve_b"], s["curve_lam"]) for l, s in specs.items()}
        bmin = {l: float(sp.prefix_budget(s["tiles"], s["tiles"] - s["m0"], SKIP_MAX)) for l, s in specs.items()}
        bmax = {l: float(sp.prefix_budget(s["tiles"], s["tiles"] - s["m0"], SKIP_MIN)) for l, s in specs.items()}
        if self.rule == "lam":
            # smallest total whose equalized network residual Lambda*(K) <= lam_target (one universal level)
            lo, hi = bmin, bmax
            grid = sorted({b for s in specs.values() for b in s["curve_b"]})
            totals = sorted({b * len(specs) for b in grid})
            chosen = totals[-1]
            for t in totals:
                if sp.solve_minimax(curves, t, lo, hi)[1] <= self.lam_target:
                    chosen = t
                    break
            target = {l: chosen / len(specs) for l in specs}
        elif self.rule == "lknee":
            nk = sp.network_knee(specs)
            g = nk[0] if nk else 0.95
            target = {l: float(sp.prefix_budget(s["tiles"], s["tiles"] - s["m0"], g)) for l, s in specs.items()}
        else:
            target = {l: min(max(rule_target(self.rule, s), bmin[l]), bmax[l]) for l, s in specs.items()}
        total = sum(target.values())
        mean = total / len(target)
        if self.split == "flat":
            alloc = {l: max(1, int(math.ceil(target[l] - 1e-9))) for l in target}
            lam_max = max(sp.lam_of(curves[l], alloc[l]) for l in curves)
            spent = sum(alloc.values())
        elif self.split == "uni":
            b = max(1, int(math.ceil(mean - 1e-9)))
            alloc = {l: min(b, specs[l]["m0"]) for l in target}
            lam_max = max(sp.lam_of(curves[l], alloc[l]) for l in curves)
            spent = sum(alloc.values())
        else:
            lo = {l: max(bmin[l], mean / self.c_layer) for l in target}
            hi = {l: min(bmax[l], self.c_layer * mean) for l in target}
            alloc, lam_max, spent = sp.solve_minimax(curves, total, lo, hi)
        self._finish_auto(specs, curves, alloc, lam_max, spent, total, target)

    def map_level(self):
        return None

    def _finish_auto(self, specs, curves, alloc, lam_max, spent, total, target):
        self._store(specs, alloc)
        mean = max(1, int(math.ceil(total / len(alloc) - 1e-9)))
        uni = max(sp.lam_of(curves[l], mean) for l in curves)
        tiles = {l: specs[l]["tiles"] for l in specs}
        self.solve_info = dict(lam_max=lam_max, lam_uniform=uni, spent=spent, total=total,
                               rule_skip=sum(equiv_skip(target[l], tiles[l], specs[l]["m0"]) for l in target) / len(target),
                               sigma_mean=sum(self.sigma.values()) / len(self.sigma),
                               sigma_min=min(self.sigma.values()), sigma_max=max(self.sigma.values()),
                               n_layers=len(alloc), canvas=self.canvas, call=self.call)

    def target(self, layer, tiles, m0, spec):
        if self.collecting() and spec and spec.get("curve_b"):
            self.curves[layer] = spec
        if self.alloc0 is not None and layer in self.alloc0:
            return round(self.sigma[layer], 5), self.mapped(tiles, m0)[layer]
        return 0.95, None

    def describe(self):
        return dict(super().describe(), rule=self.rule, split=self.split, lam=self.lam_target)


class Logged(g2d.Controller):
    """Fixed tier that also evaluates the budget curve at every Call-1 refresh of every canvas (Stage 1 audit)."""

    def wants_curve(self):
        return self.call == 1

    def budgets(self, tiles, m0):
        return sp.candidate_budgets(tiles, m0, self.tier)


def build(name, model, layers):
    """Gate 2E grammar on top of Gate 2D's (``fix@<s>`` -> ``Logged``):

    * ``hmmx@<level>[:c<c>][:call1|:probe|:prof][:shuf]``  (default ``c2``, probe activation; ``prof`` = Call-1
      active per-model layer profile from ``PROFILES``; ``shuf`` = placebo: the solved budgets dealt to random layers)
    * ``auto:<rule>[:mmx|:flat|:uni][:c<c>][:call1]`` with ``rule`` in ``r2 | r2u | sh | k90 | k80 | knee | lknee | lam=<x>``
    """
    if name.startswith("fix@") and ":" not in name:
        return Logged(int(name[4:]) / 100, name=name)
    if name.startswith("hmmx@"):
        parts = name.split(":")
        kw = dict(level=int(parts[0][5:]) / 100)
        for p in parts[1:]:
            if p.startswith("c") and p[1:].replace(".", "", 1).isdigit():
                kw["c_layer"] = float(p[1:])
            elif p in ("call1", "probe", "prof"):
                kw["act"] = p
            elif p == "shuf":
                kw["shuffle"] = True
            else:
                raise KeyError(name)
        if kw.get("shuffle") and kw.get("act") == "prof":
            raise KeyError(f"{name}: shuf needs a solved split (probe or call1)")
        return HMMX(name=name, model=model, **kw)
    if name.startswith("auto:"):
        parts = name.split(":")[1:]
        kw = {}
        head = parts[0]
        if head.startswith("lam="):
            kw.update(rule="lam", lam=float(head[4:]))
        elif head in AUTO_RULES:
            kw["rule"] = head
        else:
            raise KeyError(name)
        for p in parts[1:]:
            if p in ("mmx", "flat", "uni"):
                kw["split"] = p
            elif p.startswith("c") and p[1:].replace(".", "", 1).isdigit():
                kw["c_layer"] = float(p[1:])
            elif p in ("call1", "probe"):
                kw["act"] = p
            else:
                raise KeyError(name)
        return Auto(name=name, **kw)
    return g2d.build(name, model, layers)
