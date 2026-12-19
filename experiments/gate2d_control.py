"""Gate 2D (D-081) budget controllers and dLLM-native per-step denoising signals.

A controller owns every budget decision of one request on top of the frozen ``Stable-dLLM`` allocator: at each refresh
of each GLOBAL layer it returns ``(tier, B)`` (``B`` = per-unit optional-tile budget fed to the frozen ``r1_geo_row``
selector with ``quota = min(m0, ceil(B))``, ``cap = min(m0, max(3, ceil(2B)))``, layer total ``K = U quota``; the
balanced intra-layer allocator is untouched), it may request an extra refresh of a layer (escalation) and it observes
the native sampler after every denoising call. Every decision is appended to ``trace``.

Families (all share one rule across the three models; no per-model constant):

* ``Fixed(s)``: the frozen tier (``prefix_budget(tiles, mandatory, s)``) -- bit-exact controls.
* ``SpectrumRule`` (Direction 1): ``B`` from the refresh's own Call-0 spectrum (``gate2d_spectrum.spectrum``) at
  ``layer_refresh`` / ``layer_canvas`` / ``layer_request`` / ``request`` granularity, optionally snapped to the
  discrete tier set.
* ``Escalate`` (Direction 2): start at an aggressive tier and move to a denser tier (forced refresh of every layer at
  the next call) for the rest of the canvas when a native-sampler distress indicator fires.
* ``Combined`` (1 + 2): ``SpectrumRule`` base, ``Escalate`` override (denser of the two).

Per-step signals (``step_stats``) are computed from the canvas logits on the still-masked rows of the INPUT of the call
(SDAR / LLaDA) or from the DG native sampler observation (``dg_step_stats``: entropy-bound acceptance, argmax, top-1
probability); history-relative quantities compare with the previous call of the same canvas on persistent rows.
"""
from __future__ import annotations

import hashlib
import math

from experiments.gate2d_spectrum import TIERS, prefix_budget, snap_budget

FIXED_TIERS = (0.97, 0.95, 0.90, 0.85)


# ================================================================================================ per-step signals
def _hash_list(values):
    return hashlib.sha256(",".join(str(int(v)) for v in values).encode()).hexdigest()[:16]


def step_stats(logits, masked, tau, prev, in_ids=None):
    """SDAR / LLaDA native-M2T step signals. ``logits [Q, V]``, ``masked [Q]`` (still masked in this call's input),
    ``tau`` native acceptance threshold, ``prev`` the previous call's private arrays of the same canvas (or None).
    Returns (public summary, private arrays)."""
    import torch
    lf = logits.float()
    logp = lf - lf.logsumexp(-1, keepdim=True)
    top = logp.topk(2, dim=-1)
    conf = top.values[:, 0].exp()
    p2 = top.values[:, 1].exp()
    x0 = top.indices[:, 0]
    ent = -(logp.exp() * logp).sum(-1)
    m = masked.bool()
    acc = m & (conf > tau)
    host = torch.stack([conf, p2, ent, m.float(), acc.float(), x0.float()]).cpu()
    conf_h, p2_h, ent_h, m_h, acc_h, x0_h = (host[i].tolist() for i in range(6))
    mask_b = [bool(v) for v in m_h]
    acc_b = [bool(v) for v in acc_h]
    x0_i = [int(v) for v in x0_h]
    priv = dict(masked=mask_b, accepted=acc_b, conf=[round(v, 5) for v in conf_h], p2=[round(v, 5) for v in p2_h],
                ent=[round(v, 4) for v in ent_h], x0=x0_i)
    if in_ids is not None:
        priv["in_hash"] = _hash_list(in_ids)
    return summarize_step(priv, prev, tau), priv


def summarize_step(priv, prev, tau):
    """Public per-step summary from the private arrays (also used offline)."""
    mask, acc, conf, ent, p2 = priv["masked"], priv["accepted"], priv["conf"], priv["ent"], priv["p2"]
    idx = [i for i, v in enumerate(mask) if v]
    un = [i for i in idx if not acc[i]]
    n_m, n_a = len(idx), sum(1 for i in idx if acc[i])
    out = dict(n_masked=n_m, n_accept=n_a, forced=int(n_m > 0 and n_a == 0),
               conf_mean=_mean([conf[i] for i in idx]), ent_mean=_mean([ent[i] for i in idx]),
               conf_max_unacc=max([conf[i] for i in un], default=None),
               margin_min_unacc=min([conf[i] - p2[i] for i in un], default=None),
               n_near10=sum(1 for i in un if conf[i] >= tau * 0.9), n_near20=sum(1 for i in un if conf[i] >= tau * 0.8),
               frac_above_half_tau=_mean([float(conf[i] >= 0.5 * tau) for i in un]))
    if prev is not None:
        pm = prev["masked"]
        pers = [i for i in idx if pm[i]]
        out["n_persist"] = len(pers)
        if pers:
            dc = [conf[i] - prev["conf"][i] for i in pers]
            out.update(frac_conf_down=_mean([float(d < 0) for d in dc]), mean_dconf=_mean(dc),
                       frac_ent_up=_mean([float(ent[i] > prev["ent"][i]) for i in pers]),
                       frac_argmax_change=_mean([float(priv["x0"][i] != prev["x0"][i]) for i in pers]),
                       max_conf_drop=max(-d for d in dc))
    return out


def dg_step_stats(accepted, top, prob, prev, canvas_ids=None):
    """DiffusionGemma native entropy-bound sampler observation (``eb_mask``, argmax, top-1 probability; canvas of 256
    rows). Every row is re-sampled every call; ``accepted`` rows are the native commits of this call."""
    import torch
    a = accepted.reshape(-1).bool()
    t = top.reshape(-1)
    p = prob.reshape(-1).float()
    host = torch.stack([a.float(), t.float(), p]).cpu()
    a_h = [bool(v) for v in host[0].tolist()]
    t_h = [int(v) for v in host[1].tolist()]
    p_h = [round(v, 5) for v in host[2].tolist()]
    priv = dict(accepted=a_h, x0=t_h, conf=p_h)
    if canvas_ids is not None:
        priv["in_hash"] = _hash_list(canvas_ids)
    return summarize_dg(priv, prev), priv


def summarize_dg(priv, prev):
    acc, conf = priv["accepted"], priv["conf"]
    n = len(acc)
    un = [i for i in range(n) if not acc[i]]
    pmin_acc = min([conf[i] for i in range(n) if acc[i]], default=None)
    out = dict(n_rows=n, n_accept=sum(acc), conf_mean=_mean(conf), conf_mean_unacc=_mean([conf[i] for i in un]),
               conf_max_unacc=max([conf[i] for i in un], default=None),
               n_conf90_unacc=sum(1 for i in un if conf[i] >= 0.9),
               # fragility in the entropy-bound sampler's own units: unaccepted rows within 10% (relative) of the
               # least-confident accepted row (same relative band as ``n_near10`` for threshold samplers)
               n_near10=sum(1 for i in un if pmin_acc is not None and conf[i] >= 0.9 * pmin_acc))
    if prev is not None:
        out.update(frac_argmax_change=_mean([float(priv["x0"][i] != prev["x0"][i]) for i in range(n)]),
                   frac_conf_down=_mean([float(conf[i] < prev["conf"][i]) for i in range(n)]),
                   mean_dconf=_mean([conf[i] - prev["conf"][i] for i in range(n)]),
                   d_accept=sum(acc) - sum(prev["accepted"]),
                   lost_accept=sum(1 for i in range(n) if prev["accepted"][i] and not acc[i]))
    return out


def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


# ================================================================================================ controllers
class Controller:
    """Base: frozen fixed tier; tracks (canvas, call); logs decisions."""
    family = "fixed"

    def __init__(self, tier=0.95, name=None, refresh_every=4, canary=False):
        self.tier = tier
        self.name = name or f"fix@{int(round(tier * 100))}"
        self.refresh_every, self.canary = refresh_every, canary
        self.reset_request()

    # ---------------------------------------------------------------- lifecycle
    def reset_request(self):
        self.canvas, self.call = 0, 0
        self.trace = []
        self.pending = set()
        self.forced = 0
        self.steps = 0
        self.vetoed = 0                  # scheduled within-canvas layer refreshes held instead (temporal control)
        self.shock = True                # canary verdict of the current call
        self.canary_log = []

    # ---------------------------------------------------------------- temporal (refresh) control
    def veto(self, layer, call, first_layer):
        """True -> hold the layer's current map instead of the frozen scheduled refresh. Only within a canvas
        (call > 1: the canvas geometry is fixed); call 1 of every canvas always refreshes."""
        if call <= 1:
            return False
        if self.refresh_every != 4 and (call - 1) % self.refresh_every != 0:
            self.vetoed += 1
            return True
        if self.canary and layer != first_layer and not self.shock:
            self.vetoed += 1
            return True
        return False

    def on_canary(self, jaccard):
        """Support-shock verdict from the canary layer's fresh vs held keep map (same canvas): refresh the other
        layers only if more than half of the canary's kept support turned over (majority rule, Jaccard < 0.5)."""
        self.shock = jaccard is None or jaccard < 0.5
        self.canary_log.append(dict(c=self.canvas, t=self.call, jaccard=jaccard, shock=self.shock))

    def new_canvas(self):
        self.canvas += 1
        self.call = 0
        self.pending = set()

    def begin_call(self, call):
        self.call = call

    def force_refresh(self, layer, call, scheduled=False):
        """Consume a pending escalation of ``layer``; True only when it adds an unscheduled refresh."""
        if layer in self.pending:
            self.pending.discard(layer)
            if not scheduled:
                self.forced += 1
                return True
        return False

    def on_step(self, st):
        self.steps += 1

    def end_request(self):
        out = {}
        if self.refresh_every != 4 or self.canary:
            out.update(vetoed_layer_refreshes=self.vetoed,
                       canary_checks=len(self.canary_log), canary_shocks=sum(e["shock"] for e in self.canary_log))
        return out

    # ---------------------------------------------------------------- decisions
    def target(self, layer, tiles, m0, spec):
        """(tier, continuous per-unit budget or None)."""
        return self.tier, None

    def choose(self, layer, tiles, m0, spec):
        mand = tiles - m0
        tier, b = self.target(layer, tiles, m0, spec)
        budget = prefix_budget(tiles, mand, tier) if b is None else max(1, min(m0, int(math.ceil(b - 1e-9))))
        self.trace.append(dict(c=self.canvas, t=self.call, l=layer, tier=tier, B=budget, m0=m0))
        return tier, budget

    def describe(self):
        return dict(name=self.name, family=self.family, tier=self.tier)


Fixed = Controller

METRICS = {
    # per-unit budget (tiles) from a refresh spectrum
    "knee": lambda s: s["knee_B"],
    "ess_sh": lambda s: s["ess_sh_wmean"],
    "ess_sh_umax": lambda s: s["ess_sh_umax_wmean"],
    "ess_r2": lambda s: s["ess_r2_wmean"],
    "ess_r2_umax": lambda s: s["ess_r2_umax_wmean"],
    "k90_umax": lambda s: s["k90_umax_wmean"],
    "k95_umax": lambda s: s["k95_umax_wmean"],
    "k80_umax": lambda s: s["k80_umax_wmean"],
}


def metric_budget(metric, spec):
    if metric in METRICS:
        return float(METRICS[metric](spec))
    kind, lv = metric.split("@")                     # xrel@0.2 / xabs@0.1: fraction of U m0 -> per-unit tiles
    return float(spec[f"{kind}@{lv}"]) * spec["m0"]


def equiv_skip(b, tiles, m0):
    """Skip fraction whose frozen budget equals per-unit budget ``b`` at this geometry."""
    return max(0.0, min(0.999, 1 - (b + (tiles - m0)) / tiles))


class SpectrumRule(Controller):
    """Direction 1: per-unit budget from the Call-0 / refresh spectrum (``metric``) at granularity ``gran``;
    ``snap`` -> the sparsest tier in ``[lo, hi]`` whose frozen budget covers it (hardware-friendly discrete tiers)."""
    family = "d1"

    def __init__(self, metric, gran="layer_refresh", snap=True, lo=0.85, hi=0.97, scale=1.0, name=None):
        self.metric, self.gran, self.snap, self.lo, self.hi, self.scale = metric, gran, snap, lo, hi, scale
        super().__init__(tier=None, name=name or f"d1:{metric}:{gran}{'' if snap else ':cont'}")

    def reset_request(self):
        super().reset_request()
        self.held = {}                 # layer -> equivalent skip (layer_request / layer_canvas)
        self.req_skip = None            # request-level skip (request granularity)
        self.first_call = {}            # layer -> equivalent skip at canvas 1 call 1

    def new_canvas(self):
        super().new_canvas()
        if self.gran == "layer_canvas":
            self.held = {}

    def on_step(self, st):
        super().on_step(st)
        if self.gran == "request" and self.req_skip is None and self.first_call:
            sk = sorted(self.first_call.values())
            self.req_skip = sum(sk) / len(sk)              # mean equivalent skip over layers of the first call

    def _skip_from(self, tiles, m0, spec):
        return equiv_skip(self.scale * metric_budget(self.metric, spec), tiles, m0)

    def target(self, layer, tiles, m0, spec):
        if self.gran == "layer_refresh":
            s = self._skip_from(tiles, m0, spec)
        elif self.gran in ("layer_request", "layer_canvas"):
            if layer not in self.held:
                self.held[layer] = self._skip_from(tiles, m0, spec)
            s = self.held[layer]
        elif self.gran == "request":
            if self.req_skip is None:
                s = self._skip_from(tiles, m0, spec)
                self.first_call.setdefault(layer, s)
            else:
                s = self.req_skip
        else:
            raise KeyError(self.gran)
        mand = tiles - m0
        b = max(1.0, (1 - s) * tiles - mand)
        if self.snap:
            tier, _ = snap_budget(b, tiles, mand, TIERS, lo=self.lo, hi=self.hi)
            return tier, None
        lo_b = prefix_budget(tiles, mand, self.hi)
        hi_b = prefix_budget(tiles, mand, self.lo)
        return round(s, 4), min(max(b, lo_b), hi_b)

    def describe(self):
        return dict(super().describe(), metric=self.metric, gran=self.gran, snap=self.snap, lo=self.lo, hi=self.hi,
                    scale=self.scale)


class LayerMinimax(Controller):
    """Direction 1, cross-layer extension of the frozen Theorem 3.3 minimax allocator: the frozen policy takes a global
    top-K over the units of ONE layer (minimizing the layer's max residual score); here the layers of the request are
    treated the same way. From the first refresh of the request (canvas 1 / call 1; every layer starts at the nominal
    tier ``level``) each layer's spectrum gives its minimax residual at every discrete tier (``lamcap@t``: the frozen
    capped selector's max residual score; or ``rmax@t`` realized max residual mass, ``relw@t`` mass-weighted relative
    residual). A greedy water-filling then assigns per-layer tiers that minimize the max residual over layers subject
    to ``sum_l B_l(t_l) <= sum_l B_l(level)`` (start every layer at the sparsest tier, repeatedly move the current
    worst layer one tier denser while the total budget allows). No fitted constant: the total budget is the nominal
    fixed tier's. Applied from the next scheduled refresh (no extra discovery); ``canvas`` granularity re-solves at the
    first call of every canvas. Within each layer the balanced cap = 2B allocator is untouched."""
    family = "d1"

    def __init__(self, level=0.95, gran="request", obj="lamcap", tiers=FIXED_TIERS, budget=None, name=None):
        self.level, self.gran, self.obj, self.mtiers = level, gran, obj, tuple(sorted(tiers, reverse=True))
        self.budget_level = budget if budget is not None else level
        super().__init__(tier=level, name=name or f"d1:mmx:{int(round(level * 100))}:{gran}")

    def reset_request(self):
        super().reset_request()
        self.curves, self.alloc, self.solves = {}, None, 0

    def new_canvas(self):
        super().new_canvas()
        if self.gran == "canvas":
            self.curves = {}

    def _collect(self):
        return self.call == 1 and (self.canvas == 1 or self.gran == "canvas")

    def target(self, layer, tiles, m0, spec):
        if self._collect() and spec:
            self.curves[layer] = {t: (float(spec[f"B@{int(round(t * 100))}"]),
                                      float(spec[f"{self.obj}@{int(round(t * 100))}"]))
                                  for t in self.mtiers + ((self.budget_level,) if self.budget_level not in self.mtiers
                                                          else ())}
        tier = self.alloc.get(layer, self.level) if self.alloc else self.level
        return tier, None

    def on_step(self, st):
        super().on_step(st)
        if self._collect() and self.curves:
            self.alloc = solve_minimax(self.curves, self.mtiers, self.budget_level)
            self.solves += 1

    def end_request(self):
        tiers = list((self.alloc or {}).values())
        return dict(super().end_request(), solves=self.solves,
                    alloc_mean_tier=sum(tiers) / len(tiers) if tiers else None,
                    alloc_hist={str(t): tiers.count(t) for t in self.mtiers})

    def describe(self):
        return dict(super().describe(), level=self.level, budget_level=self.budget_level, gran=self.gran, obj=self.obj,
                    tiers=list(self.mtiers))


def solve_minimax(curves, tiers, budget_level):
    """Greedy discrete minimax water-filling. ``curves[layer][tier] = (B, objective)``; ``tiers`` sparsest first.
    Returns ``{layer: tier}`` with ``sum B <= sum B(budget_level)`` minimizing ``max objective`` (exact for objectives
    non-increasing in B: the max can only fall by upgrading the current argmax layer)."""
    tiers = tuple(sorted(tiers, reverse=True))
    cap = sum(cv[budget_level][0] for cv in curves.values())
    pos = {l: 0 for l in curves}
    total = sum(curves[l][tiers[0]][0] for l in curves)
    while True:
        worst = max(curves, key=lambda l: (curves[l][tiers[pos[l]]][1], -l))
        if pos[worst] + 1 >= len(tiers):
            break
        cost = curves[worst][tiers[pos[worst] + 1]][0] - curves[worst][tiers[pos[worst]]][0]
        if total + cost > cap + 1e-9:
            break
        total += cost
        pos[worst] += 1
    return {l: tiers[pos[l]] for l in curves}


# ------------------------------------------------------------------------------------------------ Direction 2
def indicator_fires(name, st, tau):
    """Native-sampler distress indicators (``st`` = public step summary). Thresholds are expressed in the model's own
    acceptance units (``tau``) or as majorities of persistent rows; no per-model constant."""
    if name == "forced":                       # no masked row above tau: the sampler had to force its top-1 commit
        return bool(st.get("forced"))
    if name == "near":                         # unaccepted masked rows clustered just below tau
        return (st.get("n_near10") or 0) >= 1
    if name == "near_forced":
        return bool(st.get("forced")) and (st.get("n_near20") or 0) >= 1
    if name == "regress":                      # majority of persistent masked rows lost confidence
        return (st.get("n_persist") or 0) >= 2 and (st.get("frac_conf_down") or 0) > 0.5
    if name == "churn":                        # majority of persistent masked rows changed their argmax
        return (st.get("n_persist") or 0) >= 2 and (st.get("frac_argmax_change") or 0) > 0.5
    if name == "near_any":                     # any near-acceptance row (threshold or entropy-bound sampler units)
        return (st.get("n_near10") or 0) >= 1
    if name == "dg_lost":                      # DG: a previously accepted row lost acceptance
        return (st.get("lost_accept") or 0) >= 1
    if name == "never":
        return False
    raise KeyError(name)


class Escalate(Controller):
    """Direction 2: start at ``start``; when ``indicator`` fires after a call, every GLOBAL layer is refreshed at the
    next call at the denser tier ``esc`` and stays there for the rest of the canvas (``scope = canvas``) or request."""
    family = "d2"

    def __init__(self, indicator, start=0.97, esc=0.90, scope="canvas", tau=None, layers=(), patience=1, name=None):
        self.indicator, self.start, self.esc, self.scope, self.tau = indicator, start, esc, scope, tau
        self.layers, self.patience = tuple(layers), patience
        super().__init__(tier=start, name=name or f"d2:{indicator}:{int(start * 100)}->{int(esc * 100)}:{scope}")

    def reset_request(self):
        super().reset_request()
        self.escalated = False
        self.fired = 0
        self.streak = 0
        self.events = []

    def new_canvas(self):
        super().new_canvas()
        if self.scope == "canvas":
            self.escalated = False
        self.streak = 0

    def on_step(self, st):
        super().on_step(st)
        if self.escalated:
            return
        if indicator_fires(self.indicator, st, self.tau):
            self.streak += 1
        else:
            self.streak = 0
        if self.streak >= self.patience:
            self.escalated = True
            self.fired += 1
            self.pending = set(self.layers)
            self.events.append(dict(c=self.canvas, t=self.call))

    def target(self, layer, tiles, m0, spec):
        return (self.esc if self.escalated else self.start), None

    def describe(self):
        return dict(super().describe(), indicator=self.indicator, start=self.start, esc=self.esc, scope=self.scope,
                    patience=self.patience)

    def end_request(self):
        return dict(super().end_request(), escalations=self.fired, forced_refreshes=self.forced)


class Switch(Controller):
    """Direction 2, cost-neutral: the tier of every GLOBAL layer is re-chosen only at the frozen scheduled refreshes
    (calls 1, 5, 9, ... of a canvas; r = 4): the ``alert`` tier if ``indicator`` fired on any call since the previous
    scheduled refresh (carried across canvas boundaries), else the ``calm`` tier. No forced refresh, so the discovery
    cost equals the fixed tiers'; only the kept-tile budget moves. The request starts ``calm``."""
    family = "d2"

    def __init__(self, indicator, calm=0.97, alert=0.90, tau=None, refresh_every=4, name=None):
        self.indicator, self.calm, self.alert, self.tau, self.r = indicator, calm, alert, tau, refresh_every
        super().__init__(tier=calm, name=name or f"d2s:{indicator}:{int(calm * 100)}/{int(alert * 100)}")

    def reset_request(self):
        super().reset_request()
        self.flag, self.cur, self.alerts, self.windows, self.fires = False, self.calm, 0, 0, 0

    def begin_call(self, call):
        super().begin_call(call)
        if (call - 1) % self.r == 0:
            self.cur = self.alert if self.flag else self.calm
            self.windows += 1
            self.alerts += int(self.flag)
            self.flag = False

    def on_step(self, st):
        super().on_step(st)
        if indicator_fires(self.indicator, st, self.tau):
            self.flag = True
            self.fires += 1

    def target(self, layer, tiles, m0, spec):
        return self.cur, None

    def describe(self):
        return dict(super().describe(), indicator=self.indicator, calm=self.calm, alert=self.alert, refresh_every=self.r)

    def end_request(self):
        return dict(super().end_request(), alert_windows=self.alerts, windows=self.windows,
                    indicator_fires=self.fires)


class Combined(Escalate):
    """Direction 1 + 2: ``SpectrumRule`` base tier; Direction-2 escalation forces at least the ``esc`` tier."""
    family = "d12"

    def __init__(self, base, indicator, esc=0.90, scope="canvas", tau=None, layers=(), patience=1, name=None):
        self.base = base
        super().__init__(indicator, start=None, esc=esc, scope=scope, tau=tau, layers=layers, patience=patience,
                         name=name or f"d12:{base.name}+{indicator}->{int(esc * 100)}")

    def reset_request(self):
        super().reset_request()
        if hasattr(self, "base"):
            self.base.reset_request()

    def new_canvas(self):
        super().new_canvas()
        self.base.new_canvas()

    def begin_call(self, call):
        super().begin_call(call)
        self.base.begin_call(call)

    def on_step(self, st):
        super().on_step(st)
        self.base.on_step(st)

    def target(self, layer, tiles, m0, spec):
        tier, b = self.base.target(layer, tiles, m0, spec)
        if not self.escalated:
            return tier, b
        mand = tiles - m0
        be = prefix_budget(tiles, mand, self.esc)
        cur = prefix_budget(tiles, mand, tier) if b is None else b
        return (self.esc, None) if be >= cur else (tier, b)

    def describe(self):
        return dict(Escalate.describe(self), base=self.base.describe())


# ================================================================================================ registry
def build(name, model, layers):
    """Controller for arm ``name`` (Gate 2D grammar). ``layers`` = GLOBAL layer indices of the model. A trailing
    ``:canary`` / ``:r<k>`` on a non-fixed arm adds the temporal refresh control to that controller."""
    from experiments.gate2d_common import THRESHOLD
    tau = THRESHOLD.get(model)
    if not name.startswith("fix@"):
        parts = name.split(":")
        temporal = {}
        while parts and (parts[-1] == "canary" or (parts[-1][:1] == "r" and parts[-1][1:].isdigit())):
            t = parts.pop()
            if t == "canary":
                temporal["canary"] = True
            else:
                temporal["refresh_every"] = int(t[1:])
        if temporal:
            ctrl = build(":".join(parts), model, layers)
            ctrl.name = name
            for k, v in temporal.items():
                setattr(ctrl, k, v)
            return ctrl
    if name.startswith("fix@"):                                 # fix@<s>[:r<k>][:canary]
        parts = name[4:].split(":")
        kw = {}
        for p in parts[1:]:
            if p.startswith("r") and p[1:].isdigit():
                kw["refresh_every"] = int(p[1:])
            elif p == "canary":
                kw["canary"] = True
            else:
                raise KeyError(name)
        return Controller(int(parts[0]) / 100, name=name, **kw)
    if name.startswith("d1:"):                                  # d1:<metric>:<gran>[:cont][:lo=..][:hi=..][:x=..]
        parts = name.split(":")[1:]
        metric, gran = parts[0], parts[1]
        kw = dict(snap=True)
        for p in parts[2:]:
            if p == "cont":
                kw["snap"] = False
            elif p.startswith("lo="):
                kw["lo"] = int(p[3:]) / 100
            elif p.startswith("hi="):
                kw["hi"] = int(p[3:]) / 100
            elif p.startswith("x="):
                kw["scale"] = float(p[2:])
            else:
                raise KeyError(name)
        return SpectrumRule(metric, gran, name=name, **kw)
    if name.startswith("mmx:"):                                 # mmx:<level>[:canvas][:obj=<o>][:b=<budget level>]
        parts = name.split(":")[1:]
        kw = dict(level=int(parts[0]) / 100)
        for p in parts[1:]:
            if p in ("canvas", "request"):
                kw["gran"] = p
            elif p == "x":                                       # extended tier set: easy layers may go sparser
                kw["tiers"] = (0.99, 0.98, 0.97, 0.95, 0.90, 0.85)
            elif p.startswith("obj="):
                kw["obj"] = p[4:]
            elif p.startswith("b="):
                kw["budget"] = int(p[2:]) / 100
            else:
                raise KeyError(name)
        return LayerMinimax(name=name, **kw)
    if name.startswith("d2:"):                                  # d2:<indicator>:<start>-<esc>[:req][:p=<n>]
        parts = name.split(":")[1:]
        ind = parts[0]
        start, esc = (int(x) / 100 for x in parts[1].split("-"))
        scope = "request" if "req" in parts[2:] else "canvas"
        pat = [int(p[2:]) for p in parts[2:] if p.startswith("p=")]
        return Escalate(ind, start=start, esc=esc, scope=scope, tau=tau, layers=layers,
                        patience=pat[0] if pat else 1, name=name)
    if name.startswith("d2s:"):                                 # d2s:<indicator>:<calm>/<alert>
        _, ind, tiers = name.split(":")
        calm, alert = (int(x) / 100 for x in tiers.split("/"))
        return Switch(ind, calm=calm, alert=alert, tau=tau, name=name)
    if name.startswith("d12:"):                                 # d12:<d1 spec>|<indicator>-<esc>
        body, tail = name[4:].split("|")
        base = build("d1:" + body, model, layers)
        ind, esc = tail.split("-")
        return Combined(base, ind, esc=int(esc) / 100, tau=tau, layers=layers, name=name)
    raise KeyError(f"unknown Gate 2D arm {name}")
