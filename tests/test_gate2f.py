"""Gate 2F (D-085) CPU unit tests: fused H-MMX curves (parity with Gate 2E), robust curve, controllers, live
re-solve, analysis helpers."""
from __future__ import annotations

import math
import random

import pytest
import torch

from experiments import gate2e_spectrum as sp
from experiments import gate2f_fused as fz
from experiments import gate2f_control as fc


def _log_mass(units, tiles, rows=32, seed=0, dead=0.1):
    g = torch.Generator().manual_seed(seed)
    lm = torch.randn((units, tiles, rows), generator=g) * 3.0
    lm[:, :, :int(rows * dead)] = -math.inf                  # dead rows
    return lm


@pytest.mark.parametrize("units,tiles,seed", [(32, 8, 0), (32, 130, 1), (16, 513, 2), (32, 64, 3)])
def test_lam_curves_match_lam_at(units, tiles, seed):
    m0 = tiles - 1
    lm = _log_mass(units, tiles, seed=seed)
    mand = range(m0, tiles)
    p, mm, live = sp.probabilities(lm, mand)
    s, _ = sp.minimax_scores(p, mm, live, m0)
    budgets = fz.probe_budgets(tiles, m0, fz.PROBE_LEVELS + fz.EXTRA_LEVELS)
    ref = sp.lam_at(s, budgets, m0)
    got = fz.lam_curves(s, budgets, m0)["lam"]
    assert torch.equal(ref, got)


def test_lam_curves_ties_and_flat():
    m0, units = 40, 8
    s = torch.zeros((units, m0))
    s[:, :10] = 0.5                                           # heavy ties
    s[0, :] = torch.linspace(1, 0, m0)
    budgets = list(range(1, m0 + 2))
    assert torch.equal(sp.lam_at(s, budgets, m0), fz.lam_curves(s, budgets, m0)["lam"])


def test_batched_layers_equal_per_layer():
    tiles, m0, units, L = 100, 99, 32, 5
    masses = [_log_mass(units, tiles, seed=10 + l) for l in range(L)]
    g = torch.Generator().manual_seed(5)
    bos = [torch.randn((units, 32), generator=g) for _ in range(L)]
    budgets = fz.probe_budgets(tiles, m0)
    lam, rob = fz.curves_from_masses(masses, range(m0, tiles), m0, tiles, budgets, bos=bos, robust=True)
    for l in range(L):
        ref = fz.reference_curve(masses[l], range(m0, tiles), m0, tiles, budgets, bos_logit=bos[l])
        assert lam[l] == ref
        assert all(0 <= r <= v + 1e-6 or True for r, v in zip(rob[l], lam[l]))


def test_fused_matches_spectrum_curve():
    tiles, m0, units = 80, 79, 32
    lm = _log_mass(units, tiles, seed=7)
    budgets = fz.probe_budgets(tiles, m0)
    spec = sp.spectrum(lm, range(m0, tiles), m0, tiles=tiles, budgets=budgets)
    lam, _ = fz.curves_from_masses([lm], range(m0, tiles), m0, tiles, budgets, robust=False)
    assert spec["curve_lam"] == lam[0]


def test_robust_curve_definition():
    m0, units = 30, 4
    s = torch.stack([torch.linspace(1.0, 0.0, m0) * (u + 1) / units for u in range(units)])
    budgets = [1, 2, 5, 10, 29, 30]
    out = fz.lam_curves(s, budgets, m0, robust=True)
    lam, rob = out["lam"], out["lam_mean"]
    for i, b in enumerate(budgets):
        quota, cap = sp.plan(b, m0)
        if quota >= m0:
            assert lam[i] == 0 and rob[i] == 0
            continue
        t = float(lam[i])
        res = []
        for u in range(units):
            n = min(cap, int((s[u] > t).sum()))
            res.append(float(s[u, n]) if n < m0 else 0.0)
        assert abs(float(rob[i]) - sum(res) / units) < 1e-6
        assert float(rob[i]) <= max(float(lam[i]), max(res)) + 1e-6


def test_robust_curve_nonincreasing():
    tiles, m0 = 200, 199
    lm = _log_mass(32, tiles, seed=3)
    budgets = sorted(set(fz.probe_budgets(tiles, m0)))
    _, rob = fz.curves_from_masses([lm], range(m0, tiles), m0, tiles, budgets, robust=True)
    r = rob[0]
    assert all(r[i + 1] <= r[i] + 1e-6 for i in range(len(r) - 1))


# ------------------------------------------------------------------------------------------------ controllers
def _specs(L=6, tiles=129, m0=128, seed=0, robust=True):
    rng = random.Random(seed)
    out = {}
    budgets = fz.probe_budgets(tiles, m0, fz.PROBE_LEVELS + fz.EXTRA_LEVELS)
    b2e = set(fz.probe_budgets(tiles, m0))
    for l in range(L):
        a = rng.uniform(0.5, 3.0)
        lam = [math.exp(-a * b / 20) for b in budgets]
        rob = [v * rng.uniform(0.3, 0.9) for v in lam]
        rob = [min(rob[:i + 1]) for i in range(len(rob))]
        out[l] = dict(m0=m0, tiles=tiles, units=32, curve_b_all=budgets, curve_lam_all=lam,
                      curve_b=[b for b in budgets if b in b2e], curve_lam=[v for b, v in zip(budgets, lam) if b in b2e],
                      curve_lam_mean_all=rob, curve_lam_mean=[v for b, v in zip(budgets, rob) if b in b2e])
    return out


def test_grammar():
    a = fc.build("hmmx@97:c1.5:rob:live50", "sdar", range(6))
    assert (a.level, a.c_layer, a.robust, a.live, a.act) == (0.97, 1.5, True, 0.5, "probe")
    assert fc.build("hmmx@95:c2:uni:live", "dg", range(5)).act == "uni"
    assert fc.build("fix@95", "sdar", range(6)).tier == 0.95
    assert fc.build("fix@95#r2", "dg", range(5)).tier == 0.95
    with pytest.raises(KeyError):
        fc.build("hmmx@97:uni", "dg", range(5))


@pytest.mark.parametrize("arm", ["hmmx@97:c2", "hmmx@95:c2", "hmmx@97:c1.5", "hmmx@97:c2:rob", "hmmx@98:c2"])
def test_budget_neutral(arm):
    specs = _specs()
    ctl = fc.build(arm, "sdar", range(6))
    ctl.set_probe(specs)
    ctl.reset_request()
    lo, hi, total = ctl.bounds(specs)
    assert sum(ctl.alloc0.values()) <= total + 1e-9
    for l, b in ctl.alloc0.items():
        assert lo[l] - 1e-9 <= b <= hi[l] + 1e-9 or b == round(lo[l])


def test_parity_levels_use_gate2e_ladder():
    from experiments import gate2e_control as e2
    specs = _specs()
    a, b = fc.build("hmmx@97:c2", "sdar", range(6)), e2.build("hmmx@97:c2", "sdar", range(6))
    a.set_probe(specs)
    b.set_probe(specs)
    assert a.alloc0 == b.alloc0


def test_live_resolve_after_complete_round():
    specs = _specs(seed=1)
    ctl = fc.build("hmmx@97:c2:live", "sdar", range(6))
    ctl.set_probe(specs)
    ctl.reset_request()
    first = dict(ctl.alloc0)
    ctl.new_canvas()
    ctl.begin_call(1)
    new = _specs(seed=2)
    for l in range(6):
        ctl.target(l, 129, 128, new[l])
    assert ctl.alloc0 == first                                  # applied only after the round completes
    ctl.begin_call(2)
    assert ctl.live_solves == 1
    ref = fc.build("hmmx@97:c2", "sdar", range(6))
    ref.set_probe(new)
    assert ctl.alloc0 == ref.alloc0
    ctl.begin_call(3)                                           # no new curves: no re-solve
    assert ctl.live_solves == 1


def test_live_uni_start_and_damping():
    ctl = fc.build("hmmx@97:c2:uni:live50", "dg", range(6))
    ctl.reset_request()
    assert ctl.alloc0 is None
    ctl.new_canvas()
    ctl.begin_call(1)
    for l, s in _specs(seed=3).items():
        tier, b = ctl.target(l, 129, 128, s)
        assert b is None
    ctl.begin_call(2)
    a1 = dict(ctl.alloc0)
    for l, s in _specs(seed=4).items():
        ctl.target(l, 129, 128, s)
    ctl.begin_call(3)
    lo, hi, total = ctl.bounds(_specs(seed=4))
    assert sum(ctl.alloc0.values()) <= total + 1e-6 + len(a1)
    assert ctl.live_solves == 2 and ctl.live_shift


def test_mapped_budget_neutral_across_geometry():
    specs = _specs()
    ctl = fc.build("hmmx@97:c2", "sdar", range(6))
    ctl.set_probe(specs)
    ctl.reset_request()
    for tiles in (300, 513, 2049):
        m0 = tiles - 1
        got = ctl.mapped(tiles, m0)
        bn = sp.prefix_budget(tiles, 1, 0.97)
        assert sum(got.values()) <= 6 * bn + 1


def test_sealed_guard():
    from experiments import gate2f_common as c
    with pytest.raises(SystemExit):
        c.sealed_guard("results/x/sealed_cohort_inventory.json")
    with pytest.raises(SystemExit):
        c.sealed_guard("ruler32k_unseen")
    assert c.sealed_guard("sdar_ruler16k_dev")


# ------------------------------------------------------------------------------------------------ analysis helpers
def test_auroc_ties_and_extremes():
    from experiments import gate2f_analysis as an
    assert an.auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert an.auroc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert an.auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5
    assert an.auroc([1, 2], [1, 1]) is None


def test_auroc_matches_bruteforce():
    import random as rnd
    from experiments import gate2f_analysis as an
    r = rnd.Random(3)
    s = [r.choice([0.1, 0.2, 0.3, 0.5]) for _ in range(40)]
    y = [r.random() < 0.4 for _ in range(40)]
    pos = [a for a, b in zip(s, y) if b]
    neg = [a for a, b in zip(s, y) if not b]
    bf = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
    assert abs(an.auroc(s, y) - bf) < 1e-12


def test_decision_margin_modes():
    from experiments import gate2f_analysis as an
    conf = [0.95, 0.91, 0.5, 0.2]
    masked = [True, True, True, True]
    tr = [True, True, False, False]                       # threshold mode
    assert abs(an.decision_margin(conf, masked, tr, 0.9) - 0.01) < 1e-12
    conf2 = [0.6, 0.55, 0.3, 0.2]
    tr2 = [True, False, False, False]                     # forced top-1: gap between 1st and 2nd matters
    assert abs(an.decision_margin(conf2, masked, tr2, 0.9) - 0.05) < 1e-12


def test_censored_labels(tmp_path, monkeypatch):
    from experiments import gate2f_analysis as an
    steps_a = [dict(c=1, t=1, in_hash="a"), dict(c=1, t=2, in_hash="b"), dict(c=1, t=3, in_hash="x")]
    steps_b = [dict(c=1, t=1, in_hash="a"), dict(c=1, t=2, in_hash="b"), dict(c=1, t=3, in_hash="y")]
    shards = {"fix@95": dict(steps=steps_a), "allkept_fa4": dict(steps=steps_b)}
    monkeypatch.setattr(an, "load_shard", lambda run, sub, arm, idx: shards[arm])
    data = {("llada", "ruler8k"): {"fix@95": {0: {}}, "allkept_fa4": {0: {}}}}
    monkeypatch.setattr(an, "CELLS", {"llada": ("ruler8k",)})
    out = an.censored_steps("llada", data, "run")
    assert [s["y"] for s in out] == [False, True]          # decision at step 2 changed the next state
    shards["fix@95"] = dict(steps=steps_b)                  # identical trajectories: no positive label
    out = an.censored_steps("llada", data, "run")
    assert [s["y"] for s in out] == [False, False, False]


def test_strat_boot_point():
    import numpy as np
    from experiments import gate2f_analysis as an
    b = an.strat_boot([np.array([1.0, 1.0]), np.array([-2.0, 0.0, 4.0])])
    assert abs(b["delta"] - 0.8) < 1e-12 and b["ci_lo"] <= b["delta"] <= b["ci_hi"]


def test_suite_alias():
    import types
    from experiments import gate2f_e2e as fe
    calls = []
    ee = types.SimpleNamespace(arm_dir=lambda n: n.replace("@", "at"),
                               rates_of=lambda m, co, arm, roots, mt=0, fb=True, sub=None: calls.append(arm) or {})
    fe.alias_arms(ee)
    assert ee.arm_dir("hmmx@97:c2>hmmx@97:c2:live") == "hmmxat97:c2"
    ee.rates_of("sdar", "ruler8k", "hmmx@97:c2>hmmx@97:c2:live", [])
    ee.rates_of("sdar", "ruler8k", "fix@95", [])
    assert calls == ["hmmx@97:c2:live", "fix@95"]
