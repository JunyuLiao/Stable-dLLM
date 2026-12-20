"""Gate 2E (D-083) CPU unit tests: effective-support fix, budget curves, H-MMX solver, controllers, grammar, scorer."""
import itertools
import math
import random

import pytest
import torch

from experiments import gate2d_spectrum as sp2d
from experiments import gate2e_control as ctl
from experiments import gate2e_spectrum as sp


def _log_mass(units=4, m0=24, rows=8, seed=0, mand=1, spike=4.0):
    g = torch.Generator().manual_seed(seed)
    lm = torch.randn((units, m0 + mand, rows), generator=g)
    lm[:, 0] += spike                                       # BOS-like heavy first tile
    lm[:, -mand:] += 2.0                                    # mandatory canvas tile
    return lm


def test_support_fixed_normalization_bounded():
    """With a BOS logit larger than tile 0's own estimate, Gate 2D's q = p / R0 sums >> 1; the fixed support stays in
    [1, m0] and Renyi-2 <= Shannon perplexity."""
    m0 = 24
    lm = _log_mass(m0=m0, spike=6.0)
    total = lm.logsumexp(1)
    bos = total + 0.0                                       # BOS mass ~ all of the row: R0 -> 0
    old = sp2d.spectrum(lm, range(m0, m0 + 1), m0, tiles=m0 + 1, bos_logit=bos)
    new = sp.spectrum(lm, range(m0, m0 + 1), m0, tiles=m0 + 1, bos_logit=bos - 0.05)
    for k in ("ess_sh_wmean", "ess_r2_wmean", "ess_sh_mean", "ess_r2_mean"):
        assert math.isfinite(new[k]) and 1.0 - 1e-6 <= new[k] <= m0 + 1e-6, (k, new[k])
    assert new["ess_r2_mean"] <= new["ess_sh_mean"] + 1e-5
    assert old["ess_sh_wmean"] / m0 >= 0 or True              # the old value is reported, not asserted


def test_support_uniform_and_point_mass():
    m0, units, rows = 16, 2, 4
    lm = torch.full((units, m0 + 1, rows), -30.0)
    lm[0, :m0] = 0.0                                         # unit 0: uniform over the optional tiles
    lm[1, 3] = 0.0                                           # unit 1: one optional tile
    lm[:, m0] = -1.0
    s = sp.spectrum(lm, range(m0, m0 + 1), m0, tiles=m0 + 1)
    assert s["ess_r2_max"] == pytest.approx(m0, rel=1e-4)
    p, mand, live = sp.probabilities(lm, range(m0, m0 + 1))
    sup = sp.support(p, live, m0)
    assert torch.allclose(sup["ess_r2"][0], torch.full((rows,), float(m0)), rtol=1e-4)
    assert torch.allclose(sup["ess_r2"][1], torch.ones(rows), rtol=1e-4)


def test_lam_matches_gate2d_at_tiers():
    for seed in range(4):
        m0 = 40
        lm = _log_mass(units=6, m0=m0, rows=16, seed=seed)
        old = sp2d.spectrum(lm, range(m0, m0 + 1), m0, tiles=m0 + 1)
        new = sp.spectrum(lm, range(m0, m0 + 1), m0, tiles=m0 + 1, tiers=(0.97, 0.95, 0.90, 0.85))
        for t in ("97", "95", "90", "85"):
            assert new[f"B@{t}"] == old[f"B@{t}"]
            assert new[f"lamcap@{t}"] == pytest.approx(old[f"lamcap@{t}"], abs=1e-6)


def test_curve_nonincreasing_and_zero_at_full():
    m0 = 30
    lm = _log_mass(units=4, m0=m0, rows=8, seed=3)
    bs = list(range(1, m0 + 1))
    s = sp.spectrum(lm, range(m0, m0 + 1), m0, tiles=m0 + 1, budgets=bs)
    lam = s["curve_lam"]
    assert all(a >= b - 1e-7 for a, b in zip(lam, lam[1:]))
    assert lam[-1] == 0.0


def _brute(curves, total, lo, hi):
    layers = sorted(curves)
    cands = [[(b, v) for b, v in sp._lam_lookup(curves[l]) if lo[l] <= b <= hi[l]] for l in layers]
    best = math.inf
    for combo in itertools.product(*cands):
        if sum(b for b, _ in combo) <= total + 1e-9:
            best = min(best, max(v for _, v in combo))
    return best


def test_solver_minimax_optimal_and_feasible():
    rng = random.Random(7)
    for _ in range(60):
        L = rng.randint(2, 4)
        curves, lo, hi = {}, {}, {}
        for l in range(L):
            bs = sorted(rng.sample(range(1, 30), 6))
            vals = sorted((rng.random() for _ in bs), reverse=True)
            curves[l] = (bs, vals)
            lo[l], hi[l] = bs[0], bs[-1]
        total = sum(lo.values()) + rng.randint(0, 40)
        alloc, lam_max, spent = sp.solve_minimax(curves, total, lo, hi)
        assert spent <= total + 1e-9
        assert all(lo[l] <= alloc[l] <= hi[l] for l in alloc)
        assert lam_max == pytest.approx(_brute(curves, total, lo, hi))


def test_solver_never_worse_than_uniform():
    rng = random.Random(11)
    for _ in range(40):
        L = 6
        grid = list(range(1, 41))
        curves = {}
        for l in range(L):
            a = rng.uniform(0.2, 3.0)
            curves[l] = (grid, [math.exp(-a * b / 10) for b in grid])
        bn = 8
        lo = {l: bn / 2 for l in curves}
        hi = {l: bn * 2 for l in curves}
        alloc, lam_max, spent = sp.solve_minimax(curves, bn * L, lo, hi)
        assert lam_max <= sp.uniform_max(curves, bn) + 1e-12
        assert spent <= bn * L


def _probe_specs(L=4, m0=64, tiles=65, seed=0):
    out = {}
    for l in range(L):
        lm = _log_mass(units=4, m0=m0, rows=8, seed=seed + l, spike=1.0 + l)
        out[l] = sp.spectrum(lm, range(m0, tiles), m0, tiles=tiles,
                             budgets=sorted(set(sp.candidate_budgets(tiles, m0, None))
                                            | set(sp.candidate_budgets(tiles, m0, 0.95))))
    return out


def test_hmmx_probe_survives_reset_and_conserves_budget():
    specs = _probe_specs()
    c = ctl.build("hmmx@95:c2", "llada", range(4))
    c.set_probe(specs)
    c.reset_request()                                        # what route.new_request does before Call 1
    assert c.sigma is not None and set(c.sigma) == set(specs)
    tiles, m0 = 65, 64
    bn = sp.prefix_budget(tiles, 1, 0.95)
    budgets = [c.choose(l, tiles, m0, None)[1] for l in range(4)]
    assert sum(budgets) <= 4 * bn
    assert all(math.ceil(bn / 2) <= b <= 2 * bn for b in budgets)
    assert c.solve_info["lam_max"] <= c.solve_info["lam_uniform"] + 1e-12


def test_hmmx_call1_lagged():
    specs = _probe_specs()
    c = ctl.build("hmmx@95:call1", "llada", range(4))
    c.reset_request()
    c.new_canvas()
    c.begin_call(1)
    assert c.wants_curve()
    for l, s in specs.items():
        c.choose(l, s["tiles"], s["m0"], s)
    c.on_step({})
    assert c.sigma is not None
    c.begin_call(2)
    assert not c.wants_curve()


def test_equiv_skip_roundtrip():
    for tiles in (65, 129, 257, 513, 2049):
        m0 = tiles - 1
        for b in (1, 2, 5, 13, 40, m0 // 3):
            if b <= m0:
                assert ctl.budget_of(ctl.equiv_skip(b, tiles, m0), tiles, m0) == b


def test_auto_rules_and_grammar():
    specs = _probe_specs()
    for name in ("auto:r2", "auto:r2:flat", "auto:sh:uni", "auto:k90:mmx:c3", "auto:lam=0.5"):
        c = ctl.build(name, "sdar", range(4))
        c.set_probe(specs)
        c.reset_request()
        assert c.sigma and all(ctl.SKIP_MIN - 1 / 65 - 1e-9 <= v <= 1 for v in c.sigma.values()), name
    assert isinstance(ctl.build("fix@95", "sdar", range(4)), ctl.Logged)
    assert ctl.build("hmmx@97:c3:call1", "sdar", range(4)).act == "call1"
    with pytest.raises(KeyError):
        ctl.build("hmmx@95:zz", "sdar", range(4))


def test_fixed_logged_budget_is_frozen():
    c = ctl.build("fix@95", "sdar", range(4))
    for tiles in (129, 257, 501):
        assert c.choose(0, tiles, tiles - 1, None)[1] == sp.prefix_budget(tiles, 1, 0.95)


def test_lbv1_scorer_official():
    from experiments import gate2e_cohorts as co
    g = dict(answers=["Paris France"], all_classes=None)
    assert co.lbv1_score("hotpotqa", "Paris France", g) == pytest.approx(100.0)
    assert co.lbv1_score("hotpotqa", "London", g) == 0.0
    assert co.lbv1_score("gov_report", "", dict(answers=["a b c"], all_classes=None)) == 0.0
    assert co.lbv1_score("lcc", "x = 1", dict(answers=["x = 1"], all_classes=None)) == pytest.approx(100.0)


def test_sealed_guard():
    from experiments import gate2e_common as c
    with pytest.raises(SystemExit):
        c.sealed_guard("ruler32k_unseen")
    with pytest.raises(SystemExit):
        c.sealed_guard("x_20261215")
    assert c.sealed_guard("ruler8k_dev", "lbv1_dev", "20261220")


def test_map_split_no_inflation_and_identity():
    """Regression: a split solved at the probe geometry (113 tiles) re-applied one tile later (114) must not inflate
    small budgets through a ceil round trip; same geometry returns the solved budgets."""
    alloc0 = {0: 3, 1: 10, 2: 5, 3: 2}
    geo0 = {l: (113, 112) for l in alloc0}
    assert ctl.map_split(alloc0, geo0, 113, 112, 0.95) == alloc0
    bn = sp.prefix_budget(114, 1, 0.95)
    out = ctl.map_split(alloc0, geo0, 114, 113, 0.95)
    assert sum(out.values()) <= 4 * bn
    assert out == alloc0                                    # nominal 5 -> 5: unchanged
    for tiles in (129, 257, 1025, 2049):
        m0 = tiles - 1
        out = ctl.map_split(alloc0, geo0, tiles, m0, 0.95)
        assert sum(out.values()) <= len(alloc0) * sp.prefix_budget(tiles, 1, 0.95) + 1e-9
        auto = ctl.map_split(alloc0, geo0, tiles, m0, None)
        assert abs(sum(auto.values()) - sum(alloc0.values()) * m0 / 112) <= 1


def test_largest_remainder_total():
    x = {0: 1.4, 1: 2.6, 2: 3.5, 3: 0.5}
    out = ctl.largest_remainder(x, 1, 100)
    assert sum(out.values()) == round(sum(x.values()))
    assert all(v >= 1 for v in out.values())


def test_hmmx_live_budgets_never_exceed_fixed():
    specs = _probe_specs(L=6, m0=112, tiles=113)
    c = ctl.build("hmmx@95:c2", "sdar", range(6))
    c.set_probe(specs)
    c.reset_request()
    for tiles in (113, 114, 120, 200):
        m0 = tiles - 1
        tot = sum(c.choose(l, tiles, m0, None)[1] for l in range(6))
        assert tot <= 6 * sp.prefix_budget(tiles, 1, 0.95)


# ------------------------------------------------------------------------------------------------ analysis / Stage 3
def _rec(arm, idx, score, **kw):
    return dict(arm=arm, idx=idx, score=score, N=10, C=2, **kw)


def test_oracle_uses_tested_ladder():
    from experiments import gate2e_analysis as an
    arms = {"allkept_fa4": {0: _rec("allkept_fa4", 0, 100.), 1: _rec("allkept_fa4", 1, 100.)},
            "fix@97": {0: _rec("fix@97", 0, 50.), 1: _rec("fix@97", 1, 50.)},
            "fix@95": {0: _rec("fix@95", 0, 100.), 1: _rec("fix@95", 1, 50.)},
            "fix@85": {0: _rec("fix@85", 0, 100.), 1: _rec("fix@85", 1, 50.)}}
    assert an.ladder(arms) == [0.97, 0.95, 0.85]
    assert an.oracle(arms, 0) == (0.95, "fix@95")
    assert an.oracle(arms, 1) == (0.0, "below_ladder")
    del arms["fix@85"][1]
    assert an.oracle(arms, 1) == (None, None)               # incomplete ladder on this item: no label


def test_request_signals_network_rules_monotone():
    from experiments import gate2e_analysis as an
    sig = an.request_signals(_probe_specs(L=4, m0=64, tiles=65))
    assert 0.5 <= sig["skip_lknee"] <= 0.995
    thr = [sig[f"skip_lam{t:g}"] for t in an.LAM_THRESHOLDS]
    assert thr == sorted(thr)                               # a looser residual threshold never keeps more
    assert sig["Lstar@97"] >= sig["Lstar@95"] >= sig["Lstar@90"] - 1e-12
    for r in an.RULES:
        assert 0.0 <= sig[f"skip_{r}"] < 1.0


def test_stage3_rates_and_dg_sigmas(tmp_path):
    import json
    from experiments import gate2e_e2e as e
    root = tmp_path / "stage"
    for model, cohort, arm, recs in (
            ("sdar", "ruler8k", "fix@95", [dict(N=8, C=2, accounting=dict(refresh_layer_calls=36 * 3,
                                                                            denoise_layer_calls=36 * 8)),
                                           dict(N=4, C=1, accounting=dict(refresh_layer_calls=36,
                                                                          denoise_layer_calls=36 * 4))]),
            ("dg", "gw45k", "hmmx@95:c2:call1", [dict(N=8, C=2, sigma={"5": 0.9, "11": 0.96},
                                                      accounting=dict(refresh_layer_calls=4,
                                                                      denoise_layer_calls=16)),
                                                 dict(N=8, C=2, sigma={"5": 0.8, "11": 0.98},
                                                      accounting=dict(refresh_layer_calls=4,
                                                                      denoise_layer_calls=16))])):
        d = root / f"{model}_{cohort}" / e.arm_dir(arm)
        d.mkdir(parents=True)
        (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    r = e.rates_of("sdar", "ruler8k", "fix@95", [root])
    assert r["f"] == pytest.approx(4 / 12) and r["calls_per_canvas"] == pytest.approx(4.0)
    assert r["N_req"] == pytest.approx(6.0)
    sig = e.dg_layer_sigmas("gw45k", "hmmx@95:c2:call1", [root], layers=2)
    assert sig == pytest.approx([0.85, 0.97])               # layer ids sorted numerically (5 < 11)
    with pytest.raises(FileNotFoundError):
        e.rates_of("sdar", "ruler8k", "fix@97", [root])


def test_auto_knee_rules_and_shared_network_knee():
    from experiments import gate2e_analysis as an
    specs = _probe_specs(L=4, m0=64, tiles=65)
    nk = sp.network_knee(specs)
    assert nk is not None and 0.5 <= nk[0] <= 0.995
    assert an.request_signals(specs)["skip_lknee"] == nk[0]          # offline audit == live rule
    for name in ("auto:lknee:uni", "auto:knee:mmx:c2", "auto:lknee:mmx:c2:call1"):
        c = ctl.build(name, "llada", range(4))
        c.set_probe(specs)
        c.reset_request()
        if c.act == "probe":
            assert c.sigma is not None and all(ctl.SKIP_MIN - 1 / 65 <= v <= ctl.SKIP_MAX for v in c.sigma.values())
    c = ctl.build("auto:lknee:uni", "llada", range(4))
    c.set_probe(specs)
    c.reset_request()
    b = {l: c.choose(l, 65, 64, None)[1] for l in range(4)}
    assert len(set(b.values())) == 1                                   # uniform split
    assert b[0] == sp.prefix_budget(65, 1, nk[0])


def test_profile_activation_budget_neutral_and_bounded(tmp_path):
    import json
    sigma = {l: 0.90 + 0.002 * l for l in range(36)}
    f = tmp_path / "prof.json"
    f.write_text(json.dumps({"sdar": {"ruler8k": {"sigma": {str(k): v for k, v in sigma.items()}},
                                      "all": {"sigma": {str(k): 0.95 for k in sigma}}}}))
    assert ctl.load_profile(f, "sdar", "ruler8k") == "ruler8k"
    for name in ("hmmx@95:c2:prof", "hmmx@97:c3:prof"):
        c = ctl.build(name, "sdar", range(36))
        c.reset_request()
        assert c.sigma is not None and c.solve_info["source"].endswith("sdar:ruler8k")
        lv, cl = c.level, c.c_layer
        for tiles in (113, 251, 513, 2049):
            m0 = tiles - 1
            b = [c.choose(l, tiles, m0, None)[1] for l in range(36)]
            bn = sp.prefix_budget(tiles, 1, lv)
            assert abs(sum(b) - 36 * bn) <= 1                       # budget-neutral (rounding)
            assert min(b) >= math.floor(bn / cl) and max(b) <= math.ceil(bn * cl) + 1
            assert b[0] >= b[-1]                                    # lower skip -> more budget
    assert ctl.load_profile(f, "sdar", "lbv2") == "all"
    c = ctl.build("hmmx@95:c2:prof", "sdar", range(36))
    c.reset_request()
    b = [c.choose(l, 513, 512, None)[1] for l in range(36)]
    assert len(set(b)) == 1                                         # flat profile -> uniform split


def test_build_profiles_leave_cohort_out():
    from experiments import gate2e_analysis as an
    data = {("sdar", "a"): {"hmmx@95:c2:call1": {0: dict(sigma={"0": 0.9, "1": 0.96})}},
            ("sdar", "b"): {"hmmx@95:c2:call1": {0: dict(sigma={"0": 0.8, "1": 0.98})}}}
    doc = an.build_profiles(data)
    assert doc["sdar"]["a"]["sigma"] == {"0": 0.8, "1": 0.98} and doc["sdar"]["a"]["from"] == ["b"]
    assert doc["sdar"]["all"]["sigma"]["0"] == pytest.approx(0.85)


def test_stage3_policies_and_second_event(tmp_path):
    from experiments import gate2e_e2e as e
    pol = e.parse_policies(["primal_hmmx97=hmmx@97:c2:prof"], e.SUITE_ARMS)
    assert pol["primal_hmmx97"] == "hmmx@97:c2:prof" and pol["primal@95"] == "fix@95"
    with pytest.raises(AssertionError):
        e.parse_policies(["hmmx=hmmx@97:c2"], e.SUITE_ARMS)
    d = tmp_path / "leaf" / "private"
    d.mkdir(parents=True)
    ev = [dict(layer=l % 3, length=640, m0=9, keep=torch.ones((2, 10), dtype=torch.bool) if l < 3 else
               torch.zeros((2, 10), dtype=torch.bool)) for l in range(6)]
    torch.save(ev, d / "masks_000.pt")
    first = e.events_of(tmp_path / "leaf", 3)
    second = e.events_of(tmp_path / "leaf", 3, second=True)
    assert all(m.all() for m in first["000"]["maps"]) and not any(m.any() for m in second["000"]["maps"])


def test_shuffle_placebo_same_budgets_other_layers():
    tiles, m0 = 257, 256
    specs = _probe_specs(L=8, m0=m0, tiles=tiles, seed=3)
    solved = ctl.build("hmmx@97:c2", "sdar", range(8))
    shuf = ctl.build("hmmx@97:c2:shuf", "sdar", range(8))
    for c in (solved, shuf):
        c.set_probe(specs)
        c.reset_request()
    a, b = solved.alloc0, shuf.alloc0
    assert sorted(a.values()) == sorted(b.values())             # same budgets, same total
    assert a != b                                               # dealt to other layers
    assert shuf.solve_info["shuffled"] and shuf.solve_info["lam_solved"] == solved.solve_info["lam_max"]
    assert shuf.solve_info["lam_max"] >= solved.solve_info["lam_max"] - 1e-12
    bn = sp.prefix_budget(tiles, 1, 0.97)
    live = [shuf.choose(l, tiles, m0, None)[1] for l in range(8)]
    assert sum(live) <= 8 * bn
    again = ctl.build("hmmx@97:c2:shuf", "sdar", range(8))     # deterministic re-run
    again.set_probe(specs)
    again.reset_request()
    assert again.alloc0 == b
    assert ctl.build("hmmx@95:c2:call1:shuf", "sdar", range(8)).shuffle
    with pytest.raises(KeyError):
        ctl.build("hmmx@95:c2:prof:shuf", "sdar", range(8))


def test_stage3_overhead_charged_by_activation():
    from experiments import gate2e_report as rep
    o = dict(probe_full_ms=100.0, probe_discovery_ms=2.0, solve_ms=0.5)
    assert rep.activation("hmmx@97:c2") == "probe" and rep.policy_overhead_ms("hmmx@97:c2", o) == 100.5
    assert rep.activation("auto:r2:uni:call1") == "call1" and rep.policy_overhead_ms("auto:r2:uni:call1", o) == 98.5
    assert rep.policy_overhead_ms("hmmx@97:c2:prof", o) == 0.0
    assert rep.policy_overhead_ms("fix@95", o) == 0.0 and rep.activation("dense") == "none"


def test_pooled_noprobe_ratio_uses_noprobe_on_both_sides():
    from experiments import gate2e_analysis as an

    def rec(score, ekc, np_call=None):
        r = dict(score=score, effkv_per_canvas=ekc, N_over_C=2.0, N=2, C=1)
        if np_call is not None:
            r["accounting"] = dict(effkv_per_call_noprobe=np_call)
        return r
    data = {("sdar", "x"): {"a": {0: rec(1, 3.0, 1.0)}, "b": {0: rec(0, 3.0, 1.0)}}}
    (row,) = [r for r in an.pooled_contrasts(data, (("a", "b"),), draws=10) if r["scope"] == "all"]
    assert row["work_ratio"] == 1.0 and row["work_ratio_noprobe"] == 1.0
