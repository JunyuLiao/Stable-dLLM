"""Gate 2D (D-081) CPU unit tests: spectrum vs the frozen FP64 reference, controllers, step signals, grammar, guards."""
import math

import pytest
import torch

from experiments import gate2d_common as c
from experiments import gate2d_control as ctl
from experiments import gate2d_spectrum as sp


def _inputs(seed=0, U=8, W=40, R=32, m0=38, D=16):
    g = torch.Generator().manual_seed(seed)
    lm = torch.randn(U, W, R, generator=g, dtype=torch.float64) * 3
    lm[:, :3] += 4
    q = torch.randn(U, R, D, generator=g)
    k = torch.randn(2, 64 * W, D, generator=g)
    return lm, q, k, range(m0, W), m0


def test_minimax_scores_match_frozen_reference():
    from experiments import gate1_12_kernels as k12
    from experiments import gate1_13_kernels as k13
    for seed in range(3):
        lm, q, k, mand, m0 = _inputs(seed)
        bos = k12.bos_logit_reference(q, k, 0.25, 4)
        inter = k13.principled_intermediates(lm, mand, m0, bos_logit=bos)
        ref = k13.form_scores(inter, "r1_geo_row").double()
        p, md, live = sp.probabilities(lm, mand, bos)
        s, order, res, r0 = sp.minimax_scores(p, md, live, m0)
        assert torch.equal(order, inter["ids"])
        assert float((s.double() - ref).abs().max()) < 1e-5


def test_lambda_curve_selection_equals_frozen_top_k():
    from experiments import gate1_12_kernels as k12
    from experiments import gate1_13_kernels as k13
    lm, q, k, mand, m0 = _inputs(1)
    bos = k12.bos_logit_reference(q, k, 0.25, 4)
    p, md, live = sp.probabilities(lm, mand, bos)
    s, _, _, _ = sp.minimax_scores(p, md, live, m0)
    curve = sp.lambda_curve(s)
    assert curve.numel() == s.numel() + 1 and float(curve[-1]) == 0.
    assert bool((curve[:-1] >= curve[1:]).all())
    for K in (3, 40, 150):
        keep = k13.principled_reference(lm.float(), mand, m0, K, form="r1_geo_row", tiles=lm.shape[1],
                                        mandatory_tiles=mand, bos=True, q=q, k=k, scale=0.25, units_per_kv=4)
        mine = (s >= curve[K - 1]).sum(1)
        assert keep[:, :m0].sum(1).tolist() == mine.tolist()


def test_spectrum_fields_and_knee():
    lm, q, k, mand, m0 = _inputs(2)
    out = sp.spectrum(lm.float(), mand, m0, tiles=lm.shape[1])
    assert 0 <= out["knee_x"] <= 1 and out["knee_K"] == round(out["knee_x"] * out["units"] * m0)
    assert out["lam0"] > 0 and 0 <= out["knee_y"] <= 1
    for t in sp.TIERS:
        tag = f"{int(round(t * 100))}"
        assert out[f"lamcap@{tag}"] >= out[f"lam@{tag}"] - 1e-6        # the cap can only hurt the minimax value
        assert out[f"B@{tag}"] == sp.prefix_budget(lm.shape[1], lm.shape[1] - m0, t)
    assert out["ess_r2_wmean"] <= out["ess_sh_wmean"] + 1e-4            # Renyi-2 <= Shannon perplexity
    assert out["k50_wmean"] <= out["k90_wmean"] <= out["k95_wmean"]


def test_knee_sharp_vs_diffuse():
    """A sharp (one dominant tile) layer gets a much smaller knee budget than a diffuse one."""
    U, W, R, m0 = 4, 202, 8, 200
    sharp = torch.full((U, W, R), -8.0)
    sharp[:, 7] = 6.0
    sharp[:, m0:] = 2.0
    diffuse = torch.zeros((U, W, R))
    diffuse[:, m0:] = 2.0
    a = sp.spectrum(sharp, range(m0, W), m0, tiles=W)
    b = sp.spectrum(diffuse, range(m0, W), m0, tiles=W)
    assert a["knee_x"] < 0.05 and a["knee_gain"] > 0.9
    # perfectly diffuse layer: the normalized minimax curve is the diagonal, so the knee is ill-posed (gain ~ 0, its
    # location arbitrary); the knee gain, not its location, carries the structure signal
    assert b["knee_gain"] < 0.05
    assert a["ess_sh_wmean"] < 5 and b["ess_sh_wmean"] > 150


def test_prefix_budget_and_snap():
    from experiments.gate1_bvsa_selectors import prefix_budget as frozen
    for tiles in (17, 500, 2047):
        for s in sp.TIERS:
            assert sp.prefix_budget(tiles, 1, s) == frozen(tiles, 1, s)
    t, b = sp.snap_budget(10.0, 500, 1, lo=0.85, hi=0.97)
    assert b >= 10 and t in sp.TIERS
    t2, b2 = sp.snap_budget(1e6, 500, 1, lo=0.85, hi=0.97)
    assert t2 == 0.85
    t3, _ = sp.snap_budget(0.5, 500, 1, lo=0.85, hi=0.97)
    assert t3 == 0.97
    assert ctl.equiv_skip(sp.prefix_budget(500, 1, 0.95), 500, 499) == pytest.approx(1 - 25 / 500, abs=1e-9)


def test_plan_matches_frozen():
    from experiments import gate1_13_policy as p13
    arm = p13.parse_arm113("geo:2:disc=fast")
    for b in (1, 2, 7, 25, 100):
        for m0 in (5, 499, 2000):
            assert sp.plan(b, m0) == p13.plan(arm, b, m0)[:2]


def test_fixed_controller():
    f = ctl.build("fix@95", "sdar", range(36))
    tier, b = f.choose(3, 500, 499, {})
    assert tier == 0.95 and b == sp.prefix_budget(500, 1, 0.95)
    assert f.family == "fixed" and not f.force_refresh(3, 2)


def test_spectrum_rule_granularities():
    spec = dict(knee_B=40.0, m0=499)
    r = ctl.build("d1:knee:layer_refresh", "sdar", range(36))
    t, b = r.choose(0, 500, 499, spec)
    assert t in sp.TIERS and b == sp.prefix_budget(500, 1, t) and b >= 40
    req = ctl.build("d1:knee:request", "sdar", range(2))
    req.new_canvas()
    req.begin_call(1)
    req.choose(0, 500, 499, dict(knee_B=10.0, m0=499))
    req.choose(1, 500, 499, dict(knee_B=60.0, m0=499))
    req.on_step(dict())
    assert req.req_skip is not None
    t1, _ = req.choose(0, 500, 499, dict(knee_B=1.0, m0=499))
    t2, _ = req.choose(1, 500, 499, dict(knee_B=400.0, m0=499))
    assert t1 == t2                                  # request-level: one tier for all layers after call 1
    held = ctl.build("d1:knee:layer_request", "sdar", range(2))
    a, _ = held.choose(0, 500, 499, dict(knee_B=3.0, m0=499))
    b2, _ = held.choose(0, 600, 599, dict(knee_B=300.0, m0=599))
    assert a == b2                                   # held per layer
    cont = ctl.build("d1:knee:layer_refresh:cont", "sdar", range(2))
    _, bc = cont.choose(0, 500, 499, dict(knee_B=40.0, m0=499))
    assert bc == 40


def test_escalate_forces_each_layer_once():
    e = ctl.build("d2:forced:97-90", "sdar", (0, 1, 2))
    e.reset_request()
    e.new_canvas()
    e.begin_call(1)
    assert e.choose(0, 500, 499, {})[0] == 0.97
    e.on_step(dict(forced=0))
    assert not e.escalated
    e.on_step(dict(forced=1))
    assert e.escalated
    e.begin_call(3)
    assert [e.force_refresh(l, 3) for l in (0, 1, 2)] == [True, True, True]
    assert [e.force_refresh(l, 4) for l in (0, 1, 2)] == [False, False, False]
    assert e.choose(0, 500, 499, {})[0] == 0.90
    e.new_canvas()
    assert not e.escalated and e.choose(0, 500, 499, {})[0] == 0.97
    # a pending escalation that coincides with a scheduled refresh is consumed without an extra refresh
    e.on_step(dict(forced=1))
    assert not e.force_refresh(0, 5, scheduled=True) and not e.force_refresh(0, 6)


def test_combined_takes_denser():
    cmb = ctl.build("d12:knee:layer_refresh|forced-85", "sdar", (0,))
    cmb.reset_request()
    cmb.new_canvas()
    t0, _ = cmb.choose(0, 500, 499, dict(knee_B=2.0, m0=499))
    assert t0 == 0.97
    cmb.on_step(dict(forced=1))
    t1, _ = cmb.choose(0, 500, 499, dict(knee_B=2.0, m0=499))
    assert t1 == 0.85


def test_step_stats_and_history():
    torch.manual_seed(0)
    V = 50
    logits = torch.randn(4, V)
    logits[0, 3] = 20.          # confident
    masked = torch.tensor([True, True, False, True])
    s1, p1 = ctl.step_stats(logits, masked, 0.9, None, in_ids=[1, 2, 3, 4])
    assert s1["n_masked"] == 3 and s1["n_accept"] == 1 and s1["forced"] == 0 and "frac_conf_down" not in s1
    assert len(p1["in_hash"]) == 16
    logits2 = logits.clone()
    logits2[1] = 0.
    s2, _ = ctl.step_stats(logits2, torch.tensor([False, True, False, True]), 0.9, p1)
    assert s2["n_persist"] == 2 and 0 <= s2["frac_conf_down"] <= 1 and s2["forced"] == 1


def test_dg_step_stats():
    acc = torch.tensor([True, False, True, False])
    top = torch.tensor([5, 6, 7, 8])
    prob = torch.tensor([0.99, 0.95, 0.8, 0.3])
    s1, p1 = ctl.dg_step_stats(acc, top, prob, None, canvas_ids=[1, 2])
    assert s1["n_accept"] == 2 and s1["n_conf90_unacc"] == 1
    s2, _ = ctl.dg_step_stats(torch.tensor([False, False, True, True]), torch.tensor([5, 9, 7, 8]), prob, p1)
    assert s2["lost_accept"] == 1 and s2["frac_argmax_change"] == 0.25


def test_indicators():
    assert ctl.indicator_fires("forced", dict(forced=1), 0.9)
    assert not ctl.indicator_fires("regress", dict(n_persist=1, frac_conf_down=1.0), 0.9)
    assert ctl.indicator_fires("regress", dict(n_persist=3, frac_conf_down=0.7), 0.9)
    with pytest.raises(KeyError):
        ctl.indicator_fires("nope", {}, 0.9)


def test_grammar_and_arm_dirs():
    from experiments.gate2d_runner import arm_dir
    names = ["allkept_fa4", "fix@97", "fix@95", "d1:knee:layer_refresh", "d1:knee:request", "d2:forced:97-90",
             "d2:near:97-90:req", "d12:knee:layer_refresh|forced-90", "d1:ess_r2:layer_refresh:cont"]
    dirs = [arm_dir(n) for n in names]
    assert len(set(dirs)) == len(dirs) and all("/" not in d and ":" not in d for d in dirs)
    for n in names[1:]:
        assert ctl.build(n, "llada", range(20)).name == n
    with pytest.raises(KeyError):
        ctl.build("geo@95", "sdar", range(36))


def test_guards():
    for ok in c.EXPOSED_COHORTS:
        assert c.sealed_guard(ok)
    for bad in ("ruler32k_unseen", "llada_unseen108", "dg_gw90k", "gw45k_parents", "aime26", "sdar_le32k",
                "ruler4k", "seed 20261215"):
        with pytest.raises(SystemExit):
            c.sealed_guard(bad)
    assert len(c.item_key("sdar", "x")) == 16 and c.item_key("sdar", "x") != c.item_key("llada", "x")


def test_refresh_value():
    U, m0, R = 2, 10, 4
    p = torch.rand(U, m0, R)
    p = p / p.sum(1, keepdim=True) * 0.8
    r0 = torch.full((U, R), 0.8)
    live = torch.ones(U, R)
    old = torch.zeros(U, m0, dtype=torch.bool)
    new = torch.ones(U, m0, dtype=torch.bool)
    v = sp.refresh_value(p, r0, live, old, new)
    assert v["fresh_rmax"] == pytest.approx(0, abs=1e-5) and v["stale_rmax"] == pytest.approx(0.8, abs=1e-5)
    assert v["jaccard"] == 0


def test_solve_minimax_and_layer_minimax():
    tiers = (0.97, 0.95, 0.90, 0.85)
    # layer 0 hard (high residual), layer 1 easy: budget-neutral at 95 moves layer 0 denser, layer 1 sparser
    curves = {0: {0.97: (10, 0.9), 0.95: (20, 0.8), 0.90: (40, 0.6), 0.85: (60, 0.5)},
              1: {0.97: (10, 0.2), 0.95: (20, 0.15), 0.90: (40, 0.1), 0.85: (60, 0.05)}}
    alloc = ctl.solve_minimax(curves, tiers, 0.95)
    assert alloc == {0: 0.95, 1: 0.97}          # moving layer 0 to 0.90 would exceed the 0.95 total
    assert sum(curves[l][t][0] for l, t in alloc.items()) <= 40
    # identical layers: water-filling stays budget-feasible and symmetric up to one tier
    same = {l: dict(curves[0]) for l in range(4)}
    a2 = ctl.solve_minimax(same, tiers, 0.95)
    assert sum(same[l][t][0] for l, t in a2.items()) <= 80
    m = ctl.build("mmx:95", "sdar", range(2))
    assert m.family == "d1" and m.name == "mmx:95"
    m.reset_request()
    m.new_canvas()
    m.begin_call(1)
    spec = lambda o: {**{f"B@{t}": b for t, b in ((97, 10), (95, 20), (90, 40), (85, 60))},  # noqa: E731
                      **{f"lamcap@{t}": v for t, v in zip((97, 95, 90, 85), o)}}
    assert m.choose(0, 500, 499, spec((0.9, 0.8, 0.6, 0.5)))[0] == 0.95          # call 1: nominal tier
    assert m.choose(1, 500, 499, spec((0.2, 0.15, 0.1, 0.05)))[0] == 0.95
    m.on_step({})
    m.begin_call(5)
    assert m.choose(0, 500, 499, {})[0] == 0.95 and m.choose(1, 500, 499, {})[0] == 0.97
    m.new_canvas()
    m.begin_call(1)
    assert m.choose(0, 500, 499, spec((0.1, 0.1, 0.1, 0.1)))[0] == 0.95           # request granularity: held
    assert ctl.solve_minimax({0: curves[0], 1: curves[1]}, tiers, 0.90) == {0: 0.85, 1: 0.97}
    assert ctl.build("mmx:97:canvas:obj=rmax:b=95", "dg", (5, 11)).budget_level == 0.95


def test_switch_cost_neutral():
    sw = ctl.build("d2s:near_any:97/90", "llada", range(3))
    sw.reset_request()
    sw.new_canvas()
    sw.begin_call(1)
    assert sw.choose(0, 500, 499, {})[0] == 0.97
    sw.on_step(dict(n_near10=0))
    sw.begin_call(2)
    sw.on_step(dict(n_near10=2))                   # fires mid-window: no forced refresh, applies at call 5
    assert not sw.force_refresh(0, 3)
    sw.begin_call(5)
    assert sw.choose(0, 500, 499, {})[0] == 0.90
    sw.on_step(dict(n_near10=0))
    sw.begin_call(9)
    assert sw.choose(0, 500, 499, {})[0] == 0.97
    assert sw.end_request() == dict(alert_windows=1, windows=3, indicator_fires=1)
    assert sw.forced == 0


def test_dg_near_fragility():
    acc = torch.tensor([True, True, False, False])
    prob = torch.tensor([0.95, 0.60, 0.56, 0.30])
    s, _ = ctl.dg_step_stats(acc, torch.tensor([1, 2, 3, 4]), prob, None)
    assert s["n_near10"] == 1                      # 0.56 >= 0.9 x 0.60


def test_analysis_helpers():
    from experiments import gate2d_analysis as an
    assert an.auroc([3, 4], [1, 2]) == 1.0 and an.auroc([1], [1]) == 0.5 and an.auroc([], [1]) is None
    assert an.auroc([1, 2], [3, 4]) == 0.0
    s = [dict(in_hash=h) for h in "aabc"]
    d = [dict(in_hash=h) for h in "aaxc"]
    assert an.first_divergence(s, d) == 2
    assert an.first_divergence(s, s) is None
    assert an.first_divergence(s[:3], s) == 3            # identical prefix, different length -> diverged at the end
    from experiments.gate2d_spectrum import prefix_budget
    assert an.snap_rule(1, 500, 499) == 0.97
    assert an.snap_rule(prefix_budget(500, 1, 0.95), 500, 499) == 0.95
    assert an.snap_rule(10 ** 6, 500, 499) == 0.85
    assert an.canvas_calls([dict(c=1), dict(c=1), dict(c=2)]) == [2, 1]


def test_mmx_extended_tiers():
    m = ctl.build("mmx:97:x", "sdar", range(2))
    assert m.mtiers == (0.99, 0.98, 0.97, 0.95, 0.90, 0.85)
    tiers = m.mtiers
    curves = {0: {0.99: (4, 0.95), 0.98: (9, 0.92), 0.97: (14, 0.9), 0.95: (24, 0.8), 0.90: (49, 0.6), 0.85: (74, 0.5)},
              1: {0.99: (4, 0.3), 0.98: (9, 0.25), 0.97: (14, 0.2), 0.95: (24, 0.15), 0.90: (49, 0.1), 0.85: (74, .05)}}
    alloc = ctl.solve_minimax(curves, tiers, 0.97)
    assert alloc == {0: 0.95, 1: 0.99}                    # 24 + 4 <= 28: the hard layer gains, the easy one pays
    from experiments import gate2d_spectrum as sp
    assert 0.99 in sp.TIERS and 0.98 in sp.TIERS


def test_temporal_refresh_control():
    r8 = ctl.build("fix@95:r8", "sdar", range(3))
    assert r8.tier == 0.95 and r8.refresh_every == 8
    assert not r8.veto(1, 1, 0)                       # call 1 of a canvas always refreshes
    assert r8.veto(1, 5, 0) and not r8.veto(1, 9, 0) and r8.veto(2, 13, 0)
    assert r8.end_request()["vetoed_layer_refreshes"] == 2
    can = ctl.build("fix@97:canary", "dg", (5, 11, 17))
    can.reset_request()
    can.new_canvas()
    can.begin_call(5)
    assert not can.veto(5, 5, 5)                      # the canary layer itself always refreshes
    can.on_canary(0.8)                                # stable support: hold the other layers
    assert can.veto(11, 5, 5) and can.veto(17, 5, 5)
    can.begin_call(9)
    can.on_canary(0.3)                                # majority turnover: refresh everyone
    assert not can.veto(11, 9, 5)
    e = can.end_request()
    assert e["vetoed_layer_refreshes"] == 2 and e["canary_checks"] == 2 and e["canary_shocks"] == 1
    plain = ctl.build("fix@95", "sdar", range(3))
    assert not plain.veto(1, 5, 0) and plain.end_request() == {}
    with pytest.raises(KeyError):
        ctl.build("fix@95:bogus", "sdar", range(3))
    from experiments.gate2d_runner import arm_dir
    assert arm_dir("fix@95:r8") != arm_dir("fix@95") and arm_dir("fix@97:canary") != arm_dir("fix@97")


def test_temporal_suffix_on_dynamic_controllers():
    sw = ctl.build("d2s:near_any:97/95:canary", "sdar", range(3))
    assert isinstance(sw, ctl.Switch) and sw.canary and sw.name == "d2s:near_any:97/95:canary"
    sw.reset_request()
    sw.new_canvas()
    sw.begin_call(5)
    sw.on_canary(0.9)
    assert sw.veto(2, 5, 0) and not sw.veto(0, 5, 0)
    assert sw.end_request()["alert_windows"] == 0          # Switch's own end_request (temporal counters on policy)
    m = ctl.build("mmx:95:r8", "dg", (5, 11))
    assert isinstance(m, ctl.LayerMinimax) and m.refresh_every == 8 and m.veto(11, 5, 5)


def test_phase2_buckets():
    from experiments import gate2d_analysis as an
    assert an.bucket(dict(cohort="ruler", task="niah_multikey_2")) == "retrieval"
    assert an.bucket(dict(cohort="ruler", task="fwe")) == "aggregation"
    assert an.bucket(dict(cohort="ruler", task="qa_1")) == "qa"
    assert an.bucket(dict(cohort="lbv2", stratum="long")) == "long"
    assert an.held(dict(vetoed_refreshes=3)) == 3 and an.held(dict(ctrl_vetoed_layer_refreshes=5)) == 5
    assert an.held(dict()) is None


def test_two_way_variance():
    from experiments import gate2d_analysis as an
    d = an.two_way([[1.0, 3.0], [1.0, 3.0]])                  # pure layer effect
    assert abs(d["layer"] - 1) < 1e-12 and abs(d["item"]) < 1e-12
    d = an.two_way([[1.0, 1.0], [5.0, 5.0], [3.0, 3.0]])      # pure item effect
    assert abs(d["item"] - 1) < 1e-12
    assert an.two_way([[2.0, 2.0], [2.0, 2.0]]) is None


def test_temporal_counters_survive_subclass_end_request():
    m = ctl.build("mmx:95:canary", "sdar", range(3))
    m.reset_request()
    m.new_canvas()
    m.begin_call(5)
    m.on_canary(0.9)
    assert m.veto(2, 5, 0)
    e = m.end_request()
    assert e["canary_checks"] == 1 and e["vetoed_layer_refreshes"] == 1 and "solves" in e
    sw = ctl.build("d2s:near_any:97/95:r8", "sdar", range(3))
    sw.reset_request()
    assert sw.veto(1, 5, 0)
    assert sw.end_request()["vetoed_layer_refreshes"] == 1


def test_request_work_and_cap():
    from experiments import gate2d_analysis as an
    r = dict(arm="fix@95", effkv_per_call=0.1, N=200, finish_reason="length")
    assert abs(an.ekr(r) - 20.0) < 1e-12 and an.at_cap(r) == 1.0
    assert an.ekr(dict(arm="allkept_fa4", N=50)) == 50.0
    assert an.at_cap(dict(at_cap=False)) == 0.0 and an.at_cap(dict()) is None


def test_mmx_receipt_counterfactual(tmp_path, monkeypatch):
    from experiments import gate2d_analysis as an

    def spec(lam95, lam90, lam97):
        return {"lamcap@95": lam95, "lamcap@90": lam90, "lamcap@97": lam97, "B@95": 10, "B@90": 20, "B@97": 6,
                "relw@95": 0.3, "relw@90": 0.2, "relw@97": 0.4}
    log = [dict(c=1, t=1, l=0, tier=0.95, spec=spec(0.5, 0.3, 0.6)), dict(c=1, t=1, l=1, tier=0.95, spec=spec(0.2, 0.1, 0.3)),
           dict(c=1, t=5, l=0, tier=0.90, spec=spec(0.5, 0.3, 0.6)), dict(c=1, t=5, l=1, tier=0.97, spec=spec(0.2, 0.1, 0.3))]
    monkeypatch.setattr(an, "subdirs", lambda run: ["sdar_ruler"])
    monkeypatch.setattr(an, "load_recs", lambda run, sub: {"mmx:95": {0: {}}})
    monkeypatch.setattr(an, "shard", lambda run, sub, arm, idx: dict(refresh_log=log))
    monkeypatch.setattr(an.c, "rel", lambda p: "run")
    rows = an.mmx_receipt([tmp_path], arms=("mmx:95",))
    assert len(rows) == 1 and rows[0]["scope"] == "canvas1" and rows[0]["refreshes"] == 1
    assert abs(rows[0]["worst_layer_obj"] - 0.3) < 1e-12 and abs(rows[0]["worst_layer_obj_uniform"] - 0.5) < 1e-12
    assert abs(rows[0]["budget_ratio"] - 26 / 20) < 1e-12


def test_pooling_helpers():
    from experiments import gate2d_analysis as an
    assert an.sign_test(4, 0) == 0.125 and an.sign_test(0, 0) is None and an.sign_test(3, 3) == 1.0
    m, lo, hi = an.cluster_bootstrap([1.0, 1.0, 0.0, 0.0], ["a", "a", "b", "b"], seed=1, reps=2000)
    assert m == 0.5 and 0.0 <= lo <= hi <= 1.0


def test_git_identity_keeps_first_path_intact():
    from experiments import gate2d_common as c
    ident = c.git_identity()
    assert set(ident) >= {"git_commit", "branch", "dirty_tracked", "dirty_tracked_files"}
    assert all(not f.startswith(("GENTS", " ")) for f in ident["dirty_tracked_files"])
