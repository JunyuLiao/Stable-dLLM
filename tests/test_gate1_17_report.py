"""Gate 1.17 report tests (CPU): pre-registered Wave 2A rules (fast-fail, DG adaptive rule, Cond-Winner, cap law,
lambda_r32, lambda_dg) and the generated Stage 2A / 2B / 3 queue plans, on synthetic arm tables."""
import argparse
import json
from pathlib import Path

import pytest

from experiments import gate1_17_common as g
from experiments import gate1_17_report as rep


def _arms(acc_skip):
    return {name: ({}, dict(accuracy=a, skip=s, N_over_C=4.0, n=26, runaways=r), Path("/x") / rep.arm_dir(name))
            for name, (a, s, r) in acc_skip.items()}


def _world(ll50=(89.5, 88.0), ll65=(86.0, 85.0), ll40=(89.8, 89.6), sq=(89.0, 85.5), sd=None, l4=(81.5, 81.0),
           dg=None, damp_skip=0.95, rel_skip=0.95):
    sd = sd or {0.45: (63.0, 62.5), 0.55: (62.5, 62.0), 0.65: (60.0, 59.0)}
    ll = {rep.arm("rel", 0.50): (ll50[0], rel_skip, None), rep.arm("damp", 0.50): (ll50[1], damp_skip, None),
          rep.arm("rel", 0.65): (ll65[0], rel_skip, None), rep.arm("damp", 0.65): (ll65[1], damp_skip, None),
          rep.arm("rel", 0.40): (ll40[0], rel_skip, None), rep.arm("damp", 0.40): (ll40[1], damp_skip, None),
          rep.arm("rel", 0.50, "sq4"): (sq[0], 0.95, None), rep.arm("rel", 0.65, "sq4"): (sq[1], 0.97, None),
          rep.PRIMAL: (89.10, 0.949, None)}
    sdm = {rep.arm(v, x): (sd[x][i], rel_skip if v == "rel" else damp_skip, None)
           for x in sd for i, v in enumerate(rep.VARIANTS)}
    sdm.update({rep.PRIMAL: (63.14, 0.949, None), "allkept_fa4": (60.96, 0.0, None)})
    l4m = {rep.arm("rel", 0.50): (l4[0], 0.88, None), rep.arm("damp", 0.50): (l4[1], 0.88, None),
           rep.arm("rel", 0.80): (75.0, 0.95, None), rep.arm("damp", 0.80): (74.0, 0.95, None)}
    dg = dg if dg is not None else {rep.arm("rel", 0.75): (44.0, 0.85, 4), rep.arm("rel", 0.80): (44.2, 0.90, 3),
                                    rep.arm("damp", 0.75): (40.0, 0.85, 5), rep.arm("damp", 0.80): (39.0, 0.9, 5)}
    return {"llada_ruler32k": _arms(ll), "sdar_ruler32k": _arms(sdm), "llada_ruler4k": _arms(l4m),
            "dg_gw45k": _arms(dg)}


@pytest.fixture
def study(tmp_path, monkeypatch):
    for k in ("S2A", "S2B", "S3", "QUEUE"):
        monkeypatch.setattr(g, k, tmp_path / k.lower())
        (tmp_path / k.lower()).mkdir()
    (tmp_path / "queue" / "plans").mkdir()
    return tmp_path


def _run_freeze(monkeypatch, world):
    monkeypatch.setattr(rep, "all_arms", lambda cell: world.get(cell, {}))
    rep.freeze(argparse.Namespace(force=True))
    frz = json.loads((g.S2A / "cond_freeze.json").read_text())
    plan = json.loads((g.QUEUE / "plans" / "stage2b3.json").read_text())
    return frz, plan


def test_prereg_plan(study):
    rep.prereg(argparse.Namespace(force=True))
    doc = json.loads((g.S2A / "wave2a_plan.json").read_text())
    steps = json.loads((g.QUEUE / "plans" / "stage1_2a.json").read_text())
    labels = [s["label"] for s in steps]
    assert labels[0] == "s1_all" and labels[-2:] == ["s2b3_include", "final_include_fix"]
    assert "s2a_freeze" in labels and labels.index("s2a_include_fix1") < labels.index("s2a_freeze")
    ll = next(s for s in steps if s["label"] == "s2a_llada_ruler32k")["argv"]
    assert "cond:rel:0.50:c128" in ll and "cond:damp:0.65:c128" in ll and "cond:rel:0.65:sq4" in ll
    assert rep.PRIMAL in ll and ll[ll.index("--record-masks") + 1] == "20"
    sd = next(s for s in steps if s["label"] == "s2a_sdar_ruler32k")["argv"]
    assert sd[sd.index("--record-masks") + 1] == "36" and "allkept_fa4" in sd and "cond:damp:0.45:c128" in sd
    assert all(s.get("limit", 0) <= g.WORKER_CUTOFF_HOURS for s in steps)
    assert "fast_fail" in doc["rules"] and doc["curves"]["sdar_ruler32k"] == [0.45, 0.55, 0.65]


def test_dgrule_leader_only(study, monkeypatch):
    world = _world(ll50=(90.0, 86.0), ll65=(87.0, 83.0))
    monkeypatch.setattr(rep, "all_arms", lambda cell: world.get(cell, {}))
    rep.dgrule(argparse.Namespace(force=True))
    doc = json.loads((g.S2A / "dg_rule.json").read_text())
    steps = json.loads((g.QUEUE / "plans" / "stage2a_dg.json").read_text())
    assert doc["dg_variants"] == ["rel"] and len(steps) == 2
    assert steps[0]["argv"][-1] == "cond:rel:0.75:c128" and steps[1]["argv"][-1] == "cond:rel:0.80:c128"
    assert steps[0]["argv"][steps[0]["argv"].index("--record-masks") + 1] == "5"


def test_dgrule_both_when_close(study, monkeypatch):
    world = _world()
    monkeypatch.setattr(rep, "all_arms", lambda cell: world.get(cell, {}))
    rep.dgrule(argparse.Namespace(force=True))
    steps = json.loads((g.QUEUE / "plans" / "stage2a_dg.json").read_text())
    assert steps[0]["argv"][-2:] == ["cond:rel:0.75:c128", "cond:damp:0.75:c128"]


def test_fast_fail_abort(study, monkeypatch):
    frz, plan = _run_freeze(monkeypatch, _world(ll50=(87.0, 86.0), sq=(87.4, 80.0)))
    assert frz["aborted"] and plan == []
    frz, plan = _run_freeze(monkeypatch, _world(ll65=(82.0, 82.9), sq=(88.0, 82.5)))
    assert frz["aborted"] and plan == []


def test_freeze_rel_winner_plan(study, monkeypatch):
    frz, plan = _run_freeze(monkeypatch, _world())
    assert not frz["aborted"] and frz["winner_family"] == "rel" and frz["cap_law"] == "c128"
    # margins: 0.50 -> min(89.5-88.5, sdar interp(0.50)=62.75-61.5) = 1.0; 0.55 -> min(interp 88.33-88.5, ..) < 0
    assert frz["lambda_r32"] == 0.50 and frz["cond_winner"] == "cond:rel:0.50:c128"
    assert frz["lambda_dg"] == 0.80 and frz["cond_winner_dg"] == "cond:rel:0.80:c128"
    labels = [s["label"] for s in plan if not s["label"].startswith("smoke_")]
    assert labels[:3] == ["s2b_llada_ruler32k_p90", "s2b_llada_ruler32k_p97", "s2b_sdar_ruler32k_p90"]
    assert "s2b_sdar_ruler32k_extra" in labels                    # SDAR at lambda_r32 = 0.50 not on its curve
    extra = next(s for s in plan if s["label"] == "s2b_sdar_ruler32k_extra")["argv"]
    assert extra[-1] == "cond:rel:0.50:c128"
    assert "s2b_llada_ruler32k_extra" not in labels and "s2b_llada_ruler4k_extra" not in labels
    assert labels.index("s3_llada_e2e") < labels.index("s2b_llada_humaneval")
    e2e = next(s for s in plan if s["label"] == "s3_sdar_e2e")["argv"]
    arms = e2e[e2e.index("--arms") + 1:e2e.index("--configs")]
    assert any(a.startswith("cond:rel:0.50:c128=") and a.endswith("cond_rel_0.50_c128") for a in arms)
    assert "cond:rel:0.45:c128=cond_rel_0.45_c128" in arms                    # Wave 2A recorded source (rel name)
    assert any(a.startswith("primal@0.90=") for a in arms) and any(a.startswith("primal@0.95=") for a in arms)
    lle = next(s for s in plan if s["label"] == "s3_llada_e2e")["argv"]
    assert lle[lle.index("--configs") + 1:lle.index("--rounds")] == ["1xreal", "4xreal", "8xreal", "8x65536",
                                                                     "1x131072", "4x131072"]
    assert lle[lle.index("--parity-arm") + 1] == "cond:rel:0.50:c128"
    dgl = next(s for s in plan if s["label"] == "s3_dg_latency")["argv"]
    assert any(a.startswith("cond:rel:0.80:c128=") for a in dgl)
    dgh = next(s for s in plan if s["label"] == "s2b_dg_humaneval")["argv"]
    assert dgh[-1] == "cond:rel:0.80:c128"
    sh = next(s for s in plan if s["label"] == "s2b_sdar_humaneval")["argv"]
    assert sh[-2:] == ["cond:rel:0.50:c128", "allkept_fa4"] and sh[sh.index("--mode") + 1] == "full"
    for s in plan:
        g.sealed_guard(*s.get("argv", []))
        assert s.get("limit", 0) <= g.WORKER_CUTOFF_HOURS


def test_freeze_tie_goes_to_rel_unless_damp_less_work(study, monkeypatch):
    sd = {0.45: (63.0, 63.0), 0.55: (62.5, 62.5), 0.65: (60.0, 60.0)}
    w = _world(ll50=(89.5, 89.5), ll65=(86.0, 86.0), l4=(81.0, 81.2), sd=sd)
    frz, _ = _run_freeze(monkeypatch, w)
    assert frz["winner_family"] == "rel" and "tie" in frz["winner_reason"]
    w = _world(ll50=(89.5, 89.5), ll65=(86.0, 86.0), l4=(81.0, 81.2), sd=sd, damp_skip=0.96, rel_skip=0.95)
    frz, plan = _run_freeze(monkeypatch, w)
    assert frz["winner_family"] == "damp" and frz["damp_clearly_less_work"]
    assert frz["cap_law"] == "c128"
    # damp has DG arms in the synthetic world: lambda_dg chosen among <= 4 runaways -> none -> max accuracy 0.75
    assert frz["lambda_dg"] == 0.75


def test_freeze_sq4_cap_and_missing_dg(study, monkeypatch):
    w = _world(sq=(90.5, 87.5), dg={})
    frz, plan = _run_freeze(monkeypatch, w)
    assert frz["cap_law"] == "sq4" and frz["lambda_dg"] is None
    labels = [s["label"] for s in plan]
    assert "s2b_sdar_ruler32k_extra" in labels and "s2b_llada_ruler32k_extra" in labels
    ex = next(s for s in plan if s["label"] == "s2b_llada_ruler32k_extra")["argv"]
    assert ex[-1] == "cond:rel:0.40:sq4"
    assert "s2b_dg_gw45k_l075" in labels and "s2b_refreeze_dg" in labels and "s2b_dg_humaneval_include" in labels
    assert "s3_dg_latency" not in labels


# ----------------------------------------------------------------------------- Stage 4 criteria (synthetic)
def _items(n, acc, nc=4.0, seed=0, T=1000):
    import random
    rnd = random.Random(seed)
    hits = set(rnd.sample(range(n), round(n * acc / 100)))
    return {f"q{i:03d}": dict(stratum="s", score=100. * (i in hits), N=nc, C=1., T=T, kept=5, eligible=100, S=None,
                              W=None, clean=False) for i in range(n)}


def _arm(n, acc, **kw):
    from experiments.gate1_7_analysis import summarize
    it = _items(n, acc, **kw)
    s = summarize(it)
    s["runaways"] = 0
    return (it, s, dict(kind="in-session", dir="x"))


def _e2e_cfg(batch, length, real, arms, step, em, p95, p97=None):
    rc = {}
    for a in arms:
        d = dict(step_over_dense=dict(ratio=step[a] / step["dense"], ci_lo=0, ci_hi=0),
                 step_over_em2b=dict(ratio=step[a] / em, ci_lo=step[a] / em - .01, ci_hi=step[a] / em + .01))
        d["step_over_primal@0.95"] = dict(ratio=step[a] / p95, ci_lo=0, ci_hi=0)
        if p97:
            d["step_over_primal@0.97"] = dict(ratio=step[a] / p97, ci_lo=0, ci_hi=0)
        rc[a] = d
    sm = dict(step, em2b=em)
    return dict(status="complete", batch=batch, length=length, step_ms=sm,
                speedup_vs_dense={a: step["dense"] / v for a, v in sm.items()}, attention_ms=sm,
                attention_speedup_vs_dense={a: 1. for a in sm}, ratio_ci=rc, map_stats={},
                map_source=dict(kind="real ragged maps" if real else "planted"))


def test_final_criteria_synthetic(study, monkeypatch):
    W, A = "cond:rel:0.50:c128", "cond:rel:0.65:c128"
    frz = dict(winner_family="rel", winner_mode="rel_topp", cap_law="c128", lambda_r32=0.50, lambda_dg=0.80,
               cond_winner=W, aborted=False)
    data = {"llada_ruler32k": {W: _arm(26, 92.3), A: _arm(26, 88.5, seed=1), rep.PRIMAL: _arm(26, 88.5, seed=2)},
            "sdar_ruler32k": {W: _arm(26, 65.4), rep.PRIMAL: _arm(26, 61.5, seed=3), "allkept_fa4": _arm(26, 61.5)},
            "llada_ruler4k": {W: _arm(130, 81.5)}, "llada_humaneval": {W: _arm(164, 82.0, nc=4.1),
                                                                      "cited:allkept": _arm(164, 82.0, nc=4.0)},
            "sdar_ruler4k": {W: _arm(130, 86.2), "allkept_fa4": _arm(130, 86.2)},
            "sdar_humaneval": {W: _arm(164, 71.3, nc=4.5), "allkept_fa4": _arm(164, 71.3, nc=4.0)},
            "dg_gw45k": {"cond:rel:0.80:c128": _arm(15, 46.7)}, "dg_humaneval": {"cond:rel:0.80:c128": _arm(164, 95.1)}}
    ll = dict(dense=10., **{W: 8.0, A: 7.5, "primal@0.95": 8.1, "primal@0.97": 7.8, "primal@0.90": 8.5})
    e2e = {"configs": {"8x33856": _e2e_cfg(8, 33856, True, [W, A], ll, 8.5, 8.1, 7.8),
                       "8x65536": _e2e_cfg(8, 65536, False, [W, A], dict(ll, dense=10.), 8.5, 8.1, 7.8),
                       "4x131072": _e2e_cfg(4, 131072, False, [W, A], dict(ll, dense=11.), 8.5, 8.1, 7.8)}}
    (g.S3 / "llada_e2e").mkdir()
    g.write(g.S3 / "llada_e2e" / "e2e_llada.json", e2e)
    sd = dict(dense=10., **{W: 6.0, "primal@0.95": 6.1, "primal@0.90": 6.3})
    se2e = {"configs": {"1x32480": _e2e_cfg(1, 32480, True, [W], dict(sd, dense=6.2), 6.1, 6.1),
                        "4x32480": _e2e_cfg(4, 32480, True, [W], dict(sd, dense=8.), 6.5, 6.1),
                        "8x32480": _e2e_cfg(8, 32480, True, [W], dict(sd, dense=9.), 6.5, 6.1),
                        "4x65536": _e2e_cfg(4, 65536, False, [W], dict(sd, dense=9.1), 6.5, 6.1)}}
    (g.S3 / "sdar_e2e").mkdir()
    g.write(g.S3 / "sdar_e2e" / "e2e_sdar.json", se2e)
    D = "cond:rel:0.80:c128"
    mod = lambda dense, em: {D: dict(module_us=1., layer_us_min=1., layer_us_median=1., layer_us_max=1.,  # noqa: E731
                                     ratio_vs_dense=dict(ratio=dense, ci_lo=0, ci_hi=0),
                                     ratio_vs_em2b=dict(ratio=em, ci_lo=0, ci_hi=0))}
    (g.S3 / "dg_latency").mkdir()
    g.write(g.S3 / "dg_latency" / "latency_dg.json",
            {"states": {"dg_45054_real": dict(length=45054, module=mod(0.45, 0.9), map_stats={}),
                        "dg_131072_stress": dict(length=131072, module=mod(0.29, 0.8), map_stats={})}})
    lat, rows, _ = rep.stage3_rows()
    assert {r["config"] for r in rows if r["model"] == "llada"} == {"8xreal", "8x65536", "4x131072"}
    c2 = rep.criterion2(data, frz, lat, rows)
    assert c2["models"]["llada"]["passed"], c2["models"]["llada"]["checks"]
    assert c2["models"]["sdar"]["passed"] and c2["models"]["sdar"]["at_lambda_r32"], c2["models"]["sdar"]["checks"]
    assert c2["models"]["dg"]["passed"] and c2["passed"]
    c3 = rep.criterion3(data, frz)
    assert c3["cells"]["llada_humaneval"]["passed"] and abs(c3["cells"]["llada_humaneval"]["nc_over_allkept"] - 1.025) < 1e-9
    assert not c3["cells"]["sdar_humaneval"]["passed"]                # N/C 4.5 / 4.0 = 1.125 > 1.05
    assert not c3["passed"]
    # a slower-than-EM@2B LLaDA 4x128K step fails C2 LLaDA
    e2e["configs"]["4x131072"] = _e2e_cfg(4, 131072, False, [W, A], dict(ll, dense=11., **{W: 8.6}), 8.5, 8.1, 7.8)
    g.write(g.S3 / "llada_e2e" / "e2e_llada.json", e2e, exist_ok=True)
    lat, rows, _ = rep.stage3_rows()
    c2 = rep.criterion2(data, frz, lat, rows)
    assert not c2["models"]["llada"]["checks"]["4x131072_em2b_ci_hi_lt_1"] and not c2["passed"]
    front = rep.frontier_rows(data, lat, rows)
    p = {(r["config"], r["arm"]): r for r in front if r["model"] == "llada"}
    assert p[("8xreal", W)]["pareto"] and p[("8xreal", W)]["accuracy"] == data["llada_ruler32k"][W][1]["accuracy"]
