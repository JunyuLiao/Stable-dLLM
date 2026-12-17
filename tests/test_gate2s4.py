"""CPU unit tests for Gate 2S-4 (D-070): complete DG LongBench-v2 strat60. Covers the 15-arm matrix and arm
resolution, read-only re-binding of the Gate 2S-2 runner / E2E modules, stage plans, the counterbalance rule,
ItemGuard, record merge (duplicate refusal, source tagging), trajectory parity, statistics (ratio bootstrap, DiD,
paired scores), Stage 4 cells / bootstrap / full-model anchoring, and the privacy-safe writers."""
import json
import math

import pytest

from experiments import gate2s4_common as c


# ------------------------------------------------------------------------------------------------ arm matrix
def test_arm_matrix():
    from experiments import gate2s2_common as g2s2
    assert len(c.ARMS15) == 15 == len(set(c.ARMS15))
    assert c.INHOUSE6 == ("dense_full_fix51994", "dense_piecewise", "allkept_fa4", "em:2", "geo:2:disc=fast@90",
                          "geo:2:disc=fast@95")
    assert set(c.LB_SOTA9) == set(g2s2.LB_SOTA9) and len(c.LB_SOTA9) == 9
    assert c.SCORED_AUDIT14 == c.AUDIT5 + c.LB_SOTA9 and c.DENSE_PW not in c.SCORED_AUDIT14
    assert set(c.STAGE1_ARMS) == {"allkept_fa4", "em:2", c.GEO90, c.GEO95}
    assert c.CLEAN5 == (c.DENSE_FULL, c.DENSE_PW, "em:2", c.GEO90, c.GEO95)
    assert [a for a in c.ARMS15 if c.Arm(a).mode == "FULL"] == [c.DENSE_FULL]


def test_arm_resolution_and_constructors():
    from experiments import gate2s2_common as g2s2
    kinds = {a: c.Arm(a).kind for a in c.ARMS15}
    assert kinds[c.DENSE_FULL] == kinds[c.DENSE_PW] == "dense" and kinds["allkept_fa4"] == "allkept"
    assert kinds["em:2"] == "em" and kinds[c.GEO90] == kinds[c.GEO95] == "geo"
    assert all(kinds[a] == "sota" for a in c.LB_SOTA9)
    assert c.Arm(c.GEO95).skip == 0.95 and c.Arm(c.GEO90).skip == 0.90 and c.Arm("em:2").skip == 0.95
    assert c.Arm("em:2").policy_spec() == "uniformx:2" and c.Arm(c.GEO95).policy_spec() == "geo:2:disc=fast"
    assert c.Arm("sota:mage@paper_k1024_d5").dense_layers == (5,)
    assert c.Arm("sota:mage@nom95").dense_layers == () and c.Arm("sota:mage@nom95").knob == 0.95
    fb = g2s2.make_method(c.Arm("sota:flashblock@tau2"))
    assert "qblock = R" in json.dumps(fb.describe())
    m = g2s2.make_method(c.Arm("sota:mage@paper_k1024_d5"))
    assert m.describe()["dense_layers"] == [5]


@pytest.mark.parametrize("bad", ["em:1@50", "geo:2:disc=fast@50", "primal_b64", "sota:sparse_d@nom95",
                                 "sota:blasst@cal95", "sota:mage@paper_k512_d5", "native_dense"])
def test_arm_refuses_unregistered(bad):
    with pytest.raises(KeyError):
        c.Arm(bad)


def test_blasst_c70_frozen():
    bl = c.blasst_constants()
    assert bl["c70"] == pytest.approx(c.BLASST_ALPHA * math.exp(c.BLASST_BETA * 0.70))
    assert bl["c70"] == pytest.approx(48147.546, abs=0.01)          # handoff quotes 48148.94 (rounding slip)
    assert bl["handoff_quoted_c70"] == 48148.94
    assert c.Arm("sota:blasst@paper_cal70").blasst_c == pytest.approx(bl["c70"])


# ------------------------------------------------------------------------------------------------ guards
def test_sealed_guard():
    for bad in ("ruler4k_seed", "gw45k/parents", "90k/parents", "aime26", "confirmation_reserve.json"):
        with pytest.raises(SystemExit):
            c.sealed_guard(bad)
    c.sealed_guard(c.PANEL, *c.ARMS15)


def test_read_only_scope():
    for p in ("experiments/gate1_15_sota.py", "experiments/gate3_kernels.py", "Global_Supervisor",
              "results/gate2s2_dg_fair_sota_20261216", "results/gate2s3_humaneval164_20261216",
              "experiments/gate2s2_dg_runner.py", "experiments/gate2s2_dg_e2e.py"):
        assert p in c.READ_ONLY


def test_budget_and_guards():
    assert c.WORKER_CUTOFF_HOURS == 9.25 and c.GUARDS["stage3"] == 9.25 and c.HARD_CAP_HOURS == 10.5
    assert c.WORKER_CUTOFF_HOURS < c.STAGE4_CUTOFF_HOURS < c.WATCHDOG_HOURS < c.HARD_CAP_HOURS
    assert c.LOCK_MHZ == 1755
    assert list(c.STAGE1_ITEMS) == list(range(41, 60)) and list(c.CLEAN_ITEMS) == list(range(30))


# ------------------------------------------------------------------------------------------------ re-binding
def test_bound_namespace_keeps_gate2s2_untouched():
    from experiments import gate2s2_common as g2s2
    ns = c.bound_namespace()
    assert ns.STUDY == c.STUDY and ns.LEASE == c.LEASE and ns.SHARDS == c.SHARDS
    assert ns.REAL_MAPS == c.G2S2_REAL_MAPS and ns.PANEL_STAGE == {c.PANEL: c.MERGED}
    assert ns.ARMS22 == c.ARMS15 and ns.gate2s4 is True
    assert g2s2.STUDY.name == "gate2s2_dg_fair_sota_20261216" and not hasattr(g2s2, "gate2s4")
    assert ns.make_sota_route is g2s2.make_sota_route and ns.effkv_parts is g2s2.effkv_parts
    with pytest.raises(KeyError):
        ns.Arm("primal_b64")


def test_stage_plans():
    from experiments.gate2s4_dg_runner import STAGES
    assert STAGES["stage1"]["mode"] == "PIECEWISE" and not STAGES["stage1"]["clean"]
    assert tuple(STAGES["stage1"]["arms"]) == c.STAGE1_ARMS and list(STAGES["stage1"]["items"]) == list(range(41, 60))
    assert STAGES["stage2a"]["mode"] == "FULL" and STAGES["stage2a"]["arms"] == (c.DENSE_FULL,)
    assert STAGES["stage2b"]["mode"] == "PIECEWISE" and tuple(STAGES["stage2b"]["arms"]) == c.STAGE2B_ARMS
    assert all(STAGES[s]["clean"] and list(STAGES[s]["items"]) == list(range(30)) for s in ("stage2a", "stage2b"))
    assert tuple(STAGES["stage3"]["arms"]) == c.LB_SOTA9 and list(STAGES["stage3"]["items"]) == list(range(60))
    assert {c.Arm(a).mode for s in STAGES.values() for a in s["arms"]} == {"FULL", "PIECEWISE"}
    for s in STAGES.values():
        assert {c.Arm(a).mode for a in s["arms"]} == {s["mode"]}


def test_counterbalance_matches_gate2s2_rule():
    import random
    from experiments.gate2s4_dg_runner import counterbalanced
    arms = list(c.STAGE2B_ARMS)
    for idx in range(30):
        ref = list(arms)
        random.Random(1000003 * (idx + 1) + len("dg_lbv2_strat60")).shuffle(ref)
        assert counterbalanced(arms, idx) == ref
    firsts = {counterbalanced(arms, i)[0] for i in range(30)}
    assert len(firsts) >= 3


def test_item_guard(tmp_path):
    from experiments.gate2s4_dg_runner import ItemGuard
    now = [8.9]
    g = ItemGuard(tmp_path / "g.json", deadline_h=9.25, init_s=600., clock=lambda: now[0])
    assert g.allow(0)                         # 8.9 + 0.167 <= 9.25
    g.observe(1200.)                          # c_item = 1200 s
    assert g.c_item == 1200.
    now[0] = 8.95
    assert not g.allow(1) and g.stopped_at == 1
    assert not g.allow(2)                     # monotone: once refused, stays stopped
    d = json.loads((tmp_path / "g.json").read_text())
    assert d["stopped_at"] == 1 and d["decisions"][-1]["run"] is False
    g2 = ItemGuard(tmp_path / "g.json", deadline_h=99., init_s=1., clock=lambda: 0.)
    assert g2.stopped_at == 1 and g2.deadline_h == 9.25 and not g2.allow(3)


# ------------------------------------------------------------------------------------------------ merge / parity
def test_merge_sources_and_duplicates(monkeypatch):
    from experiments import gate2s4_merge as mg
    a = {"k1": dict(item_key="k1", idx=1), "k0": dict(item_key="k0", idx=0)}
    b = {"k2": dict(item_key="k2", idx=2)}
    monkeypatch.setattr(mg, "sources", lambda phase, arm: [("2S-2", a), ("2S-4", b)])
    rows = mg.merged("audit", "allkept_fa4")
    assert [r["idx"] for r in rows] == [0, 1, 2] and [r["source_gate"] for r in rows] == ["2S-2", "2S-2", "2S-4"]
    monkeypatch.setattr(mg, "sources", lambda phase, arm: [("2S-2", a), ("2S-4", {"k1": dict(item_key="k1", idx=1)})])
    with pytest.raises(ValueError):
        mg.merged("audit", "allkept_fa4")


def test_merge_plan_and_shards():
    from experiments import gate2s4_merge as mg
    plan = mg.plan()
    assert [a for p, a in plan if p == "audit"] == list(c.SCORED_AUDIT14)
    assert [a for p, a in plan if p == "clean"] == list(c.CLEAN5)
    assert mg.shard_of("audit", c.GEO95, "abc", "2S-2").parts[-5:-1] == ("shards", c.PANEL, "audit",
                                                                         "geo_2_disc-fast_at_95")
    assert "gate2s2_dg_fair_sota_20261216" in str(mg.shard_of("audit", c.GEO95, "abc", "2S-2"))
    assert "gate2s4_dg_lbv2_complete_20261217" in str(mg.shard_of("clean", c.DENSE_PW, "abc", "2S-4"))
    with pytest.raises(KeyError):
        mg.sources("audit", c.DENSE_PW)


def test_same_trajectory():
    a = dict(output_sha256="x", N=10, C=2, T=300, canvas_calls=[6, 4], finish_reason="stop")
    assert c.same_trajectory(a, dict(a, W_seconds=1.0))
    assert not c.same_trajectory(a, dict(a, canvas_calls=[5, 5]))
    assert not c.same_trajectory(a, dict(a, output_sha256="y"))


# ------------------------------------------------------------------------------------------------ statistics
def test_bootstrap_ratio():
    r = c.bootstrap_ratio([1., 2., 3.], [2., 4., 6.])
    assert r["ratio"] == pytest.approx(0.5) and r["ci_lo"] == pytest.approx(0.5) and r["ci_hi"] == pytest.approx(0.5)
    assert r["geo_mean_ratio"] == pytest.approx(0.5)


def test_did_and_paired():
    sota, sctrl = [1, 0, 1, 1], [1, 1, 1, 1]
    geo, gctrl = [1, 1, 1, 0], [1, 1, 1, 1]
    d = c.did(sota, sctrl, geo, gctrl, draws=200)
    assert d["delta_pp"] == pytest.approx(0.0) and "definition" in d
    d2 = c.did([1, 1, 1, 1], sctrl, [0, 0, 1, 1], gctrl, draws=200)
    assert d2["delta_pp"] == pytest.approx(50.0)
    p = c.paired_scores([1, 1, 0, 1], [1, 0, 0, 0], draws=200)
    assert p["delta_pp"] == pytest.approx(50.0) and "mcnemar" in p


def test_linear_fit_and_ci():
    a, b = c.linear_fit([1., 2., 3.], [3., 5., 7.])
    assert a == pytest.approx(1.) and b == pytest.approx(2.)
    lo, hi = c.percentile_ci(list(range(101)))
    assert lo == pytest.approx(2.5) and hi == pytest.approx(97.5)
    assert c.finite(1.0) and not c.finite(float("nan")) and not c.finite(None) and not c.finite(True)


# ------------------------------------------------------------------------------------------------ Stage 4
def test_stage4_cells_bracket_mean():
    from experiments import gate2s4_e2e as e
    b = c.read(c.COHORTS / "cohort_binding.json")
    mb = e.mean_bracket(b)
    assert mb["below"] == 70815 and mb["above"] == 105390 and mb["longest"] == 122360
    assert mb["below"] <= mb["mean"] < mb["above"]
    cells = e.cell_defs(b)
    assert [x["cell"] for x in cells] == ["71K", "105K", "122K"]
    assert cells[0]["request"] and cells[1]["request"] and cells[2]["request"] is None
    assert all(x["cell"] != "90K" for x in cells)      # bench_cell's GraphWalks branch never triggers


def test_stage4_arm_inputs_dense_piecewise():
    from experiments import gate2s4_e2e as e
    calls = []

    def orig(panel, arm, keys=None):
        calls.append(arm)
        return None if arm.startswith("sota:") else dict(arm=arm, n=60, N_over_C=12.0)
    f = e.make_arm_inputs(orig)
    pw = f(c.PANEL, c.DENSE_PW)
    assert calls[-1] == c.DENSE_FULL and pw["arm"] == c.DENSE_PW and pw["N_over_C"] == 12.0
    e.STATE["preflight"] = False
    assert f(c.PANEL, "sota:allkept_exact") is None
    e.STATE["preflight"] = True
    try:
        ph = f(c.PANEL, "sota:mage@paper_k1024_d5")
        assert ph["preflight_placeholder"] and ph["schedule"]["mode"] == "mixed_d5"
    finally:
        e.STATE["preflight"] = False


def test_stage4_step_bootstrap():
    import numpy as np
    from experiments import gate2s4_e2e as e
    rng = np.random.default_rng(0)
    S = {"dense|s4": rng.normal(10., 0.1, 150), "fp8_commit": rng.normal(0.05, 0.001, 150)}
    for l in range(5):
        S[f"{c.GEO95}|held|l{l}"] = rng.normal(0.4, 0.01, 150)
        S[f"{c.GEO95}|refresh|l{l}"] = rng.normal(1.0, 0.01, 150)
        S[f"em|held|l{l}"] = rng.normal(0.8, 0.01, 150)
        S[f"em|refresh|l{l}"] = rng.normal(3.0, 0.01, 150)
    med = {k: float(np.median(v)) for k, v in S.items()}
    g_step = sum(c.g2s2.compose_inhouse_step(med[f"{c.GEO95}|held|l{l}"], med[f"{c.GEO95}|refresh|l{l}"],
                                             med["fp8_commit"], 0.25, 12.) for l in range(5))
    e_step = sum(0.75 * med[f"em|held|l{l}"] + 0.25 * med[f"em|refresh|l{l}"] for l in range(5))
    rows = [dict(arm=c.DENSE_FULL, step_ms=5 * med["dense|s4"]), dict(arm=c.GEO95, f=0.25, N_over_C=12., step_ms=g_step),
            dict(arm="em:2", f=0.25, N_over_C=12., step_ms=e_step)]
    b = e.step_bootstrap(rows, dict(dense_split="dense|s4"), S, draws=200)
    assert b["geo95_over_dense"]["strictly_faster"] and b["geo95_over_em2"]["strictly_faster"]
    assert b["geo95_over_dense"]["ci_lo"] <= b["geo95_over_dense"]["point"] <= b["geo95_over_dense"]["ci_hi"]


def test_full_model_anchor(monkeypatch, tmp_path):
    from experiments import gate2s4_e2e as e
    recs = [dict(S_seconds=3.0, N=100, prompt_tokens=100000, T=2000), dict(S_seconds=1.0, N=50, prompt_tokens=40000,
                                                                           T=1000)]
    monkeypatch.setattr(c, "load_jsonl", lambda p: recs)
    cells = [dict(length=70000, dense_layer_ms=1.0), dict(length=120000, dense_layer_ms=2.0)]
    rows = [dict(cell="x", arm=c.DENSE_FULL, step_ms=8.0, N_over_C=10.), dict(cell="x", arm=c.GEO95, step_ms=2.0,
                                                                              N_over_C=8.)]
    fm = e.full_model(rows, cells)
    ctx = (100 * 101000 + 50 * 40500) / 150
    assert fm["n_weighted_mean_context"] == pytest.approx(ctx)
    assert fm["clean30_dense_full_S_per_N_ms"] == pytest.approx(1000 * 4.0 / 150)
    base = fm["non_global_step_ms"]
    assert rows[1]["full_model_step_ms"] == pytest.approx(base + 2.0)
    assert rows[1]["full_model_canvas_speedup_vs_dense"] == pytest.approx(10 * (base + 8.) / (8 * (base + 2.)))


# ------------------------------------------------------------------------------------------------ privacy writers
def test_public_writer_refuses_private_keys(tmp_path):
    with pytest.raises(ValueError):
        c.write_public(tmp_path / "x.json", dict(output_ids=[1, 2]))
    with pytest.raises(ValueError):
        c.append_public(tmp_path / "x.jsonl", dict(prompt="secret"))
    with pytest.raises(ValueError):
        c.write_public(tmp_path / "y.json", dict(rows=[dict(token_ids=[1])]))
    c.write_public(tmp_path / "ok.json", dict(output_sha256="ab", N=1))
    assert json.loads((tmp_path / "ok.json").read_text())["N"] == 1


def test_write_private_requires_private_dir(tmp_path):
    with pytest.raises(AssertionError):
        c.write_private(tmp_path / "public" / "x.json", {})
    p = tmp_path / "private" / "x.json"
    c.write_private(p, dict(a=1))
    assert json.loads(p.read_text()) == dict(a=1) and (p.stat().st_mode & 0o777) == 0o600
