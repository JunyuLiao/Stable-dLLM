"""CPU unit tests for Gate 2S-3 (D-068): 3-model HumanEval 164/164 completion (arm matrices, DG arm resolution and
frozen-constructor parameters, seed law, read-only re-binding of the Gate 2S-1 / 2S-2 runners, guards, merge, EffKV,
dense-equivalent flags, paired statistics / consumer-matched DiD, privacy writers)."""
import json
import math

import pytest

from experiments import gate2s3_common as c


# ------------------------------------------------------------------------------------------------ arm matrices
def test_arm_matrices():
    from experiments import gate2s1_common as g2s1
    assert c.SDAR_LLADA_ARMS == tuple(g2s1.STAGE3_ARMS) and len(c.SDAR_LLADA_ARMS) == 16
    assert len(c.DG_ARMS17) == 17 == len(set(c.DG_ARMS17))
    assert c.DG_ARMS17[:7] == (c.DENSE_FULL, c.DENSE_PW, "allkept_fa4", "em:1@50", "em:2@50",
                               "geo:2:disc=fast@50", "geo:2:disc=fast@35")
    assert "sota:allkept_exact" in c.DG_ARMS17 and len(c.DG_SOTA9) == 9
    assert len(c.DG_PIECEWISE16) == 16 and c.DENSE_FULL not in c.DG_PIECEWISE16
    assert set(c.DG_SMOKE) <= set(c.DG_ARMS17)
    assert c.PARITY_ARMS == ("native_dense", "geo:2:disc=fast@50", "sota:allkept_exact")


def test_dg_arm_kinds_and_modes():
    kinds = {a: c.DGArm(a).kind for a in c.DG_ARMS17}
    assert kinds[c.DENSE_FULL] == kinds[c.DENSE_PW] == "dense"
    assert kinds["allkept_fa4"] == "allkept"
    assert kinds["em:1@50"] == kinds["em:2@50"] == "em"
    assert kinds["geo:2:disc=fast@50"] == kinds["geo:2:disc=fast@35"] == "geo"
    assert all(kinds[a] == "sota" for a in c.DG_SOTA9 + ("sota:allkept_exact",))
    assert [a for a in c.DG_ARMS17 if c.DGArm(a).mode == "FULL"] == [c.DENSE_FULL]
    assert c.DGArm("em:1@50").policy_spec() == "uniformx:1" and c.DGArm("em:2@50").policy_spec() == "uniformx:2"
    assert c.DGArm("geo:2:disc=fast@35").skip == 0.35 and c.DGArm("geo:2:disc=fast@50").skip == 0.50
    assert c.DGArm("sota:mage@paper_k512_d5").dense_layers == (5,)
    assert c.DGArm("sota:mage@nom50_d5").dense_layers == (5,) and c.DGArm("sota:mage@nom50_d5").knob == 0.50
    assert c.DGArm("sota:risa@nom50").knob == 0.50


@pytest.mark.parametrize("bad", ["em:2", "geo:2:disc=fast@95", "sota:mage@paper_k1024_d5", "sota:sparse_d@nom95",
                                 "sota:blasst@paper_cal70", "sota:flashblock@tau3", "native_dense", "primal_b64",
                                 "sota:risa@paper_def_d5"])
def test_dg_arm_refuses_unregistered(bad):
    with pytest.raises(KeyError):
        c.DGArm(bad)


def test_dg_blasst_c50():
    bl = c.dg_blasst_constants()
    assert bl["c50"] == pytest.approx(c.DG_BLASST_ALPHA * math.exp(c.DG_BLASST_BETA * 0.5))
    assert bl["c50"] == pytest.approx(9042.07, abs=0.01)          # handoff quotes 9045.80 (rounding slip)
    arm = c.DGArm("sota:blasst@paper_cal50", blasst=bl)
    assert arm.blasst_c == pytest.approx(9042.07, abs=0.01) and arm.knob == 0.50
    assert c.blasst_lambda(arm.blasst_c, 2000) == 1.0
    assert c.blasst_lambda(arm.blasst_c, 18084.14) == pytest.approx(0.5, abs=1e-4)


def test_dg_constructors_frozen_params():
    from experiments import gate1_15_sota as S
    from experiments import gate2s2_common as g2s2
    m = c.make_method(c.DGArm("sota:sparse_d@paper_short"))
    assert type(m) is S.SparseD and (m.rho, m.block) == (0.5, 32)
    m = c.make_method(c.DGArm("sota:flashblock_sparsed@paper_short"))
    assert type(m) is S.FlashBlockSparseD and (m.rho, m.block) == (0.5, 32)
    m = c.make_method(c.DGArm("sota:flashblock@tau2"))
    assert isinstance(m, S.FlashBlock) and m.tau == 2 and type(m).__name__ == "FlashBlockDG"
    m = c.make_method(c.DGArm("sota:mage@paper_k512_d5"))
    assert isinstance(m, g2s2.DensePrefixLayers5) and m.dense_layers == (5,) and m.inner.k_tokens == 512
    m = c.make_method(c.DGArm("sota:mage@nom50_d5"))
    assert isinstance(m, g2s2.DensePrefixLayers5) and m.inner.k_tokens is None
    m = c.make_method(c.DGArm("sota:step_dllm@paper_short"))
    assert (m.rho, m.delta, m.block, m.k_min) == (0.5, 4, 16, 1)
    m = c.make_method(c.DGArm("sota:risa@paper_def"))
    assert (m.rho, m.block, m.cap_pages, m.cold_pages, m.dense_below) == (0.5, 256, 512, 128, 512)
    m = c.make_method(c.DGArm("sota:risa@nom50"))
    assert (m.rho, m.block, m.cap_pages, m.cold_pages, m.dense_below) == (0.5, 256, None, None, 0)
    m = c.make_method(c.DGArm("sota:blasst@paper_cal50"))
    assert isinstance(m, S.Blasst) and m.c == pytest.approx(9042.07, abs=0.01)
    assert isinstance(c.make_method(c.DGArm("sota:allkept_exact")), S.AllKept)


def test_dg_sota_route_layer0_and_budget():
    route = c.make_sota_route(c.DGArm("sota:mage@nom50_d5"))
    assert route.layer0 == 5 and route.n_layers == 30
    from experiments.gate1_bvsa_selectors import prefix_budget
    assert route.budget_fn(40, 4) == prefix_budget(40, 4, 0.50)


def test_dg_describe_and_settings():
    for a in c.DG_ARMS17:
        d = c.DGArm(a).describe()
        assert d["name"] == a and d["setting"] in ("control", "in_house", "paper_best", "matched_budget")
    assert c.dg_setting_class("sota:mage@nom50_d5") == "matched_budget"
    assert c.dg_setting_class("sota:risa@nom50") == "matched_budget"
    assert c.dg_setting_class("sota:risa@paper_def") == "paper_best"
    assert c.dg_setting_class(c.DENSE_PW) == "control"
    assert c.dg_method_class("em:1@50") == "em" and c.dg_method_class("geo:2:disc=fast@35") == "geo"


# ------------------------------------------------------------------------------------------------ seeds / keys
def test_dg_seed_law_matches_gate113():
    assert c.dg_request_seed("humaneval-000") == 796063235
    from experiments.diffusiongemma_graphwalks_20261121.runner import request_seed
    import os
    old = os.environ.get("GATE0_SEED_CONTEXT")
    os.environ["GATE0_SEED_CONTEXT"] = "humaneval"
    try:
        for i in (0, 17, 163):
            q = f"humaneval-{i:03d}"
            assert c.dg_request_seed(q) == request_seed(q, 42)
    finally:
        if old is None:
            os.environ.pop("GATE0_SEED_CONTEXT", None)
        else:
            os.environ["GATE0_SEED_CONTEXT"] = old


def test_item_key_is_gate2s1_key():
    from experiments import gate2s1_common as g2s1
    assert c.item_key("humaneval/7") == g2s1.item_key("humaneval/7") == g2s1.sha_text("gate2s1:humaneval/7")[:16]


def test_dg_rows_in_order(tmp_path):
    from experiments import gate2s3_cohorts as co
    manifest = [dict(id=f"humaneval-{i:03d}", source_id=f"humaneval/{i}", input_sha256=f"h{i}", prompt_tokens=100 + i)
                for i in range(c.N_ITEMS)]
    order = [f"humaneval/{i}" for i in reversed(range(c.N_ITEMS))]
    rows = co.dg_rows_in_order(order, manifest, c.REPO / "x")
    assert [r["id"] for r in rows] == order and [r["_idx"] for r in rows] == list(range(c.N_ITEMS))
    assert rows[0]["dg_id"] == "humaneval-163" and rows[0]["rng_seed"] == c.dg_request_seed("humaneval-163")
    assert all(r["budget"] == 8192 and r["item_key"] == c.item_key(r["id"]) for r in rows)
    with pytest.raises(AssertionError):
        co.dg_rows_in_order(order[:-1] + ["humaneval/999"], manifest, c.REPO / "x")


# ------------------------------------------------------------------------------------------------ re-binding
def test_gate2s1_runner_rebinding():
    from experiments import gate2s1_common as g2s1
    from experiments import gate2s3_runner as r3
    ns = r3.bound_namespace()
    assert ns.STUDY == c.STUDY and ns.LEASE == c.LEASE and ns.PROTOCOL == c.PROTOCOL
    assert ns.lease_hours is c.lease_hours and ns.checkpoint is c.checkpoint and ns.sealed_guard is c.sealed_guard
    assert ns.COHORTS == g2s1.COHORTS and ns.RENDERED == g2s1.RENDERED          # frozen Gate 2S-1 renders
    assert ns.Arm is g2s1.Arm and ns.item_key is g2s1.item_key and ns._COUNTED is g2s1._COUNTED
    assert ns.PANEL_OUT["sdar_humaneval"] == r3.OUT["sdar"] and ns.PANEL_OUT["llada_humaneval"] == r3.OUT["llada"]
    assert g2s1.STUDY.name == "gate2s1_paper_sota_e2e_20261215"                 # the frozen module is untouched


def test_gate2s2_runner_rebinding():
    from experiments import gate2s2_common as g2s2
    from experiments import gate2s3_dg_runner as d3
    ns = d3.bound_namespace()
    assert ns.STUDY == c.STUDY and ns.LEASE == c.LEASE and ns.Arm is c.DGArm
    assert ns.make_sota_route is c.make_sota_route and ns.sota_accounting is g2s2.sota_accounting
    assert ns.DENSE_FULL == c.DENSE_FULL and ns.DENSE_PW == c.DENSE_PW
    assert g2s2.STUDY.name == "gate2s2_dg_fair_sota_20261216" and g2s2.Arm is not c.DGArm


def test_sealed_guard():
    for bad in ("ruler4k_unseen", "gw45k/parents", "aime26", "RULER_4K", "confirmation_reserve.json"):
        with pytest.raises(SystemExit):
            c.sealed_guard(bad)
    c.sealed_guard(c.STUDY, "dg_humaneval", "sdar_humaneval", *c.DG_ARMS17, *c.SDAR_LLADA_ARMS)


def test_guards_ordered_within_budget():
    assert c.GUARDS["sdar"] < c.GUARDS["llada"] < c.GUARDS["dg"] <= 9.25 < c.WORKER_CUTOFF_HOURS < c.HARD_CAP_HOURS


def test_dg_item_guard(tmp_path, monkeypatch):
    from experiments import gate2s3_dg_runner as d3
    t = {"h": 9.0}
    monkeypatch.setattr(c, "lease_hours", lambda lease=None: t["h"])
    g = d3.ItemGuard(tmp_path / "g.json", deadline_h=9.25, init_s=45.)
    assert g.allow(0)
    g.observe(600.)                                   # 10-minute items: 9.0 + 0.167 <= 9.25
    t["h"] = 9.1
    assert not g.allow(1) and g.stopped_at == 1 and not g.allow(2)
    st = json.loads((tmp_path / "g.json").read_text())
    assert st["stopped_at"] == 1 and len(st["decisions"]) == 2


# ------------------------------------------------------------------------------------------------ merge
def test_merge(tmp_path, monkeypatch):
    from experiments import gate2s3_cohorts as co
    from experiments import gate2s3_runner as r3
    keys = [f"k{i:03d}" for i in range(c.N_ITEMS)]
    monkeypatch.setattr(c, "COHORTS", tmp_path / "cohorts")
    (tmp_path / "cohorts").mkdir()
    (tmp_path / "cohorts/cohort_manifest.json").write_text(json.dumps(
        {"cohorts": {"humaneval.sdar": {"order_item_keys": keys}}}))
    prefix = c.GATE2S1_PREFIX["sdar"]
    monkeypatch.setattr(co, "gate2s1_records", lambda m, a: {i: dict(item_key=keys[i], arm=a, idx=i, T=1)
                                                             for i in range(prefix)})
    out = tmp_path / "out"
    for a in c.SDAR_LLADA_ARMS:
        d = out / c.arm_dir(a)
        d.mkdir(parents=True)
        d.joinpath("records.jsonl").write_text("".join(json.dumps(dict(item_key=keys[i], arm=a, idx=i, T=2)) + "\n"
                                                       for i in range(prefix, c.N_ITEMS)))
    monkeypatch.setattr(c, "git_identity", lambda: dict(git_commit="x"))
    rec = r3.merge("sdar", out)
    assert rec["complete"] and all(v["merged"] == 164 and v["missing"] == 0 for v in rec["arms"].values())
    rows = c.load_jsonl(out / "merged164" / c.arm_dir("native_dense") / "records.jsonl")
    assert [r["item_key"] for r in rows] == keys
    assert rows[0]["source_gate"] == "2S-1" and rows[-1]["source_gate"] == "2S-3"
    # a missing item is reported, not invented
    p = out / c.arm_dir("allkept_fa4") / "records.jsonl"
    p.write_text("".join(p.read_text().splitlines(True)[:-1]))
    rec = r3.merge("sdar", out)
    assert not rec["complete"] and rec["arms"]["allkept_fa4"]["missing"] == 1


# ------------------------------------------------------------------------------------------------ EffKV / dense-equivalent
def test_dg_effkv_and_dense_equivalent():
    sota = dict(eligible_rows=1000., read_k_rows=600., read_v_rows=400.)
    assert c.effkv_per_call("dg", "sota:sparse_d@paper_short", sota) == pytest.approx(0.5)
    assert not c.dense_equivalent("dg", "sota:sparse_d@paper_short", sota)
    full = dict(eligible_rows=1000., read_k_rows=1000., read_v_rows=1000.)
    assert c.dense_equivalent("dg", "sota:mage@paper_k512_d5", full)
    geo = dict(kept_tiles=50., eligible_tiles=100., refresh_opt_tiles=40.)
    assert c.effkv_per_call("dg", "geo:2:disc=fast@50", geo) == pytest.approx(0.6)
    em = dict(kept_tiles=50., eligible_tiles=100., refresh_opt_tiles=40.)
    assert c.effkv_per_call("dg", "em:1@50", em) == pytest.approx(0.7)
    assert c.effkv_per_call("dg", "allkept_fa4", dict(eligible_tiles=10.)) == 1.0
    assert c.dense_equivalent("dg", "geo:2:disc=fast@35", dict(kept_tiles=100., eligible_tiles=100.))
    agg = c.effkv_aggregate("dg", "geo:2:disc=fast@50", [geo, geo], N=20, C=4)
    assert agg["effkv_per_canvas"] == pytest.approx(5 * 0.6)
    # SDAR / LLaDA delegate to the frozen Gate 2S-1 accounting
    assert c.effkv_per_call("sdar", "em:1@50", em) == pytest.approx(0.7)


# ------------------------------------------------------------------------------------------------ statistics
def test_bootstrap_and_did():
    a = [1, 1, 0, 1, 0, 1, 1, 1]
    b = [1, 0, 0, 1, 0, 1, 0, 1]
    out = c.bootstrap_mean([x - y for x, y in zip(a, b)], draws=2000)
    assert out["mean"] == pytest.approx(25.0) and out["ci95"][0] <= 25.0 <= out["ci95"][1]
    d = c.did(sota=[1, 0, 1, 1], sota_ctrl=[1, 1, 1, 1], geo=[1, 1, 1, 0], geo_ctrl=[1, 1, 1, 1], draws=2000)
    # per item: (s - sc) - (g - gc) = [0, -1, 0, 1] -> mean 0
    assert d["mean"] == pytest.approx(0.0) and d["n"] == 4
    with pytest.raises(ValueError):
        c.did([1], [1, 0], [1], [1])
    assert c.bootstrap_mean([])["mean"] is None


# ------------------------------------------------------------------------------------------------ privacy
def test_public_writer_rejects_private_keys(tmp_path):
    for bad in ({"problem": 1}, {"x": {"test": 1}}, {"rows": [{"code": "x"}]}, {"test_result": "x"}):
        with pytest.raises(ValueError):
            c.write_public(tmp_path / "x.json", bad)
    c.write_public(tmp_path / "ok.json", {"item_key": "abc", "passed": True, "T": 3})


def test_scan_flags_token_fields(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"output_ids": [1, 2, 3]}))
    assert c.scan_file(p, "r.json")
    q = tmp_path / "ok.json"
    q.write_text(json.dumps({"item_key": "abc", "passed": True}))
    assert not c.scan_file(q, "ok.json")
