"""CPU unit tests for Gate 2S-1 (D-064): DensePrefixLayers accounting, @paper_best constructors, frozen BLASST c,
EffKV / schedule accounting, the same-FA4-backend E2E compositor, Pearson / Spearman, the HumanEval scorer, the item
guard and the privacy rules."""
import json
import math

import pytest
import torch

from experiments import gate1_15_sota as S
from experiments import gate2s1_common as c


# ------------------------------------------------------------------------------------------------ wrapper
class HalfRead(S.Method):
    """Stub sparse method: every unit reads the first half of the KV rows (exact masks, deterministic)."""
    name = "half"

    def call(self, ctx):
        H, L = ctx.q.shape[0], ctx.L
        keep = torch.zeros((H, 1, L), dtype=torch.bool)
        keep[..., : L // 2] = True
        out, lse, _ = S.exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep, qblock=ctx.q.shape[1])
        return out, lse, "sparse", keep, keep


def drive(route, layers=4, calls=2, H=4, KV=2, R=32, start=256, D=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    L = start + R
    route.new_request(prompt_len=start)
    route.new_canvas(start, L)
    for call in range(1, calls + 1):
        route.begin_call(call)
        for layer in range(layers):
            q = torch.randn((H, R, D), generator=g)
            k = torch.randn((KV, L, D), generator=g)
            v = torch.randn((KV, L, D), generator=g)
            out = route(layer, q, k, v)
            assert out.shape == (H, R, D) and torch.isfinite(out).all()
    return L


def counted(method, layers=4):
    return c.CountedSotaRoute(method, budget_fn=lambda t, m: 2, scale=0.25, audit=True, layers=layers)


def test_dense_prefix_layers_accounting_stub():
    r = counted(c.DensePrefixLayers(HalfRead(), dense_layers=(0, 1)))
    L = drive(r)
    s = r.summary()
    units = 4 * 1                                           # H x ceil(R / 128)
    assert s["layer_calls"] == 8 and s["dense_layer_calls"] == 4
    assert r.stats.events == {"dense_layer": 4, "sparse": 4}
    assert s["dense_call_eligible_rows"] == 4 * units * L
    assert s["read_v_rows"] == 4 * units * L + 4 * units * (L // 2)
    acc = c.sota_accounting(r)
    sch = c.schedule_of("sota:mage@paper_k512_d2", [acc], N=2, C=1, layers=4)
    assert sch["exact_dense_rows"] and sch["p_sparse_v"] == pytest.approx(0.5)
    assert sch["f_layer_dense"] == 0.5 and sch["f_call_dense"] == 0.0           # last layer never dense
    assert sch["f_call_dense_formula"] == pytest.approx(0.0)
    assert sch["mode"] == "mixed_d2" and sch["dense_prefix_layers"] == 2
    eff = c.effkv_per_call("sota:mage@paper_k512_d2", acc)
    assert eff == pytest.approx((4 * L + 4 * L / 2) / (8 * L))


def test_dense_prefix_layers_with_frozen_mage():
    inner = S.Mage(k_tokens=64)
    r = counted(c.DensePrefixLayers(inner, dense_layers=(0, 1)))
    drive(r, calls=2)
    s = r.summary()
    ev = r.stats.events
    assert ev["dense_layer"] == 4                           # layers 0..1 at both calls
    assert s["dense_layer_calls"] == 6                      # + MAGE's dense first call on layers 2..3
    assert s["last_layer_calls"] == 2 and s["last_layer_dense_calls"] == 1
    sch = c.schedule_of("sota:mage@paper_k512_d2", [c.sota_accounting(r)], N=2, C=1, layers=4)
    assert sch["f_call_dense"] == 0.5
    assert 0 < sch["p_sparse_v"] < 1
    # the wrapper never changes the inner method's own sparse layers
    bare = counted(S.Mage(k_tokens=64))
    drive(bare, calls=2)
    assert bare.summary()["dense_layer_calls"] == 4 and "dense_layer" not in bare.stats.events


def test_wrapper_delegates():
    w = c.DensePrefixLayers(S.Mage(k_tokens=1024))
    assert w.name == "mage" and w.dense_layers == (0, 1) and w.qblock == 128
    d = w.describe()
    assert d["dense_layers"] == [0, 1] and d["k"] == 1024


# ------------------------------------------------------------------------------------------------ arms
def test_stage_arm_sets():
    assert len(c.STAGE1_ARMS) == 7 and len(c.PAPER_LONG8) == 8
    assert len(c.STAGE2_SDAR_ARMS) == 11 and len(c.STAGE2_LLADA_ARMS) == 15
    assert len(c.STAGE3_ARMS) == 16 and len(c.PAPER_SHORT9) == 9
    assert len(set(c.GATE2A2_ARMS) | set(c.STAGE1_ARMS)) == 28
    assert not set(c.GATE2A2_ARMS) & set(c.STAGE1_ARMS)
    for panel, arms in c.STAGE_ARMS.items():
        for a in arms:
            arm = c.Arm(a, c.PANEL_MODEL[panel])
            if arm.sota:
                c.make_method(arm)


@pytest.mark.parametrize("model", c.MODELS)
def test_paper_best_constructors(model):
    m = lambda a: c.make_method(c.Arm(a, model))          # noqa: E731
    x = m("sota:mage@paper_k1024_d2")
    assert isinstance(x, c.DensePrefixLayers) and x.inner.k_tokens == 1024 and x.dense_layers == (0, 1)
    assert m("sota:mage@paper_k512_d2").inner.k_tokens == 512
    assert isinstance(m("sota:mage@nom50_d2"), c.DensePrefixLayers) and m("sota:mage@nom50_d2").inner.k_tokens is None
    assert c.Arm("sota:mage@nom50_d2", model).knob == 0.50
    sd = m("sota:sparse_d@paper_r30")
    assert type(sd) is S.SparseD and (sd.rho, sd.block) == (0.30, 128)
    sd = m("sota:sparse_d@paper_short")
    assert (sd.rho, sd.block) == (0.50, 32)
    fb = m("sota:flashblock_sparsed@paper_r30")
    assert type(fb) is S.FlashBlockSparseD and (fb.rho, fb.block) == (0.30, 128)
    assert m("sota:flashblock@tau2").tau == 2
    st = m("sota:step_dllm@paper_d4")
    assert (st.rho, st.delta, st.block, st.k_min) == (0.90, 4, 16, 1)
    st = m("sota:step_dllm@paper_short")
    assert (st.rho, st.delta, st.block, st.k_min) == (0.50, 4, 16, 1)
    rs = m("sota:risa@paper_def")
    ref = S.build("risa", model=model, skip=0.95, block=32, steps_nominal=32)
    assert (rs.rho, rs.block, rs.cap_pages, rs.cold_pages, rs.dense_below) == (ref.rho, 32, 512, 128, 512)
    rs = m("sota:risa@nom50")
    assert (rs.cap_pages, rs.cold_pages, rs.dense_below) == (None, None, 0)
    assert c.Arm("sota:risa@nom50", model).knob == 0.50
    assert type(m("sota:allkept_exact")) is S.AllKept


def test_blasst_constants_frozen():
    bl = c.blasst_constants()
    for model, (a, b) in c.HANDOFF_FIT.items():
        assert bl[model]["alpha"] == pytest.approx(a, rel=1e-12) and bl[model]["beta"] == pytest.approx(b, rel=1e-12)
        assert bl[model]["c70"] == pytest.approx(a * math.exp(b * 0.70), rel=1e-12)
        assert bl[model]["c50"] == pytest.approx(a * math.exp(b * 0.50), rel=1e-12)
        assert bl[model]["c95"] == pytest.approx(a * math.exp(b * 0.95), rel=1e-9)
        arm = c.Arm("sota:blasst@paper_cal70", model)
        assert arm.blasst_c == pytest.approx(bl[model]["c70"]) and c.make_method(arm).c == arm.blasst_c
        assert c.Arm("sota:blasst@paper_cal50", model).blasst_c == pytest.approx(bl[model]["c50"])


def test_inhouse_budget_arms():
    assert c.Arm(f"{c.PRIMAL}@50", "sdar").skip == 0.50
    assert c.Arm(f"{c.PRIMAL}@35", "llada").skip == 0.35
    assert c.Arm("em:2@50", "sdar").skip == 0.50 and c.Arm("em:1", "sdar").skip == 0.95
    with pytest.raises(KeyError):
        c.Arm("geo:3@95", "sdar")
    with pytest.raises(KeyError):
        c.Arm("sota:mage@paper_k9999", "sdar")


def test_setting_class():
    assert c.setting_class("sota:mage@paper_k512_d2") == "paper_best"
    assert c.setting_class("sota:flashblock@tau2") == "paper_best"
    assert c.setting_class("sota:mage@nom95") == "matched_budget"
    assert c.setting_class("sota:blasst@cal95") == "matched_budget"
    assert c.setting_class("sota:blasst@paper_cal70") == "paper_best"
    assert c.setting_class("native_dense") == "control" and c.setting_class(c.GEO95) == "in_house"


# ------------------------------------------------------------------------------------------------ EffKV / schedule
def test_effkv_unified():
    acc = dict(read_k_rows=100., read_v_rows=50., eligible_rows=200.)
    assert c.effkv_per_call("sota:blasst@paper_cal70", acc) == pytest.approx(0.375)
    geo = dict(kept_tiles=10., refresh_opt_tiles=40., eligible_tiles=100.)
    assert c.effkv_per_call(c.GEO95, geo) == pytest.approx(0.20)
    assert c.effkv_per_call("em:2", geo) == pytest.approx(0.30)
    assert c.effkv_per_call("native_dense", dict(eligible_tiles=5.)) == 1.0
    assert c.effkv_per_canvas(0.2, 30, 5) == pytest.approx(1.2)
    agg = c.effkv_aggregate("sota:mage@nom95", [dict(read_k_rows=10, read_v_rows=10, eligible_rows=100),
                                                 dict(read_k_rows=30, read_v_rows=30, eligible_rows=100)], 10, 2)
    assert agg["effkv_per_call"] == pytest.approx(0.2) and agg["effkv_per_canvas"] == pytest.approx(1.0)


def test_schedule_tile_fallback_and_approx():
    acc = dict(denoise_layer_calls=10, dense_layer_calls=2, eligible_tiles=1000., optional_tiles=900.,
               pv_tiles=280., kept_tiles=280., kept_optional_tiles=190.)
    sch = c.schedule_of("sota:risa@nom95", [acc], 5, 1, 36)
    assert sch["granularity"].startswith("KV64") and not sch["exact_dense_rows"]
    assert sch["f_call_dense"] == pytest.approx(0.2)
    assert sch["p_sparse_v"] == pytest.approx((280 - 200) / (1000 - 200))
    assert sch["p_sparse_opt"] == pytest.approx((190 - 180) / (900 - 180))
    d2 = c.schedule_of("sota:mage@paper_k512_d2", [dict(acc, dense_layer_calls=4)], 5, 1, 20)
    assert d2["f_call_dense"] == pytest.approx((0.4 - 0.1) / 0.9)


# ------------------------------------------------------------------------------------------------ E2E compositor
def test_e2e_compositor():
    assert c.compose_sota_step(20., 10., 0.25) == pytest.approx(0.25 * 20 + 0.75 * 10)
    assert c.compose_sota_step(20., 30., 0.25) == pytest.approx(20.)                      # generous fallback
    assert c.compose_sota_step(20., 30., 0.25, fallback=False) == pytest.approx(27.5)
    assert c.compose_inhouse_step(10., 14., 2., 0.25, 4.) == pytest.approx(0.75 * 10 + 0.25 * 14 + 0.5)
    assert c.canvas_ms(12.5, 6.0) == pytest.approx(75.)
    assert c.kept_tiles(0.05, 500) == 25 and c.kept_tiles(0., 500) == 0 and c.kept_tiles(1.2, 500) == 500


def test_balanced_maps():
    from experiments.gate2s1_e2e_sota import balanced_maps, timed_arms
    g = torch.Generator().manual_seed(0)
    maps = balanced_maps(6, 20, 16, 3, 5, g)
    assert len(maps) == 3
    for mp in maps:
        assert mp[:, 16:].all() and (mp[:, :16].sum(1) == 5).all()
    ruler = timed_arms("sdar_ruler32k")
    assert len(ruler) == 27 and "sota:allkept_exact" not in ruler and c.GEO95 in ruler


# ------------------------------------------------------------------------------------------------ statistics
def test_pearson_spearman():
    x = [1, 2, 3, 4, 5]
    assert c.pearson(x, [2, 4, 6, 8, 10]) == pytest.approx(1.0)
    assert c.spearman(x, [1, 4, 9, 16, 25]) == pytest.approx(1.0)
    assert c.spearman(x, [5, 4, 3, 2, 1]) == pytest.approx(-1.0)
    assert c.ranks([10, 20, 20, 30]) == [1, 2.5, 2.5, 4]
    r = c.correlation([1, 2, 3, 4], [1, 3, 2, 4])
    assert r["spearman_rho"] == pytest.approx(0.8) and r["r2"] == pytest.approx(r["pearson_r"] ** 2)
    assert c.pearson([1, 1, 1], [1, 2, 3]) is None


def test_paired_binary():
    a = [1] * 30 + [0] * 10
    b = [1] * 25 + [0] * 15
    out = c.paired_binary(a, b, draws=2000)
    assert out["mcnemar"]["p"] <= 1.0
    assert out["delta_pp"] == pytest.approx(12.5)


# ------------------------------------------------------------------------------------------------ HumanEval scorer
def test_humaneval_scorer():
    from experiments.gate0_llada_suite_runner import score_humaneval
    from scripts.v27_humaneval import sandbox_preflight
    try:
        sandbox_preflight()
    except Exception as e:                                       # noqa: BLE001
        pytest.skip(f"sandbox unavailable: {e}")
    problem = dict(task_id="toy/0", entry_point="add", prompt="def add(a, b):\n    \"\"\"Add.\"\"\"\n",
                   test="def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n")
    good = score_humaneval("```python\ndef add(a, b):\n    return a + b\n```", problem)
    bad = score_humaneval("```python\ndef add(a, b):\n    return a - b\n```", problem)
    assert good["passed"] and not bad["passed"]


# ------------------------------------------------------------------------------------------------ guards / privacy
def test_sealed_guard():
    for ok in ("sdar_ruler32k", "llada_ruler128k", "llada_lbv2_strat100", "sdar_humaneval",
               "results/gate2s1_paper_sota_e2e_20261215/stage1_ruler/attempt001/sdar_ruler32k"):
        c.sealed_guard(ok)
    for bad in ("ruler4k_unseen", "gw90k", "dg_parents_45k", "graphwalks"):
        with pytest.raises(SystemExit):
            c.sealed_guard(bad)


def test_item_guard(tmp_path, monkeypatch):
    from experiments import gate2s1_runner as r
    now = {"h": 1.0}
    monkeypatch.setattr(c, "lease_hours", lambda lease=None: now["h"])
    g = r.ItemGuard(tmp_path, deadline_h=2.0, init_s=1800.)
    assert g.allow(0)                                            # first item: lease < deadline
    g.observe(1800.)
    now["h"] = 1.4
    assert g.allow(1)                                            # 1.4 + 0.5 <= 2.0
    g.observe(1800.)
    now["h"] = 1.6
    assert not g.allow(2) and not g.allow(3)                     # 1.6 + 0.5 > 2.0, monotone stop
    st = json.loads((tmp_path / "item_guard.json").read_text())
    assert st["stopped_at"] == 2 and r.ItemGuard(tmp_path, deadline_h=9., init_s=0.).stopped_at == 2


def test_privacy_rules(tmp_path):
    assert c.forbidden_keys_in({"a": {"prompt": 1}}) == ["/a/prompt"]
    assert c.forbidden_keys_in({"problem": {}, "x": [{"test": 1}]})
    with pytest.raises(ValueError):
        c.write_public(tmp_path / "x.json", {"outputs": ["x"]})
    p = tmp_path / "ok.json"
    p.write_text(json.dumps({"item_key": "ab", "ids": [1, 2]}))
    assert any(f["rule"] == "raw_token_field" for f in c.scan_file(p, "ok.json"))
    q = tmp_path / "fine.json"
    q.write_text(json.dumps({"item_key": "ab", "passed": True}))
    assert c.scan_file(q, "fine.json") == []


def test_public_record_has_no_forbidden_keys():
    from experiments import gate2s1_runner as r
    arm = c.Arm("sota:mage@paper_k512_d2", "sdar")
    acc = dict(eligible_tiles=100., kept_tiles=40., eligible_rows=6400., eligible_optional_rows=6000.,
               read_k_rows=2000., read_v_rows=2000., read_optional_v_rows=1700., denoise_layer_calls=36,
               dense_layer_calls=4, dense_call_eligible_rows=700., dense_call_eligible_optional_rows=650.,
               last_layer_calls=1, last_layer_dense_calls=0, effkv_per_call=0.31)
    res = dict(tokens=[1, 2, 3], N=3, C=1, block_calls=[3], finished=True, seconds=1.0, events={"dense_layer": 2},
               native={})
    row = dict(id="secret-id", ids=list(range(50)), budget=1024, prompt="SECRET", problem={"test": "x"})
    rec = r.public_record(row, arm, res, acc, 0.5, "sdar_humaneval", 1.0, None)
    assert c.forbidden_keys_in(rec) == []
    blob = json.dumps(rec)
    assert "SECRET" not in blob and "secret-id" not in blob
    assert rec["schedule"]["mode"] == "mixed_d2" and rec["cohort_label"].startswith("previously_examined")


# ------------------------------------------------------------------------------------------------ report helpers
def test_smoke_checks_corrected_rule():
    from experiments import gate2s1_report as rep
    arm = lambda e, ev=None: dict(effkv_per_call=e, nonfinite_layer_calls=0, events=ev or {})   # noqa: E731
    rec = dict(arms_long={"sota:allkept_exact": arm(1.0), "sota:mage@nom95": arm(0.15), "allkept_fa4": arm(1.0),
                          "sota:mage@paper_k1024_d2": arm(0.2, {"dense_layer": 4})},
               arms_short={"em:2@50": arm(1.025), "sota:risa@paper_def": arm(1.0),
                           "sota:mage@paper_k512_d2": arm(0.99, {"dense_layer": 2})})
    checks, ok = rep.smoke_checks(rec)
    assert ok and checks["inhouse_effkv_finite_positive"]
    rec["arms_short"]["sota:risa@paper_def"] = arm(1.01)
    assert not rep.smoke_checks(rec)[1]                    # a SOTA arm can never exceed EffKV 1


def test_frontier():
    from experiments import gate2s1_report as rep
    pts = {"a": (90., 1.0), "b": (85., 0.5), "c": (80., 0.8), "d": (90., 2.0)}
    assert rep.frontier(pts) == ["a", "b"]


def test_spot_derived_mage_sensitivity():
    from experiments import gate2s1_report as rep
    spot = dict(status="complete", results=[
        dict(geometry="4x131072", op="ours_foldedsparse@0.95", median_us=80.),
        dict(geometry="4x131072", op="mage_triton_sparse@0.95", median_us=70.),
        dict(geometry="4x131072", op="sparsed_flex_sparse@0.95", median_us=200.),
        dict(geometry="4x131072", op="ours_dense_splitdensefused", median_us=400.)])
    base = dict(model="llada", cell="4x131072", panel="llada_ruler128k", N_over_C=4., step_dense_ms=15.)
    lat = [dict(base, arm="sota:mage@nom95", sparse_step_ms=10., f_call_dense=0.25, canvas_ms=4 * (0.25 * 15 + 7.5)),
           dict(base, arm=c.GEO95, canvas_ms=44.9)]
    summ = {"llada_ruler128k": {"sota:mage@nom95": dict(accuracy=87.), c.GEO95: dict(accuracy=85.)}}
    d = rep.spot_derived(spot, lat, summ)
    row = d["comparison"][0]
    assert row["mage_over_ours"] == 70. / 80. and row["sparsed_over_ours"] == 200. / 80.
    s, = d["mage_kernel_sensitivity"]
    assert s["per_layer_attention_delta_us"] == 10.
    # 20 layers x 10 us = 0.2 ms off the sparse step: (0.25 x 15 + 0.75 x 9.8) x 4 = 44.4 ms
    assert abs(s["canvas_ms_mage_kernel_attention"] - 4 * (0.25 * 15 + 0.75 * 9.8)) < 1e-9
    assert not s["dominates_geo95_same_backend"] and s["dominates_geo95_mage_kernel"]
    assert rep.spot_derived(dict(status="not_run"), lat, summ) is None


def test_consumer_matched_did():
    from experiments import gate2s1_report as rep
    mk = lambda v: {f"k{i}": dict(passed=bool(x)) for i, x in enumerate(v)}               # noqa: E731
    tab = {"allkept_fa4": mk([1, 1, 0, 0]), "geo:2:disc=fast@50": mk([1, 0, 0, 0]),
           "sota:allkept_exact": mk([1, 1, 1, 0]), "sota:mage@nom50_d2": mk([1, 1, 1, 1])}
    cm = rep.consumer_matched("sdar_humaneval", tab)
    assert cm["headline"] == "geo:2:disc=fast@50"
    assert cm["own_control"]["sota:mage@nom50_d2"]["control"] == "sota:allkept_exact"
    assert abs(cm["own_control"]["sota:mage@nom50_d2"]["delta_pp"] - 25.) < 1e-9
    assert abs(cm["own_control"]["geo:2:disc=fast@50"]["delta_pp"] + 25.) < 1e-9
    # (SOTA - its control) - (geo - allkept_fa4) = (+25) - (-25) = +50 pp
    assert abs(cm["did_vs_headline"]["sota:mage@nom50_d2"]["delta_pp"] - 50.) < 1e-9
    assert "sota:allkept_exact" not in cm["did_vs_headline"] and rep.own_control("native_dense") is None
