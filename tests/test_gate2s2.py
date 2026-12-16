"""CPU unit tests of the Gate 2S-2 (D-066) DiffusionGemma fair-SOTA harness pieces: the 22-arm matrix, the frozen
BLASST constants, ``DensePrefixLayers(dense_layers=(5,))``, ``CountedSotaRoute`` on the 5 GLOBAL layers, the sealed
guard, the EffKV formulas and the SOTA schedule."""
import math

import pytest
import torch

from experiments import gate2s2_common as c


def test_arm_matrix_resolves():
    assert len(c.ARMS22) == 22
    kinds = {a: c.Arm(a).kind for a in c.ARMS22}
    assert kinds[c.DENSE_FULL] == "dense" and c.Arm(c.DENSE_FULL).mode == "FULL"
    assert all(c.Arm(a).mode == "PIECEWISE" for a in c.ARMS22 if a != c.DENSE_FULL)
    assert sum(k == "sota" for k in kinds.values()) == 16
    assert kinds["em:2"] == "em" and kinds[c.GEO90] == "geo" and kinds["allkept_fa4"] == "allkept"
    assert sum(c.setting_class(a) == "paper_best" for a in c.ARMS22) == 9
    assert sum(c.setting_class(a) == "matched_budget" for a in c.ARMS22) == 6
    for a in c.GW_AUDIT + c.GW_CLEAN + c.LB_AUDIT + c.LB_CLEAN + c.LB_SOTA9:
        c.Arm(a)
    assert c.Arm("primal_b64").fixed == 64 and c.Arm("em2b_b128").policy_spec() == "uniform:128"
    assert c.Arm("em:2").policy_spec() == "uniformx:2" and c.Arm(c.GEO95).skip == 0.95
    with pytest.raises(KeyError):
        c.Arm("sota:mage@match")
    with pytest.raises(KeyError):
        c.Arm("geo:2:disc=fast@80")


def test_budget_rules():
    from experiments.gate1_bvsa_selectors import prefix_budget
    assert c.Arm("primal_b64").budget_rule()(2000, 5) == 64
    assert c.Arm("primal_b128").budget_rule()(100, 5) == 95
    assert c.Arm(c.GEO95).budget_rule()(2020, 5) == prefix_budget(2020, 5, 0.95) == 96
    assert c.Arm(c.GEO90).budget_rule()(516, 5) == prefix_budget(516, 5, 0.90)


def test_blasst_constants_frozen():
    b = c.blasst_constants()
    assert b["alpha"] == 138.1981573272403 and b["beta"] == 8.361909812835835
    assert math.isclose(b["c70"], 138.1981573272403 * math.exp(8.361909812835835 * 0.70))
    assert math.isclose(b["c95"], 138.1981573272403 * math.exp(8.361909812835835 * 0.95))
    assert 48000 < b["c70"] < 48300 and 389000 < b["c95"] < 390000
    assert c.blasst_lambda(b["c70"], 131072) < 0.38 and c.blasst_lambda(b["c95"], 32768) == 1.0
    assert c.Arm("sota:blasst@paper_cal70").blasst_c == b["c70"]


def test_sota_constructors():
    from experiments import gate1_15_sota as S
    m = c.make_method(c.Arm("sota:sparse_d@nom95"))
    assert isinstance(m, S.SparseD) and math.isclose(m.rho, 0.05) and m.block == 128
    m = c.make_method(c.Arm("sota:step_dllm@nom95"))
    assert isinstance(m, S.StepDLLM) and m.delta == 10 and math.isclose(m.rho, 0.95)
    m = c.make_method(c.Arm("sota:step_dllm@paper_d4"))
    assert m.delta == 4 and math.isclose(m.rho, 0.90) and m.block == 16
    m = c.make_method(c.Arm("sota:risa@paper_def"))
    assert isinstance(m, S.Risa) and m.cap_pages == 512 and m.cold_pages == 128 and m.block == 256
    m = c.make_method(c.Arm("sota:risa@nom95"))
    assert isinstance(m, S.Risa) and m.cap_pages is None and m.block == 256
    assert isinstance(c.make_method(c.Arm("sota:flashblock@tau2")), S.FlashBlock)
    m = c.make_method(c.Arm("sota:mage@paper_k1024"))
    assert isinstance(m, S.Mage) and m.k_tokens == 1024
    m = c.make_method(c.Arm("sota:mage@paper_k512_d5"))
    assert isinstance(m, c.DensePrefixLayers5) and m.dense_layers == (5,) and m.inner.k_tokens == 512
    assert isinstance(c.make_method(c.Arm("sota:allkept_exact")), S.AllKept)


def _ctx(layer, call=1, L=320, start=256, H=4, KV=2, R=8, D=16, seed=0):
    from experiments import gate1_15_sota as S
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(H, R, D, generator=g).to(torch.bfloat16)
    k = torch.randn(KV, L, D, generator=g).to(torch.bfloat16)
    v = torch.randn(KV, L, D, generator=g).to(torch.bfloat16)
    return S.Ctx(layer=layer, call=call, start=start, q=q, k=k, v=v, scale=1.0, budget_tiles=2, changed=R,
                 gen_start=start, prompt_len=start)


def test_dense_prefix_layers5():
    from experiments import gate1_15_sota as S
    w = c.DensePrefixLayers5(S.Mage(k_tokens=64))
    w.new_request(prompt_len=256)
    w.new_canvas(256, 320)
    out, lse, kind, rk, rv = w.call(_ctx(5))
    assert kind == "dense_layer" and rk is None and rv is None
    ref, _, _ = S.exact_attention(_ctx(5).q, _ctx(5).k, _ctx(5).v, 1.0)
    assert torch.equal(out, ref)
    out, lse, kind, rk, rv = w.call(_ctx(11, call=1))
    assert kind == "dense_select"                                  # MAGE Algorithm 1: call 1 dense + selection
    out, lse, kind, rk, rv = w.call(_ctx(11, call=2))
    assert kind == "sparse" and rv is not None and int(rv[..., :256].sum()) < rv[..., :256].numel()
    assert w.describe()["dense_layers"] == [5]


def test_counted_route_dense_layer5_on_global_layers():
    from experiments import gate1_15_sota as S
    from experiments import gate2s1_common as g2s1
    from experiments.gate1_bvsa_selectors import prefix_budget
    route = g2s1.CountedSotaRoute(c.DensePrefixLayers5(S.Mage(k_tokens=64)),
                                  budget_fn=lambda t, m: prefix_budget(t, m, 0.95), scale=1.0, audit=True,
                                  layers=c.N_LAYERS)
    route.layer0 = c.GLOBAL[0]
    route.new_request(prompt_len=256)
    route.new_canvas(256, 320)
    for call in (1, 2):
        route.begin_call(call)
        for layer in c.GLOBAL:
            ctx = _ctx(layer, call)
            out = route(layer, ctx.q, ctx.k, ctx.v)
            assert out.shape == ctx.q.shape and out.dtype == torch.bfloat16
    acc = c.sota_accounting(route)
    # call 1: every layer dense (MAGE dense select); call 2: layer 5 dense (wrapper), layers 11..29 sparse
    assert acc["denoise_layer_calls"] == 10 and acc["dense_layer_calls"] == 6
    assert acc["last_layer_calls"] == 2 and acc["last_layer_dense_calls"] == 1
    units = 4 * 1
    assert acc["dense_call_eligible_rows"] == 6 * units * 320
    assert acc["dense_call_eligible_optional_rows"] == 6 * units * 256
    assert acc["read_v_rows"] < acc["eligible_rows"]
    sch = c.schedule_of("sota:mage@paper_k1024_d5", [acc], 2, 1)
    assert sch["mode"] == "mixed_d5" and sch["f_call_dense"] == 0.5 and math.isclose(sch["f_layer_dense"], 0.6)
    assert 0 <= sch["p_sparse_v"] < 1 and 0 <= sch["p_sparse_opt"] < 1


def test_counted_route_allkept_is_dense():
    from experiments import gate1_15_sota as S
    from experiments import gate2s1_common as g2s1
    route = g2s1.CountedSotaRoute(S.AllKept(), budget_fn=lambda t, m: 1, scale=1.0, audit=True, layers=c.N_LAYERS)
    route.layer0 = 5
    route.new_request(prompt_len=256)
    route.new_canvas(256, 320)
    route.begin_call(1)
    for layer in c.GLOBAL:
        ctx = _ctx(layer)
        route(layer, ctx.q, ctx.k, ctx.v)
    acc = c.sota_accounting(route)
    assert acc["dense_layer_calls"] == 5 and acc["last_layer_dense_calls"] == 1
    n, d = c.effkv_parts("sota:allkept_exact", acc)
    assert n == d


def test_effkv_formulas():
    acc = dict(kept_tiles=100., refresh_opt_tiles=400., eligible_tiles=1000.)
    n, d = c.effkv_parts(c.GEO95, acc)
    assert math.isclose(n / d, (100 + 0.25 * 400) / 1000)
    n, d = c.effkv_parts("primal_b64", acc)
    assert math.isclose(n / d, 0.2)
    n, d = c.effkv_parts("em:2", acc)
    assert math.isclose(n / d, (100 + 0.5 * 400) / 1000)
    n, d = c.effkv_parts("em2b_b128", acc)
    assert math.isclose(n / d, 0.3)
    n, d = c.effkv_parts("sota:sparse_d@paper_r30", dict(read_k_rows=600., read_v_rows=200., eligible_rows=1000.))
    assert math.isclose(n / d, 0.4)
    for a in (c.DENSE_FULL, c.DENSE_PW, "allkept_fa4"):
        n, d = c.effkv_parts(a, acc)
        assert n == d
    agg = c.effkv_aggregate(c.GEO95, [acc, acc], 10, 2)
    assert math.isclose(agg["effkv_per_canvas"], 5 * 0.2)


def test_sealed_guard():
    for bad in ("ruler4k_unseen", "dg_gw45k_parents", "90k/parents", "aime26", "RULER_4K"):
        with pytest.raises(SystemExit):
            c.sealed_guard(bad)
    c.sealed_guard("dg_ruler32k", "dg_ruler128k", "dg_gw90k", "dg_lbv2_strat60", "gw-639", "ruler128k_unseen_dg")


def test_job_parse_and_keys():
    from experiments import gate2s2_dg_runner as r
    j = r.parse_job(f"dg_lbv2_strat60:clean={c.DENSE_PW},em:2,{c.GEO90}|subset=clean30")
    assert j["phases"] == [("clean", [c.DENSE_PW, "em:2", c.GEO90])] and j["subset"] == "clean30"
    j = r.parse_job("dg_gw90k:audit=allkept_fa4,primal_b64;clean=dense_piecewise,primal_b64|guard=8.9")
    assert j["phases"] == [("audit", ["allkept_fa4", "primal_b64"]), ("clean", [c.DENSE_PW, "primal_b64"])]
    assert j["guard_hours"] == 8.9 and j["panel"] == "dg_gw90k"
    j = r.parse_job(f"dg_ruler32k:audit={c.GEO95},sota:mage@paper_k1024_d5,sota:blasst@paper_cal70")
    assert j["phases"][0][1] == [c.GEO95, "sota:mage@paper_k1024_d5", "sota:blasst@paper_cal70"]
    with pytest.raises(KeyError):
        r.parse_job("dg_ruler32k:audit=sota:mage@match")
    with pytest.raises(AssertionError):
        r.parse_job("dg_ruler32k:score=allkept_fa4")
    k = c.item_key("dg_ruler32k", "niah_single_1/u32000")
    assert len(k) == 16 and k == c.item_key("dg_ruler32k", "niah_single_1/u32000") and "niah" not in k
    assert c.arm_dir(c.GEO95) == "geo_2_disc-fast_at_95"
    assert r.expected_refresh(c.Arm(c.GEO95), [5, 9]) == 5 * (2 + 3)
    assert r.expected_refresh(c.Arm("sota:flashblock@tau2"), [5, 9]) == 70
    assert c.GUARDS["stage2"] < c.GUARDS["stage3"] < c.GUARDS["stage5b"] < c.WORKER_CUTOFF_HOURS < c.HARD_CAP_HOURS


def test_kept_tiles_and_compose():
    assert c.kept_tiles(0.05, 2000) == 100 and c.kept_tiles(1.2, 10) == 10
    assert c.compose_sota_step(10., 4., 0.25) == 0.25 * 10 + 0.75 * 4
    assert c.compose_sota_step(10., 14., 0.) == 10.
    assert math.isclose(c.compose_inhouse_step(4., 8., 1., 0.25, 5.), 0.75 * 4 + 0.25 * 8 + 0.2)


def test_report_extractors_and_stats():
    from experiments import gate2s2_report as r
    assert r.dg_final_response("<|channel>thought\nx<channel|>The correct answer is (B)<turn|>tail", True) == \
        "The correct answer is (B)"
    assert r.dg_final_response("unfinished thought", True) == ""
    assert r.dg_final_response("plain<eos>", False) == "plain"
    assert r.cut_at_end("abc<turn|>def<eos>") == "abc"
    q = r.ratio_ci([1., 2., 3.], [2., 4., 6.])
    assert math.isclose(q["ratio"], 0.5) and math.isclose(q["ci_lo"], 0.5) and math.isclose(q["geo_mean_ratio"], 0.5)
    stats = {p: {f"{g} vs allkept_fa4": dict(delta_pp=0., ci_lo=-1., ci_hi=1., one_sided_lb95=-0.5, n=10,
                                             p_ni_one_sided=pv)
                 for g, pv in ((c.GEO90, 0.001), (c.GEO95, 0.02))} for p in ("dg_ruler32k", "dg_ruler128k")}
    ni = r.ni_tests(stats)
    assert len(ni) == 4 and [t["ni_pass"] for t in ni] == [True, False, True, False]
    assert all(t["p_ni_holm"] >= t["p_ni"] for t in ni)


def test_e2e_balanced_map():
    from experiments import gate2s2_dg_e2e as e
    g = torch.Generator().manual_seed(0)
    m = e.balanced_map(32, 100, 96, 7, g)
    assert m.shape == (32, 100) and bool(m[:, 96:].all()) and (m[:, :96].sum(1) == 7).all()
    assert {x["cell"] for x in e.CELLS} == {"32K", "90K", "128K"}
    assert e.CELLS[1]["maps"][c.GEO95] == "primal_b64" and e.CELLS[1]["sota_panel"] == "dg_ruler128k"


def test_flashblock_dg_shape_fix_r256():
    """Frozen FlashBlock indexes out of bounds at R = 256 (DG canvas); the DG wrapper equals the reference (internal
    rows [start, L) + external rows [0, start) merged == dense) and keeps the frozen semantics at R = 32."""
    from experiments import gate1_15_sota as S
    for R in (256, 32):
        ctx = _ctx(11, call=1, L=400, start=300, H=4, KV=2, R=R, D=16)
        fb = c.flashblock_dg_class()(tau=2)
        fb.new_canvas(300, 400)
        out, lse, kind, rk, rv = fb.call(ctx)
        ref, rl, _ = S.exact_attention(ctx.q, ctx.k, ctx.v, 1.0)
        assert kind == "dense_first" and torch.allclose(out, ref, atol=1e-5) and torch.allclose(lse, rl, atol=1e-5)
        ctx2 = _ctx(11, call=2, L=400, start=300, H=4, KV=2, R=R, D=16)
        ctx2.changed = 0
        out2, _, kind2, rk2, rv2 = fb.call(ctx2)
        assert kind2 == "reuse" and rv2.shape == (4, 1, 400) and bool(rv2[..., 300:].all()) and not rv2[..., :300].any()
        if R == 32:
            frozen = S.FlashBlock(tau=2)
            frozen.new_canvas(300, 400)
            o_f, l_f, k_f, _, _ = frozen.call(ctx)
            assert k_f == kind and torch.equal(o_f, out) and torch.equal(l_f, lse)
    with pytest.raises((IndexError, RuntimeError)):
        S.FlashBlock(tau=2).call(_ctx(11, call=1, L=400, start=300, H=4, KV=2, R=256, D=16))
    assert type(c.make_method(c.Arm("sota:flashblock@tau2"))).__name__ == "FlashBlockDG"
