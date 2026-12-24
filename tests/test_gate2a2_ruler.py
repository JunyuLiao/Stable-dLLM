"""Gate 2A-2 (D-062) CPU unit tests: official RULER scorer parity, the unified EffKV formulas for every method class,
the Fair-Protocol arm suite (tiers, BLASST c_90 / c_95, paper defaults), non-degeneracy of ``mage@paper_k512`` and
``risa@paper_def`` on synthetic tensors, task-stratified bootstrap / Holm / Pareto, the Tier 4 guard, the sealed
guard and the privacy writers. GPU parity / determinism / arm smoke run on the lease (``gate2a2_ruler_runner
gputest``)."""
import json
import math
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate2a2_common as c  # noqa: E402


# ------------------------------------------------------------------------------------------------ RULER scorer
def test_scorer_matches_pinned_metric_and_v31_helper():
    from scripts.v31_official import ruler_postprocess, ruler_sample_score
    m = c.metrics()
    cases = [("niah", "The special magic number is 123 and 456.", ["123", "456"]),
             ("niah", "only 123 here", ["123", "456"]),
             ("variable_tracking", "VAR AAA VAR BBB", ["aaa", "bbb", "ccc"]),
             ("common_words_extraction", "  apple\x01banana ", ["apple", "banana", "cherry"]),
             ("freq_words_extraction", "", ["x", "y", "z"]),
             ("qa", "Paris is the answer", ["paris", "Lyon"]),
             ("qa", "no", ["paris"])]
    for base, text, refs in cases:
        ours = c.sample_score(base, text, refs)
        theirs = ruler_sample_score(m[base]["metric_fn"], ruler_postprocess(text), refs)
        assert ours == theirs
        assert round(ours, 2) == m[base]["metric_fn"]([c.postprocess(text)], [refs])
    assert c.sample_score("niah", "only 123 here", ["123", "456"]) == 50.0
    assert c.sample_score("qa", "Paris is the answer", ["paris", "Lyon"]) == 100.0
    assert m["niah"]["metric_fn"].__name__ == "string_match_all"
    assert m["qa"]["metric_fn"].__name__ == "string_match_part"


def test_scorer_identity_and_caps():
    assert c.sha(c.RULER_METRICS) == c.RULER_METRICS_SHA256
    assert c.RULER_METRICS_SHA256.startswith("6740467c")
    caps = c.official_caps()
    base = c.task_base_map()
    assert caps == {t: c.OFFICIAL_CAPS[base[t]] for t in c.TASKS}
    assert {caps[t] for t in c.TASKS if t.startswith("niah")} == {128}
    assert (caps["vt"], caps["cwe"], caps["fwe"], caps["qa_1"], caps["qa_2"]) == (30, 120, 50, 32, 32)


def test_equal_task_average():
    by = {"a": [100., 0.], "b": [50.], "c": [0., 0., 0.]}
    assert c.equal_task_average(by) == pytest.approx((50 + 50 + 0) / 3)
    rows = {t: [10. * i for i in range(10)] for t in c.TASKS}
    assert c.equal_task_average(rows) == pytest.approx(45.0)


def test_judge_wraps_gold():
    j = c.judge("magic 77", dict(task_base="niah", outputs=["77"]))
    assert j["score"] == 100.0 and j["correct"] == 100.0


# ------------------------------------------------------------------------------------------------ EffKV (D-062)
def test_effkv_dense_and_controls():
    for arm in ("native_dense", "allkept_fa4", "sota:allkept_exact"):
        assert c.method_class(arm) == "control"
        assert c.effkv_per_call(arm, dict(eligible_tiles=1000, kept_tiles=1000, eligible_rows=64000,
                                          read_k_rows=64000, read_v_rows=64000)) == 1.0


def test_effkv_geo_charges_fp8_discovery():
    acc = dict(eligible_tiles=10000, kept_tiles=500, refresh_opt_tiles=2400)
    assert c.method_class("geo:2:disc=fast@95") == "geo"
    assert c.effkv_per_call("geo:2:disc=fast@95", acc) == pytest.approx(500 / 10000 + 0.25 * 2400 / 10000)
    assert c.effkv_per_call("geo:2:disc=fast@90", acc) == pytest.approx(0.11)


def test_effkv_em_charges_bf16_discovery():
    acc = dict(eligible_tiles=10000, kept_tiles=1000, refresh_opt_tiles=2400)
    for arm in ("em:1", "em:2"):
        assert c.method_class(arm) == "em"
        assert c.effkv_per_call(arm, acc) == pytest.approx(0.1 + 0.5 * 0.24)


@pytest.mark.parametrize("arm", ["sota:sparse_d@nom95", "sota:mage@nom90", "sota:mage@paper_k512",
                                 "sota:risa@paper_def", "sota:step_dllm@nom95", "sota:flashblock_sparsed@nom90"])
def test_effkv_selecting_sotas_native_rows(arm):
    acc = dict(eligible_rows=1_000_000, read_k_rows=300_000, read_v_rows=300_000, eligible_tiles=15625,
               kept_tiles=15000)                       # tile counts deliberately ignored (no 64-tile rounding)
    assert c.method_class(arm) == "sota"
    assert c.effkv_per_call(arm, acc) == pytest.approx(0.30)


def test_effkv_blasst_half_plus_half_pv():
    skip_v = 0.8
    acc = dict(eligible_rows=1_000_000, read_k_rows=1_000_000, read_v_rows=1_000_000 * (1 - skip_v))
    for arm in ("sota:blasst@cal95", "sota:blasst@cal90"):
        assert c.effkv_per_call(arm, acc) == pytest.approx(0.5 + 0.5 * (1 - skip_v))


def test_effkv_per_canvas_and_aggregation():
    assert c.effkv_per_canvas(0.2, 40, 10) == pytest.approx(0.8)
    accs = [dict(eligible_tiles=100, kept_tiles=10, refresh_opt_tiles=20),
            dict(eligible_tiles=300, kept_tiles=15, refresh_opt_tiles=60)]
    agg = c.effkv_aggregate("geo:2:disc=fast@95", accs, N=30, C=10)
    assert agg["effkv_per_call"] == pytest.approx((25 + 0.25 * 80) / 400)
    assert agg["effkv_per_canvas"] == pytest.approx(3 * agg["effkv_per_call"])
    assert agg["effkv_saving"] == pytest.approx(1 - agg["effkv_per_call"])


def test_effkv_real_sota_route_accounting():
    """SotaRoute on synthetic tensors: dense first call = 1.000; BLASST = 0.5 + 0.5 (1 - V skip); MAGE native rows."""
    import torch
    from experiments import gate1_15_sota as S
    torch.manual_seed(0)
    H, KV, D, start, R = 4, 2, 16, 1024, 32
    L = start + R
    k = torch.randn(KV, L, D).bfloat16()
    v = torch.randn(KV, L, D).bfloat16()
    q = torch.randn(H, R, D).bfloat16() * 3

    def run(method, calls=3):
        sr = S.SotaRoute(method, budget_fn=lambda t, m: 2, scale=D ** -0.5, audit=True)
        sr.new_request(prompt_len=start)
        sr.new_canvas(start, L)
        for call in range(1, calls + 1):
            sr.begin_call(call)
            for layer in range(2):
                sr(layer, q, k, v)
        return sr.summary()
    s = run(S.AllKept())
    assert c.effkv_per_call("sota:allkept_exact", s) == 1.0
    s = run(S.Blasst(c=4.0))
    acc = dict(eligible_rows=s["eligible_rows"], read_k_rows=s["read_k_rows"], read_v_rows=s["read_v_rows"])
    assert s["read_k_rows"] == s["eligible_rows"]
    assert c.effkv_per_call("sota:blasst@cal95", acc) == pytest.approx(0.5 + 0.5 * (1 - s["skip_v_rows"]))
    s = run(S.Mage(k_tokens=100))
    # call 1 dense (2 layers x H units x L rows); calls 2, 3 read 100 prefix + R canvas rows per unit
    exp = 2 * H * L + 2 * 2 * H * (100 + R)
    assert s["read_v_rows"] == exp and s["read_k_rows"] == exp
    assert c.effkv_per_call("sota:mage@paper_k512", s) == pytest.approx(exp / (3 * 2 * H * L))


# ------------------------------------------------------------------------------------------------ arm suite
def test_arm_suite_tiers():
    assert len(c.ARMS) == 21 and len(set(c.ARMS)) == 21
    assert c.TIER1 == ("native_dense", "allkept_fa4", "em:1", "em:2", "geo:2:disc=fast@90", "geo:2:disc=fast@95")
    assert c.TIER2[0] == "sota:allkept_exact" and len(c.TIER2) == 7 and "sota:blasst@cal95" in c.TIER2
    assert c.TIER3 == ("sota:mage@paper_k512", "sota:risa@paper_def")
    assert len(c.TIER4) == 6 and "sota:blasst@cal90" in c.TIER4
    assert not any("match" in a or "max_sparse" in a for a in c.ARMS)
    assert len(c.FAITHFUL_SOTAS) == 14 and "sota:allkept_exact" not in c.FAITHFUL_SOTAS


def test_blasst_c90_c95_frozen():
    bl = c.blasst_constants()
    assert bl["sdar"]["c95"] == pytest.approx(12448.92, abs=0.01)
    assert bl["llada"]["c95"] == pytest.approx(6589.92, abs=0.01)
    # the handoff quotes c_90 "~ 6846.84 / ~ 3530.44"; the contract is the formula on the frozen fit (6859.81 /
    # 3531.38, within 0.2 % / 0.03 % of the quoted approximations; disclosed in the protocol)
    assert bl["sdar"]["c90"] == pytest.approx(6846.84, rel=3e-3)
    assert bl["llada"]["c90"] == pytest.approx(3530.44, rel=3e-3)
    for m in c.MODELS:
        assert bl[m]["c90"] == pytest.approx(bl[m]["alpha"] * math.exp(bl[m]["beta"] * 0.90))


def test_arm_parsing_and_sota_constructors():
    from experiments import gate1_15_sota as S
    from experiments.gate2a2_ruler_runner import Arm, build_sota
    bl = c.blasst_constants()
    for model in c.MODELS:
        for name in c.ARMS:
            a = Arm(name, model, bl)
            if not a.sota:
                assert a.skip == (0.90 if name.endswith("@90") else 0.95)
                continue
            sr = build_sota(a, 0.1)
            m = sr.method
            if name == "sota:mage@paper_k512":
                assert isinstance(m, S.Mage) and m.k_tokens == 512
            elif name == "sota:risa@paper_def":
                assert isinstance(m, S.Risa) and (m.cap_pages, m.cold_pages) == (512, 128)
                assert m.rho == (1.0 if model == "sdar" else 0.5) and m.block == 32 and m.grace == 8
                assert m.page == 16 and tuple(m.protect) == (4, 8)
            elif name.startswith("sota:blasst"):
                assert isinstance(m, S.Blasst) and m.c == bl[model]["c95" if name.endswith("cal95") else "c90"]
            elif name == "sota:allkept_exact":
                assert isinstance(m, S.AllKept)
            elif name.startswith("sota:sparse_d") or name.startswith("sota:flashblock_sparsed"):
                assert m.rho == pytest.approx(0.05 if name.endswith("nom95") else 0.10) and m.block == 128
            elif name.startswith("sota:step_dllm"):
                assert (m.rho, m.delta, m.block, m.k_min) == (a.knob, 6, 16, 1)
            elif name.startswith("sota:risa@nom"):
                assert m.cap_pages is None and m.cold_pages is None        # 4 B / B from the budget rule
            elif name.startswith("sota:mage@nom"):
                assert m.k_tokens is None                                    # B * 64 from the budget rule
            assert sr.budget_fn(513, 1) >= 1
    with pytest.raises(KeyError):
        Arm("sota:mage@match", "sdar", bl)
    with pytest.raises(KeyError):
        Arm("sota:sparse_d@kmax_sparse_1tile", "llada", bl)


def _risa_sequence(method, *, prompt=8192, blocks=12, H=4, KV=2, D=16, block=32, budget=4):
    """Feed one request (prompt + ``blocks`` committed canvases) through a SotaRoute; returns per-call read stats of
    the last canvas (seed call 1 and plan call 2)."""
    import torch
    from experiments import gate1_15_sota as S
    torch.manual_seed(1)
    total = prompt + (blocks + 1) * block
    K = torch.randn(KV, total, D).bfloat16()
    V = torch.randn(KV, total, D).bfloat16()
    sr = S.SotaRoute(method, budget_fn=lambda t, m: budget, scale=D ** -0.5, audit=True)
    sr.new_request(prompt_len=prompt)
    out = {}
    for b in range(blocks + 1):
        start = prompt + b * block
        L = start + block
        sr.new_canvas(start, L)
        q = torch.randn(H, block, D).bfloat16() * 2
        for call in (1, 2):
            sr.begin_call(call)
            before = float(sr.stats.acc["read_v"]) if sr.stats is not None else 0.
            sr(0, q, K[:, :L], V[:, :L])
            out[(b, call)] = (float(sr.stats.acc["read_v"]) - before) / (H * L)
    return out


def test_risa_paper_default_nondegenerate():
    from experiments import gate1_15_sota as S
    fr = _risa_sequence(S.Risa(rho=0.5, block=32, cap_pages=512, cold_pages=128), prompt=20000)
    nom = _risa_sequence(S.Risa(rho=0.5, block=32, cap_pages=None, cold_pages=None), prompt=20000)
    last = max(b for b, _ in fr)
    plan_paper, plan_nom = fr[(last, 2)], nom[(last, 2)]
    assert 0 < plan_paper < 1 and 0 < plan_nom < 1            # sparse plan calls, not dense
    assert plan_paper > plan_nom                              # paper cap (512 pages) reads more than 4B pages
    assert plan_paper <= (512 + 12 + 128) * 16 / 20000 + 0.05  # bounded by cap + protected + cold quota (+ grace)


def test_mage_paper_k512_nondegenerate():
    import torch
    from experiments import gate1_15_sota as S
    torch.manual_seed(2)
    H, KV, D, start, R = 4, 2, 16, 4096, 32
    L = start + R
    k, v = torch.randn(KV, L, D).bfloat16(), torch.randn(KV, L, D).bfloat16()
    q = torch.randn(H, R, D).bfloat16()
    reads = {}
    for name, m in (("paper", S.Mage(k_tokens=512)), ("nom95", S.Mage())):
        sr = S.SotaRoute(m, budget_fn=lambda t, mand: 3, scale=D ** -0.5, audit=True)
        sr.new_request(prompt_len=start)
        sr.new_canvas(start, L)
        for call in (1, 2):
            sr.begin_call(call)
            sr(0, q, k, v)
        reads[name] = sr.summary()["read_v_rows"] - H * L          # call 2 reads only
    assert reads["paper"] == H * (512 + R)
    assert reads["nom95"] == H * (3 * 64 + R)


# ------------------------------------------------------------------------------------------------ statistics
def test_stratified_bootstrap_point_ci_ni():
    a = [100., 100., 0., 50.] * 13
    b = [100., 0., 0., 50.] * 13
    strata = [t for t in c.TASKS for _ in range(4)]
    r = c.stratified_bootstrap(a, b, strata, draws=2000, seed=1, margin=-2.0)
    assert r["delta_pp"] == pytest.approx(25.0)
    assert r["ci_lo"] <= 25.0 <= r["ci_hi"] and r["ni_pass"] and r["strata"] == 13
    same = c.stratified_bootstrap(a, a, strata, draws=500, seed=1, margin=-2.0)
    assert same["delta_pp"] == 0 and same["ci_lo"] == 0 and same["ci_hi"] == 0 and same["ni_pass"]
    worse = c.stratified_bootstrap(b, a, strata, draws=500, seed=1, margin=-2.0)
    assert not worse["ni_pass"] and worse["p_ni_one_sided"] > 0.5


def test_stratified_bootstrap_equal_task_weights():
    a = [100.] * 3 + [0.] * 1
    b = [0.] * 4
    strata = ["x", "x", "x", "y"]
    r = c.stratified_bootstrap(a, b, strata, draws=200, seed=3)
    assert r["delta_pp"] == pytest.approx(50.0)                       # task means 100 and 0, not item mean 75


def test_holm_and_pareto():
    assert c.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    ok, dom = c.pareto_undominated((80., 0.5), {"x": (79., 0.4), "y": (81., 0.6), "z": (80., 0.5)})
    assert ok and not dom
    ok, dom = c.pareto_undominated((80., 0.5), {"x": (80., 0.4)})
    assert not ok and dom == ["x"]
    ok, dom = c.pareto_undominated((80., 0.5), {"x": (85., 0.5)})
    assert not ok


def test_report_pareto_and_criteria_wiring():
    from experiments import gate2a2_report as R
    summ = {c.GEO95: dict(score=80., effkv_per_canvas=0.5)}
    for a in c.FAITHFUL_SOTAS + ("em:2",):
        summ[a] = dict(score=70., effkv_per_canvas=1.0)
    p = R.pareto_check(summ)
    assert p["undominated"] and not p["missing"]
    summ["sota:risa@paper_def"] = dict(score=81., effkv_per_canvas=0.45)
    assert not R.pareto_check(summ)["undominated"]
    del summ["sota:mage@nom90"]
    assert R.pareto_check(summ)["missing"] == ["sota:mage@nom90"]


def test_reconstruct_refresh_opt_exact():
    from experiments import gate2a2_report as R
    P, layers, units = 1000, 20, 16
    p0 = (P // 32) * 32
    bc = [5, 3]
    elig = opt_ref = refresh = 0
    for ci, n in enumerate(bc):
        s = p0 + 32 * ci
        m0, J = s // 64, -(-(s + 32) // 64)
        elig += n * layers * units * J
        refresh += -(-n // 4) * layers
        opt_ref += -(-n // 4) * layers * units * m0
    rec = dict(prompt_tokens=P, block_calls=bc, accounting=dict(refresh_layer_calls=refresh, eligible_tiles=elig,
                                                                 denoise_layer_calls=8 * layers))
    got, _, how = R.reconstruct_refresh_opt(rec, layers, units)
    assert got == opt_ref and how.startswith("exact")
    rec["accounting"]["eligible_tiles"] += 1
    _, _, how = R.reconstruct_refresh_opt(rec, layers, units)
    assert how.startswith("proportional")


# ------------------------------------------------------------------------------------------------ guards / privacy
def test_sealed_guard():
    for bad in ("results/x/ruler4k_unseen", "ruler4k_20261215", "gw45k_parents", "gw90k_bfs", "graphwalks90k"):
        with pytest.raises(SystemExit):
            c.sealed_guard(bad)
    for ok in ("ruler32k_unseen", "ruler128k_unseen", "sdar_ruler32k", "llada_ruler128k", str(c.STUDY)):
        c.sealed_guard(ok)


def test_cohort_specs_and_seeds():
    s32, s128 = c.COHORT_SPECS["ruler32k_unseen"], c.COHORT_SPECS["ruler128k_unseen"]
    assert (s32[0], s32[1], s32[2], s32[3]) == (32768, 10, 20261215, 32256)
    assert (s128[0], s128[1], s128[2], s128[3]) == (131072, 5, 20311215, 130560)
    assert s32[4] == ("sdar", "llada") and s128[4] == ("llada",)
    f32 = {c.per_task_seed("ruler32k_unseen", i) for i in range(13)}
    f128 = {c.per_task_seed("ruler128k_unseen", i) for i in range(13)}
    assert len(f32) == 13 and len(f128) == 13 and not f32 & f128
    assert min(f32) == 20261215 and max(f32) == 20261215 + 12000


def test_cohort_order_round_robin():
    from experiments.gate2a2_ruler_runner import cohort_order
    rows = [dict(task=t, i=i) for t in c.TASKS for i in range(10)]
    o = cohort_order(rows)
    assert len(o) == 130 and [r["task"] for r in o[:13]] == list(c.TASKS)
    assert {r["task"] for r in o[:16]} == set(c.TASKS) and all(r["i"] == 0 for r in o[:13])


def test_privacy_writers(tmp_path):
    with pytest.raises(ValueError):
        c.write_public(tmp_path / "a.json", dict(x=dict(outputs=["secret"])))
    with pytest.raises(ValueError):
        c.write_public(tmp_path / "b.json", dict(text="raw"))
    with pytest.raises(ValueError):
        c.append_public(tmp_path / "c.jsonl", dict(input="prompt"))
    c.write_public(tmp_path / "d.json", dict(score=1.0, effkv_per_call=0.1, item_key="abc"))
    p = tmp_path / "e.json"
    p.write_text(json.dumps({"ids": [1, 2, 3]}))
    assert any(f["rule"] == "raw_token_field" for f in c.scan_file(p))
    assert c.scan_file(tmp_path / "d.json") == []


def test_tier_guard_monotone(tmp_path, monkeypatch):
    from experiments.gate2a2_ruler_runner import TierGuard

    class A:
        def __init__(self, n):
            self.name = n
    clock = {"h": 7.0}
    monkeypatch.setattr(c, "lease_hours", lambda lease=None: clock["h"])
    g = TierGuard(tmp_path, limit_h=8.75, c123_init=60., c4_init=20.)
    arms = [A(a) for a in c.ARMS]
    assert len(g.select(0, arms, remaining=60)) == 21                 # 7 + 60 x 80 s = 8.33 h <= 8.75
    clock["h"] = 7.5
    kept = g.select(1, arms, remaining=59)                            # 7.5 + 59 x 80 s = 8.81 h > 8.75
    assert [a.name for a in kept] == list(c.TIER1 + c.TIER2 + c.TIER3) and g.stopped_at == 1
    clock["h"] = 7.0
    assert len(g.select(2, arms, remaining=1)) == 15                  # monotone: stays dropped
    g.observe(70., None)
    st = json.loads((tmp_path / "tier_guard.json").read_text())
    assert st["stopped_at"] == 1 and st["n123"] == 1


def test_read_only_list_covers_frozen_paths():
    ro = set(c.READ_ONLY)
    for p in ("experiments/gate1_11_kernels.py", "experiments/gate1_13_kernels.py", "experiments/gate3_kernels.py",
              "experiments/gate3_dg_consumer.py", "experiments/gate1_15_sota.py", "Global_Supervisor",
              "results/gate2a1_longbenchv2_20261212"):
        assert p in ro
    assert any(p.endswith("sealed_cohort_inventory.json") for p in ro)
