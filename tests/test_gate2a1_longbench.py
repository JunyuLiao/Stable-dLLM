"""Gate 2A-1 (D-060) LongBench-v2 runner: CPU unit tests (official protocol parity, truncation, cohorts / 0 overlap,
statistics, privacy, arm grammar, SOTA knob wiring, shared-prefix cache semantics, read-only guards) plus CUDA tests
of the Gate 3 kernel parity used by ``Policy3``. The live shared-prefill / determinism / full-generation parity runs
on exposed dev under the lease (``gate2a1_longbench_runner.py gputest``)."""
import ast
from collections import Counter
import json
from pathlib import Path
import re

import pytest

from experiments import gate2a1_common as c

REPO = Path(__file__).resolve().parents[1]
DATA_OK = c.DATA.exists()


def _official(name):
    """Function ``name`` of the official ``reference/LongBench/pred.py`` (parsed, not imported: pred.py pulls API
    clients at import time)."""
    src = (c.OFFICIAL / "pred.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"re": re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "pred.py", "exec"), ns)
    return ns[name]


# ------------------------------------------------------------------------------------------------ official protocol
RESPONSES = ["The correct answer is (B)", "**The correct answer is (C)**", "The correct answer is D.",
             "the correct answer is (A)", "The correct answer is (E)", "", "Answer: (A)",
             "The correct answer is (A) or The correct answer is (B)", "The correct answer is *(*D*)*",
             " The correct answer is A ", "The correct answer is(B)", "The correct answer is (b)",
             "The correct answer is \n(C)", "I think The correct answer is (D), because"]


def test_extract_answer_matches_official_pred_py():
    official = _official("extract_answer")
    for r in RESPONSES:
        assert c.extract_answer(r) == official(r), r


def test_judge_strips_like_pred_py():
    assert c.judge("  The correct answer is (B)\n", "B") == dict(pred="B", correct=True, parsed=True)
    assert c.judge("no answer", "A") == dict(pred=None, correct=False, parsed=False)
    assert c.judge("The correct answer is (C)", "A")["correct"] is False


def test_render_matches_official_get_pred_line():
    template = c.TEMPLATE.read_text()
    item = dict(context="  doc $Q$ body \n", question=" q? ", choice_A=" a ", choice_B="b", choice_C="c ",
                choice_D=" d")
    official = template.replace('$DOC$', item["context"].strip()).replace('$Q$', item['question'].strip()) \
        .replace('$C_A$', item['choice_A'].strip()).replace('$C_B$', item['choice_B'].strip()) \
        .replace('$C_C$', item['choice_C'].strip()).replace('$C_D$', item['choice_D'].strip())
    assert c.render(item, template) == official


def test_template_and_official_pin():
    assert c.sha(c.TEMPLATE) == c.TEMPLATE_SHA256
    assert c.sha(c.SEALED_INVENTORY)        # present, read-only
    inv = c.read(c.SEALED_INVENTORY)["longbench_v2"]
    assert inv["template_sha256"] == c.TEMPLATE_SHA256 and inv["sha256"] == c.DATA_SHA256


def test_result_breakdown_matches_result_py():
    recs = [dict(correct=bool(i % 3 == 0), difficulty=("easy" if i % 2 else "hard"),
                 length=("short", "medium", "long")[i % 3], domain=f"d{i % 4}", parsed=bool(i % 5)) for i in range(60)]
    out = c.result_breakdown(recs)
    easy = [r for r in recs if r["difficulty"] == "easy"]
    long_ = [r for r in recs if r["length"] not in ("short", "medium")]
    assert out["overall"] == pytest.approx(100 * sum(r["correct"] for r in recs) / 60)
    assert out["easy"] == pytest.approx(100 * sum(r["correct"] for r in easy) / len(easy))
    assert out["long"] == pytest.approx(100 * sum(r["correct"] for r in long_) / len(long_))
    assert out["n_short"] + out["n_medium"] + out["n_long"] == 60 and out["compensated"] is False
    assert out["unparsed_count"] == sum(not r["parsed"] for r in recs)


# ------------------------------------------------------------------------------------------------ truncation
class FakeTok:
    """Char-level tokenizer with a 6-token chat wrapper (decode/encode round trip exact)."""

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i >= 0)

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True):
        return [-1, -2, -3] + self.encode(msgs[0]["content"]) + [-4, -5, -6]


def test_middle_truncation_fits_and_keeps_both_ends():
    tok = FakeTok()
    prompt = "A" * 500 + "M" * 4000 + "Z" * 500
    text, ids, orig, trunc = c.middle_truncate(tok, prompt, 1000)
    assert trunc and orig == len(prompt) + 6 and len(ids) <= 1000
    assert text.startswith("A" * 400) and text.endswith("Z" * 400)
    assert abs(text.count("A") - text.count("Z")) <= 1          # equal halves (official max_len // 2 split)
    short = "x" * 900
    assert c.middle_truncate(tok, short, 1000) == (short, tok.apply_chat_template([{"content": short}]), 906, False)


def test_middle_truncation_equals_historical_fit_prompt():
    from scripts.longbench_multimodel import fit_prompt
    tok = FakeTok()
    for n, limit in ((5000, 1128), (1200, 1128), (33000, 32768), (10, 200)):
        prompt = "".join(chr(65 + (i * 7) % 26) for i in range(n))
        assert c.middle_truncate(tok, prompt, limit - 128) == fit_prompt(tok, prompt, limit, cap=128)


def test_context_limits_fit_block_samplers():
    for m in c.MODELS:
        p = c.MAX_PROMPT[m]
        assert -(-(p + c.MAX_NEW) // 32) * 32 <= c.LIMITS[m]
    assert c.MAX_PROMPT == {"sdar": 32608, "llada": 130912}


# ------------------------------------------------------------------------------------------------ cohorts / overlap
@pytest.mark.skipif(not DATA_OK, reason="LongBench-v2 data.json not cached")
def test_llada_unseen108_zero_overlap_with_20261104_manifest():
    data = c.read(c.DATA)
    assert len(data) == 503 and Counter(d["length"] for d in data) == {"short": 180, "medium": 215, "long": 108}
    seen = c.llada_seen_ids()
    long_ids = [d["_id"] for d in data if d["length"] == "long"]
    proof = c.overlap_proof(long_ids, seen)
    assert proof["overlap"] == 0 and proof["unseen_n"] == 108 and proof["exposed_n"] == 395
    assert {d["_id"] for d in data if d["length"] != "long"} == seen


def test_cohort_manifest_if_prepared():
    path = c.COHORTS / "cohort_manifest.json"
    if not path.exists():
        pytest.skip("cohorts not prepared yet")
    man = c.read(path)
    assert not c.forbidden_keys_in(man)
    co = man["cohorts"]
    assert co["llada_long108"]["n"] == 108 and co["llada_long108"]["overlap_vs_20261104"]["overlap"] == 0
    assert co["llada_seen395"]["n"] == 395 and co["llada_seen395"]["equals_20261104_manifest"]
    assert co["sdar_le32k"]["truncated"] == 0 and co["sdar_le32k"]["prompt_tokens"]["max"] <= 32608
    assert co["sdar_le32k"]["n"] + co["sdar_gt32k"]["n"] == 503
    assert co["llada_seen395"]["stretch_c1_slice"]["n"] == 100


def test_cohort_order_deterministic_permutation():
    ids = [f"id{i}" for i in range(50)]
    a, b = c.cohort_order(ids, 7), c.cohort_order(list(reversed(ids)), 7)
    assert a == b and sorted(a) == sorted(ids) and a != sorted(ids)
    assert c.cohort_order(ids, 8) != a


def test_item_keys_hide_dataset_ids():
    k = c.item_key("66f36490821e116aacb2cc22")
    assert len(k) == 16 and "66f36490" not in k
    assert c.id_commitment(["b", "a"]) == c.id_commitment(["a", "b"])


# ------------------------------------------------------------------------------------------------ statistics
def test_paired_bootstrap_known_values():
    a = [1] * 60 + [0] * 40
    b = [1] * 55 + [0] * 45
    out = c.paired_bootstrap(a, b, draws=2000, seed=1, margin=-3.0)
    assert out["delta_pp"] == pytest.approx(5.0) and out["n"] == 100
    assert out["ci_lo"] <= 5.0 <= out["ci_hi"] and out["one_sided_lb95"] >= out["ci_lo"]
    assert out["ni_pass"] is True                                        # 5 discordant pairs all favour a
    same = c.paired_bootstrap(a, a, draws=500)
    assert same["delta_pp"] == same["ci_lo"] == same["ci_hi"] == 0.0
    assert c.paired_bootstrap(a, b, draws=500, seed=3) == c.paired_bootstrap(a, b, draws=500, seed=3)


def test_mcnemar_exact_and_holm():
    a = [1, 1, 1, 1, 1, 0, 0, 1]
    b = [0, 0, 0, 0, 0, 0, 0, 1]
    m = c.mcnemar_exact(a, b)
    assert (m["a_only"], m["b_only"]) == (5, 0) and m["p"] == pytest.approx(2 / 32)
    assert c.mcnemar_exact(a, a)["p"] == 1.0
    assert c.mcnemar_exact([1, 0], [0, 1])["p"] == 1.0
    assert c.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert c.holm([0.5]) == [0.5]


# ------------------------------------------------------------------------------------------------ privacy
def test_forbidden_keys_refused(tmp_path):
    for key in ("text", "prompt", "completion", "answer", "gold", "context", "question", "choice_A", "choice_D",
                "response"):
        assert c.forbidden_keys_in({"a": [{key: 1}]})
        with pytest.raises(ValueError):
            c.write_public(tmp_path / f"{key}.json", {key: "x"})
    c.write_public(tmp_path / "ok.json", dict(item_key="ab", correct=True, output_sha256="00"))
    assert not (tmp_path / "text.json").exists()


def test_scan_file_rules(tmp_path):
    good = tmp_path / "pub" / "a.json"
    good.parent.mkdir()
    good.write_text(json.dumps(dict(item_key="x", correct=1)))
    assert c.scan_file(good, "pub/a.json") == []
    bad = tmp_path / "pub" / "b.jsonl"
    bad.write_text(json.dumps(dict(prompt="secret")) + "\n")
    assert c.scan_file(bad, "pub/b.jsonl")[0]["rule"] == "forbidden_key"
    tok = tmp_path / "pub" / "t.md"
    tok.write_text('{"tokens": [1, 2, 3]}')
    assert c.scan_file(tok, "pub/t.md")[0]["rule"] == "raw_token_field"
    pt = tmp_path / "pub" / "m.pt"
    pt.write_bytes(b"\x00\x01")
    assert c.scan_file(pt, "pub/m.pt")[0]["rule"] == "binary_tensor_or_dataset"
    cred = tmp_path / "pub" / "k.txt"
    cred.write_text("hf_" + "a" * 34)
    assert c.scan_file(cred, "pub/k.txt")[0]["rule"] == "credential_pattern"


def test_scan_tree_private_dirs(tmp_path):
    root = tmp_path / "study"
    (root / "pub").mkdir(parents=True)
    (root / "pub" / "ok.json").write_text("{}")
    priv = root / "private"
    priv.mkdir(mode=0o755)
    priv.chmod(0o755)
    (priv / "raw.json").write_text(json.dumps(dict(prompt="x")))
    rec = c.scan_tree(root, base=tmp_path)
    assert rec["findings"] == [] and rec["private_dirs_not_0700"] and not rec["passed"]
    c.private_dir(priv)
    assert c.scan_tree(root, base=tmp_path)["passed"]


def test_sealed_guard():
    for bad in ("ruler32k_seed20261215", "results/x/gw90k_bfs", "dg_parents_45k", "aime26"):
        with pytest.raises(SystemExit):
            c.sealed_guard(bad)
    c.sealed_guard("llada_long108", "results/gate2a1_longbenchv2_20261212/stage1_sdar/attempt001", "geo:2:disc=fast@95")


# ------------------------------------------------------------------------------------------------ provenance / RO
def test_read_only_inputs_unchanged_and_frozen_hashes():
    rec = c.read_only_clean()
    assert rec["unchanged"], rec
    assert c.assert_frozen_sha()
    gi = c.git_identity()
    assert len(gi["git_commit"]) == 40 and isinstance(gi["dirty_tracked"], bool)


def test_gate3_adoptions_present():
    a = c.read(c.G3_FAST_LSE_ADOPTION)
    s = c.read(c.G3_SELECTOR_ADOPTION)
    assert a.get("adopted_rows") is not None and s.get("adopted") is not None


# ------------------------------------------------------------------------------------------------ arm grammar / SOTA
def test_split_arm_and_dirs():
    assert c.split_arm("geo:2:disc=fast@95") == ("geo:2:disc=fast", "95")
    assert c.split_arm("sota:mage@match") == ("sota:mage", "match")
    assert c.split_arm("em:2") == ("em:2", None)
    assert c.arm_dir("geo:2:disc=fast@95") == "geo_2_disc-fast-95"
    assert c.knob_value("max_sparse_1tile") is None and c.knob_value("0.985") == 0.985
    assert len(c.INHOUSE) == 6 and len(c.SOTA_NOMINAL) == 7


def test_armspec_resolution():
    from experiments import gate2a1_longbench_runner as R
    R.STATE["model"] = "sdar"
    proto = dict(sota_calibration=dict(sdar=dict(matched=dict(mage=dict(knob="max_sparse_1tile"),
                                                              risa=dict(knob=0.985)),
                                                 blasst=dict(c=12.5))))
    g = R.ArmSpec("geo:2:disc=fast@90", proto)
    assert g.skip == 0.90 and not g.sota
    assert R.ArmSpec("sota:mage@match", proto).knob is None
    assert R.ArmSpec("sota:risa@match", proto).knob == 0.985
    assert R.ArmSpec("sota:sparse_d@nom95", proto).knob == 0.95
    b = R.ArmSpec("sota:blasst@cal95", proto)
    assert b.blasst_c == 12.5 and b.method == "blasst"
    assert R.ArmSpec("sota:step_dllm@k0.992").knob == 0.992
    for bad in ("geo:1000:disc=fast", "rce:head:0.5", "main"):
        with pytest.raises(KeyError):
            R.ArmSpec(bad, proto)


def test_build_sota_knobs_faithful_parameters():
    pytest.importorskip("torch")
    from experiments import gate2a1_longbench_runner as R
    from experiments.gate1_bvsa_selectors import prefix_budget
    r = R.build_sota("sparse_d", model="sdar", knob=0.985, scale=1.)
    assert r.method.rho == pytest.approx(0.015) and r.budget_fn(2048, 1) == prefix_budget(2048, 1, 0.985)
    r = R.build_sota("step_dllm", model="llada", knob=None, scale=1.)
    assert r.method.rho == 1.0 and r.method.k_min == 1 and r.method.delta == 6 and r.budget_fn(2048, 1) == 1
    r = R.build_sota("mage", model="llada", knob=None, scale=1.)
    assert r.budget_fn(500, 1) == 1                                      # k = 1 * 64 tokens per KV head
    r = R.build_sota("risa", model="sdar", knob=0.95, scale=1.)
    assert r.method.rho == 1.0 and r.method.cap_pages is None
    r = R.build_sota("risa", model="llada", knob=0.95, scale=1.)
    assert r.method.rho == 0.5
    r = R.build_sota("blasst", model="sdar", knob=0.95, scale=1., blasst_c=100.)
    assert r.method.c == 100. and r.method.calibration == 100.
    r = R.build_sota("allkept_exact", model="sdar", knob=0.95, scale=1.)
    assert r.method.name == "allkept_exact"
    cal = R.build_sota("allkept_exact", model="sdar", knob=0.95, scale=1., calibrate=True)
    assert cal.method.calibrate and cal.method.name == "allkept_exact"


def test_shared_prefix_cache_restores_snapshot():
    from experiments import gate2a1_longbench_runner as R
    cache = R.SharedPrefix()
    cache[0] = ("k0", "v0")
    cache.clear()
    assert dict(cache) == {}
    cache.snapshot = {0: ("k0", "v0"), 1: ("k1", "v1")}
    cache[0] = ("k0_long", "v0_long")
    cache[5] = ("x", "y")
    cache.clear()
    assert dict(cache) == {0: ("k0", "v0"), 1: ("k1", "v1")}
    cache.snapshot = None
    cache.clear()
    assert dict(cache) == {}


# ------------------------------------------------------------------------------------------------ CUDA kernel parity
@pytest.mark.cuda
def test_gate3_fast_lse_and_selector_parity_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments import gate3_kernels as k3
    from experiments import gate2a1_longbench_runner as R
    R.install_gate3()
    g = torch.Generator(device="cuda").manual_seed(0)
    for kv, length in ((8, 32768), (4, 65536)):
        units = kv * 4
        tiles = k10.tile_count(length)
        m0 = tiles - 1
        q = torch.randn(units, 32, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        k = torch.randn(kv, length, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        f8 = k10.FP8Keys(kv, length, 128, "cuda")
        f8.extend(k, 64 * m0)
        a = k3.fast_lse(q, k, f8.buf, f8.chan, 128 ** -0.5, m0, length, out=torch.empty(units, tiles, 32,
                                                                                       device="cuda"))
        b = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, 128 ** -0.5, m0, length,
                                             out=torch.empty(units, tiles, 32, device="cuda"))
        fin = torch.isfinite(a)
        assert torch.equal(fin, torch.isfinite(b)) and float((a[fin] - b[fin]).abs().max()) == 0.0
        must = range(m0, tiles)
        cap = 2 * max(1, int(tiles * 0.05))
        kw = dict(form="r1_geo_row", tiles=tiles, mandatory_tiles=must, bos=False, q=q, k=k, scale=128 ** -0.5,
                  units_per_kv=4, floor=0)
        fast = k3.select_principled_fast(a.contiguous(), must, cap, units * (cap // 2),
                                         workspace=k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device),
                                         **kw).clone()
        ref = k13.select_principled(a.contiguous(), must, cap, units * (cap // 2),
                                    workspace=k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device), **kw)
        assert torch.equal(fast, ref)


def test_budget_rule_monotone_drop(tmp_path, monkeypatch):
    from experiments import gate2a1_longbench_runner as R
    now = {"h": 1.0}
    monkeypatch.setattr(c, "lease_hours", lambda lease=None: now["h"])

    class S:
        def __init__(self, sota):
            self.sota = sota
    inh, so = [S(False), S(False)], [S(True), S(True)]
    b = R.BudgetRule(tmp_path, reserve_h=1.0, later_h=2.0, cutoff_h=9.5, sota_init_s=600., inhouse_init_s=60.)
    assert b.select(0, inh + so, 100) == inh + so            # 1 + (600 + 6000)/3600 + 3 = 5.83 <= 9.5
    b.observe(60., 600.)
    now["h"] = 6.0
    assert b.select(1, inh + so, 99) == inh                    # 6 + 1.82 + 3 > 9.5 -> drop
    now["h"] = 1.0
    assert b.select(2, inh + so, 98) == inh                    # monotone: never resumes in this pass
    assert b.select(3, so, 0) == []                            # SOTA-only pending after the drop -> nothing
    st = c.read(tmp_path / "sota_coverage.json")
    assert st["stopped_at"] == 1 and [d["sota"] for d in st["decisions"]] == [True, False]
    b2 = R.BudgetRule(tmp_path, reserve_h=1.0, later_h=2.0, cutoff_h=9.5, sota_init_s=1., inhouse_init_s=1.)
    assert b2.stopped_at == 1 and b2.c_sota == 600. and b2.select(4, inh + so, 1) == inh   # resumes the state
    assert not c.forbidden_keys_in(st)


# ------------------------------------------------------------------------------------------------ report / criteria
def test_matched_knob_rule():
    from experiments import gate2a1_report as rp

    def arm(skip, dense):
        return dict(physical_skip=skip, pv_skip=skip, dense_layer_call_fraction=dense, n=8)
    cal = {"arms": {"sota:mage@k0.95": arm(0.5, 0.1), "sota:mage@kmax_sparse_1tile": arm(0.87, 0.09),
                    "sota:risa@k0.95": arm(0.7, 0.0), "sota:risa@kmax_sparse_1tile": arm(0.84, 0.0),
                    "sota:sparse_d@k0.95": arm(0.93, 0.05), "sota:sparse_d@kmax_sparse_1tile": arm(0.97, 0.05)}}
    m = rp.matched_knob(cal, "mage", 0.949)
    assert m["knob"] == "max_sparse_1tile" and m["flag"] == "capped_by_dense_calls"
    assert rp.matched_knob(cal, "risa", 0.949)["flag"] == "capped_by_method_minimum_reads"
    s = rp.matched_knob(cal, "sparse_d", 0.949)                 # 0.97 exceeds the 96 % ceiling -> 0.95 knob
    assert s["knob"] == 0.95 and s["flag"] is None


def test_plan_fit_guard_degenerate_lengths():
    from experiments import gate2a1_report as rp
    flat = rp._lin([(32000, 0.10), (32010, 0.30)])              # one prompt length: no slope extrapolation
    assert flat["b"] == 0. and abs(flat["a"] - 0.20) < 1e-12
    fit = rp._lin([(32000, 0.1), (64000, 0.2), (128000, 0.4)])
    assert abs(fit["b"] * 32000 - 0.1) < 1e-9 and fit["b"] > 0


def _summary(acc, skip):
    return dict(overall=acc, physical_skip=skip)


def test_c2_within_noise_or_pareto(monkeypatch):
    from experiments import gate2a1_report as rp
    arms = list(c.INHOUSE) + ["sota:mage@match", "sota:risa@match"]
    protocol = {"cohorts": {"sdar_le32k": {"n": 2}, "llada_long108": {"n": 1}, "llada_seen395": {"n": 1}},
                "arms": {"sdar": {"sdar_le32k": arms}, "llada": {"llada_long108": [], "llada_seen395": []}}}
    tabs = {"sdar_le32k": {a: {"k1": {}, "k2": {}} for a in arms}}
    summ = {"sdar_le32k": {a: _summary(30., 0.) for a in arms}}
    summ["sdar_le32k"][rp.GEO95] = _summary(30., 0.95)
    summ["sdar_le32k"]["sota:mage@match"] = _summary(35., 0.80)       # more accurate, less sparse: needs CI
    summ["sdar_le32k"]["sota:risa@match"] = _summary(25., 0.70)       # Pareto-dominated by geo@95
    ci = lambda lo, hi, d=0.: dict(delta_pp=d, ci_lo=lo, ci_hi=hi)     # noqa: E731
    stats = {"sdar_le32k": {f"{rp.GEO90} vs allkept_fa4": ci(-5, 5), f"{rp.GEO95} vs allkept_fa4": ci(-5, 5, -1.),
                            f"{rp.GEO95} vs em:2": ci(-3, 3),
                            "geo95_vs_every_sota": {"sota:mage@match": ci(-10., 1., -5.),
                                                    "sota:risa@match": ci(-1., 10., 5.)}}}
    out = rp.evaluate(protocol, stats, summ, tabs, {}, {})
    assert out["C2"]["status"] == "PASS" and all(out["C2"]["within_noise_or_dominates"].values())
    stats["sdar_le32k"]["geo95_vs_every_sota"]["sota:mage@match"] = ci(-10., -1., -5.)   # significantly worse
    out = rp.evaluate(protocol, stats, summ, tabs, {}, {})
    assert out["C2"]["status"] == "FAIL" and not out["C2"]["within_noise_or_dominates"]["sota:mage@match"]
    tabs["sdar_le32k"]["em:1"] = {"k1": {}}                                              # incomplete arm
    stats["sdar_le32k"]["geo95_vs_every_sota"]["sota:mage@match"] = ci(-10., 1., -5.)
    out = rp.evaluate(protocol, stats, summ, tabs, {}, {})
    assert out["C2"]["status"] == "FAIL" and out["C2"]["incomplete_arms"] == {"em:1": 1}


def test_report_best_sota_is_matched_and_secondary_holm(tmp_path, monkeypatch):
    from experiments import gate2a1_report as rp
    import json as _json
    arms = list(c.INHOUSE) + ["sota:step_dllm@nom95", "sota:mage@match", "sota:risa@match", "sota:blasst@cal95"]
    rng = __import__("random").Random(3)

    def rec(k, correct):
        return dict(item_key=k, correct=correct, parsed=True, difficulty="easy", length="short", domain="d", eos=True,
                    at_cap=False, N=4, C=1, T=8, S_audit_seconds=1., W_audit_seconds=2., prompt_tokens=100,
                    accounting=dict(eligible_tiles=10, kept_tiles=5, denoise_layer_calls=4, dense_layer_calls=0))
    s1 = tmp_path / "s1"
    for a in arms:
        d = s1 / c.arm_dir(a)
        d.mkdir(parents=True)
        p = 0.9 if a == "sota:step_dllm@nom95" else 0.4                  # the best overall SOTA is a nominal arm
        (d / "records.jsonl").write_text("".join(_json.dumps(rec(f"k{i:03d}", rng.random() < p)) + "\n"
                                                 for i in range(40)))
    monkeypatch.setattr(rp, "STAGE_DIRS", {"sdar_le32k": s1})
    monkeypatch.setattr(c, "FINAL", tmp_path / "final")
    prot = {"status": "frozen", "cohorts": {"sdar_le32k": {"n": 40}}, "arms": {"sdar": {"sdar_le32k": arms}},
            "stats": {"primary_family": ["sdar_le32k"]}}
    monkeypatch.setattr(c, "read", lambda p, _r=c.read: prot if p == c.PROTOCOL else _r(p))
    rp.cmd_report(None)
    st = _json.loads((tmp_path / "final" / "paired_stats.json").read_text())["cohorts"]["sdar_le32k"]
    assert st["best_matched_skip_sota"].endswith("@match")
    assert st[f"{rp.GEO95} vs allkept_fa4"]["holm_family"] == "primary"
    assert st[f"{rp.GEO95} vs allkept_fa4"]["holm_family_size"] == 6
