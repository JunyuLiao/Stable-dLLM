"""CPU unit tests of the Gate 5 Stage 0 probe (the GPU is hidden before torch can be imported)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json  # noqa: E402

import pytest  # noqa: E402

from experiments import gate5_stage0_common as c  # noqa: E402
from experiments import gate5_stage0_score as s  # noqa: E402

MANIFEST = c.STUDY / "cohorts/probe_manifest.json"


def test_sealed_material_is_refused():
    for name in ("aime26", "math-ai/AIME26", "ruler4k_x", "gw45k_parents"):
        with pytest.raises(SystemExit):
            c.sealed_guard(name)
    assert c.sealed_guard("aime24", "aime25", "math", "lcb", "lbv1")


def test_paths_point_at_this_study():
    from experiments import gate2i_common, gate2j_common, gate2k_common
    c.bind()
    for m in (gate2i_common, gate2j_common, gate2k_common):
        assert m.LEASE == c.LEASE and m.PRIVATE_CACHE == c.PRIVATE_CACHE and m.PROTOCOL == c.PROTOCOL


def test_final_answer_needs_a_closed_thinking_block():
    assert s.final_text("dg", "<|channel>thought\n\\boxed{1}<channel|>\\boxed{2}<turn|>x") == "\\boxed{2}"
    assert s.final_text("dg", "<|channel>thought\n\\boxed{1}") == ""
    assert s.final_text("sdar", "<think>a</think>b") == "b" and s.final_text("sdar", "<think>a") == "" and s.final_text("llada", " x ") == "x"


def test_last_box():
    assert s.last_box("\\boxed{9} then \\boxed{\\frac{1}{2}} end") == "\\boxed{\\frac{1}{2}}"
    assert s.last_box("\\boxed{3} and \\boxed{unclosed") == "\\boxed{3}" and s.last_box("plain 7") == "plain 7"


def test_official_longbench_rules():
    g = dict(answers=["Food"], all_classes=["Food", "Date"])
    assert s.lb_score("trec", "\nFood\nDate", g) == 100 and s.lb_score("trec", "Date", g) == 0
    assert set(s.METRIC) == set(json.loads((s.LB / "config/dataset2prompt.json").read_text())) & set(s.METRIC) and len(s.METRIC) == 16


def test_probe_manifest_and_timing_items():
    from experiments import gate5_stage0_dg as d
    from experiments import gate5_stage0_run as r
    man = c.read(MANIFEST)
    assert not c.k.forbidden_keys_in(man)
    n = dict(lbv1=(16, 16), lbv1_raw=(5, 5), math=(25, 25), lcb=(15, 15), aime=(10, 5))
    for p, (a, b) in n.items():
        for m in c.MODELS:
            assert man["panels"][p][m]["n"] == (b if m == "llada" else a)
            for row in c.cohort(p, m):
                assert len(row["ids"]) + row["budget"] + c.RESERVE[m] <= c.WINDOW[m]
    for m in c.MODELS:
        for p, stratum, arms in d.timing_plan() if m == "dg" else r.timing_plan(m):
            assert any(x["stratum"] == stratum for x in c.cohort(p, m)) and len(arms) in (3, 4)
