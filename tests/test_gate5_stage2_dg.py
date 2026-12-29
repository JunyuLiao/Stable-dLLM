"""CPU-only unit tests for Gate 5 Stage 2 — Lease 2 (DiffusionGemma-26B-A4B: MATH-500 + LongBench-v1).

Verifies:
1. Frozen ``chat_no_prefill`` omits ``<|channel>thought\\n<channel|>`` on all 3,750 LongBench-v1 items.
2. Exact 100% unfiltered official counts: 500 MATH-500 items (Levels 1-5: 43/90/105/128/134) and 3,750 LongBench-v1
   items across all 16 tasks.
3. Track 1 ``k_min=1536`` vs Track 2 ``k_min=0`` ``step_row`` budgets & ``ranks=768`` headroom (``head_cap <= 768``).
4. Exact arm lists, SOTA constructor parameters (incl. ``dense_layers=(5,)`` for MAGE and ``FlashBlockDG`` qblock fix).
5. Sealed-reserve and out-of-scope guards (refuses AIME26, RULER-4K 20261215, GW-45K parents, LCB, SDAR, LLaDA, etc.).
6. Atomic JSONL checkpointing & EffKV accounting formulas.
7. Official scorer smoke checks (``math_verify`` + ``reference/LongBench/LongBench/metrics.py``).
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage1a_dg as dg  # noqa: E402
from experiments import gate5_stage2_dg_common as c  # noqa: E402
from experiments import gate5_stage2_dg_cohorts as co  # noqa: E402
from experiments import gate5_stage2_dg_score as sc  # noqa: E402


def test_exact_arm_lists_and_specs():
    assert c.MATH_FULL_ARMS == ("native_dense", "a2:carry:r4@50")
    assert c.LBV1_FULL_ARMS == ("native_dense", "allkept_fa4", "a2:carry:r4@95", "a2:carry:r4@90", "a2:carry:r4@85")
    assert c.MATH_SOTA_ARMS == (
        "sota:mage@paper_k512_d5",
        "sota:sparse_d@paper_short",
        "sota:step_dllm@paper_short",
        "sota:flashblock@tau2",
        "sota:risa@paper_def",
        "sota:blasst@paper_cal50",
    )
    assert c.LBV1_SOTA_ARMS == (
        "sota:mage@paper_k1024_d5",
        "sota:sparse_d@paper_r30",
        "sota:step_dllm@paper_d4",
        "sota:flashblock@tau2",
        "sota:risa@paper_def",
        "sota:blasst@paper_cal70",
    )
    assert len(c.MATH_ARMS) == 8 and len(c.LBV1_ARMS) == 11

    # Track 2 MATH-500 k_min == 0; Track 1 LongBench-v1 k_min == 1536
    assert c.arm_spec("dg_math500", "a2:carry:r4@50")["k_min"] == 0
    assert c.arm_spec("dg_math500", "a2:carry:r4@50")["skip"] == 0.50
    for s in (95, 90, 85):
        sp = c.arm_spec("dg_longbench_v1", f"a2:carry:r4@{s}")
        assert sp["k_min"] == 1536
        assert sp["bos_mode"] == "on"
        assert sp["mode"] == "FULL" and sp["layers"] == "vllm"

    # Verify SOTA constructors build cleanly on CPU with exact frozen parameters
    for panel, arms in (("dg_math500", c.MATH_SOTA_ARMS), ("dg_longbench_v1", c.LBV1_SOTA_ARMS)):
        for arm in arms:
            route = c.make_sota_route(panel, arm, audit=True)
            assert route.layer0 == 5
            if arm.endswith("_d5"):
                assert tuple(route.method.dense_layers) == (5,)
            if arm == "sota:flashblock@tau2":
                assert "dg_shape_fix" in route.method.describe()


def test_step_row_budgets_and_ranks_headroom():
    # Track 1 (k_min=1536): inactive at 32K/128K for s=95%, active at 8K/16K
    row_8k_k0 = dg.step_row(8192, 7936, skip=0.95, k_min=0)
    row_8k_k1536 = dg.step_row(8192, 7936, skip=0.95, k_min=1536)
    bud_8k_k0 = row_8k_k0[5] // dg.UNITS
    bud_8k_k1536 = row_8k_k1536[5] // dg.UNITS
    assert bud_8k_k1536 > bud_8k_k0
    assert bud_8k_k1536 == 20  # ceil(128 * (1536/8192)) - 4 = 24 - 4 = 20

    row_32k_k0 = dg.step_row(32768, 32512, skip=0.95, k_min=0)
    row_32k_k1536 = dg.step_row(32768, 32512, skip=0.95, k_min=1536)
    assert row_32k_k0[5] == row_32k_k1536[5]  # 1536/32768 = 4.69% < 5% -> zero overhead at >= 32K!

    # Worst-case head_cap <= DG_RANKS (768) across BOTH LongBench-v1 (131072, s=85%) and MATH-500 (18432, s=50%)
    row_128k_85 = dg.step_row(131072, 131072 - 256, skip=0.85, k_min=1536)
    assert row_128k_85[6] <= c.DG_RANKS, (row_128k_85[6], c.DG_RANKS)
    row_math_max = dg.step_row(18432, 18432 - 256, skip=0.50, k_min=0)
    assert row_math_max[6] <= c.DG_RANKS, (row_math_max[6], c.DG_RANKS)
    assert c.DG_RANKS % 16 == 0 and c.DG_RANKS <= 1024


def test_sealed_and_out_of_scope_guard():
    for bad in ("aime26", "ruler4k_20261215", "gw45k_parents", "livecodebench", "ruler32k",
                "ruler128k", "graphwalks", "longbench_v2", "humaneval", "sdar_math500", "llada_lbv1"):
        with pytest.raises(SystemExit):
            c.sealed_guard(bad)
    assert c.sealed_guard("dg_math500", "dg_longbench_v1", "a2:carry:r4@95", "sota:mage@paper_k1024_d5")


def test_rendered_cohorts_and_chat_no_prefill():
    assert co.MANIFEST.exists(), "Run gate5_stage2_dg_cohorts.py render first"
    man = c.read(co.MANIFEST)["cohorts"]
    assert man["dg_math500"]["n"] == 500
    assert man["dg_math500"]["levels"] == {"1": 43, "2": 90, "3": 105, "4": 128, "5": 134}
    assert man["dg_math500"]["enable_thinking"] is True
    assert man["dg_math500"]["thinking_tag_present"] is True
    assert man["dg_math500"]["max_new_tokens"] == 16384

    assert man["dg_longbench_v1"]["n"] == 3750
    assert man["dg_longbench_v1"]["tasks_count"] == 16
    assert man["dg_longbench_v1"]["enable_thinking"] is False
    assert man["dg_longbench_v1"]["prompt_format"] == "chat_no_prefill"
    assert man["dg_longbench_v1"]["empty_thought_prefill_absent"] is True

    # Load actual private cohorts and verify chat_no_prefill & exact counts
    m_rows, m_gold = co.load_cohort("dg_math500")
    l_rows, l_gold = co.load_cohort("dg_longbench_v1")
    assert len(m_rows) == 500 and len(m_gold) == 500
    assert len(l_rows) == 3750 and len(l_gold) == 3750
    for r in l_rows:
        assert r["ids"][-len(c.DG_EMPTY_THOUGHT_IDS):] != c.DG_EMPTY_THOUGHT_IDS
        assert r["prompt_len"] + r["max_tokens"] <= c.CONTEXT

    # Verify private directory permissions are 0700
    assert (c.PRIVATE.stat().st_mode & 0o777) == 0o700
    assert ((c.PRIVATE / "cohorts").stat().st_mode & 0o777) == 0o700


def test_atomic_checkpointing_and_effkv():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "records.jsonl"
        rows = [dict(idx=0, score=100.0), dict(idx=1, score=0.0)]
        c.atomic_write_jsonl(p, rows, private=False)
        loaded = c.load_jsonl(p)
        assert loaded == rows
        assert not (Path(td) / "records.jsonl.tmp").exists()

    assert c.effkv_from_counts("dense", eligible_tiles=100, kept_tiles=100) == 1.0
    assert c.effkv_from_counts("allkept", eligible_tiles=100, kept_tiles=100) == 1.0
    # Stable-dLLM: (kept + 0.25 * refresh_opt) / eligible
    assert abs(c.effkv_from_counts("stable_dllm", eligible_tiles=1000, kept_tiles=100, refresh_opt_tiles=200) - 0.15) < 1e-9
    # SOTA: (0.5 * K + 0.5 * V) / eligible_rows
    assert abs(c.effkv_from_counts("sota", eligible_rows=1000, read_k_rows=1000, read_v_rows=300) - 0.65) < 1e-9


def test_official_scorers_smoke():
    assert sc.final_text_dg("<|channel>thought\n2+2=4<channel|>\\boxed{4}<turn|>", thinking=True) == "\\boxed{4}"
    assert sc.final_text_dg("<|channel>thought\nunclosed", thinking=True) == ""
    assert sc.final_text_dg("Paris<turn|>", thinking=False) == "Paris"
    assert sc.final_text_dg("<|channel>thought\n<channel|>Paris<turn|>", thinking=False) == "Paris"
    res = sc.smoke_check()
    assert res["all_passed"], res


def test_protocol_frozen():
    assert c.PROTOCOL.exists(), "Run gate5_stage2_dg_protocol.py all first"
    p = c.frozen_protocol()
    assert p["hostname"] == "mpk"
    assert p["gpu_uuid"] == "GPU-c7326dfa-a04b-3ff0-9345-8442439e70ba"
    assert p["git_commit"] == "bbee47571"
    assert p["backbone_parity_rule"]["process1_mode"] == "FULL"
    assert p["backbone_parity_rule"]["process1_layers"] == "vllm"
    assert p["backbone_parity_rule"]["process2_mode"] == "PIECEWISE"
    assert p["backbone_parity_rule"]["process2_layers"] == "vllm"
    assert p["backbone_parity_rule"]["native_layers_forbidden"] is True
