"""Gate 5 Stage 1B (D-108) CPU unit tests (CUDA_VISIBLE_DEVICES="" enforced before torch import).

Tests:
1. Contamination guard (sealed reserves & unexamined Stage 2 benchmarks refused) and read-only path integrity.
2. Option A ``k_min`` budget mapping: bitwise parity with frozen ``prefix_budget`` at ``k_min = 0``, and exact
   tile/token counts at ``k_min in {1024, 1536, 2048}`` across ``L in {4K, 8K, 16K, 32K, 64K, 128K}`` for both
   SDAR/LLaDA (b = 32) and DiffusionGemma (b = 256).
3. ``p_bos``-gating helper & DiffusionGemma ``-inf`` phantom BOS cancellation math.
4. Batch-synchronized refresh scheduler (``align_ongoing`` & ``defer_to_phase``): never refreshes concurrently with
   commit, always gives every block a map before held steps, aligns ongoing refreshes strictly onto ``pass_idx % 4 == 0``,
   reduces ``select=True`` pass fraction on staggered 8-slot schedules, and resets deterministically.
5. Dev cohort binding integrity (if bound): zero overlap with sealed reserves and exact expected item counts.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import math
from pathlib import Path
import sys
import types

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage1a_backbone as bb
from experiments import gate5_stage1a_dg as dg
from experiments import gate5_stage1b_common as c
from experiments import gate5_stage1b_methods as m


# ------------------------------------------------------------------------------------------------ 1. Guards
@pytest.mark.parametrize("bad", [
    "aime26", "AIME26", "aime24", "aime25", "math500", "MATH_500", "livecodebench", "lcb_test6",
    "ruler4k_unseen", "ruler4k_20261215", "gw45k_parents", "90k_parents", "90k_bfs",
    "lbv2_unseen", "ruler128k", "math.sdar.json", "lcb.llada.json",
])
def test_sealed_and_stage2_material_refused(bad):
    with pytest.raises(SystemExit):
        c.sealed_guard(bad)


def test_allowed_exposed_dev_names_pass_guard():
    for ok in ("sdar_ruler32k_dev26", "llada_ruler32k_dev26", "sdar_lbv1_exposed_dev",
               "dg_lbv1_exposed_dev", "dg_lbv1_stage0_probe", "sdar_live32k"):
        assert c.sealed_guard(ok) is True


def test_read_only_baseline_unchanged():
    if not c.BASELINE.exists():
        pytest.skip("baseline not captured yet")
    st = c.read_only_clean()
    assert st["unchanged"], st["new_changes"]


# ------------------------------------------------------------------------------------------------ 2. Option A k_min
def test_option_a_kmin_zero_bitwise_parity_with_frozen():
    from experiments.gate1_bvsa_selectors import prefix_budget
    for length in (4096, 8192, 16384, 32768, 65536, 131072):
        for block in (32, 256):
            start = length - block
            m0 = start // 64
            t = bb.tiles_of(length)
            mand = t - m0
            for skip in (0.50, 0.85, 0.90, 0.95):
                b0 = bb.tile_budget(length, m0, skip, 0)
                b_ref = min(m0, prefix_budget(t, mand, skip))
                assert b0 == b_ref, (length, block, skip, b0, b_ref)
                if block == 32:
                    assert bb.row_block(0, start, budget=b0, heads=32) == bb.row_block(0, start, budget=b_ref, heads=32)
                else:
                    assert dg.step_row(length, start, skip=skip, k_min=0) == dg.step_row(length, start, skip=skip)


@pytest.mark.parametrize("length", [4096, 8192, 16384, 32768, 65536, 131072])
@pytest.mark.parametrize("skip", [0.85, 0.90, 0.95])
@pytest.mark.parametrize("k_min", [0, 1024, 1536, 2048])
def test_option_a_exact_tile_counts_sdar_llada_and_dg(length, skip, k_min):
    for block in (32, 256):
        start = length - block
        info = m.option_a_tiles(length, start, skip, k_min)
        t = length // 64
        m0 = start // 64
        mand = t - m0
        want_keep = min(1.0, max(1.0 - skip, k_min / length))
        want_total_tiles = max(mand + 1, math.ceil(t * want_keep - 1e-9))
        want_total_tiles = min(t, want_total_tiles)
        assert info["tiles"] == t
        assert info["m0"] == m0
        assert info["mand"] == mand
        assert info["kept"] == want_total_tiles
        assert info["kept_tokens"] >= min(length, k_min)
        # Verify monotonicity in k_min and (1 - skip)
        base = m.option_a_tiles(length, start, skip, 0)
        assert info["budget"] >= base["budget"]
        if k_min <= (1.0 - skip) * length + 1e-9:
            assert info["budget"] == base["budget"], f"k_min={k_min} should be inactive at L={length}, s={skip}"


def test_option_a_kmin_inactive_at_32k_for_1024_and_1536_at_95():
    for length in (32768, 65536, 131072):
        for k_min in (1024, 1536):
            assert m.option_a_tiles(length, length - 32, 0.95, k_min)["budget"] == m.option_a_tiles(length, length - 32, 0.95, 0)["budget"]
            assert m.option_a_tiles(length, length - 256, 0.95, k_min)["budget"] == m.option_a_tiles(length, length - 256, 0.95, 0)["budget"]
    # At 64K and 128K, even k_min=2048 is completely inactive at s=95%
    for length in (65536, 131072):
        assert m.option_a_tiles(length, length - 32, 0.95, 2048)["budget"] == m.option_a_tiles(length, length - 32, 0.95, 0)["budget"]
    # At 8K and 16K, k_min=1536 and 2048 materially boost kept tiles at s=95%
    assert m.option_a_tiles(8192, 8192 - 32, 0.95, 0)["kept"] == 7
    assert m.option_a_tiles(8192, 8192 - 32, 0.95, 1024)["kept"] == 16
    assert m.option_a_tiles(8192, 8192 - 32, 0.95, 1536)["kept"] == 24
    assert m.option_a_tiles(8192, 8192 - 32, 0.95, 2048)["kept"] == 32


def test_dg_step_row_carries_kmin_without_extra_fields():
    r0 = dg.step_row(8192, 8192 - 256, skip=0.95, k_min=0)
    r1 = dg.step_row(8192, 8192 - 256, skip=0.95, k_min=1536)
    assert len(r0) == len(r1) == 12
    assert r0[5] == 32 * 3 and r1[5] == 32 * 20  # 24 total tiles - 4 mandatory canvas tiles = 20 optional tiles
    assert r1[6] == bb.head_cap(20, 124) == 40


# ------------------------------------------------------------------------------------------------ 3. p_bos gating
def test_pbos_gate_mask_thresholds_and_2d_max():
    assert m.bos_gate_mask(0.05, 0.10) is False
    assert m.bos_gate_mask(0.10, 0.10) is False
    assert m.bos_gate_mask(0.1001, 0.10) is True
    # 2D [units, rows]: max over rows compared to threshold
    p = np.array([
        [0.001, 0.002, 0.003],   # SDAR-like low sink -> False
        [0.02, 0.05, 0.09],      # DG-like below 0.10 -> False
        [0.01, 0.25, 0.02],      # LLaDA-like sink row -> True
    ])
    got = m.bos_gate_mask(p, 0.10)
    assert got.dtype == bool and got.tolist() == [False, False, True]


def test_dg_bos_phantom_neg_inf_cancels_bos_separation_exactly():
    a1 = np.array([-3.5, 0.0, 12.25, 4.1])
    b_neg_inf = np.full_like(a1, -np.inf)
    first, ph = m.dg_bos_phantom_check(a1, b_neg_inf)
    np.testing.assert_allclose(first, a1, rtol=0, atol=0)
    assert np.all(np.isneginf(ph))
    # When b1 is finite and close to a1 (high BOS sink), tile 0 residual drops cleanly and phantom captures b1
    b_sink = a1 - 0.1
    first_s, ph_s = m.dg_bos_phantom_check(a1, b_sink)
    assert np.all(first_s < a1)
    np.testing.assert_allclose(ph_s, b_sink, rtol=0, atol=1e-12)


# ------------------------------------------------------------------------------------------------ 4. Batch-sync refresh
def simulate_staggered_batch(arm, n_slots=8, steps_per_block=(7, 9, 11, 8, 10, 6, 12, 9), n_blocks=6):
    """Pure-CPU simulator of an 8-slot staggered decode running ``arm``."""
    arm.bind(types.SimpleNamespace(key_copy=lambda i, r: None))
    slots = []
    for i in range(n_slots):
        # Start all 8 requests at 32K prompt, block 1, call 1
        slots.append(dict(start=32768, block=1, call=1, done_blocks=0, spb=steps_per_block[i % len(steps_per_block)]))
    seen_map = {i: None for i in range(n_slots)}
    select_passes, total_passes = 0, 0
    ongoing_ref_phases = []
    while any(s is not None for s in slots):
        rows = [None] * n_slots
        for i, s in enumerate(slots):
            if s is None:
                continue
            r = types.SimpleNamespace(start=s["start"], block=s["block"], call=s["call"])
            if s["call"] == 1:
                arm.begin_block(i, r)
            flags, budget, extra = arm.row(i, r)
            rows[i] = (flags, budget, extra)
            # Invariant: a held step (not DENSE and not SELECT) must NEVER occur before this block got a map!
            is_dense = bool(flags & bb.DENSE)
            is_select = bool(flags & bb.SELECT)
            if not is_dense and not is_select:
                assert seen_map[i] == s["block"], f"held step without map on slot {i} block {s['block']} call {s['call']}"
            if is_select:
                if seen_map[i] == s["block"]:
                    ongoing_ref_phases.append(total_passes % 4)
                seen_map[i] = s["block"]
        variant = arm.variant(rows, mixed=True)
        total_passes += 1
        if variant[1]:
            select_passes += 1
        # Advance each slot by 1 step
        for i, s in enumerate(slots):
            if s is None:
                continue
            s["call"] += 1
            if s["call"] > s["spb"]:
                s["done_blocks"] += 1
                if s["done_blocks"] >= n_blocks:
                    slots[i] = None
                else:
                    s["start"] += 32
                    s["block"] += 1
                    s["call"] = 1
    return dict(
        total_passes=total_passes,
        select_passes=select_passes,
        select_frac=select_passes / max(1, total_passes),
        ongoing_ref_phases=ongoing_ref_phases,
        stats=arm.summary_stats(),
    )


def test_batch_sync_refresh_invariants_and_pass_reduction():
    unsync = m.StableTracked("a4b:c2:r4", skip=0.95, k_min=0)
    sync_align = m.BatchSyncStable("a4b:c2:r4", skip=0.95, k_min=0, sync_mode="align_ongoing", period=4, min_age=2)
    sync_defer = m.BatchSyncStable("a4b:c2:r4", skip=0.95, k_min=0, sync_mode="defer_to_phase", period=4, min_age=2)

    r_un = simulate_staggered_batch(unsync, steps_per_block=(15, 18, 17, 20, 16, 19, 21, 17), n_blocks=6)
    r_al = simulate_staggered_batch(sync_align, steps_per_block=(15, 18, 17, 20, 16, 19, 21, 17), n_blocks=6)
    r_df = simulate_staggered_batch(sync_defer, steps_per_block=(15, 18, 17, 20, 16, 19, 21, 17), n_blocks=6)

    # All ongoing refreshes in both sync modes happen strictly on phase 0 (pass_idx % 4 == 0)
    assert set(r_al["ongoing_ref_phases"]) <= {0}
    assert set(r_df["ongoing_ref_phases"]) <= {0}
    # align_ongoing strictly lowers select pass fraction vs unsync on staggered batches
    assert r_al["select_frac"] < r_un["select_frac"]
    # defer_to_phase caps select_frac strictly <= 0.26 (only pass_idx % 4 == 0!)
    assert r_df["select_frac"] <= 0.26
    assert r_df["select_frac"] < r_al["select_frac"]
    # Deterministic reset reproduces identical stats
    sync_align.reset_sync()
    r_al_2 = simulate_staggered_batch(sync_align, steps_per_block=(15, 18, 17, 20, 16, 19, 21, 17), n_blocks=6)
    assert r_al_2["stats"] == r_al["stats"]


def test_batch_sync_never_selects_on_block_ge2_call1_commit_step():
    for mode in ("align_ongoing", "defer_to_phase"):
        arm = m.BatchSyncStable("a4b:c2:r4", skip=0.95, k_min=0, sync_mode=mode, period=4, min_age=2)
        arm.bind(types.SimpleNamespace(key_copy=lambda i, r: None))
        for pass_idx in range(8):
            arm.pass_idx = pass_idx
            r = types.SimpleNamespace(start=32800, block=2, call=1)
            flags, _, _ = arm.row(0, r)
            assert (flags & bb.DENSE) and not (flags & bb.SELECT)


def test_batch_sync_consecutive_one_block_requests_in_same_slot():
    """Regression test: when a 1-block request finishes in slot 0 and a new 1-block request enters slot 0,
    the new request MUST select a fresh tile map on its first call (never reuse the previous request's map)."""
    for mode in ("align_ongoing", "defer_to_phase"):
        arm = m.BatchSyncStable("a4b:c2:r4", skip=0.95, k_min=0, sync_mode=mode, period=4, min_age=2)
        arm.bind(types.SimpleNamespace(key_copy=lambda i, r: None))
        req_a = object()
        r1 = types.SimpleNamespace(req=req_a, start=32768, block=1, call=1)
        arm.begin_block(0, r1)
        f1, _, _ = arm.row(0, r1)
        assert f1 & bb.SELECT
        arm.pass_idx = 1
        # New request req_b enters slot 0 at block=1, call=1 off-phase
        req_b = object()
        r2 = types.SimpleNamespace(req=req_b, start=32768, block=1, call=1)
        arm.begin_block(0, r2)
        f2, _, _ = arm.row(0, r2)
        assert f2 & bb.SELECT


@pytest.mark.parametrize("length", [8192, 16384, 32768, 131072])
@pytest.mark.parametrize("skip", [0.85, 0.90, 0.95])
@pytest.mark.parametrize("k_min", [0, 1024, 1536, 2048])
def test_check2_timing_eff_skip_recovers_exact_budget(length, skip, k_min):
    m0 = bb.optional_tiles(length - 32)
    t_tot = bb.tiles_of(length)
    mand = t_tot - m0
    bud = bb.tile_budget(length, m0, skip, k_min)
    eff_skip = max(0.0, 1.0 - (bud + mand - 0.25) / t_tot)
    assert bb.tile_budget(length, m0, eff_skip, 0) == bud
    stride = bb.rank_slots(min(t_tot, math.ceil(2 * 1.2 * (1 - eff_skip) * t_tot) + 2))
    assert bb.head_cap(bud, m0) <= stride


# ------------------------------------------------------------------------------------------------ 5. Cohort binding
def test_dev_cohort_binding_if_present():
    bf = c.COHORTS / "dev_cohort_binding.json"
    if not bf.exists():
        pytest.skip("dev_cohort_binding.json not generated yet")
    b = c.read(bf)
    assert b["scope"] == "EXPOSED DEV SPLITS ONLY"
    assert b["cohorts"]["ruler32k_dev26"]["sdar"]["n"] == 26
    assert b["cohorts"]["ruler32k_dev26"]["llada"]["n"] == 26
    assert b["cohorts"]["dg_ruler32k_dev10"]["n"] == 10
    assert b["cohorts"]["lbv1_exposed_dev"]["sdar"]["n"] == 150
    assert b["cohorts"]["lbv1_exposed_dev"]["llada"]["n"] == 150
    assert b["cohorts"]["lbv1_exposed_dev"]["dg"]["n"] == 80
    assert b["cohorts"]["lbv1_stage0_probe16"]["dg"]["n"] == 16


def test_stage0_probe_variants_prompt_structure():
    from experiments import gate5_stage1b_cohorts as co
    for model in ("sdar", "llada"):
        v = co.render_stage0_probe_variants(model)
        assert set(v) == {"all_chat", "official_lb"}
        assert len(v["all_chat"]) == len(v["official_lb"]) == 16
        raw_changed = [r["stratum"] for a, r in zip(v["all_chat"], v["official_lb"]) if a["ids"] != r["ids"]]
        assert set(raw_changed) == set(co.RAW_TASKS)
    vd = co.render_stage0_probe_variants("dg")
    assert set(vd) == {"chat_empty_thought", "chat_no_prefill", "official_empty_thought", "official_no_prefill"}
    for a, b in zip(vd["chat_empty_thought"], vd["chat_no_prefill"]):
        assert a["ids"][:-4] == b["ids"] and a["ids"][-4:] == [100, 45518, 107, 101]


def test_lb_scorer_and_final_text_without_mutating_cuda_env():
    before = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert m.final_text("dg", "Paris<turn|>", thinking=False) == "Paris"
    assert m.final_text("dg", "<|channel>thought\n<channel|>42<turn|>", thinking=False) == "42"
    assert m.final_text("sdar", "<think>\nx\n</think>\nhello", thinking=False) == "hello"
    assert abs(m.lb_score("hotpotqa", "the red fox", dict(answers=["red fox"], all_classes=None)) - 100.0) < 0.01
    assert abs(m.lb_score("trec", "Food\nQuestion: next", dict(answers=["Food"], all_classes=["Food", "Date"])) - 100.0) < 0.01
    assert abs(m.lb_score("lcc", "x = a + b\n", dict(answers=["x = a + b"], all_classes=None)) - 100.0) < 0.01
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == before


# ------------------------------------------------------------------------------------------------ 6. mpk (254) port
def test_mpk_study_dir_gpu_uuid_and_overlay_propagation():
    from experiments import gate1_16_common as g16
    from experiments import gate1_18_common as g18
    from experiments import gate2j_common as g2j
    from experiments import gate2k_common as g2k
    from experiments import gate3_common as g3
    from experiments import gate5_stage1a_common as s1a
    c.bind_study()
    assert c.STUDY.name == "gate5_stage1b_dev_freeze_20261227"
    assert c.GPU_UUID.startswith("GPU-")
    for mod in (g2k, s1a, g2j, g3, g16, g18):
        assert mod.GPU_UUID == c.GPU_UUID, f"{mod.__name__}.GPU_UUID drifted: {mod.GPU_UUID} != {c.GPU_UUID}"
        assert mod.PIN_OVERLAY == c.PIN_OVERLAY, f"{mod.__name__}.PIN_OVERLAY drifted"
        assert mod.STUDY == c.STUDY
    assert Path(c.PIN_OVERLAY).exists(), f"resolved PIN_OVERLAY does not exist: {c.PIN_OVERLAY}"


def test_direct_cuda_default_mode_shim_without_touching_mps(tmp_path):
    import json
    import scripts.gpu_reservation as gr
    c.install_direct_cuda_shim()
    lease_dir = tmp_path / "attempt001"
    lease_dir.mkdir()
    pid = os.getpid()
    ticks = c._start_ticks(pid)
    (lease_dir / "lease.json").write_text(json.dumps(dict(
        status="held", runtime_mode="direct_cuda_default_mode",
        hostname=c.HOSTNAME, gpu_uuid=c.GPU_UUID,
        pid=pid, pid_start_ticks=ticks, keeper_pid=pid, mps_server_pid=0,
    )))
    assert gr.environment(lease_dir) == {}
    # When released.json exists, validation must refuse
    (lease_dir / "released.json").write_text(json.dumps(dict(status="released")))
    with pytest.raises(AssertionError):
        gr.environment(lease_dir)


def test_report_decision_rules_synthetic():
    from experiments import gate5_stage1b_report as rep
    # Option A rule: choose smallest k_min recovering SDAR code within -2pp at s=95% with <= 1.03x 32K cost
    k_rows = [
        dict(model="sdar", cohort="lbv1_exposed_dev", skip_pct=95, k_min=0, delta_all_vs_dense_pp=-3.0, delta_code_vs_dense_pp=-5.2, step_ms_32k=10.0),
        dict(model="sdar", cohort="lbv1_exposed_dev", skip_pct=95, k_min=1024, delta_all_vs_dense_pp=-1.8, delta_code_vs_dense_pp=-2.8, step_ms_32k=10.0),
        dict(model="sdar", cohort="lbv1_exposed_dev", skip_pct=95, k_min=1536, delta_all_vs_dense_pp=-0.9, delta_code_vs_dense_pp=-1.2, step_ms_32k=10.0),
        dict(model="sdar", cohort="lbv1_exposed_dev", skip_pct=95, k_min=2048, delta_all_vs_dense_pp=-0.7, delta_code_vs_dense_pp=-0.9, step_ms_32k=10.1),
    ]
    assert rep.decide_option_a_kmin(k_rows)["chosen_k_min_tokens"] == 1536
    # Batch sync rule: must satisfy BOTH +-0.5pp dev26 AND >= +10% SDAR 8x32K speedup
    sy_fail_speed = [
        dict(model="sdar", variant="sync_align_a2", dev26_delta_vs_unsync_pp=0.0, live_8x32k_eq_gain_vs_unsync_pct=5.0),
        dict(model="llada", variant="sync_align_a2", dev26_delta_vs_unsync_pp=0.0, live_8x32k_eq_gain_vs_unsync_pct=4.0),
    ]
    assert rep.decide_batch_sync(sy_fail_speed)["adopted"] is False
    sy_pass = [
        dict(model="sdar", variant="sync_defer_a2", dev26_delta_vs_unsync_pp=-0.2, live_8x32k_eq_gain_vs_unsync_pct=14.5),
        dict(model="llada", variant="sync_defer_a2", dev26_delta_vs_unsync_pp=0.1, live_8x32k_eq_gain_vs_unsync_pct=4.2),
    ]
    assert rep.decide_batch_sync(sy_pass)["selected_refresh_sync_rule"] == "sync_defer_a2"
    # p_bos rule: keep unconditional BOS-0 folding when DG bos_off CI includes 0
    pb = [
        dict(model="dg", cohort="lbv1_exposed_dev", bos_variant="bos_off", delta_vs_bos_on_pp=0.3, ci95_lo_pp=-0.4),
        dict(model="sdar", cohort="ruler32k_dev26", bos_variant="bos_off", delta_vs_bos_on_pp=-4.0, ci95_lo_pp=-7.0),
    ]
    assert rep.decide_pbos(pb)["selected_bos_rule"] == "unconditional_zero_copy_bos0_folding"

