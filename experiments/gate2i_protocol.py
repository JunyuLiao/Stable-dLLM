"""Freeze the Gate 2I (D-092) protocol before any Gate 2I generation or timing (CPU)."""
from __future__ import annotations

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2i_common as c  # noqa: E402

TAUS = (1.20, 1.35, 1.50)
STAGE2_ARMS = {
    "b32": ["a4b:c2:r4", "a4b:c2:rinf"] + [f"a4b:c2:a1_std_mmean_{t:.2f}" for t in TAUS]
    + ["a4b:c2:a1_std_mmean_1.35:cool=2"],
    "dg": ["a2:carry:r4"] + [f"a2:carry:a1_std_mmean_{t:.2f}" for t in TAUS] + ["a2:carry:a1_std_mmean_1.35:cool=2"],
}

PROTOCOL = dict(
    gate="2I", decision="D-092", status="frozen", branch="multi-models",
    lease=dict(target_hours=c.TARGET_HOURS, soft_cutoff_hours=c.SOFT_CUTOFF_HOURS, watchdog_hours=c.WATCHDOG_HOURS,
               hard_cap_hours=c.HARD_CAP_HOURS, one_worker=True, persistent_mps_reservation=True),
    native_decoding="official proposal / acceptance / stopping of each model unchanged; no added forwards",
    method=dict(
        transition="b = 32 (SDAR, LLaDA): blocks c >= 2 run exact dense Step 0 (to be fused with Commit(c-1)), first "
                   "sparse discovery at Step 1. b = 256 (DiffusionGemma): blocks c >= 2 reuse the previous block's last "
                   "map at Step 0, first discovery at Step 1. Block 1 discovers at its own Step 0 on every model.",
        drift="after the first discovery, at every step: per KV head, the mean over its query heads and the still-masked "
              "rows of scale * ||(q - q_ref) * std(K)||_2 (all rows if none is masked); rescan the head when the value "
              "exceeds tau. std(K) = per-channel standard deviation of the committed prefix keys, kept as running sums. "
              "No prefix KV is read by the check.",
        universal_threshold="one tau and one cooldown for all three models; no per-model setting, no static candidate "
                            "pool, no minimum step",
        correction="Gate 2H scored heads that did not rescan inconsistently (DiffusionGemma: the BOS term was subtracted "
                   "again from already corrected cached scores; SDAR / LLaDA: BOS term at the current query beside "
                   "cached scores at the old query). Gate 2I scores every head at its own last-rescan query. Fixed, "
                   "r4 and rinf arms are unaffected; Gate 2H's published partial-refresh arms used the old rule."),
    stage1=dict(
        geometries={"sdar": ["1x32768", "4x32768", "8x32768"], "llada": ["8x32768", "4x131072"],
                    "dg": ["1x65536", "1x131072"]},
        parity_bars=dict(keep_map_diff_active_requests=0, keep_map_diff_inactive_requests=0, log_mass_diff=0,
                         q_ref_diff=0, fa4_lists_equal=True, activity_as_commanded=True, drift_rel_err_max=1e-3,
                         key_std_rel_err_max=1e-4),
        timing=dict(sm_clock_mhz=c.LOCK_MHZ, timed_graph_captures=0, host_syncs_in_chain=0,
                    dg_drift_check_us_per_layer_target=15),
        on_failure="a parity failure is fixed before Stage 2; a missed latency target is reported, not hidden"),
    stage2=dict(
        cohorts={m: dict(zip(c.DEV_COHORTS[m], c.DEV_ITEMS[m])) for m in c.DEV_COHORTS}, items=293, label="exposed dev",
        arms=STAGE2_ARMS, smoke="fix@95 on the first 2 items per cohort, bit-exact against the Gate 2H records",
        reference_records="Gate 2H allkept_fa4 and fix@95 (not rerun)",
        metrics=dict(cohort="official metric; RULER = equal-task mean", model_mean="equal-cohort mean of the model",
                     all10="equal-cohort mean over the 10 cohorts",
                     cost="projected decode time with the arm's exact call counts and Stage 1 1755 MHz step costs "
                          "(SDAR 8x32K, LLaDA 8x32K, DG 1x64K module), combined as the geometric mean of ratios to r4"),
        lock_rule=[
            "1. Drift setting: take the highest ALL-10 accuracy; settings within 1.0 pt of it are tied and the cheapest "
            "tied setting wins. cooldown = 1 unless cooldown = 2 is better by > 1.0 pt ALL-10 or >= 3% cheaper at a "
            "loss <= 0.5 pt.",
            "2. Lock the drift refresh as c3_unified only if (a) ALL-10 >= r4 - 0.5 pt, (b) no model mean is > 2.0 pt "
            "below r4, and (c) its projected cost is not above r4 (ratio <= 1.00; within 1% is a tie and the simpler "
            "r4 wins unless drift is > 1.0 pt more accurate).",
            "3. Otherwise lock the r4 variants and report that r4 dominated; the best drift setting is then the Stage 3 "
            "ablation. rinf is an ablation only (not run on DiffusionGemma).",
            "The other of {drift, r4} always runs in Stage 3 as the controlled ablation."],
        caveat="293 exposed items; differences of 1-2 pt are within noise, so the rule encodes simplicity and cost "
               "preferences rather than significance"),
    stage3=dict(
        opened_only_after="protocol/gate2i_stage2_lock.json status == locked",
        label="unseen = never used by any Contribution 3 design decision; the panels were opened once by Gates 2A-1 / "
              "2A-2 / 2S-1 / 2S-2 / 2S-4 for the baselines joined here",
        panels=c.PANELS, smoke="fix@95 on the first 2 items per panel where a record exists, bit-exact, else stop",
        priority1=["sdar_lbv2", "sdar_ruler32k", "llada_ruler32k", "llada_ruler128k", "dg_gw90k"],
        priority2=dict(order=["dg_ruler32k", "dg_ruler128k", "dg_lbv2_strat60", "llada_lbv2_unseen108",
                              "llada_lbv2_strat100"],
                       reason="the DiffusionGemma panels share the already built GW-90K process",
                       stop_hours=c.P2_START_BEFORE_HOURS, rule="stop at an item boundary once lease >= 7.8 h"),
        overlap_with_dev=dict(dg_lbv2_strat60="its first 24 rows are the Stage 2 dev cohort: also report the other 36",
                              llada_lbv2_strat100="contains the Stage 2 lbv2 dev items: also report the remainder"),
        gw90k=dict(extra_arm="fix@95 (no record exists on this panel): audit + clean",
                   clean="audit = False, SM clock 1755 MHz, batch 1, warm-up discarded, passes with captures / compiles "
                         "/ allocation retries discarded; W = full request wall clock including prefill",
                   bridge="dense_piecewise and primal_b64 repeated on the first 3 items to check that the Gate 2S-2 "
                          "wall clocks are comparable to this session"),
        statistics=dict(paired_bootstrap_draws=c.BOOT_DRAWS, seed=c.BOOT_SEED, interval="95% percentile, items "
                        "resampled within task for RULER", contrasts=["candidate - fix@95", "candidate - dense "
                        "reference", "candidate - ablation"], noninferiority_margin_pts=-2.0,
                        note="a nonsignificant difference is not reported as noninferiority")),
    stage4=dict(
        geometries={"sdar": ["1x32768", "4x32768", "8x32768", "4x65536"],
                    "llada": ["4x32768", "8x32768", "8x65536", "4x131072"], "dg": ["1x32768", "1x98304", "1x131072"]},
        headline=["dense_std", "allkept_fa4", "fix@95", "Gate 2S-1 / 2S-2 fair SOTAs (published 1755 MHz rows)"],
        ablations=["dense_fused", "a4b:c2:r4 / a2:carry:r4"],
        composition="W_decode = sum of exact call counts x measured CUDA-graph step costs at fixed context; drift steps "
                    "timed on recorded Stage 3 activity patterns, no interpolation; prefill excluded",
        timed_graph_captures=0),
    always_sealed=list(c.ALWAYS_SEALED),
    privacy="public records hold no prompt, gold, token id or text; raw shards mode 0700 under private/",
)


def main():
    if c.PROTOCOL.exists():
        raise SystemExit("protocol already frozen")
    ro = c.read_only_clean()
    assert ro["unchanged"], ro["changed"]
    from experiments import gate2i_policy as gp
    for a in STAGE2_ARMS["b32"] + STAGE2_ARMS["dg"]:
        gp.parse(a)
    c.write_public(c.PROTOCOL, dict(PROTOCOL, frozen_utc=c.utc(), read_only=ro, **c.git_identity()))
    print("frozen", c.rel(c.PROTOCOL))


if __name__ == "__main__":
    main()
