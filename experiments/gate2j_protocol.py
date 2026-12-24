"""Freeze the Gate 2J (D-094) protocol before any Gate 2J generation or timing (CPU)."""
from __future__ import annotations

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2j_cohorts as co  # noqa: E402
from experiments import gate2j_common as c  # noqa: E402

PROTOCOL = dict(
    gate="2J", decision="D-094", status="frozen", branch="multi-models",
    lease=dict(target_hours=c.TARGET_HOURS, soft_cutoff_hours=c.SOFT_CUTOFF_HOURS, watchdog_hours=c.WATCHDOG_HOURS,
               hard_cap_hours=c.HARD_CAP_HOURS, one_worker=True, persistent_mps_reservation=True),
    native_decoding="official proposal / acceptance / stopping / temperature / thinking of each model unchanged; no added "
                    "forwards",
    method=dict(
        b32="SDAR, LLaDA (a4b:c2:r4): from block 2 on, the Commit of block c and the all-[MASK] Step 0 of block c + 1 run as "
            "one exact block-causal 64-row pass; sparse tiles are first selected at Step 1, then every r = 4 steps",
        b256="DiffusionGemma (a2:carry:r4): Step 0 of block c + 1 reuses the last map of block c; first selection at Step 1",
        retired="drift-triggered refresh (Gate 2I); no budget is spent on it"),
    fairness="any speedup that also applies to standard dense decoding is applied to dense_std_opt, dense_fused and the "
             "separate Commit of fix@95. Both the unmodified dense_std and dense_std_opt are reported; the headline "
             "speedup is against the faster one",
    stage1=dict(
        parity=dict(attention_vs_fp32=dict(cos_min=0.99999, max_abs_max=2e-2),
                    full_step=dict(cos_min=0.99999, prob_max_abs_max=2e-2, compared="64-row fused step vs separate Commit + "
                                   "Step 0: Step 0 logits (cosine), next-token probabilities (max-abs), K / V of the "
                                   "committed rows (cosine)", note="raw logit max-abs is reported as well; logits are "
                                   "O(10), so the 2e-2 absolute bar is applied to attention outputs and probabilities"),
                    keep_map_mismatches=0, fp8_mismatches=0),
        timing=dict(sm_clock_mhz=c.LOCK_MHZ, idle_gap_ms=c.GAP_MS, nvml_sampling_ms=4, timed_graph_captures=0,
                    reported=["mean_mhz", "min_mhz", "bursts_below_lock"]),
        refresh_period=dict(
            arms=["r6", "r8"], reference="Gate 2I dev records of r4 (same controllers; 2-item bit-exact smoke)",
            cohorts=c.DEV_COHORTS,
            lock_rule="stay on r = 4 unless a larger r loses <= 0.3 points on EVERY tested model mean (equal-cohort mean) "
                      "AND cuts the projected multi-block decode time by >= 3% on every model"),
        lock="protocol/gate2j_stage1_lock.json, written before any confirmation panel is opened"),
    stage2=dict(
        opened_only_after="protocol/gate2j_stage1_lock.json status == locked", panels=c.PANELS,
        lbv1=dict(manifest=str(co.MANIFEST.relative_to(c.REPO)), manifest_sha256=c.sha(co.MANIFEST),
                  n={m: v["per_task"] for m, v in c.read(co.MANIFEST)["cohorts"].items()},
                  note="multi_news (5) and lcc (25) have fewer than 40 non-dev items in the 8K-32K range; all of them are "
                       "used. DiffusionGemma: 25 / 5 / 25 / 25"),
        arms=dict(
            sdar_lbv1_unseen=["native_dense", "fix@95", "a4b:c2:r4", "allkept_fa4 on the first 25 items"],
            llada_lbv1_unseen=["native_dense", "fix@95", "a4b:c2:r4"],
            dg_lbv1_unseen=["dense_full_fix51994", "fix@95", "a2:carry:r4"],
            llada_lbv2_unseen108=["a4b:c2:r4 on the 59 items Gate 2I did not reach"],
            llada_lbv2_strat100=["a4b:c2:r4"], sdar_humaneval=["a4b:c2:r4@50", "a4b:c2:r4@35"],
            llada_humaneval=["a4b:c2:r4@50"], dg_humaneval=["a2:carry:r4@50"],
            dg_gw90k_parents=["dense_full_fix51994", "fix@95", "a2:carry:r4"]),
        order="Priority 1 -> 2 -> 3 -> 4; Priority 4 starts only if lease < 7.5 h and stops at an item boundary at 8.2 h",
        smoke="fix (and locked where Gate 2I has records) on the first 2 items, bit-exact against the earlier records, else "
              "stop; every DiffusionGemma sparse process first reproduces fix@95 on 2 Gate 2E lbv1 dev items",
        statistics=dict(paired_bootstrap_draws=c.BOOT_DRAWS, seed=c.BOOT_SEED, interval="95% percentile, items resampled "
                        "within task", task_mean="LongBench v1 cohort score = item mean and equal-task mean, both reported",
                        contrasts=["locked - fix", "locked - dense", "fix - dense"],
                        note="a nonsignificant difference is not reported as noninferiority")),
    stage3=dict(
        geometries={"sdar": ["1x32768", "4x32768", "8x32768", "4x65536"],
                    "llada": ["4x32768", "8x32768", "8x65536", "4x131072"], "dg": ["1x32768", "1x98304", "1x131072"]},
        arms=["dense_std", "dense_std_opt", "dense_fused", "allkept_fa4", "fix@95", "locked"],
        composition="decode time after prefill = exact recorded call counts x measured CUDA-graph step costs",
        block_scaling=[2, 4, 8, 16, 32],
        live="audit-free multi-block decode loop, prefill excluded, SDAR and LLaDA, batch 1 and 8 / 4, LongBench v1 "
             "summarization prompts middle-truncated (official LongBench rule) to one common length per batch",
        sota="Gate 2S-1 SDAR 8x32K dense and fair SOTA step costs re-timed under the same power-headroom protocol"),
    always_sealed=["RULER 4K (seed 20261215)", "GW-45K parents (n=31)", "AIME26"],
    privacy="public records hold no prompt, gold, token id or text; raw shards mode 0700 under private/",
)


def main():
    if c.PROTOCOL.exists():
        raise SystemExit("protocol already frozen")
    ro = c.read_only_clean()
    assert ro["unchanged"], ro["changed"]
    c.write_public(c.PROTOCOL, dict(PROTOCOL, frozen_utc=c.utc(), read_only=ro, **c.git_identity()))
    print("frozen", c.rel(c.PROTOCOL))


if __name__ == "__main__":
    main()
