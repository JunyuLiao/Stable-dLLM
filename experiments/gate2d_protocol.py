"""Gate 2D (D-081) protocol freeze (CPU, before the lease). ``python experiments/gate2d_protocol.py freeze``.

Phase 2 arms are chosen from the Phase 1 exposed-dev audit (exploratory by design, D-081); every selection, rule change
and its reason is appended to ``protocol/addendum_*.json`` before the corresponding launch. The frozen file is never
edited.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2d_common as c  # noqa: E402

PHASE1_ARMS = ("allkept_fa4", "fix@97", "fix@95", "fix@90", "fix@85")


def freeze(overwrite=False):
    if c.PROTOCOL.exists() and not overwrite:
        raise SystemExit("protocol already frozen")
    ro = c.read_only_clean()
    assert ro["unchanged"], ro["changed"]
    proto = dict(
        gate="2D", decision="D-081", status="frozen", utc=c.utc(), **c.git_identity(),
        mode="exploratory research on EXPOSED development cohorts only (previously examined prompts); descriptive, "
             "no confirmation claim",
        base_method="Stable-dLLM = geo:2:disc=fast (frozen Gate 3 fast_lse FP8 discovery, r1_geo_row beta = 0.5, exact "
                    "BOS-0 separation + zero-copy fold, cap = min(m0, max(3, ceil(2B))), r = 4 refresh, balanced "
                    "per-layer total K = U * quota)",
        adaptation_granularity="per-layer balanced integer budget B per refresh (all units of a layer share one global "
                               "top-K; zero intra-layer CTA skew), per canvas, per request; snapped rules use the "
                               "discrete tier set {0.99, 0.98, 0.97, 0.95, 0.90, 0.85, 0.80} clamped to [lo, hi]",
        models=dict(sdar="SDAR-8B-Chat-b32 (Gate 2A-1 SdarHarness, RMSNorm determinism pin, RoPE restore)",
                    llada="LLaDA2.2-mini (Gate 2A-1 LladaHarness)",
                    dg="DiffusionGemma-26B-A4B-it (Gate 2S-2 live runtime, vLLM PIECEWISE, FA4_LOCAL_FIX=1, "
                       "FIX_51994=1, ResidentPagedFA4, thinking on)"),
        interpreter="miniconda ljy_dlm python + the pinned v31 site-packages overlay (as Gates 2C / 2M)",
        cohorts=dict(
            sdar_ruler32k_dev26="26 items (2 x 13 tasks); Gate 1.14 render",
            llada_ruler32k_dev26="26 items; Gate 1.8 render",
            llada_lbv2_seen="label-free slice of Gate 2A-1 llada_seen395: strata by prompt tokens [10K,32K) / "
                            "[32K,100K) / [100K,131K]; first n per stratum in the pre-registered order, interleaved; "
                            "Phase 1 n = 8 (24 items), Wave B up to n = 16 (superset)",
            dg_gw45k_dev15="15 graphs; Study 1d exposed protocol; native limit 32768 tokens; GraphWalks seed law",
            dg_lbv2_strat60="previously examined Gate 2S-2 / 2S-4 render; first n rows (interleaved s, m, l); cap 8192; "
                            "Phase 1 n = 24, Wave B up to 60"),
        refused=["RULER 4K / 128K / 32K seed-20261215 unseen", "SDAR LongBench-v2 (sdar_le32k / sdar_gt32k: Gate 2 "
                 "confirmation splits)", "LLaDA LongBench-v2 unseen108 / long108", "GW-45K parents", "GW-90K",
                 "aime26", "sealed reserves"],
        phase1=dict(arms=list(PHASE1_ARMS),
                    logging="per denoising call: native-sampler step signals + input-state hash (private); per refresh "
                            "x layer: zero-extra-pass spectrum of the fast_lse log-masses (minimax curve, knee, "
                            "effective support, coverage, per-tier realized residuals) + within-canvas refresh value",
                    parity="fix@95 / allkept_fa4 must reproduce Gate 2M M4 geo_full / allkept_fa4 (SDAR, LLaDA dev26: "
                           "output digest, N, C on every item) and Gate 2S-4 geo@95 / allkept_fa4 (DG LBv2 items) and "
                           "Gate 2M M4-DG allkept_fa4 (GW-45K); any mismatch is reported, not hidden",
                    direction1_audit="offline: request-level tier lookup simulation over the 4 fixed tiers (exact for "
                                     "request-level rules); oracle per-item sparsest lossless tier (score >= allkept "
                                     "and trajectory-identical variants); Spearman of each Call-0 statistic vs the "
                                     "oracle; Pareto (accuracy, EffKV/canvas) of every rule vs fixed tiers",
                    direction2_audit="labels from exact first divergence: the first sparse call whose input-state hash "
                                     "matches allkept but whose next state differs = damaging step; earlier identical "
                                     "calls = healthy; indicator AUROC damage vs healthy and false-alarm rate on every "
                                     "allkept (dense) call; item-level N/C inflation / score loss vs allkept"),
        phase2=dict(waveA="broad screen of the cleanest zero-calibration Direction 1 / Direction 2 / combined rules chosen "
                          "from the Phase 1 audit (one rule across all 3 models), plus fixed-tier controls",
                    waveB="refine the best 1-2 mechanisms on broader exposed cohorts vs fix@97 / fix@95 / fix@90 / "
                          "allkept_fa4"),
        metrics=["accuracy (official scorers: RULER, LongBench-v2 pred.py extract, DG lb_extract_answer, GraphWalks F1)",
                 "N, C, N/C, T", "EffKV/call = (kept + 0.25 refresh_opt) / eligible (D-062), EffKV/canvas = N/C x "
                 "EffKV/call", "realized GLOBAL skip", "forced refreshes", "paired item bootstrap 95% CI (10,000 draws, "
                 "seed 20261219)"],
        budget=dict(target_gpu_hours=list(c.TARGET_HOURS), soft_cutoff_h=c.SOFT_CUTOFF_HOURS,
                    watchdog_request_h=10.0, watchdog_sigterm_h=10.2, hard_release_h=c.HARD_CAP_HOURS),
        hygiene="one computational worker at a time on the held lease (EXCLUSIVE_PROCESS + private MPS); audit pass "
                "only (no clean timing claims); raw outputs / traces in 0700 private/; private_cache purged at release",
        read_only=ro, frozen_paths=list(c.read_only_paths()))
    c.write_public(c.PROTOCOL, proto, exist_ok=overwrite)
    print(json.dumps(dict(protocol=c.rel(c.PROTOCOL), git=proto["git_commit"], dirty=proto.get("dirty_tracked"))))


def addendum(n, body):
    path = c.PROTOCOL.parent / f"addendum_{n:03d}.json"
    c.write_public(path, dict(gate="2D", utc=c.utc(), **c.git_identity(), **body), exist_ok=False)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    freeze(args.overwrite)


if __name__ == "__main__":
    main()
