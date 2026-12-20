"""Gate 2F (D-085) protocol freeze and dated addenda (written before the runs they govern; never edited after)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2f_common as c  # noqa: E402


def protocol():
    return dict(
        gate="2F", decision="D-085", status="frozen", frozen_utc=c.utc(), **c.git_identity(),
        handoff="Global_Supervisor/GATE2F_DYNAMIC_SPARSITY_AUTOPSY_HANDOFF.md",
        mode="exploratory closing study on Gate 2E's exposed dev cohorts only; no confirmation claim",
        lease=dict(gpu=c.GPU_UUID, target_hours=list(c.TARGET_HOURS), soft_cutoff_hours=c.SOFT_CUTOFF_HOURS,
                   watchdog_hours=c.WATCHDOG_HOURS, hard_release_hours=c.HARD_CAP_HOURS),
        frozen_stack=dict(allocator="Stable-dLLM geo:2:disc=fast (r1_geo_row, FP8 fast_lse discovery, balanced cap 2B)",
                          refresh="r = 4 within a canvas + every canvas Call 1 (inherited V31 cross-step reuse; "
                                  "initial implementation by Yuhan)", frozen_files=list(c.FROZEN_FILES)),
        cohorts=dict(
            sdar=["ruler8k_dev (26)", "ruler16k_dev (26)", "lbv1_dev (42)", "ruler32k_dev26 (26)"],
            llada=["ruler8k_dev (26)", "ruler16k_dev (26)", "lbv1_dev (42)", "ruler32k_dev26 (26)",
                   "lbv2 slice (24, WS3 only)"],
            dg=["lbv1_dev (42)"],
            offline=["Gate 2D Phase 1 private per-row arrays (allkept_fa4, fix@97/95/90/85): SDAR / LLaDA RULER-32K "
                     "dev26, LLaDA LBv2 slice, DG LBv2 strat / GW-45K dev15 (read-only)",
                     "Gate 2E public records (all arms) as accuracy labels (read-only; SDAR / LLaDA trajectories are "
                     "deterministic, Gate 2E re-runs matched bit for bit)"],
            refused=list(c.SEALED_MARKERS)),
        ws1=dict(
            aim="what causes fix@95 item failures that Call-1 attention statistics cannot see",
            arms=dict(
                bifurcation=["allkept_fa4", "native_dense", "pert@<e>:s1", "pert@<e>:s2"],
                pert="all-kept FA4 + seeded isotropic Gaussian noise of relative RMS e per (row, head) of every "
                     "denoising attention output; e = the model's median (over items) of fix@95's median per-layer "
                     "relative attention-output error at Canvas 1 Call 1, measured in the smoke and fixed in "
                     "addendum 001 before any pert run",
                instrumented="SDAR fix@95+sh: main fix@95, shadow allkept_fa4 + fix@85 forwards on every state "
                             "(exact per-step decision flips), per-(layer, call) relative attention error / exact "
                             "missing mass / FP8-estimated missing mass, single-layer rescue / cause autopsy at the "
                             "first divergence; LLaDA fix@95 instrumented the same way (no shadows; exact counterfactual "
                             "only up to the first divergence of the paired trajectories)",
                splice="SDAR, items with |allkept - fix@95| >= 10 points in Gate 2E: splice@2/3/5 (dense canvases "
                       "< c, then fix@95) and head@2 (fix@95 on canvas 1 only)"),
            metrics=["per cell and arm vs allkept: mean delta, mean |delta|, share of items changed (|delta| >= 10), "
                     "share of identical outputs, ups / downs",
                     "agreement of the changed / damaged item sets between arms (pert s1 vs s2, fix@95 vs pert, "
                     "fix@95 vs fix@97/90/85), phi coefficient and conditional rates",
                     "systematic component: paired mean delta fix@95 - pert (bootstrap CI)",
                     "first divergence (canvas, call); margin to the threshold and logit margin of the flipped rows; "
                     "share of divergences reproduced / rescued by a single layer",
                     "coupled signal z = attention perturbation / (distance to threshold) vs the components alone: "
                     "step-level AUROC for sparse-induced decision flips (SDAR exact; LLaDA / DG censored), false "
                     "alarms at 80% / 90% recall, item-level AUROC for fix@95 damage"],
            closed_loop_rule="run a live coupled trigger only if the step AUROC >= 0.85 with <= 20% false alarms at "
                             "80% recall AND the item-level AUROC for damage >= 0.70 (SDAR); otherwise record the "
                             "falsification"),
        ws2=dict(
            stage2a="Canvas 1 Call 1 (identical state across arms): accept-set disagreement, argmax flips, KL (SDAR / "
                    "LLaDA), max / mean |delta top-1 prob| for pairs (97 vs 90), (95 vs 85), (95 vs dense), noise floor "
                    "(native_dense vs allkept; DG fix@95 repeat); SDAR also along the fix@95 trajectory (95 vs dense, "
                    "95 vs 85 at every state). Per-item Spearman vs the oracle lossless skip, AUROC for fix@95 damage "
                    "(>= 10 points), cell rank agreement (Gate 2E attention-statistic ceiling <= 0.30)",
            stage2b_rule="live closed loop only if item AUROC >= 0.70 on >= 2 models and cell rank agreement > 0.30; "
                         "request-level routing (verify at C1T1, then fix@95 or fix@85) is always evaluated exactly "
                         "offline for SDAR / LLaDA (deterministic trajectories), charged one extra forward at the "
                         "denser budget, and compared with random routing of the same share"),
        ws3=dict(
            fused_probe="gate2f_fused: batched FP8 fast_lse per layer (no sync) + one vectorized curve pass (same "
                        "order statistic as gate2e_spectrum.lam_at; unit-tested equality) + CPU solve; per-item parity "
                        "vs Gate 2E's reference probe recorded in every WS3 run; target < 5 ms / request at 1755 MHz",
            wave1=["hmmx@97:c2 (fused probe; Gate 2E parity arm)", "hmmx@97:c2:rob (mean-unit residual curves)",
                   "hmmx@97:c1.5 (tighter bounds)", "hmmx@97:c2:live (probe split, then live re-solve each refresh "
                   "round from the decode discovery, one-round lag)"],
            wave1_cohorts="SDAR ruler8k/16k/lbv1/ruler32k; LLaDA ruler8k/16k/ruler32k/lbv2 (+ lbv1 for the arms "
                          "carried to wave 2)",
            dg="hmmx@97:c2:uni:live and hmmx@95:c2:uni:live on DG lbv1 with same-run allkept / fix@97 / fix@95 / "
               "fix@95#r2",
            wave2="chosen in an addendum after wave 1: the best variant at 97 and 95 (98 only if 97 reaches fix@95 "
                  "parity), on every cell incl. LLaDA lbv1",
            timing="locked 1755 MHz: fused probe / live round overhead (gate2f_e2e probe) and Gate 2E's frozen-suite "
                   "decode steps (dense, fix@95, fix@97, hmmx@97:c2 recorded maps; budget-neutral splits time as "
                   "hmmx@97:c2); W_req = N_req(own) x amortized step + probe + live rounds x round overhead",
            promote_bar="promote only if (a) an upgraded H-MMX at 97/98 is within 0.5 points of fix@95 pooled over "
                        "SDAR + LLaDA cells (each model >= -1.0) AND its total W + probe beats fix@95 in >= 2/3 of the "
                        "timed configs incl. both models, or (b) an upgraded H-MMX at 95 beats fix@95 by >= +1.5 "
                        "points pooled with a CI excluding 0 at <= 1.05x total W; or a WS1 / WS2 rule clearly dominates "
                        "fix@95 on (accuracy, real E2E); otherwise abandon dynamic sparsity"),
        accounting=dict(effkv_per_call="(kept + 0.25 x discovery-scanned optional tiles [+ 0.25 x probe tiles]) / "
                                       "eligible tiles; all-kept = 1 (Gate 2E)",
                        ci="item-paired, cell-stratified bootstrap, 10,000 draws, seed 20261220"),
    )


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("freeze", "addendum"))
    p.add_argument("--file", help="addendum JSON body")
    args = p.parse_args(argv)
    if args.cmd == "freeze":
        assert not c.PROTOCOL.exists(), "protocol already frozen"
        c.write_public(c.PROTOCOL, protocol())
        print(c.PROTOCOL)
    else:
        body = json.loads(Path(args.file).read_text())
        n = len(list(c.PROTOCOL.parent.glob("addendum_*.json"))) + 1
        path = c.PROTOCOL.parent / f"addendum_{n:03d}.json"
        c.write_public(path, dict(body, gate="2F", utc=c.utc(), **c.git_identity()))
        print(path)


if __name__ == "__main__":
    main()
