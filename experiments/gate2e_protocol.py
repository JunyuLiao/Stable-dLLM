"""Gate 2E (D-083) protocol freeze and dated addenda (written before the runs they govern; never edited after)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2e_common as c  # noqa: E402

FIXED = ["allkept_fa4", "fix@97", "fix@95", "fix@90", "fix@85", "fix@80"]
TRACK_A = ["hmmx@95:c2", "hmmx@97:c2", "hmmx@95:c2:call1"]
TRACK_B0 = ["auto:r2:mmx:c2"]


def protocol():
    return dict(
        gate="2E", decision="D-083", status="frozen", frozen_utc=c.utc(), **c.git_identity(),
        handoff="Global_Supervisor/GATE2E_HMMX_AUTOSPARSITY_HANDOFF.md",
        mode="exploratory, exposed / newly generated dev cohorts only; no confirmation claim",
        lease=dict(gpu=c.GPU_UUID, target_hours=list(c.TARGET_HOURS), soft_cutoff_hours=c.SOFT_CUTOFF_HOURS,
                   watchdog_hours=c.WATCHDOG_HOURS, hard_release_hours=c.HARD_CAP_HOURS),
        frozen_stack=dict(allocator="Stable-dLLM geo:2:disc=fast (r1_geo_row, FP8 fast_lse discovery, balanced cap = 2B)",
                          refresh="r = 4 within canvas, every canvas Call 1 (inherited V31 cross-step reuse; initial "
                                  "implementation by Yuhan)", frozen_files=list(c.FROZEN_FILES)),
        cohorts=dict(
            new=dict(ruler8k_dev="SDAR / LLaDA, 13 tasks x 2, RULER c3f5e3b4, seed 20261220 + 1000 ti, context 8192",
                     ruler16k_dev="SDAR / LLaDA, 13 tasks x 2, seed 20261220 + 50000 + 1000 ti, context 16384",
                     lbv1_dev="SDAR / LLaDA / DG, LongBench v1 GovReport, MultiNews, LCC, RepoBench-P, HotpotQA, "
                              "2WikiMQA, MuSiQue x 6 (4K-16K, label-free first-in-file selection), official metrics"),
            inherited_exposed=dict(ruler32k_dev26="SDAR / LLaDA (Gate 2D)", llada_lbv2_seen="LLaDA (Gate 2D slice)",
                                   dg_lbv2_strat60="DG", dg_gw45k_dev15="DG"),
            refused=list(c.SEALED_MARKERS)),
        arms=dict(
            controls=FIXED,
            track_a=dict(arms=TRACK_A, rule="H-MMX: per request, greedy minimax water-filling of the per-layer capped "
                         "residual lam_l(b) over fine integer budgets, sum_l b_l <= sum_l b_nom(level), b_l in "
                         "[b_nom / c, c b_nom]; probe = prefill last prompt block (Call-1 activation, SDAR / LLaDA); "
                         "call1 = Gate 2D timing (solve after Call 1, apply from Call 5); DG uses call1 only"),
            track_b=dict(initial=TRACK_B0, rule="Auto: total per-unit budget = sum_l N_eff^(2)_l (Renyi-2 effective "
                         "support of the probe, activity weighted, fixed normalization), split by H-MMX (c = 2); "
                         "per-layer skip clamped to [0.50, 0.995]; refinements in addenda after Stage 1")),
        accounting=dict(effkv_per_call="(kept tiles + 0.25 x discovery-scanned optional tiles [+ 0.25 x probe tiles]) / "
                                       "eligible tiles; dense / all-kept = 1",
                        effkv_per_canvas="N/C x EffKV/call", ci="item-paired bootstrap, 10,000 draws, seed 20261219"),
        stage3=dict(timing="locked SM clock 1755 MHz, CUDA-graphed decode steps, real recorded keep maps, 0 timed "
                           "captures, clocks reset with -rgc after"),
    )


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("freeze", "addendum"))
    p.add_argument("--file", help="addendum JSON body")
    args = p.parse_args(argv)
    if args.cmd == "freeze":
        c.write_public(c.PROTOCOL, protocol())
        print(c.PROTOCOL)
    else:
        body = json.loads(Path(args.file).read_text())
        n = len(list(c.PROTOCOL.parent.glob("addendum_*.json"))) + 1
        path = c.PROTOCOL.parent / f"addendum_{n:03d}.json"
        c.write_public(path, dict(body, gate="2E", utc=c.utc(), **c.git_identity()))
        print(path)


if __name__ == "__main__":
    main()
