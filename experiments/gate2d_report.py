"""Gate 2D (D-081) final report assembly (CPU, after the verified GPU release).

``python experiments/gate2d_report.py build``: Phase 1 audit -> ``final_report/attempt001/phase1_signal_audit.csv``,
``phase1_items.csv``, ``phase1_summary.json``; Phase 2 closed loop (Phase 1 fixed controls + Wave A + Wave B, merged by
item key) -> ``phase2_closed_loop.csv``; hardware-friendliness counters of the dynamic arms -> ``hardware_check.json``;
privacy scan of the whole study tree -> ``privacy_scan.json``; ``receipt.json``. ``summary.md`` / ``phase1_report.md``
are written by hand from these tables; ``final_complete.json`` is written last by ``complete``.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2d_common as c  # noqa: E402
from experiments import gate2d_analysis as an  # noqa: E402

RUNS = (c.PHASE1.parent / "attempt002", c.WAVEA, c.WAVEB)


def hardware_check(runs):
    """Per dynamic arm: distinct tiers used, tier switches per request (per layer), forced refreshes, solves."""
    out = defaultdict(lambda: defaultdict(list))
    for run in runs:
        run = Path(run)
        if not run.exists():
            continue
        for sub in an.subdirs(run):
            for arm, by in an.load_recs(run, sub).items():
                if arm.startswith("fix@") or arm in (an.DENSE, "dense_piecewise"):
                    continue
                for idx in by:
                    sh = an.shard(run, sub, arm, idx)
                    if not sh:
                        continue
                    log = sh.get("refresh_log") or []
                    per_layer = defaultdict(list)
                    for e in log:
                        per_layer[e["l"]].append(e["tier"])
                    switches = sum(sum(1 for a, b in zip(v, v[1:]) if a != b) for v in per_layer.values())
                    o = out[f"{sub}|{arm}"]
                    o["distinct_tiers"].append(len({e["tier"] for e in log}))
                    o["switches_per_request"].append(switches)
                    o["refreshes"].append(len(log))
                    o["forced_refreshes"].append(by[idx].get("forced_refreshes") or 0)
    res = {}
    for k, v in sorted(out.items()):
        res[k] = {m: dict(mean=an.mean(x), max=max(x) if x else None) for m, x in v.items()}
    return res


def build():
    c.FINAL.mkdir(parents=True, exist_ok=True)
    runs = [r for r in RUNS if Path(r).exists()]
    s1, _, _ = an.phase1(runs[0], c.FINAL)
    rows = an.phase2(runs, c.FINAL / "phase2_closed_loop.csv")
    hw = hardware_check(runs[1:])
    c.write_public(c.FINAL / "hardware_check.json", dict(utc=c.utc(), arms=hw,
                   note="discrete tiers per layer from {0.97, 0.95, 0.90, 0.85}; switches counted between consecutive "
                        "refreshes of the same layer; consumer shapes per tier are static (CUDA-graph friendly)"))
    scan = c.scan_tree(c.STUDY)
    c.write_public(c.FINAL / "privacy_scan.json", dict(utc=c.utc(), root=c.rel(c.STUDY), **scan))
    leases = c.read(c.FINAL / "gpu_release_verification.json") if (c.FINAL / "gpu_release_verification.json").exists() \
        else None
    adds = sorted(p.name for p in c.PROTOCOL.parent.glob("addendum_*.json"))
    receipt = dict(gate="2D", decision="D-081", utc=c.utc(), **c.git_identity(), protocol=c.rel(c.PROTOCOL),
                   addenda=adds, runs=[c.rel(r) for r in runs], aborted_runs=["phase1/attempt001 (shard-namespace "
                   "collision with the smoke run; 1 record; unused)"],
                   parity={k: dict(equal=v["parity"]["equal"], compared=v["parity"]["compared"],
                                   reference=v["parity"].get("reference")) for k, v in s1.items()},
                   gpu=None if leases is None else dict(lease_hours=leases.get("lease_hours_at_release"),
                                                        verified=leases.get("verified")),
                   phase2_rows=len(rows), read_only=c.read_only_clean(), privacy_findings=len(scan.get("findings", [])))
    c.write_public(c.FINAL / "receipt.json", receipt)
    print(json.dumps(dict(phase2_rows=len(rows), privacy_findings=receipt["privacy_findings"],
                          read_only_unchanged=receipt["read_only"]["unchanged"])))


def complete():
    need = ["summary.md", "phase1_signal_audit.csv", "phase1_report.md", "phase2_closed_loop.csv", "receipt.json",
            "privacy_scan.json", "gpu_release_verification.json"]
    missing = [n for n in need if not (c.FINAL / n).exists()]
    assert not missing, missing
    scan = c.read(c.FINAL / "privacy_scan.json")
    rel = c.read(c.FINAL / "gpu_release_verification.json")
    c.write_public(c.FINAL / "final_complete.json", dict(gate="2D", utc=c.utc(), **c.git_identity(), files=need,
                   privacy_findings=len(scan.get("findings", [])), gpu_release_verified=rel.get("verified"),
                   lease_hours=rel.get("lease_hours_at_release"),
                   status="complete: exploratory exposed-dev study (no confirmation claim)"), exist_ok=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("build", "complete"))
    args = p.parse_args(argv)
    {"build": build, "complete": complete}[args.cmd]()


if __name__ == "__main__":
    main()
