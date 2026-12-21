"""Gate 2G (D-087) report: Stage 1 CSVs (``gate2g_analysis.build``), Stage 1 verdict JSON, privacy scan, receipt and the
completion marker in ``final_report/attempt001``. ``summary.md`` is written by hand from these files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2g_common as c  # noqa: E402

STAGE1 = ["stage1_d1_hardware_plans.csv", "stage1_d2_union_demand.csv", "stage1_d3_l2_and_excess_topp.csv",
          "stage1_lamcap_audit.csv"]
STAGE2 = ["stage2_live_cross_benchmark.csv", "stage2_e2e_h100_1755mhz.csv"]


def verdict_of(res):
    d1 = res.get("d1", {})
    d1_models = {}
    for (menu, variant, model), v in d1.items():
        b = v.get("best")
        ok = bool(b and b.get("d_ok"))
        d1_models.setdefault(model, {})[f"{menu}/{variant}"] = dict(
            abc_delta_range=[min(v["abc_deltas"]), max(v["abc_deltas"])] if v["abc_deltas"] else None,
            abc_deltas=len(v["abc_deltas"]), best_delta=b.get("delta") if b else None, accuracy_ok=ok,
            cells=[dict(cell=a["cell"], n=a["n"], delta=a["delta"], unverified=a["unverified"])
                   for a in (b or {}).get("acc", [])])
    d1_pass = {m: any(x["accuracy_ok"] and x["abc_deltas"] for x in v.values()) for m, v in d1_models.items()}
    d2 = {str(f): dict(passed=v["passed"], models_beating_both=v["wins"], real_minus_perm=v["b_perm"],
                       real_minus_random=v["b_random"]) for f, v in res.get("d2", {}).items()}
    d3 = {k: dict(passed=v["passed"], i_signal=v["i"], per_model=v["per_model"], ii=v["ii"])
          for k, v in res.get("d3", {}).items()}
    survivors = []
    if d1_pass and all(d1_pass.get(m) for m in ("sdar", "llada", "dg")):
        survivors.append("D1")
    if d2.get("0.25", {}).get("passed"):
        survivors.append("D2")
    for k, name in (("l2_perturbation", "D3"), ("excess_left_out", "Excess-Signal Top-p")):
        if d3.get(k, {}).get("passed"):
            survivors.append(name)
    return dict(d1=d1_models, d1_pass_by_model=d1_pass, d2=d2, d3=d3, stage1_survivors=survivors)


def build():
    from experiments import gate2g_analysis as an
    c.FINAL.mkdir(parents=True, exist_ok=True)
    res = an.build(write=True)
    v = verdict_of(res)
    c.write_public(c.FINAL / "stage1_verdict.json", dict(gate="2G", utc=c.utc(), **v), exist_ok=True)
    print(json.dumps(an.jsonable(v), indent=1, default=str)[:12000])


def receipt():
    scan = c.scan_tree(c.STUDY)
    c.write_public(c.FINAL / "privacy_scan.json", dict(utc=c.utc(), root=c.rel(c.STUDY), **scan))
    rel = c.read(c.FINAL / "gpu_release_verification.json") if (c.FINAL / "gpu_release_verification.json").exists() \
        else None
    runs = sorted({c.rel(p.parent) for p in c.STUDY.glob("*/attempt*/*.json")})
    caps = {}
    for f in sorted((c.STUDY / "capture/attempt001").glob("*_*/records.jsonl")):
        recs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        caps[f.parent.name] = dict(items=len(recs), parity95_all=all(r.get("parity95", True) for r in recs),
                                   projected_all=all(r.get("projected", False) for r in recs if r.get("layers_measured")))
    verdict = c.read(c.FINAL / "stage1_verdict.json") if (c.FINAL / "stage1_verdict.json").exists() else {}
    rec = dict(gate="2G", decision="D-087", utc=c.utc(), **c.git_identity(), protocol=c.rel(c.PROTOCOL),
               runs=runs, captures=caps, stage1_survivors=verdict.get("stage1_survivors"),
               gpu=None if rel is None else dict(lease_hours=rel.get("lease_hours_at_release"),
                                                 verified=rel.get("verified"),
                                                 clock_resets=(rel.get("clock_resets") or {}).get("all_reset")),
               read_only=c.read_only_clean(), privacy_findings=len(scan.get("findings", [])),
               sealed_untouched="sealed_guard on every cohort / output path; only exposed dev cohorts loaded; "
                                "sealed_cohort_inventory.json and the unseen splits never opened")
    c.write_public(c.FINAL / "receipt.json", c.scrub_paths(rec))
    print(json.dumps(dict(privacy_findings=rec["privacy_findings"], read_only=rec["read_only"].get("unchanged"),
                          captures=caps), default=str))


def complete():
    need = ["summary.md", *STAGE1, "stage1_verdict.json", "receipt.json", "privacy_scan.json",
            "gpu_release_verification.json"]
    need += [n for n in STAGE2 if (c.FINAL / n).exists()]
    missing = [n for n in need if not (c.FINAL / n).exists()]
    assert not missing, missing
    scan = c.read(c.FINAL / "privacy_scan.json")
    rel = c.read(c.FINAL / "gpu_release_verification.json")
    assert not scan.get("findings"), "privacy findings"
    v = c.read(c.FINAL / "stage1_verdict.json")
    c.write_public(c.FINAL / "final_complete.json", dict(
        gate="2G", decision="D-087", utc=c.utc(), **c.git_identity(), files=need,
        privacy_findings=len(scan.get("findings", [])), gpu_release_verified=rel.get("verified"),
        lease_hours=rel.get("lease_hours_at_release"), stage1_survivors=v.get("stage1_survivors"),
        status="complete: exploratory exposed-dev final study (no confirmation claim)"), exist_ok=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("build", "receipt", "complete"))
    a = p.parse_args(argv)
    {"build": build, "receipt": receipt, "complete": complete}[a.cmd]()


if __name__ == "__main__":
    main()
