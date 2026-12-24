"""Gate 2F (D-085) final report assembly (CPU, after the verified GPU release).

``build``: the analysis CSVs (``gate2f_analysis.build``), ``ws3_fused_probe_e2e_1755mhz.csv`` (Gate 2E's frozen-suite
CUDA-graphed decode steps re-timed in this session at 1755 MHz, with every policy's per-request overhead charged from
this session's fused-probe / live re-solve bench), the privacy scan of the whole study tree and ``receipt.json``.
``summary.md`` is written by hand from these tables; ``final_complete.json`` is written last by ``complete``.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2f_common as c  # noqa: E402

KEEP = ("model", "config", "batch", "length", "map_source", "arm", "policy", "cohort_rates", "step_held_ms",
        "step_refresh_ms", "step_amortized_ms", "step_ratio_vs_dense", "step_ci_lo", "step_ci_hi", "speedup_vs_dense",
        "attn_amortized_us", "attn_ratio_vs_dense", "f", "calls_per_canvas", "N_req", "W_req_s", "N_req_own",
        "W_req_own_s")


def _csv(path):
    if not Path(path).exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def activation(policy):
    p = (policy or "").split(">")[-1]
    if not p.startswith("hmmx@"):
        return "none"
    return "call1" if ":call1" in p else "uni" if ":uni" in p else "probe"


def live_solves(model, cohort, arm):
    v = []
    for run in ("ws3_acc/attempt001", "ws3_acc/attempt002"):
        from experiments.gate2d_runner import arm_dir
        f = c.STUDY / run / f"{model}_{cohort}" / arm_dir(arm) / "records.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                if r.get("ctrl_live_solves") is not None:
                    v.append(r["ctrl_live_solves"])
    return statistics.mean(v) if v else 0.0


def e2e_rows():
    bench = c.read(c.WS3_E2E / "probe_timing.json") if (c.WS3_E2E / "probe_timing.json").exists() else {}
    probe = {(r["model"], r["length"]): r for r in bench.get("rows", [])}
    out = []
    for model in ("sdar", "llada"):
        d = c.WS3_E2E_SUITE / model
        suite = c.read(d / f"suite_{model}.json") if (d / f"suite_{model}.json").exists() else {}
        for r in _csv(d / f"{model}_e2e_serving.csv"):
            row = {k: r.get(k) for k in KEEP}
            length = int(float(r["length"]))
            pl = min((k for k in probe if k[0] == model), key=lambda k: abs(k[1] - length), default=None)
            pb = probe.get(pl, {})
            pol = row.get("policy") or ""
            act = activation(pol)
            rate_arm = pol.split(">")[-1]
            probe_ms = pb.get("fused_total_ms") if act == "probe" else 0.0
            lv = live_solves(model, r.get("cohort_rates"), rate_arm) if ":live" in rate_arm else 0.0
            live_ms = lv * (pb.get("live_round_ms") or 0.0)
            ovh = (probe_ms or 0.0) + live_ms
            w = float(row["W_req_own_s"]) if row.get("W_req_own_s") not in (None, "") else None
            b = int(float(row.get("batch") or 1))
            shared_ms = (pb.get("fused_shared_total_ms") if act == "probe" else 0.0) or 0.0
            row.update(level="decode_step_cuda_graph", clock_mhz=(suite.get("clock") or {}).get("mhz"),
                       activation=act, probe_fused_ms_per_req=probe_ms, probe_fused_shared_ms_per_req=shared_ms,
                       W_total_shared_keys_s=None if w is None else w + b * (shared_ms + live_ms) / 1e3,
                       live_solves_per_req=lv,
                       live_round_ms=pb.get("live_round_ms") if lv else None, overhead_ms_per_req=ovh,
                       probe_gate2e_ms_per_req=pb.get("ref_total_ms") if act == "probe" else None,
                       W_total_s=None if w is None else w + b * ovh / 1e3)
            out.append(row)
    # ratios vs fix@95 / dense within each (model, config) on total W
    by = {}
    for r in out:
        by.setdefault((r["model"], r["config"]), {})[r["arm"]] = r
    for (model, cfg), arms in by.items():
        ref = arms.get("primal@95")
        dense = arms.get("dense")
        for r in arms.values():
            if r.get("W_total_s") is None:
                continue
            if ref and ref.get("W_total_s"):
                r["W_total_ratio_vs_fix95"] = r["W_total_s"] / ref["W_total_s"]
            if dense and dense.get("W_total_s"):
                r["W_total_speedup_vs_dense"] = dense["W_total_s"] / r["W_total_s"]
    return out, bench


def build():
    from experiments import gate2f_analysis as an
    c.FINAL.mkdir(parents=True, exist_ok=True)
    tabs = an.build(write=True)
    rows, bench = e2e_rows()
    cols = list(dict.fromkeys(k for r in rows for k in r))
    if rows:
        c.write_csv(c.FINAL / "ws3_fused_probe_e2e_1755mhz.csv", rows, columns=cols)
    if bench.get("rows"):
        c.write_csv(c.FINAL / "ws3_fused_probe_timing_1755mhz.csv", bench["rows"])
    scan = c.scan_tree(c.STUDY)
    c.write_public(c.FINAL / "privacy_scan.json", dict(utc=c.utc(), root=c.rel(c.STUDY), **scan))
    rel = c.read(c.FINAL / "gpu_release_verification.json") if (c.FINAL / "gpu_release_verification.json").exists() \
        else None
    adds = sorted(p.name for p in c.PROTOCOL.parent.glob("addendum_*.json"))
    runs = sorted(c.rel(p.parent) for p in c.STUDY.glob("*/attempt*/README.md")) + \
        sorted({c.rel(p.parent.parent) for p in c.STUDY.glob("*/attempt*/*_*/*/records.jsonl")})
    receipt = dict(gate="2F", decision="D-085", utc=c.utc(), **c.git_identity(), protocol=c.rel(c.PROTOCOL),
                   addenda=adds, runs=sorted(set(runs)), steps=tabs.get("steps_n"), e2e_rows=len(rows),
                   gate2e_join=tabs.get("gate2e_parity"),
                   gpu=None if rel is None else dict(lease_hours=rel.get("lease_hours_at_release"),
                                                     verified=rel.get("verified"),
                                                     clock_resets=(rel.get("clock_resets") or {}).get("all_reset")),
                   read_only=c.read_only_clean(), privacy_findings=len(scan.get("findings", [])),
                   sealed_untouched="sealed_guard on every cohort / output path; only Gate 2E's exposed dev cohorts "
                                    "were loaded; sealed_cohort_inventory.json never opened")
    c.write_public(c.FINAL / "receipt.json", c.scrub_paths(receipt))
    print(json.dumps(dict(e2e_rows=len(rows), privacy_findings=receipt["privacy_findings"],
                          read_only_unchanged=receipt["read_only"]["unchanged"], steps=tabs.get("steps_n")),
                     default=str))


def complete():
    need = ["summary.md", "ws1_failure_autopsy.csv", "ws1_coupled_signal_audit.csv", "ws2_counterfactual_audit.csv",
            "ws3_hmmx_refined.csv", "ws3_fused_probe_e2e_1755mhz.csv", "receipt.json", "privacy_scan.json",
            "gpu_release_verification.json"]
    missing = [n for n in need if not (c.FINAL / n).exists()]
    assert not missing, missing
    scan = c.read(c.FINAL / "privacy_scan.json")
    rel = c.read(c.FINAL / "gpu_release_verification.json")
    assert not scan.get("findings"), "privacy findings"
    c.write_public(c.FINAL / "final_complete.json", dict(gate="2F", decision="D-085", utc=c.utc(), **c.git_identity(),
                   files=need, privacy_findings=len(scan.get("findings", [])),
                   gpu_release_verified=rel.get("verified"), lease_hours=rel.get("lease_hours_at_release"),
                   status="complete: exploratory exposed-dev closing study (no confirmation claim)"), exist_ok=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("build", "complete"))
    args = p.parse_args(argv)
    {"build": build, "complete": complete}[args.cmd]()


if __name__ == "__main__":
    main()
