"""Gate 2E (D-083) final report assembly (CPU, after the verified GPU release).

``python experiments/gate2e_report.py build``: every CPU table of ``gate2e_analysis.write_tables`` over Stage 1 + Stage 2
(Stage 1 attempt002 + Stage 2 attempt001; fixed tiers of the inherited 32K+ cells from Gate 2D Phase 1 after the fix@95
parity check), the Stage 3 table ``stage3_e2e_h100_1755mhz.csv`` (SDAR / LLaDA CUDA-graphed decode steps + DG 5-GLOBAL
module, with the per-request probe / solve overhead), the privacy scan of the whole study tree and ``receipt.json``.
``summary.md`` is written by hand from these tables; ``final_complete.json`` is written last by ``complete``.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2e_common as c  # noqa: E402
from experiments import gate2e_analysis as an  # noqa: E402

RUNS = c.RUN_ROOTS
S3_KEEP = ("model", "config", "batch", "length", "map_source", "arm", "policy", "cohort_rates", "step_held_ms",
           "step_refresh_ms", "step_amortized_ms", "step_ratio_vs_dense", "step_ci_lo", "step_ci_hi",
           "speedup_vs_dense", "ratio_vs_em2b", "em2b_ci_lo", "em2b_ci_hi", "attn_held_us", "attn_refresh_us",
           "attn_amortized_us", "attn_ratio_vs_dense", "f", "calls_per_canvas", "N_req", "W_req_s", "N_req_own",
           "W_req_own_s", "split")


def _csv(path):
    if not Path(path).exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def activation(policy):
    """How a Stage 3 policy obtains its split: probe (prefill probe + solve before Call 1), call1 (Call-1 curves +
    solve), prof (static per-model profile, nothing per request) or none (fixed tier / control)."""
    p = policy or ""
    if not (p.startswith("hmmx@") or p.startswith("auto:")):
        return "none"
    return "call1" if ":call1" in p else "prof" if ":prof" in p else "probe"


def policy_overhead_ms(policy, o):
    """Per-request controller overhead charged to W: probe = full probe + solve; call1 = the curve computation on the
    Call-1 discovery scores (full probe minus its discovery pass) + solve; prof / none = 0."""
    act = activation(policy)
    full, disc, solve = (o.get(k) for k in ("probe_full_ms", "probe_discovery_ms", "solve_ms"))
    if act == "probe" and full is not None:
        return full + (solve or 0.0)
    if act == "call1" and full is not None:
        return max(full - (disc or 0.0), 0.0) + (solve or 0.0)
    return 0.0


def stage3_rows():
    """One table: SDAR / LLaDA serving rows (+ per-request probe / solve overhead of the config) and DG module rows."""
    out = []
    for model in ("sdar", "llada"):
        d = c.STAGE3 / model
        suite = c.read(d / f"suite_{model}.json") if (d / f"suite_{model}.json").exists() else {}
        ovh = {k: (v or {}).get("overhead") or {} for k, v in (suite.get("configs") or {}).items()
               if isinstance(v, dict)}
        for r in _csv(d / f"{model}_e2e_serving.csv"):
            row = {k: r.get(k) for k in S3_KEEP}
            o = ovh.get(r["config"], {})
            ovh_ms = policy_overhead_ms(row.get("policy"), o)
            w = float(row["W_req_own_s"]) if row.get("W_req_own_s") not in (None, "") else None
            b = int(float(row.get("batch") or 1))
            row.update(level="decode_step_cuda_graph", clock_mhz=(suite.get("clock") or {}).get("mhz"),
                       activation=activation(row.get("policy")),
                       probe_full_ms_per_req=o.get("probe_full_ms"), probe_discovery_ms_per_req=o.get("probe_discovery_ms"),
                       solve_ms_per_req=o.get("solve_ms"), overhead_ms_per_req=round(ovh_ms, 3),
                       # conservative: the B requests of a batch run their probes / solves one after another
                       W_req_own_plus_overhead_s=None if w is None else w + b * ovh_ms / 1e3)
            out.append(row)
    dg = c.STAGE3 / "dg"
    clk = (c.read(dg / "dg_module.json").get("clock") or {}).get("mhz") if (dg / "dg_module.json").exists() else None
    for r in _csv(dg / "dg_module.csv"):
        out.append(dict(model="dg", config=r.get("config"), arm=r.get("arm"), policy=r.get("policy"),
                        level="attention_module_5_global", clock_mhz=clk, module_us=r.get("module_us"),
                        attn_ratio_vs_dense=r.get("ratio_vs_dense"), step_ci_lo=r.get("dense_ci_lo"),
                        step_ci_hi=r.get("dense_ci_hi"), ratio_vs_fix95=r.get("ratio_vs_fix95"),
                        f=r.get("f"), calls_per_canvas=r.get("calls_per_canvas"), N_req=r.get("N_req"),
                        attn_module_per_req_s=r.get("attn_module_per_req_s"), layer_budgets=r.get("layer_budgets"),
                        kept_optional_per_unit=r.get("kept_optional_per_unit")))
    return out


def build():
    c.FINAL.mkdir(parents=True, exist_ok=True)
    runs = [r for r in RUNS if Path(r).exists()]
    tabs = an.write_tables(c.FINAL, tuple(runs))
    s3 = stage3_rows()
    cols = list(dict.fromkeys(k for r in s3 for k in r))          # union: DG module rows carry their own columns
    c.write_csv(c.FINAL / "stage3_e2e_h100_1755mhz.csv", s3, columns=cols)
    scan = c.scan_tree(c.STUDY)
    c.write_public(c.FINAL / "privacy_scan.json", dict(utc=c.utc(), root=c.rel(c.STUDY), **scan))
    rel = c.read(c.FINAL / "gpu_release_verification.json") if (c.FINAL / "gpu_release_verification.json").exists() \
        else None
    adds = sorted(p.name for p in c.PROTOCOL.parent.glob("addendum_*.json"))
    receipt = dict(gate="2E", decision="D-083", utc=c.utc(), **c.git_identity(), protocol=c.rel(c.PROTOCOL),
                   addenda=adds, runs=[c.rel(r) for r in runs] + [c.rel(c.STAGE3), c.rel(c.STUDY / "stage3_maps/attempt001")],
                   aborted_runs=["stage1/attempt001 (dynamic-arm budget-mapping bug, 15 SDAR RULER-8K items; "
                                 "ABORTED.md; fixed tiers valid, unused)",
                                 "stage2/attempt001 (stopped: degenerate c3 profile arms; STOPPED.md; records valid, "
                                 "pooled, re-run determinism checked)"],
                   gate2d_join_rule=f"Gate 2D fixed tiers joined only where the Gate 2E fix@95 re-run reproduces "
                                    f"Gate 2D on >= {an.JOIN_MIN:.0%} of common items",
                   parity_vs_gate2d=tabs["parity"], tables=tabs, stage3_rows=len(s3),
                   gpu=None if rel is None else dict(lease_hours=rel.get("lease_hours_at_release"),
                                                     verified=rel.get("verified"),
                                                     clock_resets=(rel.get("clock_resets") or {}).get("all_reset")),
                   read_only=c.read_only_clean(), privacy_findings=len(scan.get("findings", [])),
                   sealed_untouched="sealed_guard on every cohort / output path; no sealed or unseen-confirmation "
                                    "cohort was loaded")
    c.write_public(c.FINAL / "receipt.json", receipt)
    print(json.dumps(dict(tables=tabs, stage3_rows=len(s3), privacy_findings=receipt["privacy_findings"],
                          read_only_unchanged=receipt["read_only"]["unchanged"]), default=str))


def complete():
    need = ["summary.md", "stage1_mixed_regime_audit.csv", "stage1_prefill_fidelity.csv", "stage2_hmmx_and_auto.csv",
            "stage3_e2e_h100_1755mhz.csv", "receipt.json", "privacy_scan.json", "gpu_release_verification.json"]
    missing = [n for n in need if not (c.FINAL / n).exists()]
    assert not missing, missing
    scan = c.read(c.FINAL / "privacy_scan.json")
    rel = c.read(c.FINAL / "gpu_release_verification.json")
    assert not scan.get("findings"), "privacy findings"
    c.write_public(c.FINAL / "final_complete.json", dict(gate="2E", decision="D-083", utc=c.utc(), **c.git_identity(),
                   files=need, privacy_findings=len(scan.get("findings", [])),
                   gpu_release_verified=rel.get("verified"), lease_hours=rel.get("lease_hours_at_release"),
                   status="complete: exploratory exposed-dev study (no confirmation claim)"), exist_ok=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("build", "complete"))
    args = p.parse_args(argv)
    {"build": build, "complete": complete}[args.cmd]()


if __name__ == "__main__":
    main()
