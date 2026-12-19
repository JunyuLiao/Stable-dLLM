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
                if (arm.startswith("fix@") and ":" not in arm) or arm in (an.DENSE, "dense_piecewise"):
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
                    o["held_layer_refreshes"].append(an.held(by[idx]) or 0)
                    # host decisions taken inside a forward (canary verdict: one device->host read of the canary
                    # layer's Jaccard per within-canvas scheduled refresh); mmx solves once per request between calls
                    o["mid_forward_host_syncs"].append(by[idx].get("ctrl_canary_checks") or 0)
                    o["per_layer_budget_spread"].append(
                        (max(e["B"] for e in log) / max(1, min(e["B"] for e in log))) if log else None)
    res = {}
    for k, v in sorted(out.items()):
        res[k] = {m: dict(mean=an.mean(x), max=max((y for y in x if y is not None), default=None)) for m, x in v.items()}
    return res


def build():
    c.FINAL.mkdir(parents=True, exist_ok=True)
    runs = [r for r in RUNS if Path(r).exists()]
    s1, _, _ = an.phase1(runs[0], c.FINAL)
    rows = an.phase2(runs, c.FINAL / "phase2_closed_loop.csv")
    c.write_csv(c.FINAL / "phase2_mmx_receipt.csv", an.mmx_receipt(runs[1:]))
    c.write_csv(c.FINAL / "phase2_pooled.csv", an.pooled(runs))
    hw = hardware_check(runs[1:])
    c.write_public(c.FINAL / "hardware_check.json", dict(utc=c.utc(), arms=hw,
                   note="discrete tiers per layer from {0.97, 0.95, 0.90, 0.85} (x: 0.99..0.85); switches counted between "
                        "consecutive refreshes of the same layer; consumer shapes per tier are static (CUDA-graph "
                        "friendly); the canary verdict is one device-to-host read per within-canvas scheduled refresh "
                        "(graph-unfriendly unless predicated on device); held refreshes skip discovery entirely"))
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
    p.add_argument("cmd", choices=("build", "complete", "tables"))
    args = p.parse_args(argv)
    if args.cmd == "tables":
        (c.FINAL / "tables.md").write_text("## Phase 1\n\n" + phase1_tables() + "\n\n## Phase 2 (closed loop, all arms)\n\n"
                                          + phase2_table() + "\n")
        (c.FINAL / "summary_table.md").write_text(phase2_table(SUMMARY_ARMS) + "\n")
        print(c.rel(c.FINAL / "tables.md"))
        return
    {"build": build, "complete": complete}[args.cmd]()



# ================================================================================================ markdown tables
def _f(x, n=2):
    return "" if x is None or x == "" else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def phase1_tables():
    """Markdown tables (fixed tiers + oracles, Direction 1 audit, Direction 2 audit) from the final Phase 1 files."""
    import csv
    s = c.read(c.FINAL / "phase1_summary.json")["subs"]
    audit = list(csv.DictReader(open(c.FINAL / "phase1_signal_audit.csv")))
    out = ["### Fixed tiers, oracles and parity", "",
           "| model / cohort | n | arm | accuracy | EffKV/call | EffKV/canvas | N/C |", "|---|---|---|---|---|---|---|"]
    for sub, v in s.items():
        for a in ("allkept_fa4", "fix@97", "fix@95", "fix@90", "fix@85", "oracle_tiers", "oracle_acc"):
            x = v[a]
            out.append(f"| {sub} | {v['n']} | {a} | {_f(x['score'], 2)} | {_f(x.get('ek'), 4)} | {_f(x['ekc'], 3)} | "
                       f"{_f(x.get('NC'), 2)} |")
    out += ["", "| model / cohort | parity (equal / compared) | reference | oracle tier counts (sparse-only) | "
            "damaged at fix@95 | dense vs all-kept |", "|---|---|---|---|---|---|"]
    for sub, v in s.items():
        p = v["parity"]
        dva = v.get("dense_vs_allkept")
        dv = f"{dva['identical_output']}/{dva['items']} identical" if dva else ""
        out.append(f"| {sub} | {p['equal']}/{p['compared']} | {p.get('reference', '')} | {v['oracle_tiers']['tiers']} | "
                   f"{v['damage95_items']} | {dv} |")
    out += ["", "### Direction 1: Call-0 statistics vs per-item oracle", "",
            "| model / cohort | statistic | Spearman vs oracle tier | AUROC (fix@95 damaged) | damaged / n |",
            "|---|---|---|---|---|"]
    keep1 = ("knee_x", "knee_gain", "ess_sh_n", "ess_r2_n", "k90_umax_n", "rmax@95", "relw@95", "lamcap95_rel",
             "xrel@0.1", "prompt_tokens")
    for r in audit:
        if r["direction"] == "D1" and r["signal"] in keep1:
            out.append(f"| {r['model']}_{r['cohort']} | {r['signal']} | {_f(_num(r['spearman_vs_oracle_rank']))} | "
                       f"{_f(_num(r['auroc_damage95']))} | {r['n_pos']}/{r['n_items']} |")
    out += ["", "### Direction 2: step indicators at the exact damaging step", "",
            "| model / cohort | indicator | AUROC damage vs healthy | AUROC damage vs dense | dense alarm rate | "
            "item-level AUROC | damage steps |", "|---|---|---|---|---|---|---|"]
    keep2 = ("forced", "n_near10", "n_near20", "conf_mean", "ent_mean", "frac_above_half_tau", "frac_conf_down",
             "frac_argmax_change", "lost_accept", "n_accept", "conf_mean_unacc")
    for r in audit:
        if r["direction"] == "D2" and r["signal"] in keep2:
            out.append(f"| {r['model']}_{r['cohort']} | {r['signal']} | {_f(_num(r['auroc_damage_vs_healthy']))} | "
                       f"{_f(_num(r['auroc_damage_vs_dense']))} | {_f(_num(r['dense_alarm_rate_at_damage_median']))} | "
                       f"{_f(_num(r['auroc_item_damaged_vs_not']))} | {r['n_pos']} |")
    out += ["", "### Trajectory divergence, dense variability, refresh value", "",
            "| model / cohort | diverged pairs | median first-divergence call | dense calls/canvas mean (CV) | "
            "N/C ratio sparse/dense (97, 95, 90, 85) | refresh: Jaccard, stale->fresh max residual, weighted |",
            "|---|---|---|---|---|---|"]
    for sub, v in s.items():
        d, rv = v["d2"], v["refresh_value_fix95"]
        nc = ", ".join(_f(d["nc_ratio_mean"].get(a), 3) for a in ("fix@97", "fix@95", "fix@90", "fix@85"))
        dc = d["dense_calls_per_canvas"]
        out.append(f"| {sub} | {d['diverged']}/{d['pairs']} | {d['first_div_call_median']} | {_f(dc['mean'], 1)} "
                   f"({_f(dc['cv'], 2)}) | {nc} | {_f(rv.get('jaccard', {}).get('mean'), 3)}, "
                   f"{_f(rv.get('stale_rmax', {}).get('mean'), 3)}->{_f(rv.get('fresh_rmax', {}).get('mean'), 3)}, "
                   f"{_f(rv.get('stale_relw', {}).get('mean'), 3)}->{_f(rv.get('fresh_relw', {}).get('mean'), 3)} |")
    return "\n".join(out)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


SUMMARY_ARMS = ("allkept_fa4", "fix@97", "fix@95", "fix@90", "mmx:95", "mmx:95:canvas", "fix@95:canary", "fix@95:r8",
                "mmx:95:canary", "d2s:near_any:97/95")


def phase2_table(arms=None):
    import csv
    rows = list(csv.DictReader(open(c.FINAL / "phase2_closed_loop.csv")))
    order = {a: i for i, a in enumerate(arms or ())}
    rows.sort(key=lambda r: (r["model"], r["cohort"], order.get(r["arm"], 99), r["arm"]))
    out = ["| model / cohort | arm | n | accuracy | EffKV/call | EffKV/canvas | N/C | Δacc vs fix@95 [95% CI] | "
           "ΔEffKV/canvas vs fix@95 [95% CI] | Δacc vs dense [95% CI] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["stratum"] != "all" or (arms and r["arm"] not in arms):
            continue
        def ci(k, n=1):
            v = _num(r.get(k))
            return "" if v is None else f"{v:+.{n}f} [{_num(r[k + '_lo']):+.{n}f}, {_num(r[k + '_hi']):+.{n}f}]"
        out.append(f"| {r['model']}_{r['cohort']} | {r['arm']} | {r['n']} | {_f(_num(r['accuracy']))} | "
                   f"{_f(_num(r['effkv_per_call']), 4)} | {_f(_num(r['effkv_per_canvas']), 3)} | "
                   f"{_f(_num(r['N_over_C']))} | {ci('d_acc_vs_fix95')} | {ci('d_ekc_vs_fix95', 3)} | "
                   f"{ci('d_acc_vs_dense')} |")
    return "\n".join(out)


if __name__ == "__main__":
    main()
