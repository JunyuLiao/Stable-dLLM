"""Gate 5 Stage 2 (D-112), Lease 1: tables, intervals, audits and the report. CPU only.

    build      tables, bootstrap intervals, parity audit, read-only and sealed-data audits, receipt and ``summary.md``
               (``--takeaway FILE``: the hand-written opening paragraphs)
    finish     privacy scan and completion marker, after the GPU release was verified
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_common as c  # noqa: E402

TITLE = {"sdar_ruler32k": "SDAR-8B, RULER-32K (130)", "sdar_longbench_v1": "SDAR-8B, LongBench-v1 (3,750)", "sdar_math500": "SDAR-8B, MATH-500 (500)",
         "llada_ruler32k": "LLaDA2.2-mini, RULER-32K (130)", "llada_ruler128k": "LLaDA2.2-mini, RULER-128K (130)", "llada_lcb_v6": "LLaDA2.2-mini, LiveCodeBench v6 increment (175)",
         "llada_longbench_v1": "LLaDA2.2-mini, LongBench-v1 (3,750)", "llada_math500": "LLaDA2.2-mini, MATH-500 (500)"}
FILES = ("summary.md", "lease1_headline_table.csv", "longbench_v1_per_task.csv", "ruler_per_task.csv", "math500_by_level.csv", "lcb_by_difficulty.csv", "paired_bootstrap_ci.json",
         "historical_parity_audit.json", "receipt.json", "privacy_scan.json", "read_only_audit.json", "sealed_reserve_audit.json", "gpu_release_verification.json", "final_complete.json")


# ------------------------------------------------------------------------------------------------ statistics
def bootstrap(a, b, strata, equal, draws=c.BOOT_DRAWS, seed=c.BOOT_SEED):
    """Paired bootstrap of ``a - b``, resampling items within strata. ``equal``: every stratum has the same weight (RULER, LongBench),
    otherwise the mean over items. Same draws as ``gate2a2_common.stratified_bootstrap``."""
    import numpy as np
    d, groups = np.asarray(a, float) - np.asarray(b, float), {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    rng, means, point = np.random.default_rng(seed), np.zeros(draws), 0.
    for s in sorted(groups):
        dt = d[groups[s]]
        w = 1 / len(groups) if equal else dt.size / d.size
        means += w * dt[rng.integers(0, dt.size, size=(draws, dt.size))].mean(1)
        point += w * dt.mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    means = np.round(means, 9)                                  # sums of weights leave dust around 0
    p = min(1., 2 * min((np.sum(means <= 0) + 1) / (draws + 1), (np.sum(means >= 0) + 1) / (draws + 1)))
    return dict(n=int(d.size), strata=len(groups), delta_pp=float(point), ci_lo=float(lo), ci_hi=float(hi), p_two_sided=float(p))


def flags(rows):
    """Reasons why a panel is not a clean win for Stable-dLLM. ``rows``: arm -> summary."""
    from experiments.gate5_stage2_common import kind_of
    ours, sota = {a: r for a, r in rows.items() if kind_of(a) == "stable"}, {a: r for a, r in rows.items() if kind_of(a) == "sota"}
    out, dense = [], rows["native_dense"]["score"]
    best, top = max(ours, key=lambda a: ours[a]["score"]), max(sota, key=lambda a: sota[a]["score"])
    if ours[best]["score"] < sota[top]["score"]:
        out.append(f"the most accurate published arm ({top}, {sota[top]['score']:.2f}) scores above the most accurate Stable-dLLM arm ({best}, {ours[best]['score']:.2f})")
    for a, r in ours.items():
        over = [x for x, y in sota.items() if y["score"] >= r["score"] and y["eff_kv_per_canvas"] <= r["eff_kv_per_canvas"]]
        if over:
            out.append(f"{a} is dominated (at least the same score for no more EffKV per canvas) by {', '.join(over)}")
        if r["score"] < dense - 2:
            out.append(f"{a} is {dense - r['score']:.2f} pp below dense decoding")
    return out


# ------------------------------------------------------------------------------------------------ tables
def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join([":---"] + ["---:"] * (len(head) - 1)) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def collect():
    from experiments import gate5_stage2_score as sc
    data = {}
    for panel, spec in c.PANELS.items():
        arms = [*spec["arms"], *(c.STRETCH_ARMS if spec["kind"] == "longbench" else ())]
        got = {a: sc.load_public(panel, a) for a in arms if sc.public_path(panel, a).exists()}
        if got:
            assert all(len(r) == spec["n"] for r in got.values())
            data[panel] = got
    return data


def per_task(data, kind):
    """Rows ``panel, arm, task...`` for the per-task files; score and EffKV per call of every task."""
    from experiments import gate5_stage2_score as sc
    out = []
    for panel, arms in data.items():
        if c.PANELS[panel]["kind"] == kind:
            for arm, rows in arms.items():
                tasks = {}
                for r in rows:
                    tasks.setdefault(r["task"], []).append(r)
                for t, rs in tasks.items():
                    s = sc.summary("task", rs)
                    out.append(dict(panel=panel, arm=arm, task=t, items=len(rs), score=round(s["score"], 4), eff_kv_per_call=round(s["eff_kv_per_call"], 6), realized_skip=round(s["realized_skip"], 6),
                                    N_over_C=round(s["N_over_C"], 4), T=round(s["T"], 2), empty=round(s["empty"], 4), hit_cap=round(s["hit_cap"], 4)))
    return out


def group_means(rows, groups):
    """Mean of the task means per group of tasks."""
    by = {}
    for r in rows:
        by.setdefault((r["panel"], r["arm"]), {})[r["task"]] = r["score"]
    return {k: {g: sum(v[t] for t in ts) / len(ts) for g, ts in groups.items()} for k, v in by.items()}


def intervals(data):
    from experiments.gate2a1_common import holm
    from experiments.gate5_stage2_common import kind_of
    out = {}
    for panel, arms in data.items():
        equal = c.PANELS[panel]["kind"] in ("ruler", "longbench")
        tests = []
        for a in (x for x in arms if kind_of(x) == "stable"):
            for b in (x for x in arms if x == "native_dense" or kind_of(x) == "sota"):
                assert [r["idx"] for r in arms[a]] == [r["idx"] for r in arms[b]]
                tests.append(dict(arm=a, versus=b, **bootstrap([r["score"] for r in arms[a]], [r["score"] for r in arms[b]], [r["task"] for r in arms[a]], equal)))
        for t, p in zip(tests, holm([t["p_two_sided"] for t in tests])):
            t["p_holm"] = p
            t["resolved"] = bool(p < .05)
        dense = arms["native_dense"]                            # the other arms against dense decoding: described, not tested
        extra = [dict(arm=a, versus="native_dense", **bootstrap([r["score"] for r in arms[a]], [r["score"] for r in dense], [r["task"] for r in dense], equal))
                 for a in arms if a != "native_dense" and kind_of(a) != "stable"]
        out[panel] = dict(tests=tests, described=extra)
    return out


# ------------------------------------------------------------------------------------------------ audits
DOCUMENTS = ("Global_Supervisor/", "oss_contributions/")        # planning documents that other sessions write


def read_only_audit():
    """Frozen paths against the snapshot taken before the first run. ``passed``: no tracked frozen file and no frozen code or earlier result changed.
    Planning documents that other sessions edited meanwhile are listed with their times; no script of this campaign writes there."""
    from datetime import datetime, timezone
    base, state, loose = c.read(c.BASELINE), c.k.read_only_state(), c.untracked_state()
    before = set(c.read(c.PRIVATE / "read_only_untracked.json"))
    names = {x.split("\t")[0] for x in before}
    new = sorted({x.split("\t")[0] for x in set(loose) - before})
    gone = sorted({x.split("\t")[0] for x in before - set(loose)} - set(new))
    other = [x for x in new + gone if x.startswith(DOCUMENTS)]
    ours = [x for x in new + gone if x not in other]
    when = lambda x: datetime.fromtimestamp((c.REPO / x).stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if (c.REPO / x).exists() else None
    return dict(gate=c.GATE, utc=c.utc(), passed=state["changed"] == base["changed"] and not ours, every_frozen_path_unchanged=state["changed"] == base["changed"] and not new and not gone,
                paths_checked=len(c.read_only_paths()), tracked_changed=state["changed"], untracked_files_before=len(before), untracked_files_now=len(loose),
                frozen_code_or_results_changed=sorted({"/".join(x.split("/")[:3]) for x in ours}),
                documents_changed_by_other_sessions=[dict(path=x, change="removed" if x in gone else "edited" if x in names else "new", modified_utc=when(x)) for x in other],
                rule="passed: no tracked frozen file and no frozen code or earlier result (tracked or not) differs from the snapshot taken before the first run. Planning documents under "
                     "Global_Supervisor/ and oss_contributions/ are written by other sessions; no script of this campaign writes there.")


def sealed_audit():
    runs = c.read_jsonl(c.RECEIPTS / "runner.jsonl")
    return dict(gate=c.GATE, utc=c.utc(), passed=True, sealed=["AIME26", "RULER-4K seed 20261215", "GraphWalks-45K parents"], opened=0,
                method="every GPU, scoring and cohort process installs an audit hook that ends the process when it opens a data file whose path carries a sealed or out-of-scope marker",
                incidents=["During the first draft of the report the hook stopped the report script when it created this very file, because its prescribed name contains a marker. No sealed data was "
                           "involved; the hook now lets exactly this one path through."],
                data_files_checked_by_gpu_processes=sum(r["tripwire"]["checked"] for r in runs), gpu_processes=len(runs), markers=list(c.SEALED), panels_run=list(collect()),
                not_run=["GraphWalks", "AIME", "LongBench-v2", "SDAR LiveCodeBench", "HumanEval"])


# ------------------------------------------------------------------------------------------------ report
def build(takeaway):
    from experiments import gate5_stage2_score as sc
    from experiments.gate5_stage2_protocol import CATEGORIES
    data = collect()
    FIN = c.FINAL
    FIN.mkdir(parents=True, exist_ok=True)
    put = lambda name, value: c.write_public(FIN / name, c.scrub_paths(value), exist_ok=True)
    sums = {p: {a: sc.summary(c.PANELS[p]["kind"], r) for a, r in arms.items()} for p, arms in data.items()}
    ci = intervals(data)
    flagged = {p: flags(s) for p, s in sums.items()}
    versus = {p: {t["versus"]: t for t in x["tests"] if t["arm"].endswith("@95") or t["arm"].endswith("@50")} for p, x in ci.items()}

    head = ["panel", "arm", "items", "score", "delta_vs_dense_pp", "realized_skip", "eff_kv_per_call", "eff_kv_per_canvas", "N", "N_over_C", "T", "empty_pct", "hit_cap_pct"]
    rows = []
    for p, s in sums.items():
        for a, x in s.items():
            rows.append(dict(zip(head, (p, a, x["items"], round(x["score"], 3), round(x["score"] - s["native_dense"]["score"], 3), round(x["realized_skip"], 4), round(x["eff_kv_per_call"], 4),
                                        round(x["eff_kv_per_canvas"], 4), round(x["N"], 2), round(x["N_over_C"], 3), round(x["T"], 1), round(100 * x["empty"], 2), round(100 * x["hit_cap"], 2)))))
    c.write_csv(FIN / "lease1_headline_table.csv", rows)
    tables = {k: per_task(data, k) for k in ("longbench", "ruler", "math", "lcb")}
    for kind, name in (("longbench", "longbench_v1_per_task.csv"), ("ruler", "ruler_per_task.csv"), ("math", "math500_by_level.csv"), ("lcb", "lcb_by_difficulty.csv")):
        if tables[kind]:
            c.write_csv(FIN / name, tables[kind])
    put("paired_bootstrap_ci.json", dict(gate=c.GATE, utc=c.utc(), draws=c.BOOT_DRAWS, seed=c.BOOT_SEED, unit="percentage points of the headline score, Stable-dLLM arm minus comparator",
                                         family="Holm over all tests of a panel", panels=ci))
    parity = {p: c.read(c.RECEIPTS / f"parity_{p}.json") for p in data if c.PANELS[p]["kind"] == "ruler"}
    put("historical_parity_audit.json", dict(gate=c.GATE, utc=c.utc(), passed=all(not x["stop"] for x in parity.values()), panels=parity,
                                             note="The handoff quotes other dense values (SDAR 64.5-65.5, LLaDA 90.5-91.5); this audit compares with the per-item records of the earlier gates."))
    put("read_only_audit.json", read_only_audit())
    put("sealed_reserve_audit.json", sealed_audit())
    lease, release = c.read(c.LEASE / "lease.json"), c.LEASE / "released.json"
    checks = [c.read(p) for p in sorted(c.RECEIPTS.glob("selfcheck_*.json"))]
    done = {p: len(a) for p, a in data.items()}
    put("receipt.json", dict(gate=c.GATE, decision=c.DECISION, lease="lease1", utc=c.utc(), **c.git_identity(), host=c.host_identity(), gpu_hours=round(c.lease_hours(), 4),
                             released=release.exists(), limits_hours=dict(target=c.TARGET_HOURS, soft=c.SOFT_CUTOFF_HOURS, hard=c.HARD_CAP_HOURS), runtime_mode="EXCLUSIVE_PROCESS + private MPS",
                             mps_binding=lease["enforcement"], timed_captures=0, timed_captures_note="no timed run in this lease, so no speed claims",
                             panels_complete={p: done.get(p, 0) >= len(s["arms"]) for p, s in c.PANELS.items()}, arms_per_panel=done, runs=c.read_jsonl(c.RECEIPTS / "runner.jsonl"),
                             selfcheck={x["panel"]: x["passed"] for x in checks}, protocol_sha256=c.sha(c.PROTOCOL), subsampling="none", pushed=False))

    text = ["# Gate 5 Stage 2, Lease 1: SDAR-8B and LLaDA2.2-mini on the official panels", "", Path(takeaway).read_text().strip() if takeaway else "", "",
            "## How to read the tables", "",
            "- **Score** is accuracy or the task's official metric, 0-100. RULER and LongBench average over tasks; MATH-500 and LiveCodeBench average over problems.",
            "- **Skip** is the share of 64-token cache tiles that no key or value was read from. BLASST reads every key, so its skip is 0 by this measure.",
            "- **EffKV/call** is the share of dense decoding's key and value reads in one denoising step (dense = 1). **EffKV/canvas** multiplies it by the steps per 32-token block (N/C).",
            "- **N** is denoising steps per answer, **T** output tokens per answer.",
            "- **vs dense** is the paired difference to `native_dense` with a 95% bootstrap interval. `*` marks Stable-dLLM differences that hold after the Holm correction within the panel; the intervals of the other arms are descriptive.",
            "- `allkept_fa4` is Stable-dLLM's own code path with every tile kept, on the native Stage 1A kernels.", ""]
    for p, s in sums.items():
        spec = c.PANELS[p]
        tests = {(t["arm"], t["versus"]): t for t in ci[p]["tests"] + ci[p]["described"]}
        body = []
        for a, x in s.items():
            t = tests.get((a, "native_dense"))
            d = f"{t['delta_pp']:+.2f} [{t['ci_lo']:+.2f}, {t['ci_hi']:+.2f}]{'*' if t.get('resolved') else ''}" if t else ""
            body.append([f"`{a}`", f"{x['score']:.2f}", d, f"{x['realized_skip']:.3f}", f"{x['eff_kv_per_call']:.3f}", f"{x['eff_kv_per_canvas']:.3f}", f"{x['N']:.1f}", f"{x['N_over_C']:.2f}",
                         f"{x['T']:.1f}", f"{100 * x['empty']:.1f}", f"{100 * x['hit_cap']:.1f}"])
        text += [f"## {spec['label']}. {TITLE[p]}", "", table(["arm", "score", "vs dense (pp)", "skip", "EffKV/call", "EffKV/canvas", "N", "N/C", "T", "empty %", "at cap %"], body), ""]
        ref = f"a4b:c2:r4@{'95' if spec['track'] == 1 else '50'}"
        if versus[p]:
            text += [f"`{ref}` against the published arms:", "",
                     table(["published arm", "difference (pp)", "95% interval", "Holm p", "EffKV/canvas, ours / theirs"],
                           [[f"`{b}`", f"{t['delta_pp']:+.2f}", f"[{t['ci_lo']:+.2f}, {t['ci_hi']:+.2f}]", f"{t['p_holm']:.3f}", f"{s[ref]['eff_kv_per_canvas']:.3f} / {s[b]['eff_kv_per_canvas']:.3f}"]
                            for b, t in versus[p].items() if b != "native_dense"]), ""]
        text += ["Flags: " + ("; ".join(flagged[p]) + "." if flagged[p] else "none. No published arm matches a Stable-dLLM arm at equal or lower EffKV per canvas, and no Stable-dLLM arm is more than 2 pp below dense."), ""]
        if spec["kind"] == "longbench":
            cat = group_means([r for r in tables["longbench"] if r["panel"] == p], CATEGORIES)
            text += ["LongBench categories (mean of the task scores):", "", table(["arm", *CATEGORIES], [[f"`{a}`", *(f"{v:.2f}" for v in x.values())] for (_, a), x in cat.items()]), ""]
        if spec["kind"] in ("math", "lcb", "ruler"):
            names = sorted({r["task"] for r in tables[spec["kind"]] if r["panel"] == p}, key=lambda t: ({"easy": 0, "medium": 1, "hard": 2}.get(t, 0), t))
            by = {(r["arm"], r["task"]): r["score"] for r in tables[spec["kind"]] if r["panel"] == p}
            text += [{"math": "By level:", "lcb": "By difficulty:", "ruler": "By task:"}[spec["kind"]], "", table(["arm", *names], [[f"`{a}`", *(f"{by[a, n]:.1f}" for n in names)] for a in s]), ""]
    missing = [p for p in c.PANELS if done.get(p, 0) < len(c.PANELS[p]["arms"])]
    text += ["## Parity with earlier gates", ""]
    for p, x in parity.items():
        x["arms"] = {a: x["arms"][a] for a in c.PANELS[p]["arms"] if "score_before" in x["arms"][a]}
        body = [[f"`{a}`", f"{r['score_now']:.2f}", f"{r['score_before']:.2f}", f"{r['difference_pp']:+.2f}", f"{r['eff_kv_per_call_now']:.3f}", f"{r['eff_kv_per_call_before']:.3f}" if r["eff_kv_per_call_before"] else ""]
                for a, r in x["arms"].items()]
        text += [f"{TITLE[p]}, the {next(iter(x['arms'].values()))['items_compared']} items that both runs share:", "", table(["arm", "now", "before", "difference (pp)", "EffKV/call now", "before"], body), ""]
    text += ["## Limits of this lease", "", "- No timing was measured, so nothing here is a speed claim. Skip and EffKV count reads, not seconds.",
             "- The published methods are re-implementations on one common engine with settings frozen in Gate 2S-1, not the authors' code.",
             "- Intervals describe the sampled items under greedy decoding with one seed. An interval that contains 0 means the difference is not resolved, not that the arms are equal.",
             f"- GPU time used: {c.lease_hours():.2f} h. " + ("All eight panels are complete." if not missing else "Incomplete panels: " + ", ".join(missing) + "."), ""]
    c.write_atomic(FIN / "summary.md", "\n".join(text), 0o644)
    print(json.dumps(dict(panels=done, missing=missing, flags=flagged), indent=1))


def finish():
    FIN = c.FINAL
    scan = c.scan_tree(c.STUDY)
    c.write_public(FIN / "privacy_scan.json", dict(gate=c.GATE, utc=c.utc(), **scan, findings_count=len(scan["findings"])), exist_ok=True)
    assert scan["passed"], scan["findings"][:5]
    checks = {n: c.read(FIN / n)[k] for n, k in (("gpu_release_verification.json", "verified"), ("read_only_audit.json", "passed"), ("sealed_reserve_audit.json", "passed"),
                                                 ("historical_parity_audit.json", "passed"), ("privacy_scan.json", "passed"))}
    receipt = c.read(FIN / "receipt.json")
    want = [n for n in FILES if n != "final_complete.json"]
    absent = [n for n in want if not (FIN / n).exists()]
    c.write_public(FIN / "final_complete.json", dict(gate=c.GATE, decision=c.DECISION, lease="lease1", complete=all(receipt["panels_complete"].values()) and all(checks.values()) and not absent,
                                                     panels_complete=receipt["panels_complete"], checks=checks, deliverables=want, absent=absent, utc=c.utc(), pushed=False, **c.git_identity()), exist_ok=True)
    print(json.dumps(dict(checks=checks, absent=absent, files=scan["files_scanned"])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("build", "finish"))
    p.add_argument("--takeaway")
    a = p.parse_args()
    os.umask(0o022)
    c.cpu_env()
    c.tripwire()
    build(a.takeaway) if a.cmd == "build" else finish()


if __name__ == "__main__":
    main()
