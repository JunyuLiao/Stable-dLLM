"""Gate 5 Stage 2, Lease 3B (D-120): the complete LiveCodeBench panel, the 37 arms of both leases, the index of Stage 2, and the audits. CPU only.

    build     everything in ``final_report/lease3b_attempt001/`` except the release, privacy and completion files (``--takeaway FILE``: the hand-written opening)
    finish    privacy scan, sealed-data audit and completion marker, after the GPU release was verified

The 33 arms of Lease 3 are recomputed from its public per-item files and must reproduce its published table and intervals exactly; otherwise ``build`` stops.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_lease3b_common as c  # noqa: E402  (binds Lease 3's module first)
from experiments import gate5_stage2_lease3_report as r3  # noqa: E402
from experiments import gate5_stage2_lease3_score as sc  # noqa: E402
from experiments.gate5_stage2_report import read_only_audit, table  # noqa: E402

c.bind()
FILES = ("summary.md", "dg_lcb_v6_complete_table.csv", "dg_lcb_v6_by_difficulty.csv", "lease3_plus_3b_headline_table.csv", "paired_bootstrap_ci.json", "lease3b_cross_host_parity.json",
         "stage2_master_index.json", "receipt.json", "privacy_scan.json", "read_only_audit.json", "sealed_reserve_audit.json", "gpu_release_verification.json", "final_complete.json")
TIMING_FILES = ("live_vs_composed_1755mhz.csv", "pareto_e2e_sdar_llada_1755mhz.csv", "pareto_e2e_dg_1755mhz.csv", "dg_full_crossover_1755mhz.csv", "official_kernels_1755mhz.csv")
BUNDLES = (("lease1", "D-112", "126", "lease1_attempt001", "lease1_headline_table.csv"), ("lease2", "D-114 / D-118", "mpk", "lease2_attempt001", "lease2_headline_table.csv"),
           ("lease3", "D-117", "126", "lease3_attempt001", "lease3_headline_table.csv"))
STAGE2_CELLS = 148                                          # 92 + 19 + 33 + 4; the planning documents say 155, which is not the sum of their own numbers per lease


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------------------ against Lease 3
def reproduces_lease3(rows):
    """The 33 arms recomputed here against Lease 3's published table, cell by cell."""
    old = read_csv(c.LEASE3_FINAL / "lease3_headline_table.csv")
    mine = {(r["panel"], r["arm"]): {k: str(v) for k, v in r.items()} for r in rows}
    number = lambda x: float(x) if x.replace(".", "", 1).replace("-", "", 1).isdigit() else x
    wrong = [(o["panel"], o["arm"], k) for o in old for k, v in o.items() if number(mine[o["panel"], o["arm"]][k]) != number(v)]
    return dict(rows=len(old), identical_rows=len(old) - len({w[:2] for w in wrong}), differing_cells=wrong)


def same_intervals(tests):
    """Lease 3's tests on this panel must come out the same; only the Holm correction changes, because the family grew."""
    old = {(t["arm"], t["versus"]): t for t in c.read(c.LEASE3_FINAL / "paired_bootstrap_ci.json")["panels"][c.PANEL]["tests"]}
    now = {(t["arm"], t["versus"]): t for t in tests}
    same = lambda a, b: all(abs(a[k] - b[k]) < 1e-9 for k in ("delta_pp", "ci_lo", "ci_hi", "p_two_sided"))
    return dict(tests_in_lease3=len(old), tests_now=len(now), identical=sum(k in now and same(now[k], t) for k, t in old.items()),
                note=f"Lease 3 corrected for {len(old)} tests on this panel. The family now has {len(now)}, so its corrected p-values are replaced by the ones here.")


# ------------------------------------------------------------------------------------------------ tables
def pareto(sums):
    """Arms that no other arm beats: at least the same score for no more reads per canvas, and better in one of the two. Reads, not time."""
    key = {a: (s["score"], s["eff_kv_per_canvas"]) for a, s in sums.items()}
    return {a: not any(y != key[a] and y[0] >= key[a][0] and y[1] <= key[a][1] for y in key.values()) for a in key}


def changed(arms):
    """Problems that an arm solves and dense decoding does not, and the other way round."""
    dense = [r["score"] for r in arms["native_dense"]]
    out = {}
    for a, rows in arms.items():
        s = [r["score"] for r in rows]
        out[a] = dict(solved=sum(x > 50 for x in s), gained=sum(x > y for x, y in zip(s, dense)), lost=sum(x < y for x, y in zip(s, dense)))
    return out


def reads_everything(receipt):
    """True if every layer call of the arm read all keys and values, so that it computed dense attention."""
    r = receipt["reads"]
    return r["k_rows"] == r["v_rows"] == r["rows"] and r["dense_layer_calls"] == receipt["accounting_audit"]["denoise_layer_calls"]


def complete_table(head, sums, ci, flips):
    against = {(t["arm"], t["versus"]): t for t in ci["tests"] + ci["described"]}
    front, rows = pareto(sums), []
    for r in head:
        t = against.get((r["arm"], "native_dense"), {})
        rows.append(dict(r, solved=flips[r["arm"]]["solved"], gained_vs_dense=flips[r["arm"]]["gained"], lost_vs_dense=flips[r["arm"]]["lost"], ci95_lo_pp=round(t["ci_lo"], 3) if t else "", ci95_hi_pp=round(t["ci_hi"], 3) if t else "", p_holm_14=round(t["p_holm"], 4) if "p_holm" in t else "",
                         on_front_score_vs_reads=front[r["arm"]], host=c.host_of(c.PANEL, r["arm"])))
    return rows


def master_index(headline_rows):
    """The verified report folders of Stage 2, what each contains, and the number of (panel, arm) cells counted from their tables."""
    bundles, cells = [], []
    for lease, decision, host, folder, name in BUNDLES:
        root, rows = c.STAGE2 / "final_report" / folder, read_csv(c.STAGE2 / "final_report" / folder / name)
        done, receipt = c.read(root / "final_complete.json"), c.read(root / "receipt.json")
        cells += [(r["panel"], r["arm"]) for r in rows]
        bundles.append(dict(lease=lease, decision=decision, host=host, folder=c.k.rel(root), headline_table=name, cells=len(rows), panels=_panels(rows), gpu_hours=receipt["gpu_hours"], generated_at_commit=receipt["git_commit"],
                            complete=done.get("complete", done.get("status") == "complete"), files=sorted(p.name for p in root.iterdir())))
    mine = [r for r in headline_rows if r["panel"] == c.PANEL and r["arm"] in c.ARMS]
    cells += [(r["panel"], r["arm"]) for r in mine]
    bundles[-1]["note"] = "not complete on its own: the four LiveCodeBench arms it lacks are in lease3b"
    bundles.append(dict(lease="lease3b", decision=c.DECISION, host=c.HOSTNAME, folder=c.k.rel(c.FINAL), headline_table="lease3_plus_3b_headline_table.csv", cells=len(mine), panels=_panels(mine), gpu_hours=round(c.lease_hours(), 4),
                        generated_at_commit=c.git("rev-parse", "HEAD").strip(), complete=True, files=sorted(FILES), note="its headline table lists all 37 arms of Leases 3 and 3B; the four new ones have host = mpk"))
    assert len(set(cells)) == len(cells) == STAGE2_CELLS, f"{len(cells)} cells, {len(set(cells))} different ones"
    timing = [dict(file=f"{c.k.rel(c.LEASE3_FINAL)}/{f}", rows=len(read_csv(c.LEASE3_FINAL / f))) for f in TIMING_FILES]
    return dict(gate=c.GATE, decision=c.DECISION, utc=c.utc(), complete=True, accuracy_cells=len(cells), accuracy_cells_rule="one cell is one arm on one whole panel, counted from the headline tables",
                planning_number_note="The planning documents speak of 151 of 155 cells. Their own numbers per lease (92, 19, 33 of 37) add up to 144 of 148; the tables confirm 148. No cell is missing.",
                bundles=bundles, timing=dict(clock_mhz=1755, host="126", measured_in="lease3", files=timing), use="start here for figures and tables; every number of Stage 2 comes from one of these folders")


def _panels(rows):
    out = {}
    for r in rows:
        out.setdefault(r["panel"], []).append(r["arm"])
    return out


# ------------------------------------------------------------------------------------------------ report
def arm_receipts():
    return {a: c.read(c.public_path(c.PANEL, a).with_suffix(".receipt.json")) for a in c.ARMS}


def build(takeaway):
    data, FIN = c.complete_panels(), c.FINAL
    FIN.mkdir(parents=True, exist_ok=True)
    put = lambda name, value: c.write_public(FIN / name, c.scrub_paths(value), exist_ok=True)
    head = [dict(r, host=c.host_of(r["panel"], r["arm"])) for r in r3.headline(data)]
    again = reproduces_lease3(head)
    assert again["identical_rows"] == again["rows"] == 33, f"Lease 3's table is not reproduced: {again['differing_cells'][:5]}"
    panel = {c.PANEL: data[c.PANEL]}
    ci = r3.intervals(panel)[c.PANEL]
    old = same_intervals(ci["tests"])
    assert len(ci["tests"]) == 14 and old["identical"] == old["tests_in_lease3"] == 6, old
    sums = {a: sc.summary("lcb", rows) for a, rows in data[c.PANEL].items()}
    flips = changed(data[c.PANEL])
    flagged, full, difficulty, audits = r3.flags(sums), complete_table(r3.headline(panel), sums, ci, flips), r3.per_group(panel, "lcb"), arm_receipts()
    assert all(x["accounting_audit"]["passed"] for x in audits.values())
    parity = c.read(c.PARITY)
    assert parity["passed"] is True, "the check between the hosts did not pass"
    c.write_csv(FIN / "dg_lcb_v6_complete_table.csv", full)
    c.write_csv(FIN / "dg_lcb_v6_by_difficulty.csv", [dict(r, host=c.host_of(c.PANEL, r["arm"])) for r in difficulty])
    c.write_csv(FIN / "lease3_plus_3b_headline_table.csv", head)
    put("paired_bootstrap_ci.json", dict(gate=c.GATE, utc=c.utc(), draws=c.BOOT_DRAWS, seed=c.BOOT_SEED, unit="percentage points of pass@1, Stable-dLLM arm minus comparator", strata="difficulty",
                                         family="Holm over the 14 tests of the panel", against_lease3=old, panels={c.PANEL: ci}))
    put("lease3b_cross_host_parity.json", parity)
    index = master_index(head)
    put("stage2_master_index.json", index)
    frozen = read_only_audit()
    frozen["read_only_diff_count"] = len(frozen["tracked_changed"]) + len(frozen["frozen_code_or_results_changed"])
    put("read_only_audit.json", frozen)
    put("sealed_reserve_audit.json", c.sealed_audit())
    lease, hours = c.read(c.LEASE / "lease.json"), c.lease_hours()
    total = lambda k: sum(x["accounting_audit"][k] for x in audits.values())
    release = c.read(FIN / "gpu_release_verification.json") if (FIN / "gpu_release_verification.json").exists() else {}
    put("receipt.json", dict(gate=c.GATE, decision=c.DECISION, lease="lease3b", utc=c.utc(), **c.git_identity(), git_branch=c.git("branch", "--show-current").strip(), base_commit=c.BASE_COMMIT, hostname=c.HOSTNAME,
                             gpu_uuid=c.GPU_UUID, host=c.host_identity(), gpu_hours=round(hours, 4), lease3b_gpu_hours=round(hours, 4), lease3_plus_3b_gpu_hours=round(c.LEASE3_GPU_HOURS + hours, 4),
                             limits_hours=dict(target=c.TARGET_HOURS, soft=c.SOFT_CUTOFF_HOURS, hard=c.HARD_CAP_HOURS), released=release.get("verified", False), runtime_mode="EXCLUSIVE_PROCESS + private MPS", mps_binding=lease["enforcement"],
                             clock_resets=dict(locked_by_this_lease=False, final_rgc_returncode=release.get("final_rgc_returncode")), panels_complete={p: True for p in data}, arms_run_here=list(c.ARMS), items_run_here=4 * 175,
                             captures_inside=total("captures_inside"), nonfinite_layer_calls=total("nonfinite_layer_calls"), read_only_diff_count=frozen["read_only_diff_count"], cross_host_parity={k: parity[k] for k in ("passed", "dense_identical", "dense_items", "sparse_identical", "sparse_items")},
                             runs=c.read_jsonl(c.RECEIPTS / "runner.jsonl"), protocol_sha256=c.sha(c.PROTOCOL), notes=list(NOTES), subsampling="none", speed_claims="none", pushed=False))
    c.write_atomic(FIN / "summary.md", summary(sums, ci, full, difficulty, flagged, parity, index, audits, old, flips, takeaway), 0o644)
    print(json.dumps(dict(arms={p: len(a) for p, a in data.items()}, cells=index["accuracy_cells"], resolved=[(t["arm"], t["versus"]) for t in ci["tests"] if t["resolved"]], flags=flagged, gpu_hours=round(hours, 4)), indent=1))


NOTES = (
    "Stage 2 has 148 accuracy cells, not 155. The planning documents quote 151 of 155, but their own numbers per lease add up to 144 of 148, and the headline tables confirm that. No cell is missing.",
    "The official LiveCodeBench grader was not on this host. It was cloned from the public repository at the commit that host 126 used (28fef95e) and passed the same 9 known cases before the run.",
    "The longest of the ten dense answers in the check between the hosts has 14,741 tokens (the work order says 9,994, which is another of the ten).",
    "The first reservation (`reservation/lease3b`) failed within a second, before it touched the GPU: `gpu_reservation.py` ignores a `--gpu` option that stands after the folder name, so it asked for host 126's GPU, which does not exist here. The option now stands first; the second reservation is `reservation/lease3b_attempt002`, and the clock counts both.",
    "vLLM planned with 88% of the GPU memory instead of Lease 3's 90%. The cache has 6 GiB in both, and the check between the hosts ran with this setting.",
)


def summary(sums, ci, full, difficulty, flagged, parity, index, audits, old, flips, takeaway):
    code = lambda a: f"`{a}`"
    tests = {(t["arm"], t["versus"]): t for t in ci["tests"] + ci["described"]}
    span = lambda t: f"{t['delta_pp']:+.2f} [{t['ci_lo']:+.2f}, {t['ci_hi']:+.2f}]"
    front = {r["arm"]: r["on_front_score_vs_reads"] for r in full}
    by = {(r["arm"], r["difficulty"]): r["score"] for r in difficulty}
    levels = ("easy", "medium", "hard")
    count = {d: next(r["items"] for r in difficulty if r["difficulty"] == d) for d in levels}
    text = ["# Gate 5 Stage 2, Lease 3B: DiffusionGemma on LiveCodeBench v6, all nine arms, and the close of Stage 2", "", Path(takeaway).read_text().strip() if takeaway else "", "",
            "## LiveCodeBench v6 increment, 175 problems, nine arms", "",
            table(["arm", "solved %", "vs dense (pp)", "skip", "EffKV/call", "EffKV/canvas", "N", "N/C", "T", "empty %", "at cap %", "host", "front"], [
                [code(a), f"{s['score']:.2f}", span(tests[a, "native_dense"]) if a != "native_dense" else "", f"{s['realized_skip']:.3f}", f"{s['eff_kv_per_call']:.3f}", f"{s['eff_kv_per_canvas']:.3f}", f"{s['N']:.1f}", f"{s['N_over_C']:.2f}",
                 f"{s['T']:.1f}", f"{100 * s['empty']:.1f}", f"{100 * s['hit_cap']:.1f}", c.host_of(c.PANEL, a), "yes" if front[a] else ""] for a, s in sums.items()]), "",
            "- **vs dense**: paired difference with a 95% bootstrap interval (10,000 draws, problems resampled within difficulties). An interval that contains 0 means the difference is not resolved, not that the arms are equal.",
            "- **skip**: share of 64-token cache tiles of the five GLOBAL layers from which neither a key nor a value was read. BLASST reads every key, so its skip is low by this measure.",
            "- **EffKV/call**: share of dense decoding's key and value reads in one denoising step. **EffKV/canvas** multiplies it by the steps per 256-token canvas (N/C). N: steps per problem. T: output tokens.",
            "- **front**: no other arm solves at least as many problems for no more reads per canvas. These are counted reads, not time.", "",
            "Flags: " + ("; ".join(flagged) + "." if flagged else "none. No published arm matches a Stable-dLLM arm at equal or lower EffKV per canvas, and no Stable-dLLM arm is more than 2 pp below dense."), "",
            "### By difficulty", "", table(["arm", *(f"{d} ({count[d]})" for d in levels)], [[code(a), *(f"{by[a, d]:.1f}" for d in levels)] for a in sums]), "",
            "### The 14 comparisons", "", table(["Stable-dLLM arm", "against", "difference (pp) [95% interval]", "p", "p, Holm (14)", "resolved"], [
                [code(t["arm"]), code(t["versus"]), span(t), f"{t['p_two_sided']:.4f}", f"{t['p_holm']:.4f}", "yes" if t["resolved"] else "no"] for t in ci["tests"]]), "",
            old["note"] + f" Differences, intervals and uncorrected p-values of those {old['identical']} tests are identical to Lease 3's.", "",
            *noise(flips, audits), "## Same answers on both hosts", "",
            f"Before the first arm, this host repeated 12 requests of host 126 and had to match them exactly: {parity['dense_identical']} of {parity['dense_items']} dense answers (SHA-256 of the output tokens, N, T; up to {parity['native_dense']['longest_output_tokens']:,} tokens) "
            f"and {parity['sparse_identical']} of {parity['sparse_items']} SparseD requests (N, C, T, score, eligible and kept tiles, EffKV) are identical. This is a test on a sample. It allows the two halves of the table to be read together; it does not prove that every request would agree.", "",
            table(["arm", "problem", "N", "T", "identical"], [[code("native_dense"), x["idx"], x["mpk"]["N"], x["mpk"]["T"], "yes" if x["identical"] else "no"] for x in parity["native_dense"]["items"]] +
                  [[code(c.PARITY_SPARSE_ARM), x["idx"], x["mpk"]["N"], x["mpk"]["T"], "yes" if x["identical"] else "no"] for x in parity["sparse_d"]["items"]]), "",
            "## Checks of the four new arms", "", table(["arm", "problems", "captures inside", "non-finite layer calls", "layer calls = 5 N", "eligible tiles", "graded"], [
                [code(a), x["accounting_audit"]["items"], x["accounting_audit"]["captures_inside"], x["accounting_audit"]["nonfinite_layer_calls"], f"{x['accounting_audit']['denoise_layer_calls']:,}", f"{x['accounting_audit']['eligible_tiles']:,}",
                 ", ".join(f"{k} {v}" for k, v in x["grading"].items())] for a, x in audits.items()]), "",
            "## Stage 2 is complete", "", table(["part", "host", "panels", "cells", "GPU-h", "folder"], [
                [b["lease"], b["host"], ", ".join(b["panels"]), b["cells"], f"{b['gpu_hours']:.2f}", f"`{Path(b['folder']).name}`"] for b in index["bundles"]]), "",
            f"Together {index['accuracy_cells']} cells (one arm on one whole panel) and the timing files at 1755 MHz in Lease 3's folder; `stage2_master_index.json` lists all of them.", "",
            "## Limits and notes", "", *(f"- {x}" for x in NOTES),
            "- The published methods are re-implementations on one common engine with settings frozen before this stage, not the authors' code.",
            "- One seed and 175 problems: differences of less than about 6 points cannot be resolved here.",
            "- No speed was measured on this panel. The wall times in the per-item files are logs of an instrumented run.",
            f"- GPU time: {c.lease_hours():.2f} h here, {c.LEASE3_GPU_HOURS + c.lease_hours():.2f} h with Lease 3.", ""]
    return "\n".join(text)


def noise(flips, audits):
    """What rounding alone does on this panel: FlashBlock, if it never reused a cached result."""
    flash = "sota:flashblock@tau2"
    out = ["## How much of this is chance", "", "Problems solved, and problems whose outcome differs from dense decoding:", "",
           table(["arm", "solved", "gained", "lost", "changed"], [[f"`{a}`", x["solved"], x["gained"], x["lost"], x["gained"] + x["lost"]] for a, x in flips.items() if a != "native_dense"]), ""]
    if reads_everything(audits[flash]):
        n = flips[flash]["gained"] + flips[flash]["lost"]
        out += [f"FlashBlock is a useful yardstick. It reuses a cached result only when fewer than 2 canvas tokens changed, which never happened here: all {audits[flash]['accounting_audit']['denoise_layer_calls']:,} layer calls read every key and value. "
                f"It therefore computes the same attention as dense decoding, with other rounding, and still changes the outcome of {n} of 175 problems. If each of {n} changes went either way by chance, the net result would typically move by about {n ** .5:.0f} problems, or {100 * n ** .5 / 175:.1f} points. "
                "A difference of that size between two arms is no evidence for one method over the other.", ""]
    return out


def finish():
    FIN = c.FINAL
    c.write_public(FIN / "sealed_reserve_audit.json", c.scrub_paths(c.sealed_audit()), exist_ok=True)      # once more, with the records of the release and the report
    scan = {p.name: c.c3.scan_tree(p) for p in (c.STUDY, FIN, *c.reservations())}
    found = [f for s in scan.values() for f in s["findings"]]
    c.write_public(FIN / "privacy_scan.json", dict(gate=c.GATE, utc=c.utc(), passed=not found and all(s["passed"] for s in scan.values()), files_scanned=sum(s["files_scanned"] for s in scan.values()), findings=found, findings_count=len(found)), exist_ok=True)
    assert not found, found[:5]
    checks = {n: c.read(FIN / n)[k] is True for n, k in (("gpu_release_verification.json", "verified"), ("read_only_audit.json", "passed"), ("sealed_reserve_audit.json", "passed"), ("lease3b_cross_host_parity.json", "passed"),
                                                         ("privacy_scan.json", "passed"), ("stage2_master_index.json", "complete"))}
    receipt, want = c.read(FIN / "receipt.json"), [n for n in FILES if n != "final_complete.json"]
    absent = [n for n in want if not (FIN / n).exists()]
    panels = {p: all(c.public_path(p, a).exists() for a in c.c3.arms_of(p)) for p in c.PANELS}
    timing = c.read(c.LEASE3_FINAL / "final_complete.json")["timing_complete"]
    complete = all(checks.values()) and all(panels.values()) and timing and not absent and receipt["released"] is True and receipt["read_only_diff_count"] == 0
    missing = {p: [a for a in c.c3.arms_of(p) if not c.public_path(p, a).exists()] for p, ok in panels.items() if not ok}
    c.write_public(FIN / "final_complete.json", dict(gate=c.GATE, decision=c.DECISION, lease="lease3b", status="complete" if complete else "incomplete", complete=complete, hostname=c.HOSTNAME, panels_complete=panels, timing_complete=timing,
                                                     timing_source="lease3_attempt001", missing_arms=missing, checks=checks, deliverables=want, absent=absent, utc=c.utc(), utc_completed=c.utc(), pushed=False, **c.git_identity(),
                                                     git_branch=c.git("branch", "--show-current").strip()), exist_ok=True)
    print(json.dumps(dict(checks=checks, absent=absent, complete=complete)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("build", "finish"))
    p.add_argument("--takeaway")
    a = p.parse_args()
    os.umask(0o022)
    c.cpu_env()
    c.tripwire(f"report_{a.cmd}")
    build(a.takeaway) if a.cmd == "build" else finish()
    c.save_tripwire()


if __name__ == "__main__":
    main()
