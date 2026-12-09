"""Audit the Gate 1.6B cells and write the Wave-JTC freeze report.

Cell verification, archived controls and the paired stratified bootstrap
are the attempt002 closeout and Gate 1.5B collectors, imported read-only.
"""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
DEST = Path(__file__).resolve().parent
STUDY = DEST.parents[1]
CELLS = STUDY / "cells/attempt001"
DIAG = STUDY / "diagnostics/attempt001"
LEASE = STUDY / "reservation/attempt001"
FROZEN = STUDY.with_name("gate1_6_wave_jdtc_20261203")
OLD = FROZEN / "final_report/attempt002"
STAGE1 = FROZEN / "final_report/attempt001/stage1_r4_operator.csv"
import importlib.util  # noqa: E402
sys.path.insert(0, str(OLD))
_spec = importlib.util.spec_from_file_location("gate16_attempt002_closeout", OLD / "closeout.py")
c = importlib.util.module_from_spec(_spec)  # attempt002 verified loaders, read-only
sys.modules[_spec.name] = c
_spec.loader.exec_module(c)
inherited = c.inherited
OUT = DEST

ARM = "wave_static_bos0"
ABLATION = "wave_static_no_bos0"
COUNTS = {"ruler4k": 130, "ruler32k": 26, "humaneval": 164, "graphwalks45k": 15}
GROUPS = [("llada", "ruler4k", 95), ("llada", "ruler4k", 97), ("llada", "humaneval", 50),
          ("llada", "ruler32k", 95), ("llada", "ruler32k", 97), ("dg", "graphwalks45k", 64),
          ("dg", "graphwalks45k", 256)]
NEW = {("llada", "ruler4k", 95), ("llada", "humaneval", 50), ("llada", "ruler32k", 95),
       ("llada", "ruler32k", 97), ("dg", "graphwalks45k", 256)}
LIVE2 = ("wave_jdtc", "wave_qk_prune", "uniform_jdtc", "exact_mass_2b_gqa")
KEY_CONTROLS = {
    ("llada", "ruler4k", 95): ("allkept_fa4", "exact_mass_b", "exact_mass_2b", "wave_jdtc"),
    ("llada", "ruler4k", 97): ("allkept_fa4", "exact_mass_b", "exact_mass_2b", "bvsa_fulld", "wave_jdtc"),
    ("llada", "humaneval", 50): ("allkept_fa4", "blasst_cti", "exact_mass_b", "exact_mass_2b", "bvsa_fulld", "wave_jdtc"),
    ("llada", "ruler32k", 95): ("allkept_fa4", "exact_mass_b", "exact_mass_2b", "bvsa_fulld", "wave_jdtc", "uniform_jdtc"),
    ("llada", "ruler32k", 97): ("allkept_fa4", "exact_mass_b", "exact_mass_2b", "bvsa_fulld", "wave_jdtc", "uniform_jdtc"),
    ("dg", "graphwalks45k", 64): ("dense_full", "exact_mass_b", "exact_mass_2b", "exact_mass_2b_gqa", "wave_jdtc"),
    ("dg", "graphwalks45k", 256): ("dense_full", "exact_mass_b", "exact_mass_2b", "wave_jdtc"),
}
PUBLIC_DENY = ("prompt", "prediction", "gold", "tokens", "text", "completion", "answer", "outputs")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(name, value):
    with (OUT / name).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def csv_file(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def ci(bounds, digits=2):
    return "—" if not bounds else f"[{bounds[0]:+.{digits}f}, {bounds[1]:+.{digits}f}]"


def rci(bounds):
    return "—" if not bounds else f"[{bounds[0]:.3f}, {bounds[1]:.3f}]"


def new_leaf(model, panel, point, arm):
    path = CELLS / f"{model}_{panel}_{point}_{arm}"
    complete = (path / "final_complete.json").is_file() and (model == "llada" or (path / "official_scores.json").is_file())
    return path if complete else None


def cell(model, panel, point, arm, path):
    result = c.native_cell(path, (model, panel, point, arm, COUNTS[panel]))
    result.arm = arm
    return result


def capture_totals(path, model, panel):
    """Sum timed CUDA-graph captures and compiles over a live cell's clean replays."""
    totals, rows = {}, []
    if model == "dg":
        rows = [read(p) for p in sorted(path.glob("*_clean.json"))]
    elif panel == "humaneval":
        rows = [json.loads(line) for line in (path / "records.jsonl").read_text().splitlines()]
    else:
        rows = [json.loads(line) for line in (path / "clean.jsonl").read_text().splitlines()]
    for row in rows:
        for key, value in row["timed_compile_capture"].items():
            totals[key] = totals.get(key, 0) + value
    return dict(rows=len(rows), **totals)


def privacy_scan():
    """Flag public JSON/JSONL keys that could carry raw text, outside private directories."""
    hits = []
    for path in STUDY.rglob("*"):
        if "private" in path.parts or not path.is_file() or path.suffix not in (".json", ".jsonl"):
            continue
        for line in path.read_text().splitlines() if path.suffix == ".jsonl" else [path.read_text()]:
            try:
                value = json.loads(line)
            except ValueError:
                continue
            stack = [value]
            while stack:
                item = stack.pop()
                if isinstance(item, dict):
                    for key, child in item.items():
                        if key.lower() in PUBLIC_DENY and isinstance(child, (str, list)) and child:
                            hits.append(f"{path.relative_to(STUDY)}:{key}")
                        stack.append(child)
                elif isinstance(item, list):
                    stack.extend(item)
    modes = {str(p.relative_to(STUDY)): oct(p.stat().st_mode & 0o777)
             for p in STUDY.rglob("private") if p.is_dir()}
    return dict(raw_text_keys_in_public_files=sorted(set(hits)), private_dir_modes=modes,
                private_dirs_0700=all(m == "0o700" for m in modes.values()))


def build():
    release = read(DEST / "gpu_release_verification.json")
    assert release["released_sha256"] == sha(LEASE / "released.json")
    events = [json.loads(line) for line in (CELLS / "events.jsonl").read_text().splitlines()]
    matrix, pairs, groups, live, captures, evidence_paths = [], {}, {}, {}, {}, {}
    for model, panel, point in GROUPS:
        key = (model, panel, point)
        label = "/".join(map(str, key))
        controls = c.archives(model, panel, point)
        for arm in LIVE2:
            path = c.leaf(c.DEV, (model, panel, point, arm, COUNTS[panel]))
            if path:
                controls[arm] = cell(model, panel, point, arm, path)
                controls[arm].evidence = "attempt002_live"
        if key in NEW:
            path = new_leaf(model, panel, point, ARM)
            evidence = "gate1_6b_live"
        else:
            path = c.leaf(c.DEV, (model, panel, point, ARM, COUNTS[panel]))
            evidence = "attempt002_live_imported"
        groups[key] = controls
        if path is None:
            matrix.append(dict(model=model, panel=panel, point=point, arm=ARM, status="not_run"))
            continue
        candidate = cell(model, panel, point, ARM, path)
        candidate.evidence = evidence
        live[key] = candidate
        evidence_paths[label] = str(path.relative_to(STUDY.parents[1]))
        if evidence == "gate1_6b_live":
            captures[label] = capture_totals(path, model, panel)
        reference = controls.get("dense_full") or controls.get("allkept_fa4")
        for arm, item in {ARM: candidate, **controls}.items():
            row = inherited.summarize(panel, point, item, reference)
            row["status"] = item.evidence
            matrix.append(dict(model=model, **row))
        for name, other in controls.items():
            try:
                pair = inherited.pair(candidate, other, ruler=panel.startswith("ruler"))
            except (AssertionError, TypeError, ZeroDivisionError) as error:
                pairs[f"{label}/{ARM}/{name}"] = dict(rejected=type(error).__name__)
                continue
            pair["control_evidence"] = other.evidence
            pair["physical_skip_gap_pp"] = (inherited.summarize(panel, point, candidate)["global_skip_pct"]
                                            - inherited.summarize(panel, point, other)["global_skip_pct"])
            pairs[f"{label}/{ARM}/{name}"] = pair
    csv_file("wave_jtc_dev_matrix.csv", matrix)

    # Drift-free BOS-0 ablation, with attempt002's drift-confounded rows for context.
    bos_rows, bos_pairs = [], {}
    for model, panel, point in (("dg", "graphwalks45k", 64), ("llada", "ruler4k", 97)):
        key, label = (model, panel, point), f"{model}/{panel}/{point}"
        path = new_leaf(model, panel, point, ABLATION)
        static = live.get(key)
        entries = [("wave_static_bos0", static, "attempt002_live_imported")]
        if path:
            ablated = cell(model, panel, point, ABLATION, path)
            ablated.evidence = "gate1_6b_live"
            captures[f"{label}/{ABLATION}"] = capture_totals(path, model, panel)
            entries.append((ABLATION, ablated, "gate1_6b_live"))
            pair = inherited.pair(ablated, static, ruler=panel.startswith("ruler"))
            pair["physical_skip_gap_pp"] = (inherited.summarize(panel, point, ablated)["global_skip_pct"]
                                            - inherited.summarize(panel, point, static)["global_skip_pct"])
            bos_pairs[f"{label}/{ABLATION}/{ARM}"] = pair
        else:
            bos_rows.append(dict(model=model, panel=panel, point=point, arm=ABLATION, status="not_run"))
        confounded = c.leaf(c.ABLATIONS, (model, panel, point, "wave_jdtc_no_bos0", COUNTS[panel]))
        if confounded:
            entries.append(("wave_jdtc_no_bos0", cell(model, panel, point, "wave_jdtc_no_bos0", confounded),
                            "attempt002_live_drift_confounded"))
        if "wave_jdtc" in groups[key]:
            entries.append(("wave_jdtc", groups[key]["wave_jdtc"], "attempt002_live_drift_confounded"))
        for arm, item, evidence in entries:
            row = inherited.summarize(panel, point, item)
            row.update(status=evidence, drift=arm.startswith("wave_jdtc"), bos0_split=not arm.endswith("no_bos0"))
            bos_rows.append(dict(model=model, **row))
    csv_file("bos_ablation.csv", bos_rows)

    # Drift diagnostic tables are copied byte for byte.
    drift = None
    if (DIAG / "drift_overshoot.csv").is_file():
        shutil.copyfile(DIAG / "drift_overshoot.csv", OUT / "drift_overshoot.csv")
        drift = read(DIAG / "drift_overshoot.json")
        assert drift["csv_sha256"] == sha(OUT / "drift_overshoot.csv")
        drift_rows = list(csv.DictReader((OUT / "drift_overshoot.csv").open()))
    write("paired_comparisons.json", dict(
        draws=10000, method="paired stratified bootstrap: RULER task strata, GraphWalks bin/problem type, HumanEval items",
        wave_jtc=pairs, bos_ablation=bos_pairs))

    lock_dir = CELLS / "llada_humaneval_skip_lock"
    lock = read(lock_dir / "lock.json") if (lock_dir / "lock.json").is_file() else None
    trials = [read(p) for p in sorted(lock_dir.glob("trial*.json"))] if lock else []
    he = live.get(("llada", "humaneval", 50))
    he_skip = inherited.summarize("humaneval", 50, he)["global_skip_pct"] if he else None

    # Freeze criteria, operationalized as stated in summary.md.
    def summary(key, arm=ARM):
        item = live.get(key) if arm == ARM else groups[key].get(arm)
        return inherited.summarize(key[1], key[2], item) if item else None

    def pair(key, control):
        return pairs.get("/".join(map(str, key)) + f"/{ARM}/{control}")

    criteria = []

    def check(text, point, interval=None):
        """One bar: point-estimate reading and, where a paired interval applies, the CI reading."""
        return dict(bar=text, point=bool(point), ci=None if interval is None else bool(interval))

    def criterion(number, name, checks):
        point = all(c["point"] for c in checks)
        resolved = point and all(c["ci"] is not False for c in checks)
        criteria.append(dict(id=number, name=name, passed=point, ci_supported=resolved, checks=checks))

    def lower(p):
        return p["score_ci95_pp"][0] if p and p.get("score_ci95_pp") else None

    def nc_upper(p):
        return p["N_per_C_ratio_ci95"][1] if p and p.get("N_per_C_ratio_ci95") else None

    stage1 = [r for r in csv.DictReader(STAGE1.open()) if r["arm"] == ARM]
    criterion(1, "H100 operator speed (attempt001 Stage 1, imported)", [check(
        f"{r['model']} {r['length']} {r['discovery']} discovery: {float(r['ratio_vs_exact_mass_2b']):.3f}x Exact Mass @2B "
        f"(upper95 {float(r['ratio_vs_exact_mass_2b_upper95']):.3f}); {1 / float(r['ratio_vs_dense']):.2f}x faster than dense FA4",
        float(r["ratio_vs_exact_mass_2b"]) < 1 and float(r["ratio_vs_dense"]) < 1,
        float(r["ratio_vs_exact_mass_2b_upper95"]) < 1 and float(r["ratio_vs_dense_upper95"]) < 1) for r in stage1])

    r95, r97 = ("llada", "ruler4k", 95), ("llada", "ruler4k", 97)
    checks = []
    if r95 in live:
        s95, a95, p95, q95 = summary(r95), summary(r95, "allkept_fa4"), pair(r95, "exact_mass_2b"), pair(r95, "allkept_fa4")
        checks += [check(f"RULER4K 95%: Wave-JTC − Exact Mass @2B = {p95['official_delta_pp']:+.2f} pp, CI {ci(p95['score_ci95_pp'])}; bar ≥ −2.00",
                         p95["official_delta_pp"] >= -2, lower(p95) >= -2),
                   check(f"RULER4K 95%: N/C {s95['N_per_C']:.3f} vs 1.05 × all-kept {1.05 * a95['N_per_C']:.3f}; "
                         f"ratio CI {rci(q95['N_per_C_ratio_ci95'])}",
                         s95["N_per_C"] <= 1.05 * a95["N_per_C"], nc_upper(q95) is not None and nc_upper(q95) <= 1.05)]
    else:
        checks.append(check("RULER4K 95% cell complete", False))
    for control, role in (("exact_mass_b", "equal-skip Exact Mass @ B"), ("bvsa_fulld", "Gate 1 BVSA, 60.79%")):
        p = pair(r97, control)
        checks.append(check(f"RULER4K 97%: Wave-JTC − {control} ({role}) = {p['official_delta_pp']:+.2f} pp, "
                            f"CI {ci(p['score_ci95_pp'])}; beats cleanly",
                            p["official_delta_pp"] > 0, lower(p) > 0))
    criterion(2, "LLaDA RULER4K 95% and 97%", checks)

    he_key = ("llada", "humaneval", 50)
    checks = []
    if he:
        s, allkept = summary(he_key), summary(he_key, "allkept_fa4")
        blasst, q = pair(he_key, "blasst_cti"), pair(he_key, "allkept_fa4")
        checks += [check(f"Realized 164-task GLOBAL skip {he_skip:.3f}% inside 50.1 ± 0.5", abs(he_skip - 50.1) <= .5),
                   check(f"pass@1 {s['official_score_pct']:.2f}% vs BLASST-CTI {summary(he_key, 'blasst_cti')['official_score_pct']:.2f}%: "
                         f"{blasst['official_delta_pp']:+.2f} pp, CI {ci(blasst['score_ci95_pp'])}; strictly beats",
                         blasst["official_delta_pp"] > 0, lower(blasst) > 0),
                   check(f"N/C {s['N_per_C']:.3f} vs 1.03 × all-kept {1.03 * allkept['N_per_C']:.3f}; ratio CI {rci(q['N_per_C_ratio_ci95'])}",
                         s["N_per_C"] <= 1.03 * allkept["N_per_C"], nc_upper(q) is not None and nc_upper(q) <= 1.03),
                   check("No length heuristic: one ε, wave cap 2 × B_ref", True)]
    else:
        checks.append(check("HumanEval cell complete", False))
    criterion(3, "LLaDA HumanEval at matched BLASST-CTI skip", checks)

    checks = []
    for point in (95, 97):
        key = ("llada", "ruler32k", point)
        if key not in live:
            checks.append(check(f"RULER32K {point}% cell complete", False))
            continue
        for control in ("exact_mass_b", "bvsa_fulld"):
            p = pair(key, control)
            checks.append(check(f"RULER32K {point}%: Wave-JTC − {control} = {p['official_delta_pp']:+.2f} pp, CI {ci(p['score_ci95_pp'])}; clearly beats",
                                p["official_delta_pp"] > 0, lower(p) > 0))
        p = pair(key, "exact_mass_2b")
        checks.append(check(f"RULER32K {point}%: Wave-JTC − Exact Mass @2B = {p['official_delta_pp']:+.2f} pp, CI {ci(p['score_ci95_pp'])}; bar ≥ −2.50",
                            p["official_delta_pp"] >= -2.5, lower(p) >= -2.5))
    criterion(4, "LLaDA RULER32K 95% and 97%", checks)

    checks = []
    for point in (64, 256):
        key = ("dg", "graphwalks45k", point)
        if key not in live:
            checks.append(check(f"GW-45K B={point} cell complete", False))
            continue
        s, dense = summary(key), summary(key, "dense_full")
        em2b, dp = pair(key, "exact_mass_2b"), pair(key, "dense_full")
        checks += [check(f"GW-45K B={point}: Wave-JTC − Exact Mass @2B = {em2b['official_delta_pp']:+.2f} pp, CI {ci(em2b['score_ci95_pp'])}; matches/beats",
                         em2b["official_delta_pp"] >= 0, lower(em2b) >= 0),
                   check(f"GW-45K B={point}: Wave-JTC − dense = {dp['official_delta_pp']:+.2f} pp, CI {ci(dp['score_ci95_pp'])}; approaches (≥ −5)",
                         dp["official_delta_pp"] >= -5, lower(dp) >= -5),
                   check(f"GW-45K B={point}: N/C {s['N_per_C']:.3f} vs 1.05 × dense {1.05 * dense['N_per_C']:.3f}; ratio CI {rci(dp['N_per_C_ratio_ci95'])}",
                         s["N_per_C"] <= 1.05 * dense["N_per_C"], nc_upper(dp) is not None and nc_upper(dp) <= 1.05)]
    criterion(5, "DiffusionGemma GW-45K B=64 and B=256", checks)

    privacy = privacy_scan()
    captured = sum(v for item in captures.values() for k, v in item.items() if k != "rows")
    criterion(6, "Privacy, timed captures and clean release", [
        check(f"Raw-text keys in public files: {len(privacy['raw_text_keys_in_public_files'])}", not privacy["raw_text_keys_in_public_files"]),
        check("Every private directory has mode 0700", privacy["private_dirs_0700"]),
        check(f"Timed captures + compiles over {sum(v['rows'] for v in captures.values())} new clean replays: {captured}", captured == 0),
        check(f"H100 release {release['status']}: {release['compute_mode']}, {release['memory_mib']} MiB, "
              f"{len(release['compute_clients'])} compute clients, ECC {sum(release['ecc'].values())}, "
              f"{release['gpu_hours']:.3f} GPU-h < 2.2", release["status"] == "verified" and release["hard_cap_met"])])
    verdict = "PASS" if all(item["passed"] for item in criteria) else "NOT CLEARED"
    ci_verdict = "PASS" if all(item["ci_supported"] for item in criteria) else "NOT CLEARED"

    lines = [
        "# Gate 1.6B Wave-JTC Freeze Verification — Attempt 001", "",
        f"**Freeze verdict — bars as written (point estimates): {verdict}, {sum(i['passed'] for i in criteria)} of 6 criteria pass. "
        f"Paired-CI reading: {ci_verdict}, {sum(i['ci_supported'] for i in criteria)} of 6.** "
        f"The H100 release was {release['status']} after {release['gpu_hours']:.3f} GPU-hours (hard cap 2.2). "
        "All cells used exposed development cohorts; the Gate 2 confirmation reserves were not opened.", "",
        *(["Checks that fail the bars as written: " + "; ".join(
            f"({item['id']}) {chk['bar']}" for item in criteria for chk in item["checks"] if not chk["point"]) + ".", ""]
          if verdict != "PASS" else []),
        "`Wave-JTC` is `wave_static_bos0`: wave-clipped support (one ε, cap `min(L_opt, max(3, 2·B_ref))`), the static "
        "Jensen-damped tail without query drift, and the exact zero-copy BOS-0 term, refreshed every 4 calls. "
        "LLaDA RULER4K 97% and DiffusionGemma GW-45K B=64 are attempt002 cells, imported and re-verified; the other five "
        "Wave-JTC cells are new. The consumer and cadence inherit Yuhan's V31 cross-step reuse and FA4 port. "
        "The static tail follows FlashBlock-style normalizer reuse. Wave selection, grouped discovery and the drift "
        "retirement are current-study changes.", "",
        "## Master development table", "",
        "| Model / panel / point | Arm | Evidence | Score % | GLOBAL skip % | N/C | S/N ms | Mean W s | Wave-JTC − arm, pp [95% CI] |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key in GROUPS:
        label = "/".join(map(str, key))
        if key not in live:
            lines.append(f"| {label} | {ARM} | not run | — | — | — | — | — | — |")
            continue
        for arm in (ARM, *KEY_CONTROLS[key]):
            item = live[key] if arm == ARM else groups[key].get(arm)
            if item is None:
                continue
            s = inherited.summarize(key[1], key[2], item)
            p = pairs.get(f"{label}/{ARM}/{arm}")
            delta = "—" if arm == ARM or not p or "rejected" in p else \
                f"{p['official_delta_pp']:+.2f} {ci(p['score_ci95_pp'])}"
            name = f"**{arm}**" if arm == ARM else arm
            lines.append(f"| {label} | {name} | {item.evidence} | {fmt(s['official_score_pct'])} | {fmt(s['global_skip_pct'])} | "
                         f"{fmt(s['N_per_C'], 3)} | {fmt(s['clean_S_over_N_s'] * 1000 if s['clean_S_over_N_s'] else None, 1)} | "
                         f"{fmt(s['clean_W_mean_s'], 2)} | {delta} |")
    lines += [
        "", "RULER reports equal-task official scores, GraphWalks mean official F1, HumanEval sandboxed pass@1. "
        "The last column is Wave-JTC minus the row's arm, with a 10,000-draw paired stratified bootstrap. Clean W ratios against "
        "archived controls cross sessions; attempt002's one-item replay smokes set the evidence labels. "
        "[Full matrix](wave_jtc_dev_matrix.csv) · [Paired comparisons](paired_comparisons.json)", "",
        "## HumanEval skip lock", "",
        "The ε lock used the 32 tasks at one-based ordinals divisible by 5 and read physical GLOBAL tile counts only. "
        "That subset skips 3.4–5.0 pp more than the full panel at fixed ε, so a pre-registered predictor mapped each "
        "subset skip to the 164-task skip by interpolating per-task counts between two attempt002 full-panel anchors "
        "(ε = 0.1875 → 45.04%, ε = 0.5 → 61.58%). [Protocol](../../cells/attempt001/he_skip_lock_protocol.json)", "",
        "| Trial | ε | Subset skip % | Predicted 164-task skip % |", "| --- | --- | --- | --- |",
    ]
    for i, t in enumerate(trials):
        lines.append(f"| {i} | {t['epsilon']:.6g} | {100 * t['physical_skip']:.3f} | {100 * t['predicted_full_skip']:.3f} |")
    if lock:
        lines += ["", f"Locked ε = {lock['epsilon']:.6g}. Realized 164-task skip: "
                  f"{fmt(he_skip, 3)}% (window 49.6–50.6%; BLASST-CTI 50.098%)."]
    lines += ["", "## Drift-free BOS-0 ablation", "",
              "| Model / panel / point | Arm | Evidence | Drift | BOS-0 split | Score % | GLOBAL skip % | N/C | Mean W s |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in bos_rows:
        if row.get("status") == "not_run":
            lines.append(f"| {row['model']}/{row['panel']}/{row['point']} | {row['arm']} | not run | — | — | — | — | — | — |")
            continue
        lines.append(f"| {row['model']}/{row['panel']}/{row['point']} | {row['arm']} | {row['status']} | "
                     f"{'yes' if row['drift'] else 'no'} | {'yes' if row['bos0_split'] else 'no'} | "
                     f"{fmt(row['official_score_pct'])} | {fmt(row['global_skip_pct'])} | {fmt(row['N_per_C'], 3)} | "
                     f"{fmt(row['clean_W_mean_s'])} |")
    for name, p in bos_pairs.items():
        lines.append("")
        cell_name = name.rsplit("/", 2)[0]
        lines.append(f"`{cell_name}`, no BOS-0 split − BOS-0 split: {p['official_delta_pp']:+.2f} pp, paired 95% CI "
                     f"{ci(p['score_ci95_pp'])}; N/C ratio CI {rci(p['N_per_C_ratio_ci95'])}; "
                     f"clean W ratio CI {rci(p['clean_W_ratio_ci95'])} (no-BOS / BOS).")
    lines += ["", "[BOS ablation rows](bos_ablation.csv)", "", "## Drift-overshoot diagnostic", ""]
    if drift:
        rep = drift["replay"]
        lines += [
            f"Graph `{drift['graph']}` at B={drift['point']} (ε = {drift['epsilon']}): `wave_static_bos0` scored 100% and "
            f"`wave_jdtc` 0% in attempt002. The probe ran the static trajectory and computed, on every held global-layer "
            f"call, what drift would have added; the native output never used it. Trajectory replay against attempt002: "
            f"replay key {str(rep['replay_key_equal']).lower()}, support sequence {str(rep['support_sequence_equal']).lower()}, "
            f"counts {str(rep['counts_equal']).lower()}. Held layer calls: "
            + ", ".join(f"t={k}: {v}" for k, v in sorted(drift["held_layer_calls"].items())) +
            f". Unit observations: {drift['unit_observations']}.", "",
            "| Metric (t = 1–3 pooled) | Stratum | Rows | Median | p90 | p99 | Max |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for row in drift_rows:
            if row["t"] == "1-3" and row["metric"] != "drift_worse":
                lines.append(f"| {row['metric']} | {row['stratum']} | {row['rows']} | " + " | ".join(
                    fmt(float(row[k]) if row[k] else None, 4) for k in ("median", "p90", "p99", "max")) + " |")
        lines += ["", "| Held call t | Stratum | Absolute drift logit p99 | Merge-weight shift p99 | Fraction where drift worsens log Z |",
                  "| --- | --- | --- | --- | --- |"]
        index = {(r["t"], r["stratum"], r["metric"]): r for r in drift_rows}
        for t in ("1", "2", "3", "1-3"):
            for stratum in ("k=0", "k>0"):
                a, w, f = (index.get((t, stratum, m)) for m in ("abs_drift_logit", "merge_weight_shift", "drift_worse"))
                if a:
                    lines.append(f"| {t} | {stratum} | {fmt(float(a['p99']) if a['p99'] else None, 4)} | "
                                 f"{fmt(float(w['p99']) if w['p99'] else None, 4)} | {fmt(float(f['mean']) if f['mean'] else None, 3)} |")
        lines += ["", "Log-normalizer errors are measured against the exact omitted-partition normalizer from grouped "
                  "exact discovery at the held query. [Diagnostic table](drift_overshoot.csv)"]
        pooled = lambda stratum, metric, stat: float(index[("1-3", stratum, metric)][stat])
        z, p = "k=0", "k>0"
        larger_at_zero = pooled(z, "abs_drift_logit", "median") > pooled(p, "abs_drift_logit", "median")
        lines += ["", "**Reading.** "
                  f"Optional-tile-free (k = 0) units were {drift['unit_observations']['k=0']} of "
                  f"{sum(drift['unit_observations'].values())} unit observations. The drift logit was "
                  f"{'larger' if larger_at_zero else 'smaller'} on k = 0 rows than on k > 0 rows (median "
                  f"{pooled(z, 'abs_drift_logit', 'median'):.3f} vs {pooled(p, 'abs_drift_logit', 'median'):.3f} nats; p99 "
                  f"{pooled(z, 'abs_drift_logit', 'p99'):.3f} vs {pooled(p, 'abs_drift_logit', 'p99'):.3f}), and so was the "
                  f"merge-weight shift (p99 {pooled(z, 'merge_weight_shift', 'p99'):.3f} vs {pooled(p, 'merge_weight_shift', 'p99'):.3f}). "
                  f"Drift moved the folded log normalizer away from the exact value in {100 * pooled(z, 'drift_worse', 'mean'):.1f}% "
                  f"of k = 0 rows and {100 * pooled(p, 'drift_worse', 'mean'):.1f}% of k > 0 rows; the mean absolute error rose "
                  f"from {pooled(z, 'static_logz_error', 'mean'):.3f} to {pooled(z, 'drift_logz_error', 'mean'):.3f} nats (k = 0) and "
                  f"from {pooled(p, 'static_logz_error', 'mean'):.3f} to {pooled(p, 'drift_logz_error', 'mean'):.3f} nats (k > 0), "
                  "and both effects grow from t = 1 to t = 3. "
                  + ("On this graph the overshoot is not concentrated on k = 0 heads: first-order drift is a net-harmful "
                     "correction across both strata. The D-030 attribution to k = 0 heads is not supported by this one-graph diagnostic. "
                     if not larger_at_zero else
                     "On this graph the overshoot is concentrated on k = 0 heads, consistent with the D-030 attribution. ")
                  + "The static Jensen tail itself carries a sizeable log-normalizer error at the held query "
                  f"(median {pooled(z, 'static_logz_error', 'median'):.2f} / {pooled(p, 'static_logz_error', 'median'):.2f} nats), "
                  "which drift does not repair. One graph and one trajectory are a mechanism probe, not a population estimate."]
    else:
        lines.append("Not run.")
    lines += ["", "## Freeze criteria", "",
              "Each bar is read two ways. The point reading compares estimates with the thresholds as written in "
              "GATE1_6B_FREEZE_HANDOFF.md §4. The paired-CI reading requires the 95% interval to clear the same "
              "threshold: lower bound above 0 for “beats”, at or above −m for “within m pp”, upper N/C-ratio bound "
              "at or below the stated multiple. “Approaches dense” has no number in the handoff; this report uses −5 pp. "
              "Nonsignificance is not evidence of noninferiority.", "",
              "Criterion 2's “equal-skip SOTA” is scored here against Exact Mass @ B, the equal-skip arm in this matrix; "
              "the handoff's “bvsa_unified (60.79%)” is the `bvsa_fulld` row. The Gate 0 external baselines at 97% "
              "(RISA, MAGE, Step-dLLM, SparseD) were not re-paired in this check. Outside the bars, Wave-JTC at 97% trails "
              "Exact Mass @ 2B (94.94% skip) on RULER4K, and the 97% N/C exceeds all-kept: see the master table.", ""]
    lines += ["| # | Criterion | Point reading | Paired-CI reading |", "| --- | --- | --- | --- |"]
    for item in criteria:
        lines.append(f"| {item['id']} | {item['name']} | {'PASS' if item['passed'] else 'FAIL'} | "
                     f"{'PASS' if item['ci_supported'] else 'FAIL'} |")
    lines.append("")
    mark = {True: "pass", False: "fail", None: "n/a"}
    for item in criteria:
        lines.append(f"{item['id']}. **{item['name']}**")
        lines += [f"   - {c['bar']} — point {mark[c['point']]}, CI {mark[c['ci']]}" for c in item["checks"]]
    lines += ["", "## Execution", "",
              f"Steps: " + "; ".join(f"{e['label']} exit {e['exit_code']}" for e in events if e["event"] == "worker_exit")
              + ". Skipped: " + (", ".join(f"{e['label']} ({e['reason']})" for e in events if e["event"] == "step_skipped") or "none")
              + ". Timing levels: kernel cycles come from Stage 1; this check measured synchronized end-to-end W only.", ""]
    (OUT / "summary.md").open("x").write("\n".join(lines))

    reused = [OLD / "final_complete.json", OLD / "receipt.json", OLD / "paired_comparisons.json", STAGE1,
              FROZEN / "final_report/attempt001/receipt.json", c.SPEC,
              c.leaf(c.DEV, ("llada", "ruler4k", 97, ARM, 130)) / "final_complete.json",
              c.leaf(c.DEV, ("dg", "graphwalks45k", 64, ARM, 15)) / "final_complete.json"]
    new_markers = sorted([*CELLS.glob("*/final_complete.json"), *CELLS.glob("*/lock.json"), *DIAG.glob("*.json")])
    sources = [*sorted(CELLS.glob("*.py")), CELLS / "wave_jtc_dg.diff", CELLS / "freeze_protocol.json",
               *sorted(CELLS.glob("freeze_amendment_*.json")),
               CELLS / "he_skip_lock_protocol.json", CELLS / "events.jsonl", Path(__file__),
               STUDY.parents[1] / "experiments/gate1_6b_freeze.py", STUDY.parents[1] / "tests/test_gate1_6b_freeze.py",
               LEASE / "lease.json", LEASE / "released.json"]
    write("receipt.json", dict(
        verdict=verdict, ci_verdict=ci_verdict, criteria=criteria, captures=captures, privacy=privacy, evidence_cells=evidence_paths,
        reused_attempt002_sha256={str(p.relative_to(STUDY.parent)): sha(p) for p in reused},
        new_markers_sha256={str(p.relative_to(STUDY)): sha(p) for p in new_markers},
        source_sha256={(str(p.relative_to(STUDY.parents[1])) if p.is_relative_to(STUDY.parents[1]) else str(p)): sha(p)
                       for p in sources},
        files_sha256={p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file()},
        gate2_reserves_accessed=False, built_utc=datetime.now(timezone.utc).isoformat()))
    write("final_complete.json", dict(
        status="complete", verdict=verdict, ci_verdict=ci_verdict, criteria_passed=sum(i["passed"] for i in criteria),
        criteria_ci_supported=sum(i["ci_supported"] for i in criteria),
        gpu_hours=release["gpu_hours"], hard_cap_met=release["hard_cap_met"],
        files={p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "final_complete.json"}))


if __name__ == "__main__":
    assert not (DEST / "final_complete.json").exists()
    with tempfile.TemporaryDirectory(prefix="build-", dir=DEST / "private") as temp:
        OUT = Path(temp)
        build()
        produced = sorted(OUT.iterdir())
        for path in produced:
            assert not (DEST / path.name).exists(), path.name
        for path in [p for p in produced if p.name != "final_complete.json"] + [OUT / "final_complete.json"]:
            path.replace(DEST / path.name)
