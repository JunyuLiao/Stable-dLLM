"""Audit sealed native cells and write the Gate 1.6 Attempt 002 closeout."""
import csv
import json
from collections import defaultdict
from functools import lru_cache
import math
import runpy
from pathlib import Path
from statistics import mean
import sys
import tempfile

import numpy as np

FINAL = Path(__file__).resolve().parent
ROOT = FINAL.parents[1]
DEV = ROOT / "stage3_exposed_dev/attempt002"
ABLATIONS = ROOT / "stage4_ablations_profile/attempt002"
REF = ROOT.with_name("gate1_5b_jdtc_val_20261203") / "step2_exposed_dev/attempt001"
sys.path.extend((str(REF), str(DEV)))
from campaign import CAL, CELLS, LEASE, SPEC, cell_path, read, sha, write
import collect as inherited

ARCHIVES = inherited.ARCHIVE


def leaf(parent, cell):
    path = cell_path(*cell[:4], parent=parent)
    paths = [path, *sorted(path.parent.glob(path.name + "_retry*"))]
    return next((p for p in paths if (p / "final_complete.json").is_file() and
                 (cell[0] == "llada" or (p / "official_scores.json").is_file())), None)


@lru_cache(maxsize=2)
def ruler_reference(panel):
    from scripts.ruler.global70.cohort import METRICS, RULER, cohort, scorer_identity

    scorer = scorer_identity()
    metrics = runpy.run_path(str(RULER / METRICS))["TASKS"]
    if panel == "ruler4k":
        source = cohort("final")
    else:
        path = ARCHIVES / "private/ruler32k_rendered.json"
        fingerprint = read(ARCHIVES / "ruler32k_capacity_receipt.json")["rendered_sha256"]
        assert sha(path) == fingerprint
        source = read(path)
    return {r["id"]: r for r in source}, metrics, scorer


def verify_ruler_score(path, panel, count):
    from scripts.v31_official import ruler_postprocess, ruler_sample_score

    source, metrics, scorer = ruler_reference(panel)
    assert read(path / "binding.json")["scorer"] == scorer
    score = read(path / "score.json")
    audit = inherited.items(list(inherited.lines(path / "audit.jsonl")))
    clean = inherited.items(list(inherited.lines(path / "clean.jsonl")))
    raw = inherited.items(list(inherited.lines(path / "private/predictions.jsonl")))
    assert audit.keys() == clean.keys() == raw.keys() == source.keys()
    assert len(audit) == count == score["requests"]
    groups = defaultdict(list)
    from scripts.ruler.llada4k import digest
    for qid, saved in audit.items():
        item = source[qid]
        pred = raw[qid]
        assert saved["output_sha256"] == pred["output_sha256"] == clean[qid]["output_sha256"]
        assert digest(json.dumps(pred["tokens"]).encode()) == pred["output_sha256"]
        assert saved["task"] == item["task"] and saved["T"] == len(pred["tokens"])
        metric = metrics[item["task_base"]]["metric_fn"]
        text = ruler_postprocess(pred["prediction"])
        assert math.isclose(saved["score"], ruler_sample_score(metric, text, item["outputs"]))
        groups[item["task"]].append((metric, text, item["outputs"]))
    results = {}
    for task, values in groups.items():
        functions, texts, answers = zip(*values)
        results[task] = functions[0](texts, answers)
    assert results == score["scores"]
    assert math.isclose(mean(results.values()), score["equal_task_score"])


def native_cell(path, cell):
    model, panel, _, arm, count = cell
    inherited.marker(path, count)
    if model == "dg":
        from experiments.gate1_diffusiongemma_cell import verify_generation

        protocol = path.with_suffix(".json")
        config = read(protocol)
        assert config["frozen_wave_spec_sha256"] == sha(SPEC)
        _, audit, _ = verify_generation(config, protocol, path)
        score = read(path / "official_scores.json")
        assert inherited.items(score["rows"]).keys() == audit.keys()
        if panel == "graphwalks45k":
            assert score["grader_sha256"] == config["official_grader_sha256"]
        return inherited.dg_cell(path, arm, count)
    assert read(path / "binding.json")["spec_sha256"] == sha(SPEC)
    if panel.startswith("ruler"):
        verify_ruler_score(path, panel, count)
        return inherited.ruler_live(path, arm, count)
    from experiments.gate0_llada_suite_runner import digest

    records = list(inherited.lines(path / "records.jsonl"))
    raw = inherited.items(list(inherited.lines(path / "private/predictions.jsonl")))
    assert {r["id"] for r in records} == raw.keys()
    for row in records:
        tokens = raw[row["id"]]["tokens"]
        assert digest(tokens) == row["output_sha256"] and len(tokens) == row["T"]
    rows = inherited.he_rows(records)
    assert len(rows) == count
    return inherited.Cell(arm, rows, path / "final_complete.json", mean(r["score"] for r in rows.values()), "live")


def archives(model, panel, point):
    if panel == "ruler4k":
        controls = inherited.ruler4k_controls(point)
        p = REF / panel / f"s{point}" / "jdtc_exact"
        controls["uniform_jdtc"] = inherited.ruler_live(p, "uniform_jdtc", 130)
    elif panel == "ruler32k":
        controls = inherited.ruler32k_controls(point)
    elif model == "llada":
        controls = inherited.he_controls()
        if point != 50:
            controls = {name: c for name, c in controls.items() if name in ("native_dense", "allkept_fa4", "blasst_cti")}
            for name in ("exact_mass_b", "exact_mass_2b"):
                path = inherited.STUDY1A / f"cells/humaneval/s{point}/{name}/{name}_{point}"
                if (path / "final_complete.json").is_file():
                    marker, proof = inherited.marker(path, 164)
                    records = path / "records.jsonl"
                    assert sha(records) == proof["records_sha256"]
                    rows = inherited.he_rows(list(inherited.lines(records)))
                    assert len(rows) == 164
                    controls[name] = inherited.Cell(name, rows, marker, mean(r["score"] for r in rows.values()), "archived")
    else:
        suite = "graphwalks45k_exposed" if panel == "graphwalks45k" else panel
        tag = f"b{point}" if panel == "graphwalks45k" else f"s{point}"
        count = 15 if panel == "graphwalks45k" else 164
        controls = {}
        for arm in (*inherited.DG_ARMS,):
            path = ARCHIVES / "diffusiongemma" / f"dg_{suite}_{tag}_{arm}"
            if not path.is_dir() and arm in ("dense_full", "allkept_fa4"):
                base = "b64" if panel == "graphwalks45k" else "s50"
                path = ARCHIVES / "diffusiongemma" / f"dg_{suite}_{base}_{arm}"
            if path.is_dir() and (path / "official_scores.json").exists():
                controls[arm] = inherited.dg_cell(path, arm, count, archived=True)
        if panel == "graphwalks45k" and point == 64:
            controls["uniform_jdtc"] = inherited.dg_cell(REF / panel / "jdtc_exact", "uniform_jdtc", count)
    for arm, ctrl in controls.items():
        _, checked, *_ = qualifying_smoke(model, panel, point, arm, ctrl.marker)
        ctrl.evidence = "archived_smoke_verified" if checked else "archived_reference"
    return controls


def qualifying_smoke(model, panel, point, arm, marker):
    points = {point}
    if model == "dg" and arm in ("dense_full", "allkept_fa4"):
        points.add(64 if panel == "graphwalks45k" else 50)
    for candidate_point in sorted(points):
        base = cell_path(model, panel, candidate_point, arm, parent=DEV / "smoke")
        for smoke in [base, *sorted(base.parent.glob(base.name + "_retry*"))]:
            fresh = smoke / "reuse_smoke.json"
            if fresh.is_file():
                proof = read(fresh)
                if proof["output_and_counts_exact"] and proof["archive_marker_sha256"] == sha(marker):
                    generation = smoke / "final_complete.json"
                    if model == "llada" and panel == "humaneval":
                        generation = smoke / f"{arm}_{candidate_point}" / "smoke_complete.json"
                    if sha(generation) == proof["live_marker_sha256"]:
                        return fresh, True
    if model == "dg" and panel == "graphwalks45k" and 64 in points:
        path = REF / panel / "smoke" / arm / "reuse_smoke.json"
    elif model == "llada":
        path = REF / panel / f"s{point}" / "smoke" / arm / "reuse_smoke.json"
    else:
        return None, False
    if not path.is_file():
        return None, False
    r = read(path)
    expected = r.get("gate1_marker_sha256", r.get("archive_marker_sha256"))
    match = bool(r.get("output_and_counts_exact") or
                 (r.get("replay_equal") and r.get("support_equal") and r.get("counts_equal")))
    return path, match and expected == sha(marker)


def factorial(matrix, ruler):
    names = ("wave_jdtc", "wave_qk_prune", "uniform_jdtc", "exact_mass_b")
    if any(name not in matrix for name in names):
        return None
    models = [matrix[name] for name in names]
    if any(x.rows.keys() != models[0].rows.keys() for x in models):
        return None
    strata = defaultdict(list)
    for qid in sorted(models[0].rows):
        rows = [m.rows[qid] for m in models]
        if len({(r["seed"], r["strata"]) for r in rows}) != 1:
            return None
        digests = {r["digest"] for r in rows if r["digest"] is not None}
        if len(digests) > 1:
            return None
        strata[rows[0]["strata"]].append([r["score"] for r in rows])
    rng = np.random.default_rng(42)
    draws = np.zeros((10000, 4))
    for group in strata.values():
        values = np.array(group)
        resample = values[rng.integers(len(values), size=(10000, len(values)))].mean(1)
        if ruler:
            draws += resample.round(2) / len(strata)
        else:
            draws += resample * len(group) / len(models[0].rows)
    a, b, c, d = draws.T
    observed = [m.score for m in models]
    effects = dict(tail_at_wave=(a-b, observed[0]-observed[1]),
                   tail_at_uniform=(c-d, observed[2]-observed[3]),
                   wave_with_tail=(a-c, observed[0]-observed[2]),
                   wave_without_tail=(b-d, observed[1]-observed[3]),
                   interaction=((a-b)-(c-d), (observed[0]-observed[1])-(observed[2]-observed[3])))
    return {name: dict(score_delta_pp=delta, ci95_pp=np.quantile(draws, [.025, .975]).tolist())
            for name, (draws, delta) in effects.items()}


def csv_file(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (FINAL / name).open("x", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def fmt(value, precision=3):
    return f"{value:.{precision}f}" if value is not None else "—"


def interval(bounds):
    return f"[{bounds[0]:.3f}, {bounds[1]:.3f}]" if bounds is not None else "—"


def calibration_tables(cal):
    lines = ["| Calibration panel | Point | Requests | ε | Physical GLOBAL skip % |",
             "| --- | --- | --- | --- | --- |"]
    panels = (("llada_ruler4k", "LLaDA RULER4K", 12), ("llada_humaneval", "LLaDA HumanEval", 16),
              ("dg_graphwalks45k", "DiffusionGemma GW-45K", 3), ("llada_ruler32k", "LLaDA RULER32K", 4))
    for key, panel, count in panels:
        for point, fit in sorted(cal.get("spec", {}).get(key, {}).items(), key=lambda p: int(p[0])):
            label = f"B={point} eq." if key == "dg_graphwalks45k" else f"{point}%"
            lines.append(f"| {panel} | {label} | {count} | {fit['epsilon']} | {100*fit['achieved_skip']:.3f} |")
    lines += ["", "| Zero-shot recipient, ε = 0.500 | Target skip | Requests | Achieved skip % | Score % |",
              "| --- | --- | --- | --- | --- |"]
    he = cal["human_eval_transfer"]
    if "requests" in he:
        lines.append(f"| LLaDA HumanEval | {100*he['target_skip']:g}% | {he['requests']} | "
                     f"{100*he['physical_skip']:.3f} | {100*he['pass_at_1']:.2f} |")
    for point, transfer in cal["ruler32k_transfer"].items():
        if isinstance(transfer, dict):
            lines.append(f"| LLaDA RULER32K | {point}% | {transfer['requests']} | "
                         f"{100*transfer['physical_skip']:.3f} | {transfer['mean_item_score']:.2f} |")
    return lines


def build():
    assert (FINAL / "gpu_release_verification.json").is_file()
    release = read(FINAL / "gpu_release_verification.json")
    assert release["released_sha256"] == sha(LEASE / "released.json")
    old = ROOT / "final_report/attempt001"
    cal = dict(reused_ruler4k=read(old / "stage2_calibration.json")["ruler4k"], stage2_complete=SPEC.exists())
    for key, rel in (
        ("humaneval", "humaneval/calibration.json"), ("human_eval_transfer", "humaneval/transfer.json"),
        ("graphwalks45k", "graphwalks45k/calibration.json"),
        ("graphwalks45k_refinement", "graphwalks45k_refinement/calibration.json"), ("ruler32k_transfer", "transfer_ruler32k/transfer.json"),
    ):
        p = CAL / rel
        cal[key] = read(p) if p.exists() else dict(status="incomplete")
    if SPEC.exists():
        cal["spec"] = read(SPEC)
        cal["spec_sha256"] = sha(SPEC)
    write(FINAL / "stage2_calibration.json", cal)
    grouped, matrix, pairs, interactions, rejected, controls_meta = defaultdict(dict), [], {}, {}, {}, {}
    completed = 0
    for spec in CELLS:
        model, panel, point, arm, requests = spec
        path = leaf(DEV, spec)
        if path is None:
            partial = cell_path(*spec[:4])
            matrix.append(dict(model=model, panel=panel, point=point, arm=arm,
                               status="partial" if partial.exists() else "not_run", expected_requests=requests))
            continue
        grouped[model, panel, point][arm] = native_cell(path, spec)
        completed += 1
    for (model, panel, point), live in grouped.items():
        key = f"{model}/{panel}/{point}"
        control = archives(model, panel, point)
        reference = control.get("dense_full") or control.get("native_dense") or control.get("allkept_fa4")
        for arm, candidate in {**control, **live}.items():
            baseline = reference if reference and candidate.rows.keys() == reference.rows.keys() else None
            matrix.append(dict(model=model, **inherited.summarize(panel, point, candidate, baseline)))
            if arm in control:
                smoke, match = qualifying_smoke(model, panel, point, arm, candidate.marker)
                controls_meta[f"{key}/{arm}"] = dict(evidence=candidate.evidence,
                    completion_sha256=sha(candidate.marker), smoke_sha256=sha(smoke) if match else None)
        for arm, candidate in live.items():
            for name, other in {**control, **live}.items():
                if arm == name:
                    continue
                arrow = f"{key}/{arm}/{name}"
                try:
                    pair = inherited.pair(candidate, other, ruler=panel.startswith("ruler"))
                    pair["control_evidence"] = other.evidence
                    pair["physical_skip_gap_pp"] = (inherited.summarize(panel, point, candidate)["global_skip_pct"] -
                                                    inherited.summarize(panel, point, other)["global_skip_pct"])
                    pairs[arrow] = pair
                except (AssertionError, TypeError, ZeroDivisionError) as error:
                    rejected[arrow] = type(error).__name__
        interaction = factorial({**control, **live}, panel.startswith("ruler"))
        if interaction:
            interactions[key] = interaction
    csv_file("stage3_dev_matrix.csv", matrix)
    reports = []
    ablation_pairs = {}
    groups = [
        (ABLATIONS, ("llada", "ruler4k", 97, "wave_jdtc_no_bos0", 130), "no_bos0"),
        (ABLATIONS, ("dg", "graphwalks45k", 64, "wave_jdtc_no_bos0", 15), "no_bos0"),
        *[(parent, ("llada", "ruler4k", 97, "wave_jdtc", 130), cap) for parent, cap in
          ((ABLATIONS / "cap_1_5b", "1.5B"), (DEV, "2B"), (ABLATIONS / "cap_4b", "4B"),
           (ABLATIONS / "cap_unbounded", "unbounded"))],
    ]
    latency_path = ABLATIONS / "real_mask_r4/latency.json"
    latency = read(latency_path)["caps"] if latency_path.exists() else {}
    for parent, spec, arm in groups:
        path = leaf(parent, spec)
        entry = dict(ablation=arm, model=spec[0], panel=spec[1], point=spec[2], status="not_run")
        if path:
            cell = native_cell(path, spec)
            entry.update(inherited.summarize(spec[1], spec[2], cell))
            full = grouped[spec[:3]].get("wave_jdtc")
            if full and parent != DEV:
                ablation_pairs[f"{'/'.join(map(str, spec[:3]))}/{arm}"] = inherited.pair(
                    cell, full, ruler=spec[1].startswith("ruler"))
        if arm in latency:
            entry.update({k: v for k, v in latency[arm].items() if k not in ("optional_counts", "samples_us")})
        reports.append(entry)
    for binding in ("legacy", "gqa"):
        p = ABLATIONS / f"profile_{binding}/profile.json"
        entry = dict(ablation=f"profile_{binding}", model="dg", panel="graphwalks45k", point=64, status="not_run")
        if p.exists():
            proof = read(p)
            entry.update(status="complete", **{k: v for k, v in proof.items() if k != "milliseconds"}, **proof["milliseconds"])
        reports.append(entry)
    eager_path = ABLATIONS / "profile_gqa_eager/profile_qualification.json"
    eager = read(eager_path) if eager_path.exists() else None
    if eager:
        assert eager["profile_sha256"] == sha(eager_path.with_name("profile.json"))
        eager_status = "same_trajectory_eager_diagnostic" if eager["replay_exact"] and eager["scopes_covered"] else "eager_unqualified"
        reports.append(dict(ablation="profile_gqa_eager", model="dg", panel="graphwalks45k", point=64,
                            status=eager_status, wall_ms=eager["wall_ms"], **eager["milliseconds"]))
    csv_file("stage4_ablations.csv", reports)
    write(FINAL / "paired_comparisons.json", dict(draws=10000, comparisons=pairs, factorial=interactions,
          ablations_vs_wave_jdtc=ablation_pairs, unqualified_pairs=rejected, archive_bindings=controls_meta))

    pytest = read(old / "pytest_receipt.json")
    cpu_log = FINAL / "private/pytest_cpu.log"
    write(FINAL / "pytest_receipt.json", dict(
        attempt001_cuda=pytest["private_h100"], attempt001_receipt_sha256=sha(old / "pytest_receipt.json"),
        attempt002_cpu=dict(summary=cpu_log.read_text().splitlines()[-1], log_sha256=sha(cpu_log))))
    all_native = completed == len(CELLS)
    cap_skew_qualified = all(latency.get(cap, {}).get("cap_hit") for cap in ("2B", "4B"))
    all_ablation = cap_skew_qualified and all(r["status"] != "not_run" for r in reports)
    release_qualified = release["hard_cap_met"] and release["status"] == "verified"
    status = "complete" if SPEC.exists() and all_native and all_ablation and release_qualified else "closed_partial"
    primary = {
        ("llada", "ruler4k", 95): ("allkept_fa4", "exact_mass_2b"),
        ("llada", "ruler4k", 97): ("allkept_fa4", "exact_mass_2b"),
        ("llada", "humaneval", 50): ("allkept_fa4", "blasst_cti", "exact_mass_2b"),
        ("llada", "humaneval", 70): ("allkept_fa4", "exact_mass_2b"),
        ("dg", "graphwalks45k", 64): ("dense_full", "exact_mass_2b_gqa"),
        ("dg", "graphwalks45k", 256): ("dense_full", "exact_mass_2b"),
        **{("llada", "ruler32k", point): ("allkept_fa4", "exact_mass_2b")
           for point in (90, 95, 97)},
        **{("dg", "humaneval", point): ("dense_full", "exact_mass_2b")
           for point in (50, 70)},
    }
    gated = []
    unresolved = {}
    for (model, panel, point), controls in primary.items():
        for arm in controls:
            key = f"{model}/{panel}/{point}/wave_jdtc/{arm}"
            pair = pairs.get(key)
            if pair is None:
                unresolved[key] = ["paired evidence unavailable"]
                continue
            failures = []
            if pair["control_evidence"] == "archived_reference":
                failures.append("current binding smoke unverified")
            if not pair["paired_input_sha256"]:
                failures.append("paired input fingerprints missing")
            if not pair["score_ci95_pp"] or pair["score_ci95_pp"][0] < 0:
                failures.append("score interval does not establish preservation with zero margin")
            if not pair["clean_W_ratio_ci95"] or pair["clean_W_ratio_ci95"][1] >= 1:
                failures.append("clean wall interval does not establish a gain")
            if not pair["N_per_C_ratio_ci95"] or pair["N_per_C_ratio_ci95"][1] > 1:
                failures.append("N/C interval allows regression")
            if failures:
                unresolved[key] = failures
            else:
                gated.append(key)
    decision = "go" if status == "complete" and not unresolved else "no_go"
    write(FINAL / "gate2_decision.json", dict(decision=decision, qualified_comparisons=gated,
          unresolved_comparisons=unresolved, zero_score_margin=True, native_panel_complete=all_native))
    lines = [
        "# Gate 1.6 Wave-JDTC Attempt 002",
        "",
        f"**Gate 2 recommendation — {'Go' if decision == 'go' else 'No-Go'}.** {completed} of {len(CELLS)} scheduled native cells completed. "
        f"H100 release was {release['status']} after {release['elapsed_seconds'] / 3600:.3f} reservation hours. "
        f"The 12-hour cap was {'met' if release['hard_cap_met'] else 'exceeded'}. All runs used exposed cohorts.",
        "",
        "Stage 1 and the two RULER4K scalar fits carry over from Attempt 001. Its operator replays met the "
        "three numerical speed gates. The stage retains its post-receipt worker abort and synthetic-mask limits. "
        "[Stage 1 operator table](../../final_report/attempt001/stage1_r4_operator.csv)",
        "",
        "## Calibration and transfer",
        "",
        "HumanEval used tasks at one-based ordinals 10 through 160 in steps of ten. Bisection used physical "
        "GLOBAL skip alone. The score belongs to the separate zero-calibration transfer replay. All 16 tasks "
        "also appear in the 164-task development panel. LLaDA HumanEval coefficients were transferred to "
        "DiffusionGemma HumanEval. [Scalar fits](stage2_calibration.json)",
        "",
        *calibration_tables(cal),
        "",
        "## Native development",
        "",
        "| Model | Panel | Point | Arm | Evidence | Score % | GLOBAL skip % | N/C | Mean W s |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in matrix:
        if "official_score_pct" not in m:
            continue
        lines.append(f"| {m['model']} | {m['panel']} | {m['point']} | {m['arm']} | {m['status']} | "
                     + " | ".join(fmt(m.get(k)) for k in ("official_score_pct", "global_skip_pct", "N_per_C", "clean_W_mean_s"))
                     + " |")
    lines += [
        "",
        "RULER uses equal-task official scores. GraphWalks reports mean official F1. HumanEval reports "
        "sandboxed pass@1. The paired intervals use 10,000 draws within RULER tasks or GraphWalks strata. "
        "Archive evidence labels identify the available one-item replay receipts. "
        "[Full matrix](stage3_dev_matrix.csv) · [Paired comparisons](paired_comparisons.json)",
        "",
        "## Wave selection and tail compensation",
        "",
        "| Model / panel / point | Wave effect with JDTC | Wave effect with pruning | Tail effect with Wave | Tail effect with uniform support | Interaction |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    def effect(row):
        lo, hi = row["ci95_pp"]
        return f"{row['score_delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] pp"
    for key, interaction in sorted(interactions.items()):
        lines.append("| " + " | ".join([key, *[effect(interaction[name]) for name in
                     ("wave_with_tail", "wave_without_tail", "tail_at_wave", "tail_at_uniform", "interaction")]]) + " |")
    lines += [
        "",
        "Native support and denoising trajectories can differ across arms. The paired records retain "
        "the achieved GLOBAL skip gap and intervals for calls, canvases, calls per canvas, output tokens, "
        "generation time and synchronized wall time.",
        "",
        "## Gate 2 comparisons",
        "",
        "| Model / panel / point | Control | Evidence | Score Δ pp | Score 95% CI pp | GLOBAL skip Δ pp | Clean W ratio 95% CI | N/C ratio 95% CI |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group, controls in primary.items():
        label = "/".join(map(str, group))
        for arm in controls:
            pair = pairs.get(f"{label}/wave_jdtc/{arm}")
            if pair:
                lines.append(f"| {label} | {arm} | {pair['control_evidence']} | {fmt(pair['official_delta_pp'])} | "
                             f"{interval(pair['score_ci95_pp'])} | {fmt(pair['physical_skip_gap_pp'])} | "
                             f"{interval(pair['clean_W_ratio_ci95'])} | {interval(pair['N_per_C_ratio_ci95'])} |")
    lines += [
        "",
        f"{len(gated)} required paired comparisons met the joint score, clean W, and native N/C criteria. "
        "The decision uses a zero score margin since the protocol supplies no noninferiority margin. "
        "[Gate 2 decision evidence](gate2_decision.json)",
        "",
        "## Mechanistic evidence",
        "",
        f"The cap timing {'uses a captured exposed LLaDA state' if latency else 'remains pending'}. "
        "The timing receipt records actual cap hits and held-query repeats. The DiffusionGemma audit "
        "residual includes FFN/MoE, sampler, and other uninstrumented operations. "
        "[Ablations and profiling](stage4_ablations.csv)",
        "",
        "| Ablation | Model / panel | Evidence | Score % | GLOBAL skip % | N/C | Mean W s | 128K r=4 μs | Peak optional tiles | Cap hit |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in reports:
        if row["ablation"].startswith("profile_"):
            continue
        cap_hit = str(row["cap_hit"]).lower() if "cap_hit" in row else "—"
        values = [fmt(row.get(k)) for k in ("official_score_pct", "global_skip_pct", "N_per_C", "clean_W_mean_s", "r4_median_us")]
        lines.append(f"| {row['ablation']} | {row['model']}/{row['panel']} | {row['status']} | "
                     + " | ".join([*values, str(row.get("optional_max", "—")), cap_hit]) + " |")
    lines += ["", "| DiffusionGemma GW-45K audit component | Legacy discovery ms | GQA discovery ms |",
              "| --- | --- | --- |"]
    profiles = [read(ABLATIONS / f"profile_{binding}/profile.json") if (ABLATIONS / f"profile_{binding}/profile.json").exists()
                else {} for binding in ("legacy", "gqa")]
    timings = [dict(p.get("milliseconds", {}), wall=p.get("wall_ms")) for p in profiles]
    for component in dict.fromkeys(k for p in timings for k in p):
        lines.append(f"| {component.replace('_', ' ')} | {fmt(timings[0].get(component))} | {fmt(timings[1].get(component))} |")
    if eager:
        lines += ["", f"An eager GQA diagnostic recorded explicit MLP, MoE, router and sampler CUDA spans. "
                  f"The native trajectory parity flag was `{str(eager['replay_exact']).lower()}` and the "
                  f"scope coverage flag was `{str(eager['scopes_covered']).lower()}`. Those durations describe "
                  "eager execution and appear in the ablation CSV.", "",
                  "| Eager GQA scope | Duration ms |", "| --- | --- |"]
        for scope in ("ffn_mlp", "ffn_router", "ffn_moe", "sampler", "other_denoising_residual"):
            lines.append(f"| {scope.replace('_', ' ')} | {fmt(eager['milliseconds'].get(scope))} |")
    lines += [
        "",
        "The consumer and cadence inherit Yuhan’s V31 cross-step reuse and FA4 port. "
        "The static ablation follows FlashBlock-style normalizer reuse. Wave selection and grouped discovery are current-study changes.",
        "",
    ]
    (FINAL / "summary.md").open("x").write("\n".join(lines))
    pins = [*([Path(p) for p in read(SPEC)["worker_sources"]] if SPEC.exists() else []),
            CAL / "wave_llada.py", CAL / "calibrate_graphwalks.py", Path(__file__), DEV / "campaign.py",
            DEV / "wave_dg.py", DEV / "controller.py", DEV / "ruler_control_smoke.py", DEV / "archive_smoke.py",
            DEV / "controller_with_archive_smokes.py", ABLATIONS / "no_bos.py", ABLATIONS / "real_masks.py",
            ABLATIONS / "matched_profile.py", Path("scripts/gpu_reservation.py"),
            Path("Global_Supervisor/GATE1_6_OVERNIGHT_HANDOFF.md"), LEASE / "watchdog.py"]
    evidence = [LEASE / "service_deadlines.txt", LEASE / "released.json", old / "receipt.json",
                ROOT / "stage1_kernels_r4/attempt001/benchmark_receipt.json",
                ROOT / "stage1_kernels_r4/attempt001/gqa_binding.json"]
    write(FINAL / "receipt.json", dict(status=status, source_sha256={str(p): sha(p) for p in pins},
          stage1_sha256=read(old / "final_complete.json")["files"],
          evidence_sha256={str(p): sha(p) for p in evidence},
          current_sha256={p.name: sha(p) for p in FINAL.iterdir() if p.is_file()},
          spec_sha256=sha(SPEC) if SPEC.exists() else None,
          native_cells_complete=completed, native_cells_expected=len(CELLS), unseen_gate2_access=False))
    write(FINAL / "final_complete.json", dict(status=status, campaign_complete=status == "complete",
          native_cells_complete=completed, stage4_complete=all_ablation, gate2_recommendation=decision,
          real_mask_skew_qualified=cap_skew_qualified, hard_cap_met=release["hard_cap_met"],
          files={p.name: sha(p) for p in FINAL.iterdir() if p.is_file()}))


if __name__ == "__main__":
    import fcntl
    import shutil

    destination = FINAL
    with (destination / "private" / "closeout.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (destination / "final_complete.json").exists():
            with tempfile.TemporaryDirectory(prefix="report-", dir=destination / "private") as temp:
                FINAL = Path(temp)
                (FINAL / "private").symlink_to(destination / "private", target_is_directory=True)
                for name in ("gpu_release_verification.json", "closeout.py"):
                    shutil.copyfile(destination / name, FINAL / name)
                build()
                publication = [p for p in FINAL.iterdir() if p.is_file() and p.name not in
                               ("gpu_release_verification.json", "closeout.py", "final_complete.json")]
                for source in publication + [FINAL / "final_complete.json"]:
                    target = destination / source.name
                    if target.exists():
                        assert sha(target) == sha(source), target
                    else:
                        source.replace(target)
