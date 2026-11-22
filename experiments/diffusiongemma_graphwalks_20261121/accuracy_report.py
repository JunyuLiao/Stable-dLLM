"""Independently rescore, analyze, and close the 45K accuracy panel."""

import csv
from datetime import datetime, timezone
import fcntl
from pathlib import Path
from statistics import mean
import time

from .accuracy_calibrate import BUDGETS, LIMITS, TOLERANCE
from .campaign import CONTROLS, load, names
from .checkpoints import file_hash, seal_json
from .release import worker_allocation
from .rescore import rescore

BASELINES = ("mass_prefix_r4", "blasst_cti_r4")
VALUES = ("v2_cti_r4", "cgate_v2_cti_r4")
LABELS = dict(zip((*CONTROLS, *BASELINES, *VALUES), (
    "Corrected FULL", "PIECEWISE", "All-kept FA4", "Exact mass", "BLASST-CTI",
    "V2-CTI", "C-gate V2-CTI"), strict=True))


def table(path, rows):
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_coverage(panel, cells, publication):
    rescore_dir = panel.root / "private/independent_scores"
    rescore_dir.mkdir(parents=True)
    expected = {row["id"] for row in panel.rows}
    verified, shards, cell_rows = {}, {}, {}
    for arm, budget in cells:
        cell = names(arm if budget is None else (arm, budget))
        directory = panel.root / "development" / cell
        coverage = load(directory / "coverage.json")
        if set(coverage["rows"]) != expected or (coverage["arm"], coverage["budget"]) != (arm, budget):
            raise ValueError(f"Incomplete paired coverage for {cell}")
        grouped = {}
        for row in coverage["rows"].values():
            grouped.setdefault(Path(row["directory"]), []).append(row)
        for source, prior in grouped.items():
            cfg = load(source / "protocol.json")
            seal = load(source / "stage_complete.json")
            if arm != cfg["arm"] or (budget or 128) != cfg["budget"] or (source == directory and cfg["clean"]):
                raise ValueError("Final cell and generation identity differ")
            from .accuracy import verify_files
            verify_files(source, seal["files"])
            leaf = source / "attempt001"
            score_path = rescore_dir / f"shard{len(shards) + 1:03}.json"
            rescore(source / "protocol.json", leaf, panel.card, score_path)
            independent = load(score_path)
            if independent["grader_sha256"] != panel.receipt["grader_sha256"]:
                raise ValueError("Pinned official grader changed")
            official = {row["id"]: row for row in independent["rows"]}
            for row in prior:
                question = row["question"]
                audit_path = leaf / f"{question}_audit.json"
                if (row["score"] != official[question]
                        or row["audit_sha256"] != file_hash(audit_path)
                        or row["stage_sha256"] != file_hash(source / "stage_complete.json")
                        or row["tokens_sha256"] != file_hash(leaf / "private" / f"{question}.json")):
                    raise ValueError(f"Independent score or source rows differ for {cell}/{question}")
                audit = load(audit_path)
                verified[cell, question] = {**row, "audit": audit}
            shards[str(source)] = {"rescore_sha256": file_hash(score_path), "requests": len(prior)}
        cell_rows[arm, budget] = [verified[cell, row["id"]] for row in panel.rows]
    for row in panel.rows:
        q = row["id"]
        controls = [verified[arm, q] for arm in CONTROLS]
        parity = {(r["trajectory_sha256"], r["score"]["f1"], r["score"]["parsed"]) for r in controls}
        row["control_parity"] = len(parity) == 1

    plan = load(panel.root / "generation_plan.json")
    reuse_count = sum(row["archive"] for row in verified.values())
    if (len(verified), reuse_count) != (plan["scored_matrix"], plan["reused_scored"]):
        raise ValueError("Final coverage disagrees with the generation plan")
    seal_json(publication / "rescore.json", {
        "status": "independent_decoding_and_official_scores_agree", "requests": len(verified),
        "reused_scored": reuse_count, "new_scored": len(verified) - reuse_count,
        "grader_sha256": panel.receipt["grader_sha256"], "shards": shards,
        "coverage_sha256": {names(arm if budget is None else (arm, budget)):
            file_hash(panel.root / "development" / names(arm if budget is None else (arm, budget)) / "coverage.json")
            for arm, budget in cells},
        "control_parity_graphs": sum(row["control_parity"] for row in panel.rows),
        "control_divergent_graphs": sum(not row["control_parity"] for row in panel.rows),
    })
    return cell_rows


def summarize(rows):
    audits = [row["audit"] for row in rows]
    counts = [record["counts"] for record in audits]
    work = {key: sum(c.get(key, 0) for c in counts) for key in (
        "global_eligible", "global_kept", "local_eligible", "local_kept", "discovery_qk_tile_iterations",
        "discovery_qk_pairs", "refresh_layer_calls", "held_layer_calls", "N", "C", "committed_canvases",
        "prefill_global_eligible", "prefill_local_eligible", "commit_global_eligible", "commit_local_eligible")}
    return {"graphs": len(rows), "f1": mean(row["score"]["f1"] for row in rows),
            "parse_failures": sum(not row["score"]["parsed"] for row in rows),
            "output_caps": sum(record["finish_reason"] == "length" for record in audits),
            "total_output_tokens": sum(record["T"] for record in audits),
            "mean_output_tokens": mean(record["T"] for record in audits),
            "mean_N": work["N"] / len(rows), "pooled_N_over_C": work["N"] / work["C"], **work,
            "global_sparsity": 1 - work["global_kept"] / work["global_eligible"],
            "global_skipped": work["global_eligible"] - work["global_kept"]}


def figure(publication, summaries):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    for ax, task in zip(axes, ("macro", "bfs", "parents"), strict=True):
        control = summaries["allkept_paged_fa4", None, task]
        ax.axhline(control["f1"], color="#666666", linestyle="--", label="All-kept FA4")
        for arm, color, symbol in zip((*BASELINES, *VALUES),
                                      ("#393939", "#977019", "#08739a", "#873d80"), ("o", "s", "^", "D"), strict=True):
            points = [summaries[arm, b, task] for b in BUDGETS]
            ax.plot([100 * p["global_sparsity"] for p in points], [p["f1"] for p in points],
                    color=color, marker=symbol, label=LABELS[arm])
        ax.set_title({"macro": "Equal-task mean", "bfs": "BFS", "parents": "Parent-finding"}[task])
        ax.set_xlabel("Achieved GLOBAL sparsity (%)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Official F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
    fig.subplots_adjust(top=0.81, bottom=0.16, wspace=0.17)
    fig.savefig(publication / "f1_curve.png", dpi=200)
    plt.close(fig)


def publish(panel, cells):
    import numpy as np

    publication = panel.root / "publication/attempt001"
    publication.mkdir(parents=True)
    cell_rows = verify_coverage(panel, cells, publication)
    tasks = [row["problem_type"] for row in panel.rows]
    if sorted(tasks) != ["bfs"] * 15 + ["parents"] * 15:
        raise ValueError("Unexpected task balance")
    summaries = {}
    for (arm, budget), rows in cell_rows.items():
        summaries[arm, budget, "macro"] = summarize(rows)
        for task in ("bfs", "parents"):
            summaries[arm, budget, task] = summarize(
                [row for row in rows if row["audit"]["problem_type"] == task])
    control = summaries["allkept_paged_fa4", None, "macro"]
    targets = load(panel.root / "import_calibration.json")["targets"]
    fits = {arm: load(panel.root / "calibration" / arm / "attempt001/final_complete.json")["selected"]
            for arm in LIMITS}
    curve = []
    for (arm, budget, task), point in summaries.items():
        calibration = fits[arm][str(budget)]["sparsity"] if arm in fits else targets.get(str(budget))
        target = targets.get(str(budget))
        curve.append({"arm": arm, "budget": budget, "task": task, **point,
                      "calibration_sparsity": calibration, "calibration_mass_target": target,
                      "calibration_gap_pp": None if target is None else 100 * (calibration - target)})
    table(publication / "curve_points.csv", curve)
    rng = np.random.default_rng(42)
    strata = [np.flatnonzero(np.asarray(tasks) == task) for task in ("bfs", "parents")]
    draws = np.concatenate([rng.choice(indices, (10000, len(indices))) for indices in strata], axis=1)
    f1 = {key: np.asarray([row["score"]["f1"] for row in rows]) for key, rows in cell_rows.items()}

    def paired_interval(delta, adjusted=False):
        co = np.quantile(delta[draws].mean(axis=1), [0.00625, 0.99375] if adjusted else [0.025, 0.975])
        return {"f1_difference": float(delta.mean()), "lower": float(co[0]), "upper": float(co[1])}

    def comparison(value, baseline, budget):
        v = summaries[value, budget, "macro"]
        b = summaries[baseline, budget, "macro"]
        gap = v["global_sparsity"] - b["global_sparsity"]
        return {"achieved_gap_pp": 100 * gap, "matched": abs(gap) <= TOLERANCE}

    paired = []
    for value in VALUES:
        for baseline in BASELINES:
            for budget in BUDGETS:
                paired.append({"value": value, "baseline": baseline, "budget": budget,
                               **comparison(value, baseline, budget),
                               **paired_interval(f1[value, budget] - f1[baseline, budget])})
    table(publication / "paired_f1.csv", paired)

    crossing = {}
    deterioration = []
    for baseline in BASELINES:
        points = {b: summaries[baseline, b, "macro"] for b in BUDGETS}
        candidates = [b for b, point in points.items()
                      if control["f1"] - point["f1"] >= 0.05 or point["mean_N"] >= 1.20 * control["mean_N"]]
        crossed = next(iter(candidates), None)
        bracketed = crossed is not None and crossed != BUDGETS[0]
        mild, stressed = (BUDGETS[BUDGETS.index(crossed) - 1], crossed) if bracketed else (BUDGETS[0], BUDGETS[-1])
        crossing[baseline] = {"first_crossing": crossed, "bracketed": bracketed, "mild": mild, "stressed": stressed,
                              "f1_losses": {b: control["f1"] - point["f1"] for b, point in points.items()},
                              "mean_call_ratio": {b: point["mean_N"] / control["mean_N"] for b, point in points.items()}}
        for value in VALUES:
            delta = (f1[value, stressed] - f1[value, mild]) - (f1[baseline, stressed] - f1[baseline, mild])
            low, high = comparison(value, baseline, mild), comparison(value, baseline, stressed)
            deterioration.append({"value": value, "baseline": baseline, "mild": mild, "stressed": stressed,
                                  "mild_gap_pp": low["achieved_gap_pp"], "stressed_gap_pp": high["achieved_gap_pp"],
                                  "matched_both": low["matched"] and high["matched"],
                                  "stressed_value_f1": summaries[value, stressed, "macro"]["f1"],
                                  "stressed_baseline_f1": summaries[baseline, stressed, "macro"]["f1"],
                                  **paired_interval(delta, adjusted=True)})
    table(publication / "deterioration.csv", deterioration)
    seal_json(publication / "baseline_crossing.json", crossing)
    figure(publication, summaries)
    plan = load(panel.root / "generation_plan.json")
    rescore_receipt = load(publication / "rescore.json")
    with (publication / "summary.md").open("x") as stream:
        print("# DiffusionGemma GraphWalks 45K development sweep\n", file=stream)
        print(f"The pinned official grader independently reproduced {plan['scored_matrix']} scores. "
              f"The run used {plan['new_scored']} new scored generations, {plan['reused_scored']} reused rows "
              f"and {plan['new_count_only']} new count-only generations. "
              "The 62 untouched 45K graphs remain reserved for confirmation.\n", file=stream)
        print(f"Controls agreed on output tokens, native trajectory and official F1 on "
              f"{rescore_receipt['control_parity_graphs']}/30 graphs. "
              "Each row keeps all LOCAL attention dense.\n", file=stream)
        print("| Arm | B | Macro F1 | BFS F1 | Parents F1 | GLOBAL sparsity | Mean calls | Parse failures | Caps |\n"
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|", file=stream)
        for arm, budget in cells:
            m, bfs, parents = [summaries[arm, budget, task] for task in ("macro", "bfs", "parents")]
            print(f"| {LABELS[arm]} | {budget or '—'} | {m['f1']:.3f} | {bfs['f1']:.3f} | {parents['f1']:.3f} "
                  f"| {100*m['global_sparsity']:.2f}% | {m['mean_N']:.1f} | {m['parse_failures']} | {m['output_caps']} |", file=stream)
        print("\nThe macro weights BFS and parent-finding equally. "
              "Task scores and parse failures show where floor or ceiling effects limit the development curve.\n", file=stream)
        for baseline, result in crossing.items():
            tested = f"B={result['mild']} to B={result['stressed']}"
            first = result["first_crossing"]
            detail = f"first crossed at B={first}" if first else "stayed below both thresholds at all four budgets"
            bracket = "bracketed the crossing" if result["bracketed"] else "provides the unbracketed range comparison"
            print(f"- {LABELS[baseline]} {detail}. {tested} {bracket}.", file=stream)
        print("\nThe paired deterioration contrast is positive when value-aware F1 falls less. "
              "Its bootstrap intervals are 98.75% per contrast across four comparisons. "
              "Matching requires absolute achieved GLOBAL sparsity gaps of at most 0.5 percentage points at both endpoints.\n", file=stream)
        for r in deterioration:
            if not r["matched_both"]:
                conclusion = "unmatched"
            elif r["lower"] > 0:
                conclusion = "slower deterioration"
            elif r["upper"] < 0:
                conclusion = "faster deterioration"
            else:
                conclusion = "inconclusive at matched sparsity"
            print(f"- {LABELS[r['value']]} vs {LABELS[r['baseline']]} at B={r['mild']} to {r['stressed']} "
                  f"is {conclusion}. Contrast {r['f1_difference']:+.3f} "
                  f"[{r['lower']:+.3f}, {r['upper']:+.3f}]. "
                  f"Stressed F1 {r['stressed_value_f1']:.3f} vs {r['stressed_baseline_f1']:.3f}. "
                  f"Achieved sparsity gaps {r['mild_gap_pp']:+.2f} and {r['stressed_gap_pp']:+.2f} pp.", file=stream)
        print("\n[Curve and work table](curve_points.csv) · [Curve figure](f1_curve.png) · "
              "[Per-budget paired F1](paired_f1.csv) · [Deterioration](deterioration.csv) · "
              "[Independent rescore](rescore.json) · [Generation plan](../../generation_plan.json)", file=stream)
    seal_json(publication / "verification.json", {
        "status": "verified_accuracy_only", "requests": len(cells) * len(panel.rows),
        "source_commit": panel.commit, "preparation_sha256": panel.identity["preparation_sha256"],
        "protocol_sha256": file_hash(panel.root / "protocol.json"),
        "artifact_hashes": {p.name: file_hash(p) for p in sorted(publication.iterdir())},
    })


def release(panel):
    from scripts.gpu_reservation import apps, environment, run, start_ticks, write

    publication = panel.root / "publication/attempt001/verification.json"
    verification = load(publication)
    from .accuracy import verify_files
    verify_files(publication.parent, verification["artifact_hashes"])
    if file_hash(panel.root / "protocol.json") != verification["protocol_sha256"]:
        raise ValueError("Published protocol checksum changed")
    reservation = panel.reservation
    lease = load(reservation / "lease.json")
    gpu = lease["gpu_uuid"]
    if lease["status"] == "held":
        environment(reservation)
        write(reservation / "release_requested.json", {"utc": datetime.now(timezone.utc).isoformat()})
    elif lease["status"] != "released":
        raise ValueError("Unexpected reservation status at release")
    original_mode = lease["original_compute_mode"].replace("_", "").lower()
    receipt_path = reservation / "released.json"
    expiry = time.monotonic() + 90
    last_reading = None
    while time.monotonic() < expiry:
        if receipt_path.is_file() and load(reservation / "lease.json")["status"] == "released":
            released = load(receipt_path)
            restored_mode = released["restored_compute_mode"].replace("_", "").lower()
            if released["status"] != "released" or restored_mode != original_mode:
                raise ValueError("Holder release receipt disagrees with the lease")
            with Path(lease["advisory_lock"]).open("r+") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(0.2)
                    continue
                reading = run(["nvidia-smi", "-i", gpu,
                               "--query-gpu=compute_mode,memory.used,ecc.errors.uncorrected.volatile.total",
                               "--format=csv,noheader,nounits"]).stdout.strip()
                mode, memory, ecc = [value.strip() for value in reading.split(",")]
                clients = apps(gpu)
                last_reading = {"mode": mode, "memory_MiB": int(memory),
                                "uncorrected_ecc_errors": int(ecc), "active_compute_clients": clients}
                if mode.replace("_", "").lower() == original_mode and not (clients or int(memory) or int(ecc)):
                    break
        time.sleep(1)
    else:
        raise RuntimeError(f"Owned H100 did not reach the restored idle state: {last_reading}")
    for key in ("pid", "mps_server_pid", "keeper_pid"):
        try:
            ticks = start_ticks(lease[key])
            state = Path(f"/proc/{lease[key]}/stat").read_text().split(") ", 1)[1][0]
        except FileNotFoundError:
            continue
        tick_key = "pid_start_ticks" if key == "pid" else key.replace("_pid", "_start_ticks")
        if ticks == lease[tick_key] and state != "Z":
            raise RuntimeError(f"Reservation {key} is still live")
    release_receipt = panel.root / "gpu_release_verification.json"
    result = {"status": "restored_idle", "gpu_uuid": gpu, **last_reading,
              "worker_accounting": worker_allocation(panel.root),
              "release_receipt_sha256": file_hash(receipt_path)}
    if release_receipt.is_file():
        if load(release_receipt) != result:
            raise ValueError("Final readback differs from the recorded verification")
    else:
        seal_json(release_receipt, result)
    seal_json(panel.root / "final_complete.json", {
        "status": "complete_accuracy_only_independently_rescored_released", "source_commit": verification["source_commit"],
        "requests": verification["requests"], "protocol_sha256": verification["protocol_sha256"],
        "publication_sha256": file_hash(publication), "release_sha256": file_hash(release_receipt),
    })
