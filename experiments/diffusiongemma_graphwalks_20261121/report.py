"""Publish verified paired GraphWalks aggregates and the sparsity curve."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

from .analysis import STRATA
from .prepare import digest, json_bytes, save
from .runner import assert_clean, replay_key

DISPLAY = {
    "dense_full_fix51994": "Corrected FULL",
    "dense_piecewise": "PIECEWISE",
    "allkept_paged_fa4": "All-kept FA4",
    "mass_prefix_r4": "Exact mass",
    "blasst_cti_r4": "BLASST-CTI",
    "v2_cti_r4": "V2-CTI",
    "cgate_v2_cti_r4": "C-gate V2-CTI",
}


def load(path):
    return json.loads(path.read_text())


def summarize(arm, budget, rows):
    import numpy as np

    def total(key):
        return sum(row["counts"].get(key, 0) for row in rows)

    calls, canvases = total("N"), total("C")
    tokens = total("global_eligible")
    kept = total("global_kept")
    local = total("local_eligible")
    dense_other = sum(total(f"{phase}_{scope}_eligible") for phase in ("prefill", "commit")
                      for scope in ("global", "local"))
    sparsity = [1 - row["global_kept"] / row["global_eligible"] for row in rows]
    s = sum(row["S_seconds"] for row in rows)
    return {
        "arm": arm, "budget": budget, "n": len(rows), "f1": fmean(row["f1"] for row in rows),
        "mean_W_seconds": fmean(row["W_seconds"] for row in rows),
        "p90_W_seconds": float(np.quantile([row["W_seconds"] for row in rows], 0.9)),
        "mean_S_seconds": s / len(rows), "S_per_call_seconds": s / calls,
        "mean_N": calls / len(rows), "started_canvases": canvases, "committed_canvases": total("committed_canvases"),
        "pooled_N_per_started_canvas": calls / canvases, "mean_T": fmean(row["T"] for row in rows),
        "stop": sum(row["finish_reason"] == "stop" for row in rows),
        "cap": sum(row["finish_reason"] == "length" for row in rows),
        "parse_failures": sum(not row["parsed"] for row in rows),
        "global_eligible": tokens, "global_kept": kept, "global_skipped": tokens - kept,
        "global_sparsity": 1 - kept / tokens, "local_eligible": local, "local_kept": total("local_kept"),
        "local_skipped": local - total("local_kept"), "prefill_and_commit_dense_mapped_tiles": dense_other,
        "overall_mapped_sparsity": (tokens - kept) / (tokens + local + dense_other),
        "per_request_global_sparsity_sd": float(np.std(sparsity)),
        "per_request_global_sparsity_p10": float(np.quantile(sparsity, 0.1)),
        "per_request_global_sparsity_p90": float(np.quantile(sparsity, 0.9)),
        "refresh_layer_calls": total("refresh_layer_calls"), "held_layer_calls": total("held_layer_calls"),
        "selected_full_D512_PV_pairs": total("global_kept_pairs"),
        "discovery_QK_pairs": total("discovery_qk_pairs"),
        "discovery_projected_PV_pairs": total("discovery_qk_pairs") if arm in ("v2_cti_r4", "cgate_v2_cti_r4") else 0,
        "derived_cache_copy_bytes": total("discovery_gather_kv_bytes"),
        "modeled_consumer_copy_bytes": sum(row.get("component_work_model", {}).get("consumer_copy_traffic_model_bytes", 0)
                                           for row in rows),
    }


def make_plot(points, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True, layout="constrained")
    for axis, (bin_name, problem) in zip(axes.flat, STRATA, strict=True):
        for name, text in DISPLAY.items():
            values = [row for row in points if (row["bin"], row["problem_type"], row["arm"]) == (bin_name, problem, name)]
            values.sort(key=lambda row: row["global_sparsity"])
            if name.startswith("dense_") or name == "allkept_paged_fa4":
                axis.axhline(values[0]["f1"], label=text, linestyle="--", linewidth=1, alpha=0.7)
            else:
                axis.plot([100 * row["global_sparsity"] for row in values],
                          [row["f1"] for row in values], label=text, marker="o", markersize=3)
        axis.grid(alpha=0.2)
        axis.set_title(f"{bin_name.upper()} · {problem}")
    fig.supxlabel("Achieved GLOBAL denoising sparsity (%)")
    fig.supylabel("Official GraphWalks set F1")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def verify_sources_of_totals(root, freeze, summaries):
    """Walk the frozen block schedule and reproduce each total from its primary records."""
    by_name = {row["arm"] if row["budget"] is None else f"{row['arm']}_b{row['budget']:03}": row
               for row in summaries}
    binding = load(root / "restart_binding.json")["identity"]
    gate = load(root / "qualification_complete.json")
    if gate["controls_complete_sha256"] != binding["controls_complete_sha256"]:
        raise ValueError("Qualification acceptance differs from the deployment binding")
    count = freeze["confirmation_size"]["per_stratum"]
    first = next((root / "confirmation/45k/block001").iterdir())
    config = load(first / "protocol.json")
    manifest = load(Path(config["prepared"]) / "private/confirmation_reserve.json")
    if digest(json_bytes(manifest)) != freeze["confirmation_manifest_sha256"]:
        raise ValueError("Reserve manifest fingerprint differs")
    frozen_rows = [r for key in STRATA for r in [r for r in manifest if (r["bin"], r["problem_type"]) == key][:count]]
    if (digest(json_bytes(frozen_rows)) != freeze["confirmation_rows_sha256"]
            or any(r["exposure"] != "unexposed" for r in frozen_rows)):
        raise ValueError("Selected reserve identities or exposure differ")
    by_id = {r["id"]: r for r in frozen_rows}
    for name, total in by_name.items():
        rows = []
        ids = set()
        for length in ("45k", "90k"):
            path = root / "confirmation" / length
            for block in sorted(path.glob("block*")):
                directory = block / name
                scored = load(directory / "scores.json")
                protocol = directory / "protocol.json"
                config = load(protocol)
                generation = directory / "attempt001"
                marker = generation / "final_complete.json"
                if (scored["status"] != "independent_decoding_and_official_scores_agree"
                        or scored["shard_sha256"] != digest(marker.read_bytes())
                        or load(generation / "config_binding.json")["sha256"] != digest(protocol.read_bytes())
                        or config["source_commit"] != freeze["source_commit"]
                        or config["source_hashes"] != freeze["source_hashes"]
                        or config["split"] != "confirmation_reserve"):
                    raise ValueError(f"Scoring provenance changed for {name}/{block.name}")
                sealed = load(marker)
                if [s["id"] for s in scored["rows"]] != config["ids"] or sealed["requests"] != len(config["ids"]):
                    raise ValueError("Frozen request schedule differs from the scorer")
                for score in scored["rows"]:
                    q = score["id"]
                    if q in ids or q not in by_id or by_id[q]["bin"] != length:
                        raise ValueError("Missing, repeated or cross-bin graph at final verification")
                    ids.add(q)
                    audit_path, clean_path = (generation / (q + suffix) for suffix in ("_audit.json", "_clean.json"))
                    for file in (audit_path, clean_path):
                        if sealed["files"][file.name] != digest(file.read_bytes()):
                            raise ValueError("Sealed audit/clean row differs at final verification")
                    audit, clean = load(audit_path), load(clean_path)
                    assert_clean(clean)
                    if (replay_key(audit) != replay_key(clean) or audit["input_sha256"] != by_id[q]["input_sha256"]
                            or clean["counts"]["N"] < 1 or audit["counts"]["local_kept"] != audit["counts"]["local_eligible"]):
                        raise ValueError(f"Invalid parity, input or scope for {name}/{q}")
                    rows.append((score["f1"], clean["clean_W_seconds"], audit["counts"]))
        if ids != set(by_id):
            raise ValueError(f"Incomplete source coverage for {name}")
        source_f1 = fmean(r[0] for r in rows)
        mean_w = fmean(r[1] for r in rows)
        if (abs(total["f1"] - source_f1) > 1e-12 or abs(total["mean_W_seconds"] - mean_w) > 1e-12
                or total["global_eligible"] != sum(r[2]["global_eligible"] for r in rows)
                or total["global_kept"] != sum(r[2]["global_kept"] for r in rows)):
            raise ValueError(f"Summary F1, latency or sparsity differs from primary receipts for {name}")
    return {"cells": len(by_name), "unique_graphs": len(by_id), "requests": len(by_name) * len(by_id),
            "checks": "Frozen reserve and schedule, independent scorer receipts, token/trajectory replay keys, "
                      "clean counters, LOCAL support, F1, mean W and physical GLOBAL counts."}


def verify_paired_intervals(scores, freeze, inference):
    """Recompute each F1 contrast from graph-level differences before resampling."""
    import numpy as np

    n = freeze["confirmation_size"]["per_stratum"]
    rng = np.random.default_rng(inference["seed"])
    draws = {key: rng.integers(0, n, size=(inference["draws"], n)) for key in STRATA}
    ordered = {
        (cell, key): np.asarray([r["f1"] for r in sorted(
            (r for r in rows if (r["bin"], r["problem_type"]) == key),
            key=lambda r: r["graph_sha256"])])
        for cell, rows in scores.items() for key in STRATA
    }
    for test in inference["contrasts"]:
        value, baseline = test["value"], test["baseline"]
        stressed, mild = freeze["stressed"], freeze["mild"]
        paired, simulated = [], []
        for key in STRATA:
            val = ordered[f"{value}_b{stressed:03}", key] - ordered[f"{value}_b{mild:03}", key]
            ref = ordered[f"{baseline}_b{stressed:03}", key] - ordered[f"{baseline}_b{mild:03}", key]
            effect = val - ref
            paired.append(effect.mean())
            simulated.append(effect[draws[key]].mean(axis=1))
        if len(test["work_differences"]) != 4:
            raise ValueError("Incomplete mild/stressed physical-work matching across length bins")
        sampled = np.mean(simulated, axis=0)
        for field, alpha in (("pointwise95", 0.05), ("familywise95", 0.05 / 4)):
            lower, upper = np.quantile(sampled, (alpha / 2, 1 - alpha / 2))
            reported = test[field]
            np.testing.assert_allclose(
                [reported[k] for k in ("estimate", "lower", "upper")],
                [np.mean(paired), lower, upper], rtol=0, atol=1e-12)


def publish(root, out):
    scores = load(root / "confirmation_joined.json")
    freeze = load(root / "confirmation_freeze.json")
    inference = load(root / "paired_inference.json")
    if set(scores) != set(freeze["cells"]):
        raise ValueError("Confirmation coverage differs from the freeze")
    expected_count = 4 * freeze["confirmation_size"]["per_stratum"]
    out.mkdir(parents=True, exist_ok=False)
    points, totals = [], []
    graph_set = None
    for cell in freeze["cells"]:
        rows = scores[cell]
        graphs = {row["graph_sha256"] for row in rows}
        if len(rows) != len(graphs) or len(rows) != expected_count:
            raise ValueError("Publication coverage or graph grouping mismatch")
        if graph_set is None:
            graph_set = graphs
        if graphs != graph_set:
            raise ValueError("Publication coverage is unpaired")
        stem, separator, budget = cell.rpartition("_b")
        arm, budget = (stem, int(budget)) if separator and budget.isdigit() else (cell, None)
        aggregate = summarize(arm, budget, rows)
        for bin_name, problem in STRATA:
            selected = [row for row in rows if row["bin"] == bin_name and row["problem_type"] == problem]
            if len(selected) != freeze["confirmation_size"]["per_stratum"]:
                raise ValueError("Frozen stratum sample size differs from the collected panel")
            points.append({"bin": bin_name, "problem_type": problem, **summarize(arm, budget, selected)})
        aggregate["bfs_f1"] = fmean(r["f1"] for r in points[-4:] if r["problem_type"] == "bfs")
        aggregate["parents_f1"] = fmean(r["f1"] for r in points[-4:] if r["problem_type"] == "parents")
        aggregate["f1"] = fmean(r["f1"] for r in points[-4:])
        totals.append(aggregate)
    full = next(row for row in totals if row["arm"] == "dense_full_fix51994")
    allkept = next(row for row in totals if row["arm"] == "allkept_paged_fa4")
    timing = {str(item["cell"]): item["vs_full"] for item in inference["mean_latency_ratios_vs_full"]}
    for row in totals:
        row["f1_difference_vs_FULL"] = row["f1"] - full["f1"]
        row["f1_difference_vs_allkept"] = row["f1"] - allkept["f1"]
        row["mean_W_ratio_vs_FULL"] = row["mean_W_seconds"] / full["mean_W_seconds"]
        label = row["arm"] if row["budget"] is None else [row["arm"], row["budget"]]
        ci = timing[str(label)]
        row["W_ratio_lower95"], row["W_ratio_upper95"] = ci["lower"], ci["upper"]
    for name, data in (("curve_points.csv", points), ("summary.csv", totals)):
        with (out / name).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    make_plot(points, out / "f1_sparsity.png")
    save(out / "paired_inference.json", inference)
    contrasts = inference["contrasts"]
    tests = inference["deployment_tests"]
    reference = tests[0]
    # Assess sparse quality against FULL on exactly the same held-out graphs.
    import numpy as np
    rng = np.random.default_rng(inference["seed"])
    full_by_graph = {row["graph_sha256"]: row for row in scores["dense_full_fix51994"]}
    indices = {key: rng.integers(0, expected_count // 4, size=(inference["draws"], expected_count // 4))
               for key in STRATA}
    lookup = {row["arm"] if row["budget"] is None else f"{row['arm']}_b{row['budget']:03}": row for row in totals}
    qualified = []
    for test in tests[1:]:
        arm, budget = test["comparator"]
        name = f"{arm}_b{budget:03}"
        groups = []
        for key in STRATA:
            panel = sorted((row for row in scores[name] if (row["bin"], row["problem_type"]) == key),
                           key=lambda row: row["graph_sha256"])
            deltas = np.asarray([row["f1"] - full_by_graph[row["graph_sha256"]]["f1"] for row in panel])
            groups.append(deltas[indices[key]].mean(axis=1))
        dist = np.asarray(groups).mean(axis=0)
        lower = float(np.quantile(dist, 0.05 / len(tests[1:])))
        if lower >= 0 and dist.min() != dist.max():
            qualified.append((lookup[name]["mean_W_seconds"], name, test))
    fastest = min(qualified, key=lambda value: value[0]) if qualified else None
    deploy_supported = reference["advantage_supported"] and bool(fastest and fastest[2]["advantage_supported"])
    prospect = "Supported" if deploy_supported else "Unresolved"
    lines = [
        "# DiffusionGemma GraphWalks GLOBAL study", "",
        f"Official GraphWalks F1 and clean request timing on {expected_count} independent held-out graphs.",
        f"Development selected mild B={freeze['mild']} and stressed B={freeze['stressed']}. B counts optional KV64 tiles.", "",
        "## F1 deterioration", "",
        f"{sum(r['advantage_supported'] for r in contrasts)} of four comparisons support slower deterioration "
        "at matched GLOBAL work under the family-wise interval criterion.", "",
        "| Value-aware arm | Baseline | Difference in deterioration | 95% family-wise interval | Stressed F1 gap | Matched work |",
        "|---|---|---:|---:|---:|---|",
    ]
    for result in contrasts:
        ci = result["familywise95"]
        lines.append(f"| {DISPLAY[result['value']]} | {DISPLAY[result['baseline']]} | {ci['estimate']:+.3f} "
                     f"| [{ci['lower']:+.3f}, {ci['upper']:+.3f}] | {result['stressed_gap']['estimate']:+.3f} "
                     f"| {'yes' if result['work_matched'] else 'no'} |")
    lines.extend(["", "Positive contrasts mean less F1 deterioration from mild to stressed. "
                  "Each estimate weights the four length and task strata equally.", "",
                  "## Clean request timing and quality", "",
                  f"**Deployment advantage** {prospect}. Development selected `{freeze['deployment']}`.",
                  f"Against corrected FULL, mean W ratio {reference['mean_W_ratio']:.3f} "
                  f"with one-sided 95% upper bound {reference['ratio_upper_one_sided95']:.3f}. "
                  f"Paired F1 difference {reference['f1_difference']:+.3f} "
                  f"with one-sided 95% lower bound {reference['f1_lower_one_sided95']:+.3f}.",
                  f"Fastest sparse baseline meeting the simultaneous F1 preservation bound against FULL is `{fastest[1]}`."
                  if fastest else "No sparse baseline met strict F1 preservation against FULL.", "",
                  "| Arm | B | F1 | GLOBAL sparsity | Mean W (s) | p90 W (s) | Mean S (s) | Mean N | N/C | Mean T |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in totals:
        lines.append(f"| {DISPLAY[row['arm']]} | {row['budget'] or '—'} | {row['f1']:.3f} "
                     f"| {row['global_sparsity']:.2%} | {row['mean_W_seconds']:.2f} | {row['p90_W_seconds']:.2f} "
                     f"| {row['mean_S_seconds']:.2f} | {row['mean_N']:.1f} "
                     f"| {row['pooled_N_per_started_canvas']:.2f} | {row['mean_T']:.1f} |")
    lines.extend(["", "W spans submission through synchronized request completion. S sums audit-only CUDA spans "
                  "from denoising input preparation through the sampler return and includes scheduling gaps.", "",
                  "[Per-stratum curves](curve_points.csv) · [Latency and work](summary.csv) · "
                  "[Paired inference, stressed-point F1 and trajectory groups](paired_inference.json) · "
                  "[Sparsity figure](f1_sparsity.png)", "",
                  "[Accepted controls and sparse dispatch](../../qualification_complete.json) · "
                  "[Dense GLOBAL and LOCAL kernel profile](../../dense_headroom/attempt001/final_complete.json) · "
                  "[Refresh decisions](../../refresh_deploy.json) · [Development transition](../../baseline_transition.json) · "
                  "[Frozen confirmation](../../confirmation_freeze.json)", ""])
    with (out / "README.md").open("x") as stream:
        stream.write("\n".join(lines))
    source_check = verify_sources_of_totals(root, freeze, totals)
    verify_paired_intervals(scores, freeze, inference)
    save(out / "verification.json", {"status": "coverage_verified", "cells": len(totals), "graphs": expected_count,
                                     "requests": expected_count * len(totals), "source_commit": freeze["source_commit"],
                                     "independent_source_check": source_check, "paired_F1_intervals_reproduced": True,
                                     "artifact_hashes": {p.name: digest(p.read_bytes()) for p in sorted(out.iterdir())}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    publish(args.root, args.output)
