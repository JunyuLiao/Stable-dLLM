"""Publish paired official BFS results and physical attention work."""

from itertools import combinations
from pathlib import Path

from .accuracy_calibrate import BUDGETS, TOLERANCE
from .accuracy_report import BASELINES, LABELS, VALUES, summarize, table
from .campaign import load, names
from .checkpoints import file_hash, seal_json

ARMS = (*BASELINES, *VALUES)


def figure(path, summaries):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, cohort, title in zip(axes, summaries, ("All 50 BFS questions", "31 previously untouched BFS questions"), strict=True):
        occupied = []
        annotations = []
        for arm, color, symbol in zip(ARMS, ("#393939", "#977019", "#08739a", "#873d80"), ("o", "s", "^", "D"), strict=True):
            points = [summaries[cohort][arm, budget] for budget in BUDGETS]
            xs = [100 * point["global_sparsity"] for point in points]
            ys = [point["f1"] for point in points]
            ax.plot(xs, ys, color=color, marker=symbol, label=LABELS[arm], linewidth=1.8)
            annotations.extend((x, y, budget, color) for x, y, budget in zip(xs, ys, BUDGETS, strict=True))
        ax.set_title(title)
        ax.set_xlabel("Achieved GLOBAL denoising sparsity (%)")
        ax.set_ylabel("Mean official BFS F1")
        ax.grid(alpha=0.22)
        ax.margins(x=0.1, y=0.18)
        offsets = ((0, 12), (1, -18), (-18, 12), (18, 12), (-20, -18), (20, -18), (0, 27),
                   (-28, 24), (28, 24), (0, -32))
        transform = ax.transData
        scale = fig.dpi / 72
        for x, y, budget, color in annotations:
            px, py = transform.transform((x, y))
            offset = max(offsets, key=lambda d: min(
                [((px + scale*d[0] - a) / 32)**2 + ((py + scale*d[1] - b) / 12)**2
                 for a, b in occupied], default=2) - 0.003 * (abs(d[0]) + abs(d[1])))
            occupied.append((px + scale*offset[0], py + scale*offset[1]))
            ax.annotate(f"B={budget}", (x, y), xytext=offset, textcoords="offset points",
                        color=color, ha="center", fontsize=7,
                        arrowprops={"arrowstyle": "-", "lw": 0.45, "color": color, "shrinkB": 4})
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False)
    for suffix in ("png", "pdf"):
        fig.savefig(path / f"bfs_f1_vs_global_sparsity.{suffix}", dpi=220)
    plt.close(fig)


def publish(panel, results, plan):
    import numpy as np

    publication = panel.root / "publication/attempt001"
    publication.mkdir(parents=True)
    questions = {r["id"]: r["graph_sha256"] for r in panel.rows}
    cohorts = {"full50": list(questions), "untouched31": panel.cohorts["confirmation_reserve"]}
    if set(results) != {(arm, budget) for arm in ARMS for budget in BUDGETS}:
        raise ValueError("Expected four methods at four budgets")
    coverage_hashes = {}
    verified = {}
    for (arm, budget), entries in results.items():
        cell = names((arm, budget))
        coverage = panel.root / "coverage" / f"{cell}.json"
        if set(entries) != set(questions) or load(coverage)["rows"] != entries:
            raise ValueError("Final paired coverage differs")
        coverage_hashes[cell] = file_hash(coverage)
        verified[arm, budget] = {}
        for question, rec in entries.items():
            audit_path = Path(rec["directory"]) / "attempt001" / f"{question}_audit.json"
            if rec["graph_sha256"] != questions[question] or file_hash(audit_path) != rec["audit_sha256"]:
                raise ValueError("Final paired graph or work hash differs")
            verified[arm, budget][question] = {**rec, "audit": load(audit_path)}
    reused = sum(r["archive"] for rows in verified.values() for r in rows.values())
    total = sum(map(len, verified.values()))
    if (total, reused, total - reused) != (plan["scored_matrix"], plan["reused_scored"], plan["new_scored"]):
        raise ValueError("Final actual generation counts differ from coverage")
    summary = {}
    curve = []
    gaps = []
    for cohort, ids in cohorts.items():
        rng = np.random.default_rng(42)
        draws = rng.integers(0, len(ids), (10000, len(ids)))
        values = {}
        summary[cohort] = {}
        for (arm, budget), rows in verified.items():
            records = [rows[q] for q in ids]
            values[arm, budget] = np.asarray([r["score"]["f1"] for r in records])
            metric = summarize(records)
            fits = panel.fits[arm]
            calibration = fits[budget]["selected"] if arm in BASELINES[:1] else fits["selected"][str(budget)]
            summary[cohort][arm, budget] = metric
            curve.append({"cohort": cohort, "arm": arm, "budget": budget, **metric,
                          "archived_parameter": panel.settings[arm, budget],
                          "calibration_global_sparsity": calibration["sparsity"]})
        for budget in BUDGETS:
            for first, second in combinations(ARMS, 2):
                a, b = summary[cohort][first, budget], summary[cohort][second, budget]
                delta = values[second, budget] - values[first, budget]
                lower, upper = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                gap = b["global_sparsity"] - a["global_sparsity"]
                gaps.append({"cohort": cohort, "graphs": len(ids), "budget": budget, "method": second,
                             "reference": first, "delta_f1": float(delta.mean()), "lower95": float(lower),
                             "upper95": float(upper), "sparsity_gap_pp": 100 * gap, "matched": abs(gap) <= TOLERANCE})
    table(publication / "curve_points.csv", curve)
    table(publication / "paired_f1.csv", gaps)
    figure(publication, summary)
    rescore = {
        "status": "independent_decoding_and_official_scores_agree", "requests": total, "reused_scored": reused,
        "new_scored": total - reused, "new_count_only": 0, "control_qualification_requests": load(panel.root / "cross_lease.json")["requests"],
        "graphs": len(questions), "previously_untouched_graphs": len(cohorts["untouched31"]),
        "grader_sha256": panel.receipt["grader_sha256"], "coverage_sha256": coverage_hashes,
        "cross_lease_sha256": plan["cross_lease_sha256"], "import_scored_sha256": plan["import_scored_sha256"],
    }
    seal_json(publication / "rescore.json", rescore)
    report = [
        "# DiffusionGemma GraphWalks 45K BFS sweep", "",
        f"The official grader independently reproduced {total} scores from {total - reused} new sparse generations "
        f"and {reused} imported development scores. Six control generations qualified the fresh H100 lease. "
        "The 50-question cohort combines 15 development, four prior count-only calibration and 31 previously untouched "
        "graphs. All 16 configurations use the same graph identities and seeds. LOCAL, prefill and commit stay dense.", "",
        "| Method | B | Full F1 | Full GLOBAL skip | Untouched F1 | Untouched GLOBAL skip | Full mean calls | Full parse failures | Full caps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        for budget in BUDGETS:
            a = summary["full50"][arm, budget]
            b = summary["untouched31"][arm, budget]
            report.append(f"| {LABELS[arm]} | {budget} | {a['f1']:.4f} | {100*a['global_sparsity']:.2f}% "
                          f"| {b['f1']:.4f} | {100*b['global_sparsity']:.2f}% "
                          f"| {a['mean_N']:.1f} | {a['parse_failures']} | {a['output_caps']} |")
    report.extend(["", "Same-budget paired intervals resample graphs within each cohort. A pooled achieved GLOBAL "
                   "sparsity gap above 0.5 percentage points makes the comparison unmatched. "
                   "Intervals are pointwise 95% percentile intervals.", ""])
    for cohort, label in (("full50", "Full cohort"), ("untouched31", "Previously untouched cohort")):
        matched = [r for r in gaps if r["cohort"] == cohort and r["matched"]]
        report.extend([f"## {label}", "", f"{len(matched)} of 24 paired comparisons met the sparsity tolerance.", "",
                       "| Method vs reference | B | F1 gap | Paired 95% interval | GLOBAL gap |",
                       "|---|---:|---:|---:|---:|"])
        for row in matched:
            report.append(f"| {LABELS[row['method']]} vs {LABELS[row['reference']]} | {row['budget']} "
                          f"| {row['delta_f1']:+.4f} | [{row['lower95']:+.4f}, {row['upper95']:+.4f}] "
                          f"| {row['sparsity_gap_pp']:+.3f} pp |")
        report.append("")
    report.extend(["[Curve CSV](curve_points.csv) · [PNG figure](bfs_f1_vs_global_sparsity.png) · "
                   "[PDF figure](bfs_f1_vs_global_sparsity.pdf) · [All paired comparisons](paired_f1.csv) · "
                   "[Independent rescore](rescore.json) · [Cross-lease control parity](../../cross_lease.json)", ""])
    with (publication / "summary.md").open("x") as stream:
        stream.write("\n".join(report))
    seal_json(publication / "verification.json", {
        "status": "verified_bfs_45k_accuracy_only", "requests": total, "source_commit": panel.commit,
        "protocol_sha256": file_hash(panel.root / "protocol.json"),
        "artifact_hashes": {path.name: file_hash(path) for path in sorted(publication.iterdir())},
    })
