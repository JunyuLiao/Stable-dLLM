"""Paired GraphWalks transition and uncertainty calculations."""

from collections import defaultdict
from itertools import product
import math
from statistics import fmean

BINS = ("45k", "90k")
PROBLEMS = ("bfs", "parents")
STRATA = tuple(product(BINS, PROBLEMS))
CONTROL = "allkept_paged_fa4"
BASELINES = ("mass_prefix_r4", "blasst_cti_r4")
VALUE = ("v2_cti_r4", "cgate_v2_cti_r4")


def paired_panels(arms):
    """Require one request per graph with identical pairing in every arm."""
    paired = {}
    trusted = None
    for name, rows in arms.items():
        by_stratum = defaultdict(dict)
        graphs = set()
        for row in rows:
            graph = row["graph_sha256"]
            key = row["bin"], row["problem_type"]
            if graph in graphs or key not in STRATA:
                raise ValueError("Duplicate graph or unexpected stratum")
            graphs.add(graph)
            by_stratum[key][graph] = row
        if set(by_stratum) != set(STRATA):
            raise ValueError("Missing stratum")
        keys = {key: set(values) for key, values in by_stratum.items()}
        if trusted is None:
            trusted = keys
        elif keys != trusted:
            raise ValueError("Campaign panels are not paired on graphs")
        paired[name] = {key: [values[g] for g in sorted(values)] for key, values in by_stratum.items()}
    return paired


def equal_strata(panel, field):
    return fmean(fmean(row[field] for row in panel[key]) for key in STRATA)


def transition(panels, budgets):
    budgets = sorted(budgets, reverse=True)
    allkept = panels[CONTROL]
    reference_f1 = equal_strata(allkept, "f1")
    reference_calls = equal_strata(allkept, "N")
    grid = []
    for budget in budgets:
        for arm in BASELINES:
            panel = panels[arm, budget]
            loss = reference_f1 - equal_strata(panel, "f1")
            ratio = equal_strata(panel, "N") / reference_calls
            grid.append({"budget": budget, "arm": arm, "f1_loss": loss, "N_ratio": ratio,
                         "crossed": loss >= 0.05 or ratio >= 1.2})
    crossing = next((row["budget"] for row in grid if row["crossed"]), None)
    extension = None
    if len(budgets) == 3:
        if crossing == budgets[0]:
            extension = 512
        elif crossing is None:
            extension = 32
    bracketed = crossing is not None and crossing != budgets[0]
    if bracketed:
        mild, stressed = budgets[budgets.index(crossing) - 1], crossing
    else:
        mild, stressed = budgets[0], budgets[-1]
    return {"mild": mild, "stressed": stressed, "bracketed": bracketed, "extension": extension,
            "allkept_f1": reference_f1, "allkept_mean_calls": reference_calls, "grid": grid}


def estimate_confirmation_size(panels, mild, stressed, reserve, effect=0.05):
    """Normal approximation using the largest paired stratum variance among the four contrasts."""
    from statistics import NormalDist, variance

    capacity = min(len(reserve[key]) for key in STRATA)
    if capacity < 1:
        raise ValueError("No balanced verified confirmation reserve")
    z = NormalDist()
    test_multiplier = z.inv_cdf(1 - 0.05 / 8) + z.inv_cdf(0.8)
    contrast_variances = []
    for value, reference in product(VALUE, BASELINES):
        variance_sum = 0.0
        for key in STRATA:
            rows = zip(*(panels[item, b][key] for item, b in
                         [(value, stressed), (value, mild), (reference, stressed), (reference, mild)]), strict=True)
            effects = [a["f1"] - b["f1"] - c["f1"] + d["f1"] for a, b, c, d in rows]
            variance_sum += variance(effects)
        contrast_variances.append(variance_sum / len(STRATA)**2)
    max_variance = max(contrast_variances)
    max_paired_latency_variance = max(
        sum(variance([
            math.log(a["W_seconds"] / b["W_seconds"])
            for a, b in zip(panels[arm, budget][key], panels["dense_full_fix51994"][key], strict=True)
        ]) for key in STRATA) / len(STRATA)**2
        for arm, budget in product(VALUE, (mild, stressed))
    )
    quality_need = math.ceil(test_multiplier**2 * max_variance / effect**2)
    latency_need = math.ceil((z.inv_cdf(0.95) + z.inv_cdf(0.8))**2 * max_paired_latency_variance / math.log(0.95)**2)
    needed = max(2, quality_need, latency_need)
    # Four development graphs per stratum cannot establish population
    # variability when every observed paired F1 contrast is constant.
    chosen = capacity if max_variance == 0 else min(capacity, needed)
    return {"per_stratum": chosen, "uncapped_required_per_stratum": needed, "capacity_per_stratum": capacity,
            "quality_required_per_stratum": quality_need, "latency_required_per_stratum": latency_need,
            "max_development_f1_variance": max_variance, "max_development_paired_log_latency_variance": max_paired_latency_variance,
            "detectable_f1_difference_approximation": test_multiplier * math.sqrt(max_variance / chosen),
            "underpowered_at_planned_effect": chosen < needed, "degenerate_variance": max_variance == 0,
            "use_full_reserve_when_development_f1_variance_is_zero": True}


def bootstrap(panels, mild, stressed, deployment, comparators, draws=10000, seed=42):
    import numpy as np

    if draws < 10000:
        raise ValueError("At least 10,000 joint bootstrap draws required")
    rng = np.random.default_rng(seed)
    indices = {
        key: rng.integers(0, len(panels[CONTROL][key]), size=(draws, len(panels[CONTROL][key])))
        for key in STRATA
    }

    def means(name, field):
        per_stratum = []
        for key in STRATA:
            values = np.array([row[field] for row in panels[name][key]])
            per_stratum.append(values[indices[key]].mean(axis=1))
        return np.asarray(per_stratum).mean(axis=0)

    def interval(point, simulated, alpha):
        return {"estimate": float(point),
                "lower": float(np.quantile(simulated, alpha / 2)),
                "upper": float(np.quantile(simulated, 1 - alpha / 2)),
                "degenerate": bool(simulated.min() == simulated.max())}

    point = lambda name, field: equal_strata(panels[name], field)
    full = "dense_full_fix51994"
    full_dist = means(full, "W_seconds")
    latency_ratios = [
        {"cell": name, "vs_full": interval(point(name, "W_seconds") / point(full, "W_seconds"),
                                           means(name, "W_seconds") / full_dist, 0.05)}
        for name in panels
    ]
    contrasts = []
    for value, baseline in product(VALUE, BASELINES):
        vs, vm, bs, bm = (value, stressed), (value, mild), (baseline, stressed), (baseline, mild)
        estimate = point(vs, "f1") - point(vm, "f1") - point(bs, "f1") + point(bm, "f1")
        dist = means(vs, "f1") - means(vm, "f1") - means(bs, "f1") + means(bm, "f1")
        stress_gap = point(vs, "f1") - point(bs, "f1")
        contrast_work = {}
        for budget in (mild, stressed):
            for name in BINS:
                values = []
                for arm in (value, baseline, "mass_prefix_r4"):
                    rows = [row for key in STRATA if key[0] == name for row in panels[arm, budget][key]]
                    values.append(1 - sum(row["global_kept"] for row in rows) / sum(row["global_eligible"] for row in rows))
                contrast_work[f"{name}/{budget}"] = {"value_minus_baseline": values[0] - values[1],
                                                       "value_minus_mass": values[0] - values[2],
                                                       "baseline_minus_mass": values[1] - values[2]}
        work_matched = all(abs(gap) <= 0.005 for values in contrast_work.values() for gap in values.values())
        adjusted = interval(estimate, dist, 0.05 / 4)
        contrasts.append({"value": value, "baseline": baseline, "pointwise95": interval(estimate, dist, 0.05),
                          "familywise95": adjusted, "stressed_gap": interval(stress_gap, means(vs, "f1") - means(bs, "f1"), 0.05),
                          "work_differences": contrast_work, "work_matched": work_matched,
                          "advantage_supported": work_matched and not adjusted["degenerate"] and adjusted["lower"] > 0})
    deployment_tests = []
    for comparator in comparators:
        quality = point(deployment, "f1") - point(comparator, "f1")
        ratio = point(deployment, "W_seconds") / point(comparator, "W_seconds")
        qdist = means(deployment, "f1") - means(comparator, "f1")
        wdist = means(deployment, "W_seconds") / means(comparator, "W_seconds")
        # The sparse winner is data-dependent. Simultaneous bounds across the
        # candidate-vs-baseline comparisons cover that selection.
        alpha = 0.05 if comparator == "dense_full_fix51994" else 0.05 / (len(comparators) - 1)
        lower = float(np.quantile(qdist, alpha))
        upper = float(np.quantile(wdist, 1 - alpha))
        q_degenerate = bool(qdist.min() == qdist.max())
        required_ratio = 0.95 if comparator == "dense_full_fix51994" else 1.0
        deployment_tests.append({"comparator": comparator, "one_sided_alpha": alpha,
                                 "f1_difference": quality, "f1_lower_one_sided95": lower,
                                 "mean_W_ratio": ratio, "ratio_interval95": interval(ratio, wdist, 0.05),
                                 "ratio_upper_one_sided95": upper,
                                 "quality_interval_degenerate": q_degenerate,
                                 "advantage_supported": lower >= 0 and ratio <= required_ratio and upper < 1
                                 and not q_degenerate and bool(wdist.min() != wdist.max())})
    trajectories = {}
    pairs_to_explain = [(deployment, comparator) for comparator in comparators]
    for value, baseline, budget in product(VALUE, BASELINES, (mild, stressed)):
        pair = ((value, budget), (baseline, budget))
        if pair not in pairs_to_explain:
            pairs_to_explain.append(pair)
    for candidate, comparator in pairs_to_explain:
        matched = {
            "improvement": [], "tie": [], "loss": [],
        }
        for key in STRATA:
            for ours, other in zip(panels[candidate][key], panels[comparator][key], strict=True):
                difference = ours["f1"] - other["f1"]
                group = "improvement" if difference > 0 else "loss" if difference < 0 else "tie"
                matched[group].append((ours, other))
        groups = {}
        for group, pairs in matched.items():
            field = {"graphs": len(pairs)}
            if pairs:
                deltas = [a["W_seconds"] - b["W_seconds"] for a, b in pairs]
                largest = max(deltas, key=abs)
                field.update(mean_f1_change=fmean(a["f1"] - b["f1"] for a, b in pairs),
                             total_W_change_seconds=sum(deltas), largest_W_change_by_abs_seconds=largest,
                             total_W_change_excluding_largest_abs_seconds=sum(deltas) - largest)
                for label, values in zip(("value", "comparator"), zip(*pairs, strict=True), strict=True):
                    field[label] = {"mean_N": fmean(r["N"] for r in values), "mean_T": fmean(r["T"] for r in values),
                                    "started_canvases": sum(r["C"] for r in values),
                                    "pooled_N_per_started_canvas": sum(r["N"] for r in values) / sum(r["C"] for r in values),
                                    "mean_W_seconds": fmean(r["W_seconds"] for r in values),
                                    "sparsity": 1 - sum(r["global_kept"] for r in values) / sum(r["global_eligible"] for r in values),
                                    "consumed_global_tiles": sum(r["global_kept"] for r in values)}
            groups[group] = field
        trajectories[f"{candidate} vs {comparator}"] = groups
    return {"draws": draws, "seed": seed, "contrasts": contrasts, "deployment": deployment,
            "deployment_tests": deployment_tests, "mean_latency_ratios_vs_full": latency_ratios,
            "paired_trajectory_groups": trajectories}
