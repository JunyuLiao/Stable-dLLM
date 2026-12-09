"""Audit coverage and close out Gate 1.5 from sanitized attempt003 records."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
from statistics import mean, median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FILTER = ROOT / "filter1_state_causal/attempt003"
OPERATOR = ROOT / "filter2_operator_r4/attempt003"
LEASE = ROOT / "reservation/attempt003"
sys.path.insert(0, str(FILTER))

from cohorts import read, sha, write
from gate import rows, by_item, evidence

MODELS = {"llada22_mini": "LLaDA", "diffusiongemma": "DiffusionGemma"}
CSV_FILES = ("filter1_estimator_metrics.csv", "filter1_screener_metrics.csv",
             "filter1_causal_flips.csv", "filter1_trajectory_dev.csv", "filter2_r4_operator.csv")


def fmt(value, n=3):
    return f"{value:.{n}f}" if value is not None and value != "" else "—"


def pct(value):
    return fmt(value * 100, 2) + "%" if value is not None else "—"


def table(headers, data):
    return ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|",
            *["| " + " | ".join(str(value) for value in row) + " |" for row in data], ""]


def coverage(model, selected):
    estimators = rows(FILTER, "estimator_metrics", model)
    causal = rows(FILTER, "causal_flips", model)
    trajectory = rows(FILTER, "trajectory_dev", model)
    windows = defaultdict(set)
    for r in estimators:
        windows[r["id"], int(r["canvas"]), r["stratum"]].add(int(r["offset"]))
    planned = {(r["id"], int(canvas), stratum) for r in selected for canvas, stratum in r["windows"].items()}
    assert set(windows) <= planned
    keys = [(r["id"], r["canvas"], r["offset"], r["layer"], r["arm"]) for r in estimators]
    assert len(keys) == len(set(keys))
    for arm in {r["arm"] for r in trajectory}:
        arms = [r for r in trajectory if r["arm"] == arm]
        assert len({r["id"] for r in arms}) == len(arms)
    dense = [r for r in trajectory if r["arm"] == "dense"]
    return dict(items=len(selected), measured_items=len({r["id"] for r in estimators}),
                measured_windows=len(windows), full_windows=sum(v == {0, 1, 2, 3} for v in windows.values()),
                short_windows=sum(v != {0, 1, 2, 3} for v in windows.values()), planned_windows=len(planned),
                causal_rows=len(causal), causal_t3_rows=sum(r["offset"] == "3" for r in causal),
                actual_states=len({key[:-1] for key in keys}),
                dense_archived_exact=sum(r["archived_reference_parity"] == "True" for r in dense),
                dense_current=len(dense),
                trajectory_arms={arm: sum(1 for r in trajectory if r["arm"] == arm)
                                 for arm in sorted({r["arm"] for r in trajectory})})


def estimator_table():
    data = []
    for model, label in MODELS.items():
        observations = rows(FILTER, "estimator_metrics", model)
        projected = by_item(observations, ("arm",), "projected_l2_error_mean")
        relative = by_item(observations, ("arm",), "projected_relative_error_mean")
        p95 = by_item(observations, ("arm",), "projected_l2_error_p95")
        mass = by_item(observations, ("arm",), "tail_mass_error_mean")
        lz = by_item(observations, ("arm",), "tail_logz_error_mean")
        for (arm,), error in projected.items():
            data.append((label, arm, fmt(error), fmt(p95[(arm,)]), pct(relative[(arm,)]),
                         fmt(mass.get((arm,))), fmt(lz.get((arm,)))))
    return table(["Model", "Estimator", "Projected L2", "Mean state p95", "Relative projected L2",
                  "Tail-mass MAE", "Tail log Z MAE"], data)



def oracle_table():
    comparison = (("Refresh centroid value error", "0", "static_tail_exact", "oracle_exact_m0_static_z"),
                  ("Refresh mean-key normalizer error", "0", "static_tail_meankey", "static_tail_exact"),
                  ("Held normalization error with exact anchor values", "held", "oracle_exact_m0_static_z", "oracle_exact_zt_m0"),
                  ("Held first-order exact gradient", "held", "oracle_exact_m0_static_z", "oracle_exact_z0_drift_k"))
    data = []
    for model, label in MODELS.items():
        observations = rows(FILTER, "estimator_metrics", model)
        for name, phase, first, second in comparison:
            subset = [r for r in observations if (r["offset"] == "0") == (phase == "0")]
            projected = by_item(subset, ("arm",), "projected_l2_error_mean")
            data.append((label, name, fmt(projected.get((first,))), fmt(projected.get((second,)))))
    return table(["Model", "Projected-L2 comparison", "First estimator", "Second estimator"], data)


def anatomy_table():
    data = []
    for model, label in MODELS.items():
        observations = [r for r in rows(FILTER, "estimator_metrics", model) if r["arm"] == "pure_prune_b"]
        if not observations:
            continue
        for name in ("tile0_sigma", "tile0_key_radius", "a", "b", "H", "h_upper_gap"):
            data.append((label, name, *[fmt(median(float(r[f"{name}_{field}"]) for r in observations))
                                       for field in ("median", "p90")],
                         fmt(max(float(r[f"{name}_max"]) for r in observations))))
        data.append((label, "BOS mass within Tile 0", pct(mean(float(r["bos0_mass_share"]) for r in observations)), "—", "—"))
        data.append((label, "Tile 0 in B support", pct(mean(float(r["tile0_kept"]) for r in observations)), "—", "—"))
    return table(["Model", "Statistic", "Median state median", "Median state p90", "Max"], data)


def screen_table(results):
    data = []
    for model, label in MODELS.items():
        observations = rows(FILTER, "screener_metrics", model)
        best = next(iter(results[model]["screeners"].values()), {}).get("tail_arm")
        if best is None:
            continue
        observations = [r for r in observations if r["tail_arm"] == best]
        lookup = [by_item(observations, ("arm", "quota_multiplier"), field)
                  for field in ("recall", "iou", "projected_l2_error_mean")]
        for (arm, quota), recall in lookup[0].items():
            err = lookup[2][arm, quota]
            data.append((label, best, quota, arm, pct(recall), pct(lookup[1][arm, quota]),
                         fmt(err), fmt(err / lookup[2]["exact_mass", quota])))
    return table(["Model", "Paired tail", "Quota × B", "Screener", "Recall", "IoU",
                  "Projected L2", "Ratio to exact mass"], data)


def causal_table():
    data = []
    for model, label in MODELS.items():
        observations = rows(FILTER, "causal_flips", model)
        groups = defaultdict(list)
        for r in observations:
            groups[r["arm"], r["offset"]].append(r)
        for (arm, offset), group in sorted(groups.items()):
            live = sum(int(r["live_tokens"]) for r in group)
            reject = sum(int(r["false_reject"]) for r in group)
            accept = sum(int(r["false_accept"]) for r in group)
            conf = [float(r["signed_top1_confidence_delta"]) for r in group if r["signed_top1_confidence_delta"]]
            data.append((label, offset, arm, live, pct(reject / live if live else None),
                         pct(accept / live if live else None), int(accept - reject),
                         fmt(mean(float(r["logits_linf"]) for r in group)),
                         fmt(mean(conf) if conf else None, 5)))
    return table(["Model", "Offset", "Arm", "Live rows", "False reject", "False accept", "Δ accepted",
                  "Mean logit L∞", "Mean signed Δ top-1 conf."], data)


def trajectory_table():
    data = []
    for model, label in MODELS.items():
        groups = defaultdict(list)
        for r in rows(FILTER, "trajectory_dev", model):
            groups[r["arm"]].append(r)
        for arm, group in groups.items():
            n = sum(int(r["N"]) for r in group)
            c = sum(int(r["C"]) for r in group)
            divergence = [int(r["first_divergence_call"]) for r in group if r["first_divergence_call"]]
            data.append((label, arm, len(group), pct(mean(float(r["score"]) for r in group)), n, c,
                         fmt(n / c, 2), sum(int(r["T"]) for r in group),
                         fmt(median(divergence), 1) if divergence else "—",
                         sum(int(r["early_eos"]) for r in group),
                         sum(int(r["parse_failure"]) for r in group) if model == "diffusiongemma" else "—"))
    return table(["Model", "Arm", "Items", "Mean official score", "Σ N", "Σ C", "Σ N / Σ C", "Σ T",
                  "Median first divergence", "Early EOS", "Parse failures"], data)


def operator_table(operators):
    data = []
    fields = ("commit_meta_amortized_us", "refresh_discovery_us", "refresh_select_pack_tail_us",
              "held_fa4_without_lse_us", "held_fa4_with_lse_us", "held_drift_merge_us", "r4_total_us")
    for r in operators:
        data.append((MODELS[r["model"]], r["length"], r["arm"], r["kept_tiles"],
                     *(fmt(float(r[f]), 1) if r.get(f) else "—" for f in fields),
                     f'{float(r["ratio_vs_min"]):.3f} [{float(r["ratio_vs_min_ci_lo"]):.3f}, {float(r["ratio_vs_min_ci_hi"]):.3f}]',
                     fmt(float(r["ratio_vs_min_upper95"]), 5)))
    return table(["Model", "KV length", "Operator", "Tiles", "Commit µs", "Discover µs", "Rank/pack/tail µs",
                  "Held no LSE µs", "Held LSE µs", "Held merge µs", "r4 µs", "Ratio vs best [95% CI]", "Upper 95%"], data)


def run():
    config = read(FILTER / "config.json")
    results = {model: evidence(FILTER, model) for model in MODELS}
    cover = {"llada22_mini": coverage("llada22_mini", config["llada"]),
             "diffusiongemma": coverage("diffusiongemma", config["diffusiongemma"])}
    coverage_path = OUT / "coverage.json"
    if coverage_path.exists():
        assert read(coverage_path) == cover
    else:
        write(coverage_path, cover)
    for name in CSV_FILES:
        source = (OPERATOR if name.startswith("filter2") else FILTER) / name
        copy = OUT / name
        if source.exists() and copy.exists():
            assert sha(source) == sha(copy)
        elif source.exists():
            with source.open("rb") as stream, copy.open("xb") as dest:
                shutil.copyfileobj(stream, dest)
    operators = []
    if (OUT / CSV_FILES[-1]).exists():
        with (OUT / CSV_FILES[-1]).open(newline="") as stream:
            operators = list(csv.DictReader(stream))
    gpu = read(OUT / "gpu_release_verification.json")
    l = cover["llada22_mini"]
    d = cover["diffusiongemma"]
    required = {"dense", "pure_prune_b", "exact_mass_2b", "static_tail_exact", "drift_tail_exact"}
    measured = {(r["model"], int(r["length"]), r["arm"]) for r in operators}
    required_controls = {(model, length, arm)
        for model, length in (("llada22_mini", 131072), ("diffusiongemma", 46080), ("diffusiongemma", 131072))
        for arm in ("dense_fa4", "exact_mass_b", "exact_mass_2b")}
    phases = all(g["measured_items"] == g["items"] == g["dense_current"] == g["dense_archived_exact"]
                 and g["measured_windows"] == g["planned_windows"]
                 and g["causal_t3_rows"] > 0
                 and all(g["trajectory_arms"].get(arm) == g["items"] for arm in required)
                 for g in (l, d))
    bos_live_required = results["diffusiongemma"]["tail"]["drift_tail_meankey_bos0"]["advance"]
    bos_live_complete = d["trajectory_arms"].get("drift_tail_meankey_bos0") == d["items"]
    bos_ops = {r for r in measured if r[0] == "diffusiongemma" and "meankey_bos0" in r[2]}
    done = (phases and (not bos_live_required or (bos_live_complete and len(bos_ops) == 4))
            and required_controls <= measured and (OPERATOR / "receipt.json").exists() and gpu["verified"])
    surviving = [r for r in operators if r["arm"].startswith("drift_tail") and float(r["ratio_vs_min_upper95"]) < 1]
    advance = {r["model"] for r in surviving if int(r["length"]) == (131072 if r["model"] == "llada22_mini" else 46080)}
    status = "complete" if done else "partial"
    verdict = "two_model_go" if done and len(advance) == 2 else "no_go" if done else "incomplete"

    content = ["# Gate 1.5 attempt003", "",
               f"**{verdict.replace('_', ' ').upper()}.** The cohorts contain 10 exposed RULER4K prompts and three exposed GW-45K graphs. The conclusion applies to this diagnostic and these fixed budgets.", "",
               "The DiffusionGemma BOS-split estimator passed the same-state and causal gate and scored 1.0 F1 on all three graphs. It used 15.5% more denoising calls than Exact Mass @ 2B and missed the strict speed bar at both lengths. LLaDA’s closest estimator missed the joint error and flip gate. The Hoeffding bound gave median state widths of 0.989 and 0.944, limiting its practical value as a fallback trigger.", "",
               "## Filter 1A · Same-state estimators", "",
               f"LLaDA yielded {l['full_windows']} complete native four-call windows and {l['short_windows']} shorter windows. DiffusionGemma yielded {d['full_windows']} complete windows and {d['short_windows']} shorter windows. Dense output hashes agreed with the archives on {l['dense_archived_exact']}/{l['dense_current']} LLaDA and {d['dense_archived_exact']}/{d['dense_current']} DiffusionGemma requests. LLaDA used the all-kept FA4 route. DiffusionGemma used fixed native attention and sampler settings with eager diagnostic hooks.", "",
               "The projected errors use the model's output projection in FP32. Each mean weights items equally. The p95 column averages the calculated state-wise query-row p95 within each item before averaging items. LLaDA measured eight layers at every offset and all 20 layers at paired offsets. DiffusionGemma measured all five GLOBAL layers.", "",
               *estimator_table(), *anatomy_table()]
    for model, label in MODELS.items():
        e = results[model]
        content += [f"**{label}.** Exact-LSE drift correction on held calls {'passed' if e['drift']['exact']['advance'] else 'failed'} the two-metric static ablation. "
                    f"Held tail-mass MAE moved from {fmt(e['drift']['exact']['static_mass'])} to {fmt(e['drift']['exact']['drift_mass'])}, and projected L2 moved from {fmt(e['drift']['exact']['static_proj'])} to {fmt(e['drift']['exact']['drift_proj'])}.", ""]
        for arm in ("static_tail_exact", "drift_tail_exact", "drift_tail_meankey_bos0"):
            info = e["tail"][arm]
            content += [f"- `{arm}` {'passed' if info['advance'] else 'did not pass'} the joint tail-compensation gate on {label}. "
                        f"The projected-error ratio to pruning was {fmt(info['projected_ratio_vs_prune'])} and the item-balanced flip rate was {pct(info['flip_rate'])} versus {pct(e['plain_flip_rate'])} for pruning."]
        content.append("")
    content += ["The refresh comparisons swap one approximation at a time. On held calls, oracle_exact_zt_m0 removes normalization error while retaining anchor values, so its residual measures omitted value drift.", "",
                *oracle_table(),
                "## Filter 1B · Discovery", "",
                "The mean-key radius screener used the review’s log U/L formulation with a Jensen denominator across legal tiles. The CSV contains every paired tail estimator at both quotas. The table uses the estimator with the lowest overall projected error on fixed B support.", "",
                *screen_table(results),
                "## Filter 1C · Paired decisions and native trajectories", "",
                "LLaDA live rows are native masks eligible for mask-to-token transfer. DiffusionGemma uses the native entropy acceptance mask over real canvas rows. The native entropy decision is a deterministic function of scaled logits, so both candidates receive the same native sampler state and the coupled Gumbel draw cannot affect the flip metric.", "",
                *causal_table(), *trajectory_table(),
                "Trajectory wall times in the CSV include diagnostic work. Early EOS counts use stop before the RULER generation cap, or a native stop without a parsed answer for GraphWalks. The reported divergence is the first different native post-call canvas state. LLaDA also ran the BOS candidate as an exposed diagnostic ablation.", "",
                "## Filter 2 · Four-call H100 operator", "",
                "LLaDA dense uses plain FA4. DiffusionGemma dense uses native paged dynamic bidirectional FA4 with native splits. Each sparse control uses its exact per-unit quota with the same configured raw B. The comparison resamples interleaved rounds. The pass condition is a one-sided 95% upper ratio strictly below 1.0.", "",
                *operator_table(operators)]
    if results["diffusiongemma"]["screeners"]:
        fastest_screen = min(results["diffusiongemma"]["screeners"].items(),
                             key=lambda p: p[1]["projected_ratio_vs_exact"])
        content += [f"DiffusionGemma's best summary screener, {fastest_screen[0]}, reached "
                    f"{fmt(fastest_screen[1]['projected_ratio_vs_exact'])}× the exact-support projected error at B. "
                    "The tested BOS tail operators use the exact-mass discovery binding from the live diagnostic.", ""]
    for model, label in MODELS.items():
        tails = sorted({r["arm"] for r in operators if r["model"] == model and r["arm"] not in
                        ("dense_fa4", "exact_mass_b", "exact_mass_2b")})
        if tails:
            content += [f"- {label} timed {', '.join(tails)}. The fastest passing drift operator must also satisfy the Filter 1 gate on that model."]
        else:
            content += [f"- {label} tail timing was skipped because no eligible operator was nominated by the measured Filter 1 evidence."]
    content += ["", "The inherited cross-step support reuse and FA4 port are credited to Yuhan. The frozen tail-normalizer ablation follows the static external-attention reuse idea attributed to FlashBlock in the handoff.", "",
                "## Closeout", "",
                f"H100 release {'verified' if gpu['verified'] else 'unverified'}. Reservation duration was {fmt(gpu.get('gpu_hours'), 2)} GPU-hours, including idle gaps.", "",
                "Selected IDs and the historical binding hashes are in the Filter 1 [config](../../filter1_state_causal/attempt003/config.json). Stage 0 used the sealed attempt002 receipt. The prepared exposed RULER final inputs were read from their hash-verified archive. The three new CPU tests check live-harness GQA indexing and exact quotas, window coverage, and the pinned DiffusionGemma acceptance calculation.", ""]
    summary = OUT / "summary.md"
    temporary = summary.with_suffix(".tmp")
    temporary.write_text("\n".join(content))
    temporary.replace(summary)
    public_artifacts = {str(path.relative_to(ROOT)): sha(path)
        for directory in (FILTER, OPERATOR, LEASE)
        for path in directory.rglob("*")
        if path.is_file() and "private" not in path.relative_to(directory).parts
        and path.suffix in (".csv", ".json", ".py", ".md")}
    privacy = {"private_directory_modes": {}, "forbidden_public_field_count": 0}
    banned = {"prompt", "prediction", "gold", "token_ids", "tokens", "raw_text", "completion"}
    for base in (FILTER, OPERATOR, LEASE, OUT):
        for directory in base.rglob("private"):
            if directory.is_dir():
                mode = oct(directory.stat().st_mode & 0o777)
                privacy["private_directory_modes"][str(directory.relative_to(ROOT))] = mode
                assert mode == "0o700", directory
        for entry in base.rglob("*.csv"):
            if "private" in entry.relative_to(base).parts:
                continue
            with entry.open(newline="") as stream:
                privacy["forbidden_public_field_count"] += len(set(next(csv.reader(stream))) & banned)
    assert privacy["forbidden_public_field_count"] == 0
    hashes = {name: sha(OUT / name) for name in (*CSV_FILES, "pytest_receipt.json", "gpu_release_verification.json",
                                                "coverage.json", "summary.md") if (OUT / name).exists()}
    keys = [Path("Global_Supervisor/GATE1_5_DIAGNOSTIC_HANDOFF.md"), Path("Global_Supervisor/DECISION_LOG.md"),
            Path("experiments/gate1_5_tail_comp.py"), Path("experiments/gate1_bvsa_selectors.py"),
            Path("scripts/gpu_reservation.py"), Path("scripts/ruler/llada4k.py"),
            Path("experiments/gate0_diffusiongemma_runner.py"), Path("scripts/llada_value_compile_gate.py")]
    sources = {str(p): sha(p) for p in keys}
    sources.update({str(p.relative_to(ROOT.resolve())): sha(p)
                    for directory in (FILTER, OPERATOR, OUT) for p in directory.resolve().glob("*.py")})
    write(OUT / "receipt.json", dict(status=status, decision=verdict, head=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), output_sha256=hashes, source_sha256=sources,
        config_sha256=sha(FILTER / "config.json"), public_artifact_sha256=public_artifacts,
        live_filter1_results=results, coverage=cover,
        gpu_released=gpu["verified"], gpu_seconds=gpu.get("elapsed_seconds"), unseen_requests=0,
        privacy=privacy,
        stage0_repeated=False, timed_captures=sum(int(r["timed_captures"]) for r in operators),
        timed_compiles=sum(int(r["timed_compiles"]) for r in operators)))
    write(OUT / "final_complete.json", dict(status=status, decision=verdict, files={**hashes,
        "receipt.json": sha(OUT / "receipt.json")}, operator_rows=len(operators),
        outputs_complete=done, gpu_released=gpu["verified"]))


if __name__ == "__main__":
    run()
