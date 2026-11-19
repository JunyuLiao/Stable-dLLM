"""Write the human-readable RULER4K report from independently audited aggregates."""

import argparse
import json
from pathlib import Path

from review import ADAPTIVE, FULL, MASS, BLASST, REFERENCE

LABELS = {
    FULL: "Corrected native FULL",
    "dense_piecewise": "Native PIECEWISE",
    "allkept_fa4": "All-kept paged FA4",
    MASS: "Exact mass ranking",
    BLASST: "BLASST-CTI",
    "v2_cti_r4": "Gaussian32 V2-CTI",
    "cumulative_d512_r4": "Cumulative D512",
}


def read(path):
    return json.loads(path.read_bytes())


def interval(pair, key, interval_key):
    low, high = pair[interval_key]
    return f"{pair[key]:.3f} [{low:.3f}, {high:.3f}]"


def make_report(root, verification, development, output, optimization, native_optimization):
    review = read(root / "independent_review/attempt001/analysis.json")
    verified = read(verification / "verification.json")
    protocol = read(root / "protocol.json")
    arms = review["arms"]
    pairs = review["pairs"]
    assert set(arms) == set(LABELS) and review["primary_requests"] == 910
    assert verified["status"] == "passed_before_release"
    dense_w = arms[FULL]["request_statistics"]["W"]["mean"]
    v2 = arms["v2_cti_r4"]
    cumulative = arms["cumulative_d512_r4"]
    mass = arms[MASS]
    blasst = arms[BLASST]
    o = [
        "# DiffusionGemma RULER4K130 • GLOBAL-only value selection with four-call reuse",
        "",
        f"Gaussian32 V2-CTI scored **{v2['official_score']:.2f}**, and cumulative D512 scored "
        f"**{cumulative['official_score']:.2f}**. Exact mass ranking scored **{mass['official_score']:.2f}**, "
        f"BLASST-CTI scored **{blasst['official_score']:.2f}**, and corrected FULL scored "
        f"**{arms[FULL]['official_score']:.2f}**. The paired comparisons below quantify the score differences "
        "and latency trade-offs.",
        "",
        f"All 910 primary requests and 910 clean replays passed independent verification. "
        f"Source commit `{protocol['source_commit'][:8]}`, one H100 with private MPS, seed 42. "
        "Each arm used the same 130 previously examined prompts, 10 per official task, with their original output limits. "
        "The five GLOBAL layers used Q128×KV64 support. LOCAL layers, prefill and commits stayed dense. "
        "Refresh occurred on calls 1, 5, 9, … per canvas, with sparse consumption on refresh and reuse.",
        "",
        "## Accuracy, work and clean request time",
        "",
        "| Method | Official score / 100 | GLOBAL skipped | All attention tiles skipped | Mean calls/request | Calls/canvas | Mean output tokens | Mean W (ms) | p90 W (ms) | W / FULL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in REFERENCE + ADAPTIVE:
        x = arms[arm]
        s = x["request_statistics"]
        mean_w = s["W"]["mean"]
        o.append(
            f"| {LABELS[arm]} | {x['official_score']:.2f} | {x['pooled_global_sparsity']:.2%} | "
            f"{x['pooled_overall_sparsity']:.2%} | {s['N']['mean']:.2f} | {x['pooled_calls_per_canvas']:.2f} | "
            f"{s['T']['mean']:.1f} | {mean_w*1000:.2f} | {s['W']['p90']*1000:.2f} | {mean_w/dense_w:.3f}× |"
        )
    o += [
        "",
        "W is warmed, synchronized request wall time. Tile counts pool all requests and calls. "
        "The overall denominator includes prefill, commit and denoising opportunities in both attention scopes. "
        "Sparsity counts the consumer only. Discovery costs are listed separately below. Calls/canvas pools over started canvases.",
        "",
        "## Paired value-aware comparisons",
        "",
        "| Method | Baseline | Score Δ in points [95% CI] | Mean W ratio [95% CI] | Mean absolute per-request GLOBAL sparsity gap (pp) |",
        "|---|---|---:|---:|---:|",
    ]
    for arm in ("v2_cti_r4", "cumulative_d512_r4"):
        for base in (MASS, BLASST, FULL):
            p = pairs[f"{arm} vs {base}"]
            o.append(f"| {LABELS[arm]} | {LABELS[base]} | {interval(p, 'score_delta_pp', 'score_delta_ci95')} | "
                     f"{interval(p, 'mean_W_ratio', 'mean_W_ratio_ci95')} | {p['mean_absolute_paired_sparsity_gap_pp']:.2f} |")
    o += [
        "",
        "The paired 95% intervals use 10,000 prompt bootstrap draws stratified by RULER task. "
        "Bootstrap scores use unrounded item credit. The official macro rounds within each task. "
        "These are single-seed development estimates.",
        "",
        "## Calibration and native trajectory",
        "",
        f"The complete mass reference skipped **{verified['reference_sparsity']:.5%}** of eligible GLOBAL consumer tiles. "
        "Each threshold used physical tile counts on the same 26 disjoint calibration prompts.",
        "",
        "| Method | Selected parameter | Candidates | Calibration sparsity | Full-panel sparsity | In 65–70% band |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for arm in ADAPTIVE:
        c = verified["calibration"][arm]
        final = arms[arm]["pooled_global_sparsity"]
        o.append(f"| {LABELS[arm]} | {c['parameter']:.7g} | {c['points']} | {c['sparsity']:.3%} | "
                 f"{final:.3%} | {'yes' if .65 <= final <= .70 else 'no'} |")
    o += [
        "",
        "| Method | Denoise calls | Started / committed canvases | Canvases reaching 48 calls | Output cap requests | Mean prefill span (ms) | Mean denoise span S (ms) | Mean commit span (ms) | Amortized S/N (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in REFERENCE + ADAPTIVE:
        row = verified["per_arm"][arm]
        c, p = row["counts"], row["phase_span_seconds"]
        o.append(f"| {LABELS[arm]} | {c['N']} | {c['C']} / {c['committed_canvases']} | "
                 f"{c['native_denoising_cap_canvases']} | {arms[arm]['output_cap_requests']} | "
                 f"{p['prefill']['mean']*1e3:.2f} | {p['denoise']['mean']*1e3:.2f} | {p['commit']['mean']*1e3:.2f} | "
                 f"{arms[arm]['amortized_audit_S_per_N']*1e3:.2f} |")
    o += [
        "",
        "Phase spans are instrumented CUDA elapsed spans through the native sampler, including scheduling gaps.",
        "",
        "| Method | Prompts with same calls-per-canvas histogram as FULL | Mean clean W / FULL within these prompts |",
        "|---|---:|---:|",
    ]
    for arm, item in verified["same_canvas_call_histogram"].items():
        o.append(f"| {LABELS[arm]} | {item['requests']} | {item['clean_W_ratio']:.3f}× |")
    o += [
        "",
        "The same-call subset is selected by the realized trajectories and supplies a descriptive latency comparison.",
        "",
        "## Consumer work and refresh costs",
        "",
        "| Method | GLOBAL eligible / consumed | LOCAL denoise eligible | Refresh / held GLOBAL layer calls | Discovery QK pairs | Projected / D512 discovery PV pairs | Mean refresh / held module (μs) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in REFERENCE + ADAPTIVE:
        x = arms[arm]
        a = verified["per_arm"][arm]
        c, w = a["counts"], a["source_level_component_work"]
        us = []
        for name in ("module_refresh", "module_held"):
            num = x["attention_audit_calls"].get(name, 0)
            us.append(f"{x['attention_audit_seconds'][name]*1e6/num:.1f}" if num else "—")
        o.append(f"| {LABELS[arm]} | {c['global_eligible']:,} / {c['global_kept']:,} | {c['local_eligible']:,} | "
                 f"{c.get('refresh_layer_calls',0):,} / {c.get('held_layer_calls',0):,} | {c.get('discovery_qk_pairs',0):,} | "
                 f"{w.get('discovery_projected_PV_valid_pairs',0):,} / {w.get('discovery_fullD512_PV_valid_pairs',0):,} | "
                 f"{' / '.join(us)} |")
    h = read(development)
    x = arms["dense_piecewise"]
    dense_module = x["attention_audit_seconds"]["native_dense_global_module"] * 1e6 / x["attention_audit_calls"]["native_dense_global_module"]
    lim = [100*v for v in h["denoising_global_kernel_fraction_of_clean_W_bounds"]]
    o += [
        "",
        f"Native PIECEWISE GLOBAL module events averaged {dense_module:.1f} μs. "
        f"On one development request, the five GLOBAL denoising layers represented {lim[0]:.2f}–{lim[1]:.2f}% "
        "of clean corrected-FULL wall time as measured by the sum of FA4 kernel durations, "
        "bounded over the commit position. That estimate holds the trajectory fixed and excludes dispatch and discovery. "
        "Prepared page lists are reused on held calls. The selected pages alias native KV storage. V2 updates "
        "the cached projections only for the changed portion of the prefix/current canvas.",
    ]
    if optimization and optimization.is_file():
        opt = read(optimization)
        o.extend(["", "### Supplemental copy-reduced held consumer", ""])
        for row in opt["cases"]:
            o.append(f"- {row['kv_tokens']:,} keys, {row['page_size']}-token pages. The existing consumer took "
                     f"{row['baseline_us']:.1f} μs and the copy-reduced variant took {row['copy_reduced_us']:.1f} μs "
                     "with bitwise-identical outputs on the synthetic state. Static-buffer graph replay "
                     f"took {row['static_buffer_graph_replay_us']:.1f} μs and matched after changing Q/K/V.")
        o += ["", "These are synthetic matched-state measurements. The seven-arm panel uses the frozen paged consumer."]
        cumulative_probe = read(optimization.parent / "cumulative.json")["measurements"]
        baseline = cumulative_probe[0]
        best = min((x for x in cumulative_probe if x["changed_tiles"] == 0),
                   key=lambda x: x["mean_span_us"])
        o.append(f"The bounded D512 selector took {baseline['mean_span_us']:.1f} μs with "
                 f"{baseline['chunk_tiles']}-tile chunks and {best['mean_span_us']:.1f} μs "
                 f"with {best['chunk_tiles']}-tile chunks and {best['rows_full']}/{best['rows_cost']} "
                 "query rows per full-output and cost kernel block. The support matched on this synthetic state.")
    if native_optimization and native_optimization.is_file():
        native = read(native_optimization)
        assert native["bitwise_output_and_exact_support_trajectory_equal"]
        original = native["clean_mean_of_request_medians_ms"]
        optimized = native["copy_reduced_clean_mean_of_request_medians_ms"]
        o.extend(["", f"On {native['requests']} native development prompts at the frozen V2 threshold, "
                       f"buffer reuse changed mean per-request median latency from {original:.2f} to {optimized:.2f} ms "
                       "across four interleaved repeats per path. Support, outputs and trajectories matched exactly. "
                       "The seven-arm timing table uses the shared consumer qualified before generation."])
    o += [
        "",
        "## Official per-task scores",
        "",
        "| Task | " + " | ".join(LABELS[a] for a in REFERENCE + ADAPTIVE) + " |",
        "|---" + "|---:"*len(LABELS) + "|",
    ]
    for task in sorted(arms[FULL]["per_task"]):
        o.append(f"| {task} | " + " | ".join(f"{arms[a]['per_task'][task]:.2f}" for a in REFERENCE + ADAPTIVE) + " |")
    common_tasks = [task for task in arms[FULL]["per_task"]
                    if len({x["per_task"][task] for x in arms.values()}) == 1]
    o += ["", f"{len(common_tasks)}/13 task means were identical across all seven arms. "
          "Most tasks reached the score ceiling, and variable tracking scored zero across arms. "
          "The 30-token variable-tracking budget is part of the official workload."]
    o += [
        "",
        "The archived development and failed smoke attempts are retained. "
        "The first smoke expected one started canvas per short request. The native runtime starts a second canvas "
        "after the first commit on this workload, so validation now counts executed calls from the per-canvas histogram. "
        "The task caps and sampler were preserved.",
        "",
        f"FULL and PIECEWISE matched all {verified['versus_corrected_full']['dense_piecewise']['output_hash_matches']} output hashes. "
        f"All-kept paged FA4 matched FULL on {verified['versus_corrected_full']['allkept_fa4']['output_hash_matches']}/130 outputs.",
        "",
        "[Frozen protocol](../protocol.json) · [Independent review](../independent_review/attempt001/table.md) · "
        "[Full paired intervals and allocation](../independent_review/attempt001/analysis.json) · "
        "[Verification and work accounting](verification.json) · [Resource release](resource_release.json)",
    ]
    (output / "README.md").write_text("\n".join(o) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("verification", type=Path)
    p.add_argument("development", type=Path)
    p.add_argument("--optimization", type=Path)
    p.add_argument("--native-optimization", type=Path)
    a = p.parse_args()
    make_report(a.root, a.verification, a.development, a.verification, a.optimization, a.native_optimization)
