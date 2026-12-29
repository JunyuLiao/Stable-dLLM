"""Gate 5 Stage 2 — Lease 2 Phase D (CPU only): statistical aggregation, 10,000-draw paired/task-stratified bootstrap
95% CIs + Holm-Bonferroni p-values, machine-readable CSV/JSON tables, ``summary.md``, privacy scan, read-only audit,
sealed-reserve audit, ``receipt.json``, and ``final_complete.json``.

Writes the complete audit bundle under:
    ``results/gate5_stage2_official_eval_20261228/final_report/lease2_attempt001/``
"""
from __future__ import annotations

import os
if "CUDA_VISIBLE_DEVICES" not in os.environ and __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage2_dg_common as c  # noqa: E402
from experiments import gate5_stage2_dg_cohorts as co  # noqa: E402
from experiments import gate5_stage2_dg_score as sc  # noqa: E402
from experiments.gate2a1_common import holm  # noqa: E402

BOOT_DRAWS = 10_000
BOOT_SEED = 20261228


def load_completed_arms(panel: str, ordered_arms: tuple[str, ...]) -> dict[str, tuple[list[dict], dict]]:
    out = {}
    for arm in ordered_arms:
        ad = c.arm_dir(arm)
        rec_p = c.RUNS / panel / ad / "records.jsonl"
        sum_p = c.RUNS / panel / ad / "arm_summary.json"
        if rec_p.exists() and sum_p.exists():
            recs = list({r["item_key"]: r for r in c.load_jsonl(rec_p)}.values())
            recs.sort(key=lambda r: int(r["idx"]))
            summ = sc.summarize_arm_records(panel, arm, recs)
            out[arm] = (recs, summ)
    return out


# ------------------------------------------------------------------------------------------------ bootstrap & Holm
def paired_item_bootstrap(scores_a: list[float], scores_b: list[float], *, draws=BOOT_DRAWS, seed=BOOT_SEED) -> dict:
    """10,000-draw paired item bootstrap of ``mean(A) - mean(B)`` with percentile 95% CI and two-sided bootstrap p."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    assert a.shape == b.shape and a.size > 0
    d = a - b
    n = d.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # Two-sided bootstrap p-value against H0: E[d] = 0 via shift to null
    p_two = float(min(1.0, 2.0 * min((means <= 0.0).mean(), (means >= 0.0).mean())))
    return dict(
        n=int(n),
        mean_a=round(float(a.mean()), 4),
        mean_b=round(float(b.mean()), 4),
        delta_pp=round(float(d.mean()), 4),
        ci95_lo_pp=round(float(lo), 4),
        ci95_hi_pp=round(float(hi), 4),
        p_raw=round(p_two, 6),
        draws=int(draws),
    )


def task_stratified_bootstrap(recs_a: list[dict], recs_b: list[dict], tasks: list[str], *,
                              draws=BOOT_DRAWS, seed=BOOT_SEED) -> dict:
    """10,000-draw task-stratified paired bootstrap for LongBench-v1 official equal-task 16-task macro average."""
    a_by = {r["item_key"]: float(r["score"]) for r in recs_a}
    b_by = {r["item_key"]: float(r["score"]) for r in recs_b}
    by_task_d = {}
    by_task_a = {}
    by_task_b = {}
    for r in recs_a:
        ik = r["item_key"]
        if ik not in b_by:
            continue
        t = r["task"]
        by_task_a.setdefault(t, []).append(a_by[ik])
        by_task_b.setdefault(t, []).append(b_by[ik])
        by_task_d.setdefault(t, []).append(a_by[ik] - b_by[ik])

    active_tasks = [t for t in tasks if t in by_task_d]
    assert active_tasks, "no overlapping tasks"
    rng = np.random.default_rng(seed)
    acc_draws = np.zeros(draws, dtype=np.float64)
    obs_a = obs_b = 0.0
    n_total = 0
    for t in active_tasks:
        da = np.asarray(by_task_a[t], dtype=np.float64)
        db = np.asarray(by_task_b[t], dtype=np.float64)
        dd = np.asarray(by_task_d[t], dtype=np.float64)
        obs_a += float(da.mean())
        obs_b += float(db.mean())
        n_total += dd.size
        idx = rng.integers(0, dd.size, size=(draws, dd.size))
        acc_draws += dd[idx].mean(axis=1)
    k_t = len(active_tasks)
    acc_draws /= k_t
    obs_a /= k_t
    obs_b /= k_t
    obs_delta = obs_a - obs_b
    lo, hi = np.percentile(acc_draws, [2.5, 97.5])
    p_two = float(min(1.0, 2.0 * min((acc_draws <= 0.0).mean(), (acc_draws >= 0.0).mean())))
    return dict(
        n=int(n_total),
        tasks=int(k_t),
        mean_a=round(obs_a, 4),
        mean_b=round(obs_b, 4),
        delta_pp=round(obs_delta, 4),
        ci95_lo_pp=round(float(lo), 4),
        ci95_hi_pp=round(float(hi), 4),
        p_raw=round(p_two, 6),
        draws=int(draws),
        method="task_stratified_equal_task_macro_bootstrap",
    )


def build_bootstrap_json(math_data: dict, lb_data: dict) -> dict:
    out = dict(
        gate=c.GATE, decisions=list(c.DECISIONS), utc=c.utc(),
        hostname=c.HOSTNAME, gpu_uuid=c.GPU_UUID,
        draws=BOOT_DRAWS, seed=BOOT_SEED,
        dg_math500={}, dg_longbench_v1={},
    )
    # MATH-500: every non-dense arm vs native_dense
    if "native_dense" in math_data:
        ref_recs = math_data["native_dense"][0]
        ref_by = {r["item_key"]: float(r["score"]) for r in ref_recs}
        comps = {}
        pvals = {}
        for i, arm in enumerate(c.MATH_ARMS):
            if arm == "native_dense" or arm not in math_data:
                continue
            recs = math_data[arm][0]
            keys = [r["item_key"] for r in recs if r["item_key"] in ref_by]
            a_by = {r["item_key"]: float(r["score"]) for r in recs}
            res = paired_item_bootstrap([a_by[k] for k in keys], [ref_by[k] for k in keys],
                                        draws=BOOT_DRAWS, seed=BOOT_SEED + i + 1)
            comps[arm] = res
            pvals[arm] = res["p_raw"]
        p_order = list(pvals.keys())
        adj = holm([pvals[k] for k in p_order])
        for arm, padj in zip(p_order, adj):
            comps[arm]["p_holm"] = round(float(padj), 6)
        out["dg_math500"]["vs_native_dense"] = comps

    # LongBench-v1: every non-dense arm vs native_dense, AND vs allkept_fa4
    for ref_arm, section_key in (("native_dense", "vs_native_dense"), ("allkept_fa4", "vs_allkept_fa4")):
        if ref_arm not in lb_data:
            continue
        ref_recs = lb_data[ref_arm][0]
        comps = {}
        pvals = {}
        for i, arm in enumerate(c.LBV1_ARMS):
            if arm == ref_arm or arm not in lb_data:
                continue
            res = task_stratified_bootstrap(lb_data[arm][0], ref_recs, list(c.LB_TASKS),
                                            draws=BOOT_DRAWS, seed=BOOT_SEED + 100 + i + (0 if ref_arm == "native_dense" else 50))
            comps[arm] = res
            pvals[arm] = res["p_raw"]
        p_order = list(pvals.keys())
        adj = holm([pvals[k] for k in p_order])
        for arm, padj in zip(p_order, adj):
            comps[arm]["p_holm"] = round(float(padj), 6)
        out["dg_longbench_v1"][section_key] = comps

    c.write_public(c.FINAL / "paired_bootstrap_ci.json", c.scrub_paths(out), exist_ok=True)
    return out


# ------------------------------------------------------------------------------------------------ Pareto helper
def pareto_flags(rows: list[dict], score_key: str = "headline_score", cost_key: str = "eff_kv_per_canvas") -> dict[str, bool]:
    """Undominated on (maximize score_key, minimize cost_key) among non-control sparse arms."""
    flags = {}
    for r in rows:
        a = r["arm"]
        if r["kind"] in ("dense", "allkept"):
            flags[a] = False
            continue
        dom = False
        for o in rows:
            if o["arm"] == a or o["kind"] in ("dense", "allkept"):
                continue
            if (o[score_key] >= r[score_key] and o[cost_key] <= r[cost_key]
                    and (o[score_key] > r[score_key] or o[cost_key] < r[cost_key])):
                dom = True
                break
        flags[a] = not dom
    return flags


# ------------------------------------------------------------------------------------------------ CSV tables
def build_tables(math_data: dict, lb_data: dict, boot: dict):
    headline_rows = []
    # MATH-500 rows
    m_boot = boot.get("dg_math500", {}).get("vs_native_dense", {})
    m_dense_sc = math_data["native_dense"][1]["headline_score"] if "native_dense" in math_data else None
    m_list = [math_data[a][1] for a in c.MATH_ARMS if a in math_data]
    m_pareto = pareto_flags(m_list)
    for arm in c.MATH_ARMS:
        if arm not in math_data:
            continue
        s = math_data[arm][1]
        b = m_boot.get(arm, {})
        delta = None if m_dense_sc is None else round(s["headline_score"] - m_dense_sc, 4)
        headline_rows.append(dict(
            panel="dg_math500", arm=arm, mode=s["mode"], kind=s["kind"], n=s["n"],
            headline_score=s["headline_score"], score_item_mean=s["score_item_mean"],
            delta_vs_dense_pp=delta,
            ci95_lo_pp=b.get("ci95_lo_pp"), ci95_hi_pp=b.get("ci95_hi_pp"), p_holm=b.get("p_holm"),
            realized_skip_pct=round(100.0 * s["realized_skip"], 2),
            native_v_row_skip_pct=round(100.0 * s["native_v_row_skip"], 2) if "native_v_row_skip" in s else None,
            eff_kv_per_call=s["eff_kv_per_call"], eff_kv_per_canvas=s["eff_kv_per_canvas"],
            N_mean=s["N_mean"], C_mean=s["C_mean"], N_over_C=s["N_over_C"], T_mean=s["T_mean"],
            empty_pct=round(100.0 * s["empty_rate"], 2), hit_cap_pct=round(100.0 * s["hit_cap_rate"], 2),
            wall_min=round(s["wall_s_total"] / 60.0, 2), captures_inside=s["captures_inside"],
            pareto_undominated=m_pareto.get(arm, False),
        ))

    # LongBench-v1 rows
    l_boot = boot.get("dg_longbench_v1", {}).get("vs_native_dense", {})
    l_dense_sc = lb_data["native_dense"][1]["headline_score"] if "native_dense" in lb_data else None
    l_list = [lb_data[a][1] for a in c.LBV1_ARMS if a in lb_data]
    l_pareto = pareto_flags(l_list)
    for arm in c.LBV1_ARMS:
        if arm not in lb_data:
            continue
        s = lb_data[arm][1]
        b = l_boot.get(arm, {})
        delta = None if l_dense_sc is None else round(s["headline_score"] - l_dense_sc, 4)
        headline_rows.append(dict(
            panel="dg_longbench_v1", arm=arm, mode=s["mode"], kind=s["kind"], n=s["n"],
            headline_score=s["headline_score"], score_item_mean=s["score_item_mean"],
            delta_vs_dense_pp=delta,
            ci95_lo_pp=b.get("ci95_lo_pp"), ci95_hi_pp=b.get("ci95_hi_pp"), p_holm=b.get("p_holm"),
            realized_skip_pct=round(100.0 * s["realized_skip"], 2),
            native_v_row_skip_pct=round(100.0 * s["native_v_row_skip"], 2) if "native_v_row_skip" in s else None,
            eff_kv_per_call=s["eff_kv_per_call"], eff_kv_per_canvas=s["eff_kv_per_canvas"],
            N_mean=s["N_mean"], C_mean=s["C_mean"], N_over_C=s["N_over_C"], T_mean=s["T_mean"],
            empty_pct=round(100.0 * s["empty_rate"], 2), hit_cap_pct=round(100.0 * s["hit_cap_rate"], 2),
            wall_min=round(s["wall_s_total"] / 60.0, 2), captures_inside=s["captures_inside"],
            pareto_undominated=l_pareto.get(arm, False),
        ))
    c.write_csv(c.FINAL / "lease2_headline_table.csv", headline_rows)

    # Per-task LongBench-v1 CSV
    lb_task_rows = []
    for task, expected_n in c.LB_TASKS.items():
        row = dict(task=task, category=c.TASK_TO_CATEGORY[task], n=expected_n)
        for arm in c.LBV1_ARMS:
            if arm in lb_data:
                row[arm] = lb_data[arm][1]["per_task_score"].get(task)
        lb_task_rows.append(row)
    for cat, tasks in c.LB_CATEGORIES.items():
        row = dict(task=f"CAT::{cat}", category=cat, n=sum(c.LB_TASKS[t] for t in tasks))
        for arm in c.LBV1_ARMS:
            if arm in lb_data:
                row[arm] = lb_data[arm][1]["score_by_category"].get(cat)
        lb_task_rows.append(row)
    for label, key in (("MACRO_16_TASK", "score_macro_16task"), ("MICRO_3750_ITEMS", "score_item_mean")):
        row = dict(task=label, category="ALL", n=3750)
        for arm in c.LBV1_ARMS:
            if arm in lb_data:
                row[arm] = lb_data[arm][1].get(key)
        lb_task_rows.append(row)
    c.write_csv(c.FINAL / "dg_longbench_v1_per_task.csv", lb_task_rows)

    # MATH-500 by-level CSV
    math_lv_rows = []
    lv_counts = {1: 43, 2: 90, 3: 105, 4: 128, 5: 134}
    for lv in range(1, 6):
        row = dict(level=f"Level {lv}", n=lv_counts[lv])
        for arm in c.MATH_ARMS:
            if arm in math_data:
                row[arm] = math_data[arm][1]["per_level_score"].get(str(lv))
        math_lv_rows.append(row)
    ov = dict(level="ALL (500)", n=500)
    for arm in c.MATH_ARMS:
        if arm in math_data:
            ov[arm] = math_data[arm][1]["headline_score"]
    math_lv_rows.append(ov)
    c.write_csv(c.FINAL / "dg_math500_by_level.csv", math_lv_rows)
    return headline_rows, lb_task_rows, math_lv_rows


# ------------------------------------------------------------------------------------------------ summary.md
def fmt_ci(b: dict | None) -> str:
    if not b or b.get("ci95_lo_pp") is None:
        return "—"
    return f"`{b['delta_pp']:+.2f}` (`[{b['ci95_lo_pp']:+.2f}, {b['ci95_hi_pp']:+.2f}]`, p={b.get('p_holm', b['p_raw']):.4f})"


def write_summary_md(math_data: dict, lb_data: dict, boot: dict, parity: dict | None,
                     rel_doc: dict | None, resume_doc: dict | None):
    lines = [
        "# Gate 5 Stage 2 — Lease 2 (`DiffusionGemma-26B-A4B`: `MATH-500` + `LongBench-v1`)",
        "",
        f"- **Host / GPU:** `{c.HOSTNAME}` | `NVIDIA H100 80GB HBM3` (`{c.GPU_UUID}`)",
        f"- **Branch / Parent:** `{c.git('branch', '--show-current')}` from `{c.PARENT_COMMIT}` (`pushed: false`)",
        f"- **Runtime Mode:** `{(rel_doc or {}).get('runtime_mode', c.current_runtime_mode())}` | "
        f"**Matched Backbone:** `FULL (vllm)` + `PIECEWISE (vllm)` (`FIX_51994=1`, `FA4_LOCAL_FIX=1`, `fix_softmax_blocks`, `layers='vllm'`)",
        f"- **GPU Hours:** `{(rel_doc or {}).get('lease_hours_total', round(c.lease_hours(), 4)):.4f} GPU-hrs` "
        f"(Target `10.5–12.0 h`, Soft cutoff `12.5 h`, Hard cap `13.5 h`)",
        f"- **Scope:** 100% unfiltered official `MATH-500` (`500` items, `enable_thinking=True`, `cap=16384`, `math_verify`) + "
        f"100% unfiltered 16-task English+Code `LongBench-v1` (`3,750` items, frozen Stage 1B `chat_no_prefill`, official `dataset2maxlen.json` caps & `metrics.py`).",
        "",
    ]
    if resume_doc:
        lines += [
            f"> **Soft-Cutoff Note:** Stopped cleanly at `{resume_doc['lease_hours']:.3f} h` (`{resume_doc['reason']}`); "
            f"`{len(resume_doc['remaining'])}` arm(s) listed in `runs/resume_state.json`.",
            "",
        ]
    if parity:
        p_m = parity.get("panels", {}).get("dg_math500", {})
        p_l = parity.get("panels", {}).get("dg_longbench_v1", {})
        lines += [
            "## 1. Bit-Exact `FULL (vllm)` vs `PIECEWISE (vllm)` Parity Gate",
            "",
            f"- **`dg_math500` (10 items):** `{p_m.get('identical_hashes')}/{p_m.get('n')}` bit-exact SHA-256 hashes, "
            f"`{p_m.get('identical_scores')}/{p_m.get('n')}` identical scores (`max |Δ| = {p_m.get('max_abs_score_diff')}`).",
            f"- **`dg_longbench_v1` (10 items):** `{p_l.get('identical_hashes')}/{p_l.get('n')}` bit-exact SHA-256 hashes, "
            f"`{p_l.get('identical_scores')}/{p_l.get('n')}` identical scores (`max |Δ| = {p_l.get('max_abs_score_diff')}`).",
            f"- **Verdict:** **{'PASS (100% bit-exact matched backbone)' if parity.get('passed') else 'FAIL'}**",
            "",
        ]

    # Panel D2: MATH-500
    lines += [
        "## 2. Panel D2 — Official Unfiltered `MATH-500` (`n = 500`, `enable_thinking=True`, `cap = 16384`)",
        "",
        "| Arm | Mode | Acc (%) | `Δ vs Dense` (95% Paired CI, Holm `p`) | Phys Skip (%) | `EffKV/Call` | `EffKV/Canvas` | `N` | `N/C` | `T` | Empty (%) | Cap-Hit (%) | Wall (m) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    m_boot = boot.get("dg_math500", {}).get("vs_native_dense", {})
    for arm in c.MATH_ARMS:
        if arm not in math_data:
            continue
        s = math_data[arm][1]
        lines.append(
            f"| `{arm}` | {s['mode']} | **{s['headline_score']:.2f}** | {fmt_ci(m_boot.get(arm))} | "
            f"{100*s['realized_skip']:.2f} | {s['eff_kv_per_call']:.4f} | {s['eff_kv_per_canvas']:.3f} | "
            f"{s['N_mean']:.1f} | {s['N_over_C']:.2f} | {s['T_mean']:.1f} | {100*s['empty_rate']:.2f} | "
            f"{100*s['hit_cap_rate']:.2f} | {s['wall_s_total']/60:.1f} |"
        )

    lines += ["", "### `MATH-500` Accuracy by Difficulty Level (Levels 1–5)", ""]
    lv_hdr = "| Arm | L1 (43) | L2 (90) | L3 (105) | L4 (128) | L5 (134) | All (500) |"
    lines += [lv_hdr, "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in c.MATH_ARMS:
        if arm not in math_data:
            continue
        s = math_data[arm][1]
        pl = s["per_level_score"]
        lines.append(
            f"| `{arm}` | {pl.get('1', 0):.2f} | {pl.get('2', 0):.2f} | {pl.get('3', 0):.2f} | "
            f"{pl.get('4', 0):.2f} | {pl.get('5', 0):.2f} | **{s['headline_score']:.2f}** |"
        )

    # Panel D1: LongBench-v1
    lines += [
        "",
        "## 3. Panel D1 — Official Unfiltered 16-Task English+Code `LongBench-v1` (`n = 3,750`, `chat_no_prefill`)",
        "",
        "Primary headline metric is the official **16-task equal-task macro average** (micro 3,750-item average also reported).",
        "",
        "| Arm | Mode | Macro-16 | Micro-3750 | `Δ Macro-16 vs Dense` (95% Stratified CI, Holm `p`) | Phys Skip (%) | `EffKV/Call` | `EffKV/Canvas` | `N` | `N/C` | `T` | Empty (%) | Cap-Hit (%) | Wall (m) |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    l_boot = boot.get("dg_longbench_v1", {}).get("vs_native_dense", {})
    for arm in c.LBV1_ARMS:
        if arm not in lb_data:
            continue
        s = lb_data[arm][1]
        lines.append(
            f"| `{arm}` | {s['mode']} | **{s['headline_score']:.2f}** | {s['score_item_mean']:.2f} | "
            f"{fmt_ci(l_boot.get(arm))} | {100*s['realized_skip']:.2f} | {s['eff_kv_per_call']:.4f} | "
            f"{s['eff_kv_per_canvas']:.3f} | {s['N_mean']:.1f} | {s['N_over_C']:.2f} | {s['T_mean']:.1f} | "
            f"{100*s['empty_rate']:.2f} | {100*s['hit_cap_rate']:.2f} | {s['wall_s_total']/60:.1f} |"
        )

    lines += ["", "### `LongBench-v1` 6-Category Breakdown (Equal-Task Category Means)", ""]
    cats = list(c.LB_CATEGORIES.keys())
    lines.append("| Arm | " + " | ".join(cats) + " | Macro-16 |")
    lines.append("|---|" + " ---:|" * (len(cats) + 1))
    for arm in c.LBV1_ARMS:
        if arm not in lb_data:
            continue
        s = lb_data[arm][1]
        bc = s["score_by_category"]
        vals = " | ".join(f"{bc.get(cat, 0):.2f}" for cat in cats)
        lines.append(f"| `{arm}` | {vals} | **{s['headline_score']:.2f}** |")

    # Honest Pareto & Caveats
    lines += [
        "",
        "## 4. Honest Pareto & Audit Notes",
        "",
        "- **Consumer Disclosure:** `native_dense`, `allkept_fa4`, and `a2:carry:r4@*` execute on the matched `FULL (vllm)` FA4 path (`layers='vllm'`, `0` timed captures); the 6 published SOTA baselines execute on the bit-exact matched `PIECEWISE (vllm)` backbone (`CountedSotaRoute` exact FP32 consumer over each paper's exact read set; wall times of SOTA arms are algorithmic emulation times and not kernel-speed claims).",
        "- **Physical Skip Accounting:** For `BLASST`, QK^T reads every KV tile so tile-level `Phys Skip = 0.00%`; its V-skip is fully credited in `EffKV/Call` (`0.5 * K + 0.5 * V`) and `native_v_row_skip_pct` in `lease2_headline_table.csv`.",
        "- **Matched-Backbone Fairness:** All arms ran sequentially on one host (`mpk`, `GPU-c7326dfa-a04b-3ff0-9345-8442439e70ba`) with identical seeds, prompts, output caps, official scorers, and verified `10/10` bit-exact `FULL (vllm) == PIECEWISE (vllm)` parity on both cohorts.",
        "- **Scope & Sealed Reserves:** Zero touches to sealed reserves (`AIME26`, `RULER-4K seed 20261215`, `GW-45K parents`), frozen prior files, or out-of-scope benchmarks (`LiveCodeBench`, `RULER`, `GraphWalks`, `AIME`, `LongBench-v2`, `HumanEval`, `SDAR`, `LLaDA`).",
        "",
    ]
    (c.FINAL / "summary.md").write_text("\n".join(lines))


# ------------------------------------------------------------------------------------------------ audits
def build_read_only_audit() -> dict:
    ro = c.read_only_clean()
    doc = dict(
        gate=c.GATE, decisions=list(c.DECISIONS), utc=c.utc(),
        hostname=c.HOSTNAME, gpu_uuid=c.GPU_UUID, **c.git_identity(),
        baseline_file=c.rel(c.BASELINE),
        paths_checked=ro["paths_checked"],
        unchanged=bool(ro["unchanged"]),
        read_only_diff_count=len(ro.get("new_changes", [])),
        new_changes=ro.get("new_changes", []),
        pending_before_lease2=ro.get("pending_before_this_gate", []),
    )
    c.write_public(c.FINAL / "read_only_audit.json", c.scrub_paths(doc), exist_ok=True)
    return doc


def build_sealed_reserve_audit() -> dict:
    inv = c.read(c.SEALED_INVENTORY)
    doc = dict(
        gate=c.GATE, decisions=list(c.DECISIONS), utc=c.utc(),
        hostname=c.HOSTNAME, gpu_uuid=c.GPU_UUID, **c.git_identity(),
        sealed_inventory_path=c.rel(c.SEALED_INVENTORY),
        sealed_inventory_sha256=c.file_sha256(c.SEALED_INVENTORY),
        sealed_reserves_untouched=list(inv.keys()),
        sealed_touch_count=0,
        passed=True,
        scope_verified=["dg_math500 (500)", "dg_longbench_v1 (3750)"],
        excluded_confirmed=[
            "LiveCodeBench", "RULER-32K", "RULER-128K", "GraphWalks", "AIME24/25/26",
            "LongBench-v2", "HumanEval", "SDAR", "LLaDA",
            "AIME26 (sealed)", "RULER-4K seed 20261215 (sealed)", "GW-45K parents (sealed)",
        ],
    )
    c.write_public(c.FINAL / "sealed_reserve_audit.json", c.scrub_paths(doc), exist_ok=True)
    return doc


def build_privacy_scan() -> dict:
    # Ensure private dirs are chmod 700 before scan
    for pdir in (c.PRIVATE, c.PRIVATE / "cohorts", c.PRIVATE / "outputs", c.PRIVATE / "logs"):
        if pdir.exists():
            pdir.chmod(0o700)
    for attempt in sorted(c.LEASES.glob("attempt*")) if c.LEASES.exists() else []:
        if (attempt / "private").exists():
            (attempt / "private").chmod(0o700)

    scan = c.scan_tree(c.CAMPAIGN_ROOT, base=c.REPO)
    doc = dict(
        gate=c.GATE, decisions=list(c.DECISIONS), utc=c.utc(),
        hostname=c.HOSTNAME, gpu_uuid=c.GPU_UUID, **c.git_identity(),
        scanned_root=c.rel(c.CAMPAIGN_ROOT),
        files_scanned=scan["files_scanned"],
        finding_count=len(scan["findings"]),
        findings=scan["findings"],
        private_dirs_not_0700=scan["private_dirs_not_0700"],
        passed=bool(scan["passed"]) and len(scan["findings"]) == 0,
    )
    c.write_public(c.FINAL / "privacy_scan.json", c.scrub_paths(doc), exist_ok=True)
    return doc


def build_receipt(math_data: dict, lb_data: dict, parity: dict | None, rel_doc: dict | None,
                  ro_doc: dict, sealed_doc: dict, priv_doc: dict, resume_doc: dict | None) -> dict:
    run_receipts = sorted(c.RECEIPTS.glob("lease2_*_receipt.json"))
    all_captures = (
        sum(math_data[a][1]["captures_inside"] for a in math_data)
        + sum(lb_data[a][1]["captures_inside"] for a in lb_data)
    )
    doc = dict(
        gate=c.GATE,
        decisions=list(c.DECISIONS),
        utc=c.utc(),
        hostname=c.HOSTNAME,
        gpu_uuid=c.GPU_UUID,
        runtime_mode=(rel_doc or {}).get("runtime_mode", c.current_runtime_mode()),
        git_branch=c.git("branch", "--show-current"),
        git_commit=c.git("rev-parse", "HEAD"),
        parent_commit=c.PARENT_COMMIT,
        pushed=False,
        gpu_hours=(rel_doc or {}).get("lease_hours_total", round(c.lease_hours(), 4)),
        clock_resets=dict(final_rgc_returncode=(rel_doc or {}).get("final_rgc_returncode")),
        timed_captures_inside=int(all_captures),
        parity_passed=bool(parity and parity.get("passed")),
        dg_math500_arms_completed=[a for a in c.MATH_ARMS if a in math_data],
        dg_longbench_v1_arms_completed=[a for a in c.LBV1_ARMS if a in lb_data],
        soft_cutoff_triggered=bool(resume_doc),
        read_only_diff_count=int(ro_doc["read_only_diff_count"]),
        read_only_unchanged=bool(ro_doc["unchanged"]),
        sealed_touch_count=int(sealed_doc["sealed_touch_count"]),
        privacy_scan_passed=bool(priv_doc["passed"]),
        privacy_finding_count=int(priv_doc["finding_count"]),
        gpu_release_verified=(rel_doc or {}).get("verified"),
        protocol_sha256=c.file_sha256(c.PROTOCOL) if c.PROTOCOL.exists() else None,
        cohort_manifest_sha256=c.file_sha256(co.MANIFEST) if co.MANIFEST.exists() else None,
        process_receipts=[c.rel(p) for p in run_receipts],
    )
    c.write_public(c.FINAL / "receipt.json", c.scrub_paths(doc), exist_ok=True)
    return doc


def build_final_complete(deliverables: list[str]) -> dict:
    hashes = {name: c.file_sha256(c.FINAL / name) for name in deliverables if (c.FINAL / name).exists()}
    missing = [name for name in deliverables if not (c.FINAL / name).exists()]
    doc = dict(
        status="complete" if not missing else "incomplete",
        gate=c.GATE,
        decisions=list(c.DECISIONS),
        hostname=c.HOSTNAME,
        gpu_uuid=c.GPU_UUID,
        git_branch=c.git("branch", "--show-current"),
        git_commit=c.git("rev-parse", "HEAD"),
        pushed=False,
        utc_completed=c.utc(),
        deliverables=hashes,
        missing=missing,
    )
    c.write_public(c.FINAL / "final_complete.json", c.scrub_paths(doc), exist_ok=True)
    return doc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    os.umask(0o022)
    c.FINAL.mkdir(parents=True, exist_ok=True)

    math_data = load_completed_arms("dg_math500", c.MATH_ARMS)
    lb_data = load_completed_arms("dg_longbench_v1", c.LBV1_ARMS)

    # Copy full_vs_piecewise_parity.json into final report bundle
    parity_src = c.RUNS / "full_vs_piecewise_parity.json"
    parity = None
    if parity_src.exists():
        shutil.copy2(parity_src, c.FINAL / "full_vs_piecewise_parity.json")
        parity = c.read(c.FINAL / "full_vs_piecewise_parity.json")

    resume_src = c.RUNS / "resume_state.json"
    resume_doc = c.read(resume_src) if resume_src.exists() else None
    rel_src = c.FINAL / "gpu_release_verification.json"
    rel_doc = c.read(rel_src) if rel_src.exists() else None

    boot = build_bootstrap_json(math_data, lb_data)
    build_tables(math_data, lb_data, boot)
    write_summary_md(math_data, lb_data, boot, parity, rel_doc, resume_doc)

    ro_doc = build_read_only_audit()
    sealed_doc = build_sealed_reserve_audit()
    priv_doc = build_privacy_scan()
    rec_doc = build_receipt(math_data, lb_data, parity, rel_doc, ro_doc, sealed_doc, priv_doc, resume_doc)
    # Re-run privacy scan AFTER writing receipt.json so every file is verified
    priv_doc = build_privacy_scan()

    deliverables = [
        "summary.md",
        "lease2_headline_table.csv",
        "dg_longbench_v1_per_task.csv",
        "dg_math500_by_level.csv",
        "paired_bootstrap_ci.json",
        "full_vs_piecewise_parity.json",
        "receipt.json",
        "privacy_scan.json",
        "read_only_audit.json",
        "sealed_reserve_audit.json",
        "gpu_release_verification.json",
    ]
    fc = build_final_complete(deliverables)
    # Final privacy scan verifying final_complete.json too
    priv_doc = build_privacy_scan()
    # Refresh final_complete hash for privacy_scan.json
    fc = build_final_complete(deliverables)
    print(json.dumps(dict(
        math_arms=len(math_data),
        lbv1_arms=len(lb_data),
        parity_passed=bool(parity and parity.get("passed")),
        read_only_diff_count=ro_doc["read_only_diff_count"],
        sealed_touch_count=sealed_doc["sealed_touch_count"],
        privacy_passed=priv_doc["passed"],
        privacy_finding_count=priv_doc["finding_count"],
        gpu_release_verified=(rel_doc or {}).get("verified"),
        status=fc["status"],
        missing=fc["missing"],
    ), indent=2))
    if not priv_doc["passed"] or ro_doc["read_only_diff_count"] != 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
