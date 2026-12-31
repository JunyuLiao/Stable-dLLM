#!/usr/bin/env python3
"""Figure 6: LongBench-v1 Per-Task Breakdown at 95% Skip + Universal k_min Floor Ablation (6.75 x 3.35 in)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from common import (
    AQUA,
    BLUE,
    INK,
    INK2,
    ORANGE,
    STAGE1B_KMIN_CSV,
    ensure_out_dir,
    plt,
    read_csv_rows,
    rel_repo,
    resolve_stage2_bundle_file,
    save,
    style_axes_clean,
    use_style,
)

TASK_DISPLAY = {
    "narrativeqa": "NarrativeQA",
    "qasper": "Qasper",
    "multifieldqa_en": "MultiFieldQA",
    "hotpotqa": "HotpotQA",
    "2wikimqa": "2WikiMQA",
    "musique": "MuSiQue",
    "gov_report": "GovReport",
    "qmsum": "QMSum",
    "multi_news": "MultiNews",
    "trec": "TREC",
    "triviaqa": "TriviaQA",
    "samsum": "SAMSum",
    "passage_count": "PassageCount",
    "passage_retrieval_en": "PassageRetr.",
    "lcc": "LCC (code)",
    "repobench-p": "RepoBench-P",
}

CAT_SHORT = {
    "Single-Doc QA": "Single-QA",
    "Multi-Doc QA": "Multi-QA",
    "Summarization": "Summ.",
    "Few-Shot Learning": "Few-Shot",
    "Synthetic": "Synth.",
    "Code": "Code",
}


def build(out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or ensure_out_dir()
    l1_task_csv = resolve_stage2_bundle_file("lease1", "longbench_v1_per_task.csv")
    l2_task_csv = resolve_stage2_bundle_file("lease2", "dg_longbench_v1_per_task.csv")
    l1_head_csv = resolve_stage2_bundle_file("lease1", "lease1_headline_table.csv")
    l2_head_csv = resolve_stage2_bundle_file("lease2", "lease2_headline_table.csv")

    l1_tasks = read_csv_rows(l1_task_csv)
    l2_tasks = read_csv_rows(l2_task_csv)
    l1_head = read_csv_rows(l1_head_csv)
    l2_head = read_csv_rows(l2_head_csv)
    kmin_rows = read_csv_rows(STAGE1B_KMIN_CSV)

    # Extract ordered 16 LongBench-v1 tasks & per-task deltas at 95% skip
    task_rows_dg = [r for r in l2_tasks if not r["task"].startswith(("CAT::", "MACRO", "MICRO"))]
    tasks = [r["task"] for r in task_rows_dg]
    cats = [r["category"] for r in task_rows_dg]

    def l1_delta(panel: str) -> dict[str, float]:
        dense = {r["task"]: float(r["score"]) for r in l1_tasks if r["panel"] == panel and r["arm"] == "native_dense"}
        s95 = {r["task"]: float(r["score"]) for r in l1_tasks if r["panel"] == panel and r["arm"] == "a4b:c2:r4@95"}
        return {t: s95[t] - dense[t] for t in tasks}

    sdar_d = l1_delta("sdar_longbench_v1")
    llada_d = l1_delta("llada_longbench_v1")
    dg_d = {r["task"]: float(r["a2:carry:r4@95"]) - float(r["native_dense"]) for r in task_rows_dg}

    # Macro-16 summary row from official headline tables
    sdar_macro = float([r for r in l1_head if r["panel"] == "sdar_longbench_v1" and r["arm"] == "a4b:c2:r4@95"][0]["delta_vs_dense_pp"])
    llada_macro = float([r for r in l1_head if r["panel"] == "llada_longbench_v1" and r["arm"] == "a4b:c2:r4@95"][0]["delta_vs_dense_pp"])
    dg_macro = float([r for r in l2_head if r["panel"] == "dg_longbench_v1" and r["arm"] == "a2:carry:r4@95"][0]["delta_vs_dense_pp"])

    mat = np.zeros((len(tasks) + 1, 3))
    for i, t in enumerate(tasks):
        mat[i, 0] = sdar_d[t]
        mat[i, 1] = llada_d[t]
        mat[i, 2] = dg_d[t]
    mat[-1, :] = [sdar_macro, llada_macro, dg_macro]

    use_style()
    fig = plt.figure(figsize=(6.75, 3.42))
    outer = GridSpec(
        1, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.34,
        left=0.195, right=0.985, bottom=0.125, top=0.875,
    )
    ax_hm = fig.add_subplot(outer[0, 0])
    inner_r = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[1.72, 1.0], hspace=0.17)
    ax_acc = fig.add_subplot(inner_r[0, 0])
    ax_lat = fig.add_subplot(inner_r[1, 0], sharex=ax_acc)

    # --- Panel (a): Diverging Heatmap (RdBu: red=drop, white=0, blue=gain) ---
    im = ax_hm.imshow(mat, cmap="RdBu", vmin=-6.0, vmax=6.0, aspect="auto", interpolation="nearest")

    # Crisp white cell gridlines
    for y in np.arange(0.5, len(tasks), 1.0):
        ax_hm.axhline(y, color="white", lw=0.65)
    for x in (0.5, 1.5):
        ax_hm.axvline(x, color="white", lw=0.9)

    # Category separators & left-margin category tags
    cat_runs: list[tuple[str, int, int]] = []
    start = 0
    for i in range(1, len(cats) + 1):
        if i == len(cats) or cats[i] != cats[start]:
            cat_runs.append((cats[start], start, i - 1))
            if i < len(cats):
                ax_hm.axhline(i - 0.5, color=INK, lw=0.75)
            start = i
    # Bold separator above Macro-16 row
    ax_hm.axhline(len(tasks) - 0.5, color=INK, lw=1.25)

    for cat_name, i0, i1 in cat_runs:
        mid = 0.5 * (i0 + i1)
        ax_hm.text(-1.62, mid, CAT_SHORT[cat_name], ha="right", va="center",
                   fontsize=5.4, color=INK2, style="italic", clip_on=False)

    # Annotate every cell with exact delta; dagger on DG code tasks
    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            v = mat[r_i, c_i]
            is_dg_code = (c_i == 2 and r_i < len(tasks) and tasks[r_i] in ("lcc", "repobench-p"))
            txt = f"{v:+.1f}" + ("\u2020" if is_dg_code else "")
            if abs(v) < 0.05:
                txt = "0.0"
            tcolor = "white" if abs(v) > 3.6 else INK
            weight = "bold" if r_i == len(tasks) else "normal"
            ax_hm.text(c_i, r_i, txt, ha="center", va="center", fontsize=5.75, color=tcolor, weight=weight)

    ax_hm.set_xticks([0, 1, 2])
    ax_hm.set_xticklabels(["SDAR-8B", "LLaDA2.2", "DiffGemma"], fontsize=6.4, weight="bold")
    ax_hm.xaxis.tick_top()
    ax_hm.tick_params(axis="x", length=0, pad=2.5)

    row_labels = [TASK_DISPLAY[t] for t in tasks] + ["Macro-16"]
    ax_hm.set_yticks(range(len(row_labels)))
    ax_hm.set_yticklabels(row_labels, fontsize=5.9)
    ax_hm.get_yticklabels()[-1].set_fontweight("bold")
    ax_hm.tick_params(axis="y", length=0, pad=2.5)

    for spine in ax_hm.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#999999")
        spine.set_linewidth(0.6)

    # Compact horizontal colorbar below heatmap
    cbar = fig.colorbar(im, ax=ax_hm, orientation="horizontal", fraction=0.042, pad=0.045, aspect=28)
    cbar.set_ticks([-6, -3, 0, 3, 6])
    cbar.set_ticklabels(["\u22126", "\u22123", "0", "+3", "+6 pp"])
    cbar.ax.tick_params(labelsize=5.7, length=1.8, pad=1.5)
    cbar.outline.set_linewidth(0.5)

    ax_hm.set_title("(a) LongBench-v1 per-task \u0394 vs. Dense (95% skip)",
                    loc="left", pad=16.5, x=-0.38, fontsize=7.2, weight="bold")
    fig.text(
        0.022, 0.016,
        "\u2020DG Code lift reflects fewer preambles before code fences; 14 non-code tasks match dense (48.24 vs. 48.27).",
        fontsize=5.45, color=INK2, style="italic",
    )

    # --- Panel (b): Universal k_min Floor Ablation (Dev, 95% Skip) ---
    kmins = [0, 1024, 1536, 2048]
    kx = np.arange(len(kmins))

    def get_k_series(model: str) -> tuple[list[float], list[float], list[float]]:
        sub = {
            int(r["k_min"]): r
            for r in kmin_rows
            if r["model"] == model and r["cohort"] == "lbv1_exposed_dev" and r["skip_pct"] == "95"
        }
        d_all = [float(sub[k]["delta_all_vs_dense_pp"]) for k in kmins]
        d_code = [float(sub[k]["delta_code_vs_dense_pp"]) for k in kmins]
        base_ms = float(sub[0]["step_ms_32k"])
        ovh_pct = [100.0 * (float(sub[k]["step_ms_32k"]) - base_ms) / base_ms for k in kmins]
        return d_all, d_code, ovh_pct

    sdar_all, sdar_code, sdar_ovh = get_k_series("sdar")
    llada_all, _, llada_ovh = get_k_series("llada")
    dg_all, _, dg_ovh = get_k_series("dg")

    # Highlight chosen k_min = 1536 (index 2) across both sub-panels
    for ax in (ax_acc, ax_lat):
        ax.axvspan(1.78, 2.22, color="#e6f4ef", alpha=0.95, zorder=0)
        ax.axvline(2.0, color="#009e7f", lw=0.75, ls=(0, (2.5, 1.8)), zorder=1)

    ax_acc.axhline(0.0, color="#9e9e9e", lw=0.75, ls=(0, (2.6, 1.8)), zorder=1)
    ax_acc.plot(kx, sdar_all, color=BLUE, lw=1.75, marker="o", ms=4.2, mec="white", mew=0.45,
                zorder=5, label="SDAR-8B (overall)")
    ax_acc.plot(kx, sdar_code, color=BLUE, lw=1.2, ls=(0, (2.8, 1.6)), marker="o", ms=3.5,
                mfc="white", mec=BLUE, mew=0.9, zorder=4, label="SDAR-8B (code)")
    ax_acc.plot(kx, llada_all, color=ORANGE, lw=1.75, marker="s", ms=4.0, mec="white", mew=0.45,
                zorder=5, label="LLaDA2.2 (overall)")
    ax_acc.plot(kx, dg_all, color=AQUA, lw=1.75, marker="^", ms=4.6, mec="white", mew=0.45,
                zorder=5, label="DiffGemma (overall)")

    ax_acc.text(2.0, 7.35, "Chosen $k_{\\min}=1536$", fontsize=5.65, color="#007560",
                weight="bold", ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.12", fc="#e6f4ef", ec="none", alpha=0.92), zorder=6)

    ax_acc.set(xlim=(-0.25, 3.28), ylim=(-8.6, 7.7), yticks=[-8, -4, 0, 4])
    ax_acc.set_yticklabels(["\u22128", "\u22124", "0", "+4"])
    ax_acc.set_ylabel("Dev \u0394 vs. Dense (pp)")
    ax_acc.set_title("(b) Floor $k_{\\min}$ ablation (dev, 95% skip)", loc="left", pad=22.5, fontsize=7.2, weight="bold")
    ax_acc.tick_params(labelbottom=False)
    ax_acc.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=2, frameon=False,
                  fontsize=5.45, handlelength=1.4, handletextpad=0.32, columnspacing=0.9, labelspacing=0.18, borderpad=0.05)
    style_axes_clean(ax_acc, xgrid=False, ygrid=True)

    # Bottom sub-panel: 32K step latency overhead (%)
    ax_lat.axhline(0.0, color="#9e9e9e", lw=0.7, ls="-", zorder=1)
    ax_lat.plot(kx, sdar_ovh, color=BLUE, lw=1.6, marker="o", ms=4.0, mec="white", mew=0.45, zorder=5)
    ax_lat.plot(kx, llada_ovh, color=ORANGE, lw=1.6, marker="s", ms=3.8, mec="white", mew=0.45, zorder=4)
    ax_lat.plot(kx, dg_ovh, color=AQUA, lw=1.6, marker="^", ms=4.3, mec="white", mew=0.45, zorder=3)

    ax_lat.annotate("0.00% overhead\nat 32K\u2013128K", xy=(2.0, 0.0), xytext=(1.02, 2.75),
                    fontsize=5.5, color="#007560", weight="bold", ha="center", va="center", linespacing=1.0,
                    arrowprops=dict(arrowstyle="->", color="#007560", lw=0.65, shrinkA=1, shrinkB=2.5))
    ax_lat.annotate(f"+{sdar_ovh[-1]:.1f}%", xy=(3.0, sdar_ovh[-1]), xytext=(-6, 1),
                    textcoords="offset points", fontsize=5.5, color=BLUE, weight="bold", ha="right", va="center")
    ax_lat.annotate(f"+{llada_ovh[-1]:.1f}%", xy=(3.0, llada_ovh[-1]), xytext=(-4, -7.5),
                    textcoords="offset points", fontsize=5.5, color=ORANGE, weight="bold", ha="right", va="top")

    ax_lat.set_xticks(kx)
    ax_lat.set_xticklabels(["0", "1024", "1536", "2048"])
    ax_lat.set(ylim=(-0.55, 5.2), yticks=[0, 2, 4])
    ax_lat.set_yticklabels(["0%", "+2%", "+4%"])
    ax_lat.set_xlabel("Minimum kept tokens $k_{\\min}$")
    ax_lat.set_ylabel("32K latency\noverhead")
    style_axes_clean(ax_lat, xgrid=False, ygrid=True)

    out_pdf = out_dir / "fig_eval_task_breakdown_and_kmin.pdf"
    save(fig, str(out_pdf))
    plt.close(fig)
    return {
        "figure": "fig_eval_task_breakdown_and_kmin",
        "pdf": rel_repo(out_pdf),
        "width_in": 6.75,
        "height_in": 3.42,
        "sources": [
            rel_repo(l1_task_csv),
            rel_repo(l2_task_csv),
            rel_repo(l1_head_csv),
            rel_repo(l2_head_csv),
            rel_repo(STAGE1B_KMIN_CSV),
        ],
        "summary": {
            "n_longbench_tasks": len(tasks),
            "macro16_delta_pp_95": {"sdar": sdar_macro, "llada": llada_macro, "dg": dg_macro},
            "kmin_sweep_95": {
                "kmins": kmins,
                "sdar_delta_all": sdar_all,
                "sdar_delta_code": sdar_code,
                "llada_delta_all": llada_all,
                "dg_delta_all": dg_all,
                "sdar_32k_overhead_pct": [round(x, 3) for x in sdar_ovh],
                "llada_32k_overhead_pct": [round(x, 3) for x in llada_ovh],
                "dg_32k_overhead_pct": [round(x, 3) for x in dg_ovh],
            },
        },
    }


if __name__ == "__main__":
    build()
