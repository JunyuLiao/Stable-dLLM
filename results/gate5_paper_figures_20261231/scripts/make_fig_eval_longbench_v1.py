#!/usr/bin/env python3
"""Figure 2: Official Full 16-Task LongBench-v1 (3,750 Items) Across All 3 Models (6.75 x 2.35 in)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from matplotlib.lines import Line2D

from common import (
    AQUA,
    BLUE,
    INK,
    INK2,
    MODEL_COLOR,
    ORANGE,
    SOTA_FAMILIES,
    SOTA_LABEL,
    SOTA_STYLE,
    draw_pareto_step,
    ensure_out_dir,
    parse_arm_family,
    plot_allkept_marker,
    plot_dense_star,
    plot_sota_point,
    plt,
    read_csv_rows,
    rel_repo,
    resolve_stage2_bundle_file,
    save,
    style_axes_clean,
    use_style,
)


def _plot_lb_panel(
    ax,
    rows: list[dict[str, str]],
    model: str,
    score_col: str,
    title: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    xticks: list[float],
    yticks: list[float],
    skip_offsets: dict[str, tuple[float, float, str, str]],
    sota_callouts: list[tuple[str, str, str, tuple[float, float], str, str]],
    show_ylabel: bool = False,
    dg_dagger: bool = False,
) -> dict[str, Any]:
    mcolor = MODEL_COLOR[model]
    dense_row = [r for r in rows if r["arm"] == "native_dense"][0]
    dense_kv = float(dense_row["eff_kv_per_canvas"])
    dense_score = float(dense_row[score_col])

    stable_pts: list[tuple[str, float, float]] = []
    all_pts: list[tuple[float, float]] = []
    by_arm: dict[str, tuple[float, float]] = {}

    for r in rows:
        arm = r["arm"]
        kv_red = dense_kv / float(r["eff_kv_per_canvas"])
        score = float(r[score_col])
        by_arm[arm] = (kv_red, score)
        all_pts.append((kv_red, score))
        fam, var = parse_arm_family(arm)
        if fam == "stable_dllm":
            stable_pts.append((var, kv_red, score))
        elif fam == "dense":
            plot_dense_star(ax, kv_red, score, zorder=7)
        elif fam == "allkept":
            plot_allkept_marker(ax, kv_red, score, zorder=5, ms=5.6)
        else:
            plot_sota_point(ax, kv_red, score, fam, var, zorder=4)

    stable_pts.sort(key=lambda t: int(t[0]))
    sx = [p[1] for p in stable_pts]
    sy = [p[2] for p in stable_pts]
    ax.plot(sx, sy, color=mcolor, lw=1.9, zorder=7)
    ax.plot(sx, sy, "o", ms=4.8, mfc=mcolor, mec="white", mew=0.6, zorder=8)

    label_color = "#00896e" if model == "dg" else mcolor
    for skip, px, py in stable_pts:
        dx, dy, ha, va = skip_offsets[skip]
        txt = f"{skip}%" + ("\u2020" if (dg_dagger and skip == "95") else "")
        ax.annotate(
            txt,
            xy=(px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.1,
            weight="bold",
            color=label_color,
            ha=ha,
            va=va,
            zorder=9,
        )

    for arm_key, label, color, (dx, dy), ha, va in sota_callouts:
        if arm_key in by_arm:
            px, py = by_arm[arm_key]
            ax.annotate(
                label,
                xy=(px, py),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=5.8,
                color=color,
                ha=ha,
                va=va,
                zorder=8,
            )

    draw_pareto_step(ax, all_pts, xlim[0], ylim[0])
    ax.axhline(dense_score, color="#b5b5b5", lw=0.75, ls=(0, (2.6, 1.8)), zorder=1)
    ax.axvline(1.0, color="#d6d6d6", lw=0.65, ls=(0, (2.2, 1.8)), zorder=1)

    ax.set_xscale("log", base=2)
    ax.set(xlim=xlim, ylim=ylim, yticks=yticks)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{int(t)}\u00d7" if t == int(t) else f"{t:.1f}\u00d7" for t in xticks])
    ax.minorticks_off()
    ax.set_title(title, loc="left", pad=4.0, fontsize=7.2, weight="bold")
    ax.set_xlabel("KV-read reduction vs. Dense")
    if show_ylabel:
        ax.set_ylabel("LongBench-v1 score (%)")
    style_axes_clean(ax, xgrid=True, ygrid=True)

    if dg_dagger:
        ax.text(
            0.98, 0.04,
            "\u202014 non-code tasks: 48.24\u201348.40 vs. 48.27 dense",
            transform=ax.transAxes,
            fontsize=5.4,
            color=INK2,
            ha="right",
            va="bottom",
            style="italic",
        )

    return {
        "dense_score": dense_score,
        "dense_eff_kv_per_canvas": dense_kv,
        "stable_dllm": {s: {"kv_reduction": x, "score": y} for s, x, y in stable_pts},
        "n_points": len(all_pts),
    }


def build(out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or ensure_out_dir()
    l1_csv = resolve_stage2_bundle_file("lease1", "lease1_headline_table.csv")
    l2_csv = resolve_stage2_bundle_file("lease2", "lease2_headline_table.csv")
    l1_rows = read_csv_rows(l1_csv)
    l2_rows = read_csv_rows(l2_csv)

    sdar_rows = [r for r in l1_rows if r["panel"] == "sdar_longbench_v1"]
    llada_rows = [r for r in l1_rows if r["panel"] == "llada_longbench_v1"]
    dg_rows = [r for r in l2_rows if r["panel"] == "dg_longbench_v1"]

    use_style()
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(6.75, 2.38))

    meta = {}
    meta["sdar_longbench_v1"] = _plot_lb_panel(
        ax_a, sdar_rows, "sdar", "score",
        title="(a) SDAR-8B (3,750 items)",
        xlim=(0.88, 7.6), ylim=(34.5, 47.0),
        xticks=[1, 1.5, 2, 3, 4, 6], yticks=[36, 39, 42, 45],
        skip_offsets={
            "85": (-5, 5.5, "right", "bottom"),
            "90": (-1, 12.5, "center", "bottom"),
            "95": (5, 5.5, "left", "bottom"),
        },
        sota_callouts=[
            ("sota:sparse_d@nom95", "SparseD (95%)", SOTA_STYLE["sparse_d"]["color"], (-4, 5.5), "right", "bottom"),
            ("sota:flashblock@tau2", "FlashBlock", SOTA_STYLE["flashblock"]["color"], (-5, 0), "right", "center"),
            ("sota:step_dllm@nom95", "Step-dLLM", SOTA_STYLE["step_dllm"]["color"], (-5, -2), "right", "top"),
        ],
        show_ylabel=True,
    )

    meta["llada_longbench_v1"] = _plot_lb_panel(
        ax_b, llada_rows, "llada", "score",
        title="(b) LLaDA2.2-mini (3,750 items)",
        xlim=(0.88, 11.4), ylim=(42.2, 49.3),
        xticks=[1, 2, 4, 8], yticks=[43, 45, 47, 49],
        skip_offsets={
            "85": (-6, 4.5, "right", "bottom"),
            "90": (-1, 10.5, "center", "bottom"),
            "95": (5, 4.5, "left", "bottom"),
        },
        sota_callouts=[
            ("sota:sparse_d@nom95", "SparseD (95%)", SOTA_STYLE["sparse_d"]["color"], (-4, 5.5), "right", "bottom"),
            ("sota:step_dllm@nom95", "Step-dLLM (95%)", SOTA_STYLE["step_dllm"]["color"], (-5, -1), "right", "center"),
            ("sota:flashblock@tau2", "FlashBlock", SOTA_STYLE["flashblock"]["color"], (-5, -3), "right", "top"),
        ],
        show_ylabel=False,
    )

    meta["dg_longbench_v1"] = _plot_lb_panel(
        ax_c, dg_rows, "dg", "headline_score",
        title="(c) DiffusionGemma-26B (3,750 items)",
        xlim=(0.88, 6.0), ylim=(47.15, 48.96),
        xticks=[1, 1.5, 2, 3, 4.5], yticks=[47.4, 47.8, 48.2, 48.6],
        skip_offsets={
            "85": (-5, 4.5, "right", "bottom"),
            "90": (-1, 7.5, "center", "bottom"),
            "95": (4, -8.5, "left", "top"),
        },
        sota_callouts=[
            ("sota:blasst@paper_cal70", "BLASST", SOTA_STYLE["blasst"]["color"], (4, 3), "left", "bottom"),
            ("sota:step_dllm@paper_d4", "Step-dLLM", SOTA_STYLE["step_dllm"]["color"], (4, -2), "left", "top"),
            ("sota:mage@paper_k1024_d5", "MAGE", SOTA_STYLE["mage"]["color"], (4, 2), "left", "bottom"),
        ],
        show_ylabel=False,
        dg_dagger=True,
    )

    # Clean shared horizontal top legend (2 compact rows)
    row1 = [
        Line2D([], [], color=INK2, lw=1.8, marker="o", ms=4.5, mfc=INK2, mec="white", mew=0.5,
               label="Stable-dLLM (85\u219295%, model color)"),
        Line2D([], [], ls="", marker="*", ms=7.0, mfc=INK, mec="white", mew=0.3, label="Dense"),
        Line2D([], [], ls="", marker="s", ms=4.2, mfc="white", mec=INK, mew=0.9, label="All-kept FA4"),
        Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec=INK2, mew=1.0, label="Open: matched 95%"),
    ]
    row2 = [
        Line2D([], [], ls="", marker=SOTA_STYLE[f]["marker"], ms=SOTA_STYLE[f]["ms"] * 0.9,
               mfc=SOTA_STYLE[f]["color"], mec="white", mew=0.4, label=SOTA_LABEL[f])
        for f in SOTA_FAMILIES
    ]

    fig.legend(
        handles=row1,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=4,
        frameon=False,
        fontsize=6.2,
        handlelength=1.4,
        handletextpad=0.35,
        columnspacing=1.1,
        borderpad=0.05,
    )
    fig.legend(
        handles=row2,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.915),
        ncol=6,
        frameon=False,
        fontsize=6.2,
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=1.1,
        borderpad=0.05,
    )

    fig.subplots_adjust(left=0.068, right=0.988, bottom=0.175, top=0.765, wspace=0.22)
    out_pdf = out_dir / "fig_eval_longbench_v1.pdf"
    save(fig, str(out_pdf))
    plt.close(fig)
    return {
        "figure": "fig_eval_longbench_v1",
        "pdf": rel_repo(out_pdf),
        "width_in": 6.75,
        "height_in": 2.38,
        "sources": [rel_repo(l1_csv), rel_repo(l2_csv)],
        "summary": meta,
    }


if __name__ == "__main__":
    build()
