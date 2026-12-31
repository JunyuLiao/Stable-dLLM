#!/usr/bin/env python3
"""Figure 1: Official RULER Accuracy vs. Real 1755 MHz E2E Per-Canvas Speedup (6.75 x 3.85 in)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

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
    resolve_stage2_file,
    save,
    style_axes_clean,
    use_style,
)


def _panel_sdar_llada(
    ax,
    rows: list[dict[str, str]],
    model: str,
    batch: int,
    length: int,
    title: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    xticks: list[float],
    yticks: list[float],
    skip_offsets: dict[str, tuple[float, float, str, str]],
    sota_callouts: list[tuple[str, str, str, tuple[float, float], str, str]],
    show_ylabel: bool = False,
    show_xlabel: bool = False,
) -> dict[str, Any]:
    sub = [r for r in rows if r["model"] == model and int(r["batch"]) == batch and int(r["length"]) == length]
    mcolor = MODEL_COLOR[model]

    # Pick the stronger dense baseline (speedup == 1.000) as the canonical Dense anchor.
    dense_candidates = [r for r in sub if r["arm"] in ("native_dense", "dense_fused")]
    dense_row = max(dense_candidates, key=lambda r: float(r["per_canvas_speedup"]))

    stable_pts: list[tuple[str, float, float]] = []
    all_pts: list[tuple[float, float]] = []
    by_arm: dict[str, tuple[float, float]] = {}

    for r in sub:
        arm = r["arm"]
        if arm in ("native_dense", "dense_fused") and arm != dense_row["arm"]:
            continue
        x = float(r["per_canvas_speedup"])
        y = float(r["score"])
        by_arm[arm] = (x, y)
        all_pts.append((x, y))
        fam, var = parse_arm_family(arm)
        if fam == "stable_dllm":
            stable_pts.append((var, x, y))
        elif fam == "dense":
            plot_dense_star(ax, x, y)
        elif fam == "allkept":
            plot_allkept_marker(ax, x, y)
        else:
            plot_sota_point(ax, x, y, fam, var)

    # Sort Stable-dLLM points by skip rate 85 -> 90 -> 95
    stable_pts.sort(key=lambda t: int(t[0]))
    sx = [p[1] for p in stable_pts]
    sy = [p[2] for p in stable_pts]
    ax.plot(sx, sy, color=mcolor, lw=1.9, zorder=7)
    ax.plot(sx, sy, "o", ms=5.0, mfc=mcolor, mec="white", mew=0.6, zorder=8)

    for skip, px, py in stable_pts:
        dx, dy, ha, va = skip_offsets[skip]
        ax.annotate(
            f"{skip}%",
            xy=(px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.2,
            weight="bold",
            color=mcolor,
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
    ax.axvline(1.0, color="#c8c8c8", lw=0.75, ls=(0, (2.2, 1.8)), zorder=1)
    ax.axhline(float(dense_row["score"]), color="#d2d2d2", lw=0.65, ls=(0, (2.2, 1.8)), zorder=1)

    ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks)
    ax.set_xticklabels([f"{t:.1f}\u00d7" if t % 1 else f"{int(t)}.0\u00d7" for t in xticks])
    ax.set_title(title, loc="left", pad=4.5, fontsize=7.2, weight="bold")
    if show_ylabel:
        ax.set_ylabel("RULER score (%)")
    if show_xlabel:
        ax.set_xlabel("E2E per-canvas speedup vs. Dense")
    style_axes_clean(ax, xgrid=True, ygrid=True)
    return {
        "dense_score": float(dense_row["score"]),
        "stable_dllm": {s: {"speedup": x, "score": y} for s, x, y in stable_pts},
        "n_points": len(all_pts),
    }


def _panel_dg(
    ax,
    rows: list[dict[str, str]],
    cell: str,
    title: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    xticks: list[float],
    yticks: list[float],
    skip_offsets: dict[str, tuple[float, float, str, str]],
    sota_callouts: list[tuple[str, str, str, tuple[float, float], str, str]],
    show_ylabel: bool = False,
    show_xlabel: bool = False,
) -> dict[str, Any]:
    sub = [r for r in rows if r["cell"] == cell]
    mcolor = AQUA

    dense_row = [r for r in sub if r["arm"] == "native_dense"][0]
    stable_pts: list[tuple[str, float, float]] = []
    all_pts: list[tuple[float, float]] = []
    by_arm: dict[str, tuple[float, float]] = {}

    for r in sub:
        arm = r["arm"]
        x = float(r["vllm_per_canvas_speedup"])
        y = float(r["score"])
        by_arm[arm] = (x, y)
        all_pts.append((x, y))
        fam, var = parse_arm_family(arm)
        if fam == "stable_dllm":
            stable_pts.append((var, x, y))
        elif fam == "dense":
            plot_dense_star(ax, x, y, zorder=7)
        elif fam == "allkept":
            # All-kept FA4 sits within 0.003x of Dense on DG; draw slightly behind as crisp ring
            plot_allkept_marker(ax, x, y, zorder=5, ms=5.8)
        else:
            # On DG 32K, blasst@cal95 equals blasst@paper_cal70 identically; plot open marker slightly larger so both read
            if cell == "32K" and arm == "sota:blasst@cal95":
                plot_sota_point(ax, x, y, fam, var, zorder=3, ms_scale=1.22)
            else:
                plot_sota_point(ax, x, y, fam, var, zorder=4)

    stable_pts.sort(key=lambda t: int(t[0]))
    sx = [p[1] for p in stable_pts]
    sy = [p[2] for p in stable_pts]
    ax.plot(sx, sy, color=mcolor, lw=1.9, zorder=7)
    ax.plot(sx, sy, "o", ms=5.0, mfc=mcolor, mec="white", mew=0.6, zorder=8)

    for skip, px, py in stable_pts:
        dx, dy, ha, va = skip_offsets[skip]
        ax.annotate(
            f"{skip}%",
            xy=(px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.2,
            weight="bold",
            color="#00896e",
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
    ax.axvline(1.0, color="#c8c8c8", lw=0.75, ls=(0, (2.2, 1.8)), zorder=1)
    ax.axhline(float(dense_row["score"]), color="#d2d2d2", lw=0.65, ls=(0, (2.2, 1.8)), zorder=1)

    ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks)
    ax.set_xticklabels([f"{t:.1f}\u00d7" if t % 1 else f"{int(t)}.0\u00d7" for t in xticks])
    ax.set_title(title, loc="left", pad=4.5, fontsize=7.2, weight="bold")
    if show_ylabel:
        ax.set_ylabel("RULER score (%)")
    if show_xlabel:
        ax.set_xlabel("E2E per-canvas speedup vs. Dense")
    style_axes_clean(ax, xgrid=True, ygrid=True)
    return {
        "dense_score": float(dense_row["score"]),
        "stable_dllm": {s: {"speedup": x, "score": y} for s, x, y in stable_pts},
        "n_points": len(all_pts),
    }


def _panel_legend(ax):
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0.02, 0.96, "Method & Frontier Key", fontsize=7.0, weight="bold", color=INK, va="top")

    # Section 1: Ours & Dense controls
    h_ours = [
        Line2D([], [], color=BLUE, lw=1.8, marker="o", ms=4.5, mfc=BLUE, mec="white", mew=0.5, label="Stable-dLLM (SDAR-8B)"),
        Line2D([], [], color=ORANGE, lw=1.8, marker="o", ms=4.5, mfc=ORANGE, mec="white", mew=0.5, label="Stable-dLLM (LLaDA2.2)"),
        Line2D([], [], color=AQUA, lw=1.8, marker="o", ms=4.5, mfc=AQUA, mec="white", mew=0.5, label="Stable-dLLM (DiffGemma)"),
        Line2D([], [], ls="", marker="*", ms=7.0, mfc=INK, mec="white", mew=0.3, label="Dense baseline (1.0\u00d7)"),
        Line2D([], [], ls="", marker="s", ms=4.3, mfc="white", mec=INK, mew=0.95, label="All-kept FA4 control"),
        Line2D([], [], color="#b0bcc9", lw=1.1, ls=(0, (3.0, 2.0)), label="Pareto frontier (up-right)"),
    ]
    leg1 = ax.legend(
        handles=h_ours,
        loc="upper left",
        bbox_to_anchor=(-0.02, 0.89),
        frameon=False,
        fontsize=6.05,
        handlelength=1.4,
        handletextpad=0.42,
        labelspacing=0.28,
        borderpad=0.1,
    )
    ax.add_artist(leg1)

    # Divider line
    ax.plot([0.02, 0.98], [0.40, 0.40], color="#dddddd", lw=0.6)
    ax.text(0.02, 0.365, "Published baselines\n(filled: paper; open: matched 95%)",
            fontsize=5.8, color=INK2, va="top", style="italic", linespacing=1.08)

    h_sota = [
        Line2D(
            [], [], ls="",
            marker=SOTA_STYLE[fam]["marker"],
            ms=SOTA_STYLE[fam]["ms"] * 0.92,
            mfc=SOTA_STYLE[fam]["color"],
            mec="white", mew=0.4,
            label=SOTA_LABEL[fam],
        )
        for fam in SOTA_FAMILIES
    ]
    ax.legend(
        handles=h_sota,
        loc="upper left",
        bbox_to_anchor=(-0.02, 0.22),
        ncol=2,
        frameon=False,
        fontsize=6.05,
        handlelength=1.05,
        handletextpad=0.32,
        columnspacing=0.85,
        labelspacing=0.28,
        borderpad=0.1,
    )


def build(out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or ensure_out_dir()
    sl_csv = resolve_stage2_file("pareto_e2e_sdar_llada_1755mhz.csv")
    dg_csv = resolve_stage2_file("pareto_e2e_dg_1755mhz.csv")
    sl_rows = read_csv_rows(sl_csv)
    dg_rows = read_csv_rows(dg_csv)

    use_style()
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 3.85))
    (ax_a, ax_b, ax_c), (ax_d, ax_e, ax_f) = axes

    meta = {}
    meta["panel_a_sdar_32k"] = _panel_sdar_llada(
        ax_a, sl_rows, "sdar", 8, 32768,
        title="(a) SDAR-8B \u00b7 RULER-32K (B=8)",
        xlim=(0.12, 1.50), ylim=(28.0, 72.0),
        xticks=[0.2, 0.6, 1.0, 1.4], yticks=[30, 40, 50, 60, 70],
        skip_offsets={
            "85": (-3, 5.5, "center", "bottom"),
            "90": (-2, -10.0, "center", "top"),
            "95": (2, 5.5, "center", "bottom"),
        },
        sota_callouts=[
            ("sota:flashblock@tau2", "FlashBlock", SOTA_STYLE["flashblock"]["color"], (5, 0), "left", "center"),
            ("sota:risa@paper_def", "RISA", SOTA_STYLE["risa"]["color"], (5, 0), "left", "center"),
            ("sota:mage@paper_k1024_d2", "MAGE", SOTA_STYLE["mage"]["color"], (5, -1), "left", "center"),
            ("sota:blasst@paper_cal70", "BLASST", SOTA_STYLE["blasst"]["color"], (-4, 4), "right", "bottom"),
        ],
        show_ylabel=True, show_xlabel=False,
    )

    meta["panel_b_llada_32k"] = _panel_sdar_llada(
        ax_b, sl_rows, "llada", 8, 32768,
        title="(b) LLaDA2.2-mini \u00b7 RULER-32K (B=8)",
        xlim=(0.25, 1.35), ylim=(81.5, 92.6),
        xticks=[0.4, 0.7, 1.0, 1.3], yticks=[82, 85, 88, 91],
        skip_offsets={
            "85": (1, -9.5, "center", "top"),
            "90": (5, -6, "left", "top"),
            "95": (-4, 4.5, "right", "bottom"),
        },
        sota_callouts=[
            ("sota:risa@paper_def", "RISA", SOTA_STYLE["risa"]["color"], (5, 0), "left", "center"),
            ("sota:step_dllm@nom95", "Step-dLLM", SOTA_STYLE["step_dllm"]["color"], (5, 0), "left", "center"),
            ("sota:blasst@paper_cal70", "BLASST", SOTA_STYLE["blasst"]["color"], (-4, 4), "right", "bottom"),
        ],
        show_ylabel=False, show_xlabel=False,
    )

    meta["panel_c_dg_32k"] = _panel_dg(
        ax_c, dg_rows, "32K",
        title="(c) DiffGemma-26B \u00b7 RULER-32K (B=1)",
        xlim=(0.91, 1.32), ylim=(84.5, 92.2),
        xticks=[0.9, 1.0, 1.1, 1.2, 1.3], yticks=[85, 87, 89, 91],
        skip_offsets={
            "85": (-4, 5.5, "right", "bottom"),
            "90": (1, -9.5, "center", "top"),
            "95": (0, 5.5, "center", "bottom"),
        },
        sota_callouts=[
            ("sota:sparse_d@nom95", "SparseD (95%)", SOTA_STYLE["sparse_d"]["color"], (5, 0), "left", "center"),
            ("sota:blasst@paper_cal70", "BLASST", SOTA_STYLE["blasst"]["color"], (-6, 5.0), "right", "bottom"),
            ("sota:step_dllm@nom95", "Step-dLLM", SOTA_STYLE["step_dllm"]["color"], (5, -2), "left", "center"),
        ],
        show_ylabel=False, show_xlabel=False,
    )

    meta["panel_d_llada_128k"] = _panel_sdar_llada(
        ax_d, sl_rows, "llada", 4, 131072,
        title="(d) LLaDA2.2-mini \u00b7 RULER-128K (B=4)",
        xlim=(0.30, 1.54), ylim=(79.5, 91.0),
        xticks=[0.4, 0.7, 1.0, 1.3], yticks=[80, 83, 86, 89],
        skip_offsets={
            "85": (-6, -2.5, "right", "center"),
            "90": (-2, 5.0, "center", "bottom"),
            "95": (5, 3.0, "left", "bottom"),
        },
        sota_callouts=[
            ("sota:blasst@paper_cal70", "BLASST", SOTA_STYLE["blasst"]["color"], (5, 3), "left", "bottom"),
            ("sota:risa@paper_def", "RISA", SOTA_STYLE["risa"]["color"], (5, -1), "left", "center"),
            ("sota:step_dllm@nom95", "Step-dLLM", SOTA_STYLE["step_dllm"]["color"], (5, 0), "left", "center"),
        ],
        show_ylabel=True, show_xlabel=True,
    )

    meta["panel_e_dg_128k"] = _panel_dg(
        ax_e, dg_rows, "128K",
        title="(e) DiffGemma-26B \u00b7 RULER-128K (B=1)",
        xlim=(0.70, 1.93), ylim=(69.0, 94.2),
        xticks=[0.8, 1.0, 1.2, 1.4, 1.6, 1.8], yticks=[70, 75, 80, 85, 90],
        skip_offsets={
            "85": (-4, 4.5, "right", "bottom"),
            "90": (5, -9.0, "left", "top"),
            "95": (-2, 5.0, "center", "bottom"),
        },
        sota_callouts=[
            ("sota:risa@paper_def", "RISA", SOTA_STYLE["risa"]["color"], (5, 0), "left", "center"),
            ("sota:blasst@cal95", "BLASST (95%)", SOTA_STYLE["blasst"]["color"], (-4, -10.5), "center", "top"),
            ("sota:step_dllm@nom95", "Step-dLLM", SOTA_STYLE["step_dllm"]["color"], (5, -2), "left", "center"),
        ],
        show_ylabel=False, show_xlabel=True,
    )

    _panel_legend(ax_f)

    fig.subplots_adjust(left=0.068, right=0.988, bottom=0.105, top=0.935, wspace=0.22, hspace=0.33)
    out_pdf = out_dir / "fig_eval_pareto_ruler.pdf"
    save(fig, str(out_pdf))
    plt.close(fig)
    return {
        "figure": "fig_eval_pareto_ruler",
        "pdf": rel_repo(out_pdf),
        "width_in": 6.75,
        "height_in": 3.85,
        "sources": [rel_repo(sl_csv), rel_repo(dg_csv)],
        "summary": meta,
    }


if __name__ == "__main__":
    build()
