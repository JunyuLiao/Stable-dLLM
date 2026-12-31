#!/usr/bin/env python3
"""Figure 4: Official External Kernel Benchmark at 1755 MHz (6.75 x 2.30 in)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.lines import Line2D

from common import (
    BLUE,
    INK,
    INK2,
    ORANGE,
    SOTA_STYLE,
    ensure_out_dir,
    plt,
    read_csv_rows,
    rel_repo,
    resolve_stage2_file,
    save,
    style_axes_clean,
    use_style,
)

CELL_ORDER = [
    ("sdar_8x32768", "SDAR\n8\u00d732K", "sdar", "32K"),
    ("sdar_4x65536", "SDAR\n4\u00d764K", "sdar", "64K"),
    ("llada_8x32768", "LLaDA\n8\u00d732K", "llada", "32K"),
    ("llada_4x131072", "LLaDA\n4\u00d7128K", "llada", "128K"),
]
SKIPS = ("0.7", "0.9", "0.95")
SKIP_LBL = {"0.7": "70", "0.9": "90", "0.95": "95"}


def build(out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or ensure_out_dir()
    kern_csv = resolve_stage2_file("official_kernels_1755mhz.csv")
    rows = read_csv_rows(kern_csv)

    # Canonical 8 calls-per-graph measurements (1 layer, locked 1755 MHz)
    by_key = {
        (r["cell"], r["skip"], r["kernel"]): float(r["us"])
        for r in rows
        if r["calls_per_graph"] == "8" and r["skip"] in SKIPS
    }

    use_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(6.75, 2.32), gridspec_kw={"width_ratios": [1.58, 1.0]}
    )

    # --- Panel (a): Grouped bar chart across all 12 real-overlap cells ---
    mage_color = SOTA_STYLE["mage"]["color"]
    sparsed_color = SOTA_STYLE["sparse_d"]["color"]

    xs = []
    vs_mage = []
    vs_sparsed = []
    skip_ticks = []
    group_centers = []
    group_dividers = []

    cursor = 0.0
    for gi, (cell, glabel, model, _) in enumerate(CELL_ORDER):
        g_xs = []
        for s in SKIPS:
            ours = by_key[(cell, s, "ours_real")]
            mg = by_key[(cell, s, "mage_triton")]
            sp = by_key[(cell, s, "sparsed_flex")]
            xs.append(cursor)
            g_xs.append(cursor)
            vs_mage.append(mg / ours)
            vs_sparsed.append(sp / ours)
            skip_ticks.append(SKIP_LBL[s])
            cursor += 1.0
        group_centers.append((sum(g_xs) / len(g_xs), glabel, model))
        if gi < len(CELL_ORDER) - 1:
            group_dividers.append(cursor - 0.15)
            cursor += 0.70

    x_arr = np.array(xs)
    bw = 0.37
    bars_m = ax_a.bar(x_arr - bw / 2, vs_mage, width=bw, color=mage_color, edgecolor="white",
                      linewidth=0.4, zorder=3, label="vs. official MAGE Triton")
    bars_s = ax_a.bar(x_arr + bw / 2, vs_sparsed, width=bw, color=sparsed_color, edgecolor="white",
                      linewidth=0.4, zorder=3, label="vs. official SparseD FlexAttention")

    ax_a.axhline(1.0, color=INK, lw=0.8, ls=(0, (2.6, 1.8)), zorder=4)
    for div in group_dividers:
        ax_a.axvline(div, color="#e0e0e0", lw=0.65, ls="-", zorder=1)

    # Subtle top numeric labels on SparseD peaks & MAGE min/max to stay crisp without clutter
    for bar, val in zip(bars_m, vs_mage):
        ax_a.text(bar.get_x() + bar.get_width() / 2, val + 0.07, f"{val:.2f}",
                  ha="center", va="bottom", fontsize=4.8, color=mage_color, rotation=90)
    for bar, val in zip(bars_s, vs_sparsed):
        ax_a.text(bar.get_x() + bar.get_width() / 2, val + 0.07, f"{val:.2f}",
                  ha="center", va="bottom", fontsize=4.8, color=sparsed_color, rotation=90)

    # Group labels cleanly at top of each cluster
    for cx, glabel, model in group_centers:
        ax_a.text(cx, 5.95, glabel, ha="center", va="top", fontsize=5.8,
                  weight="bold", color=BLUE if model == "sdar" else ORANGE, linespacing=1.0)

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(skip_ticks, fontsize=5.9)
    ax_a.set(xlim=(-0.65, xs[-1] + 0.65), ylim=(0, 6.12), yticks=[0, 1, 2, 3, 4, 5])
    ax_a.set_yticklabels(["0\u00d7", "1\u00d7", "2\u00d7", "3\u00d7", "4\u00d7", "5\u00d7"])
    ax_a.set_xlabel("Skip rate (%) within each geometry")
    ax_a.set_ylabel("FoldedSparse speedup (1 layer)")
    ax_a.set_title("(a) Real decode head-map overlap (12/12 wins)", loc="left", pad=4.5, fontsize=7.2, weight="bold")
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.82), frameon=True, facecolor="white",
                edgecolor="none", framealpha=0.92, fontsize=5.8, handlelength=1.1, handletextpad=0.35, borderpad=0.2)
    style_axes_clean(ax_a, xgrid=False, ygrid=True)

    # --- Panel (b): Real Decode Overlap vs. Synthetic Independent Random Maps (vs. MAGE Triton) ---
    skip_x = np.array([0.0, 1.0, 2.0])
    regimes = [
        ("ours_shared", "Shared map (upper bound)", "#7f8c8d", (0, (1.8, 1.4)), 1.15),
        ("ours_real", "Real decode overlap", "#1b64be", "-", 1.9),
        ("ours_independent", "Independent random maps", "#c93b6b", (0, (3.2, 1.8)), 1.5),
    ]

    ax_b.axhspan(0.55, 1.0, color="#f6e7e5", alpha=0.85, zorder=0)
    ax_b.axhline(1.0, color=INK, lw=0.8, ls=(0, (2.6, 1.8)), zorder=2)
    ax_b.text(2.26, 0.59, "MAGE Triton faster", fontsize=5.45, color="#8f403a",
              ha="right", va="bottom", style="italic")

    regime_summary: dict[str, dict[str, list[float]]] = {}
    dodges = [-0.10, -0.035, 0.035, 0.10]

    for kname, rlabel, rcol, rls, rlw in regimes:
        means = []
        regime_summary[kname] = {}
        for si, s in enumerate(SKIPS):
            vals = []
            for ci, (cell, _, model, tag) in enumerate(CELL_ORDER):
                ratio = by_key[(cell, s, "mage_triton")] / by_key[(cell, s, kname)]
                vals.append(ratio)
                mcol = BLUE if model == "sdar" else ORANGE
                is_long = tag in ("64K", "128K")
                ax_b.plot(
                    skip_x[si] + dodges[ci],
                    ratio,
                    marker="o" if model == "sdar" else "s",
                    ms=3.3,
                    mfc=mcol if not is_long else "white",
                    mec=mcol,
                    mew=0.85,
                    alpha=0.88 if kname != "ours_shared" else 0.55,
                    zorder=5,
                )
            regime_summary[kname][s] = [round(v, 4) for v in vals]
            means.append(float(np.mean(vals)))
        ax_b.plot(skip_x, means, color=rcol, lw=rlw, ls=rls, zorder=4, label=rlabel)

    ax_b.set_xticks(skip_x)
    ax_b.set_xticklabels(["70%", "90%", "95%"])
    ax_b.set(xlim=(-0.32, 2.32), ylim=(0.55, 3.25), yticks=[0.8, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax_b.set_yticklabels(["0.8\u00d7", "1.0\u00d7", "1.5\u00d7", "2.0\u00d7", "2.5\u00d7", "3.0\u00d7"])
    ax_b.set_xlabel("Skip rate")
    ax_b.set_ylabel("Speedup vs. MAGE Triton")
    ax_b.set_title("(b) Real overlap vs. random maps", loc="left", pad=4.5, fontsize=7.2, weight="bold")

    # Compact dual legend: regimes (top-right) + geometry markers cleanly in middle-left whitespace
    leg_reg = ax_b.legend(
        loc="upper right",
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
        fontsize=5.5, handlelength=1.45, handletextpad=0.35, labelspacing=0.23, borderpad=0.18,
    )
    ax_b.add_artist(leg_reg)

    pt_keys = [
        Line2D([], [], ls="", marker="o", ms=3.2, mfc=BLUE, mec=BLUE, label="SDAR 32K"),
        Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec=BLUE, mew=0.85, label="SDAR 64K"),
        Line2D([], [], ls="", marker="s", ms=3.1, mfc=ORANGE, mec=ORANGE, label="LLaDA 32K"),
        Line2D([], [], ls="", marker="s", ms=3.1, mfc="white", mec=ORANGE, mew=0.85, label="LLaDA 128K"),
    ]
    ax_b.legend(
        handles=pt_keys,
        loc="center left",
        bbox_to_anchor=(0.01, 0.50),
        ncol=2,
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.9,
        fontsize=5.05, handlelength=0.8, handletextpad=0.22, columnspacing=0.5, labelspacing=0.2, borderpad=0.14,
    )
    style_axes_clean(ax_b, xgrid=False, ygrid=True)

    fig.subplots_adjust(left=0.068, right=0.988, bottom=0.175, top=0.885, wspace=0.27)
    out_pdf = out_dir / "fig_eval_official_kernels.pdf"
    save(fig, str(out_pdf))
    plt.close(fig)
    return {
        "figure": "fig_eval_official_kernels",
        "pdf": rel_repo(out_pdf),
        "width_in": 6.75,
        "height_in": 2.32,
        "sources": [rel_repo(kern_csv)],
        "summary": {
            "calls_per_graph": 8,
            "n_real_overlap_cells": len(vs_mage),
            "vs_mage_real_range": [round(min(vs_mage), 4), round(max(vs_mage), 4)],
            "vs_sparsed_real_range": [round(min(vs_sparsed), 4), round(max(vs_sparsed), 4)],
            "regimes_vs_mage": regime_summary,
        },
    }


if __name__ == "__main__":
    build()
