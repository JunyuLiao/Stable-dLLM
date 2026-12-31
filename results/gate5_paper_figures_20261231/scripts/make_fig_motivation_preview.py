#!/usr/bin/env python3
"""Figure 7 (Bonus Preview): Motivation figure with explicit 95% x-axis tick on Panel (b) (3.25 x 1.62 in).

Exact polish preview of paper/scripts/make_fig_motivation.py closing GATE4C_PREFLIGHT_CHECKLIST.md §1.3,
written strictly inside results/gate5_paper_figures_20261231/figures/ (leaving paper/ untouched).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from common import (
    GRID,
    INK2,
    MODEL_COLOR,
    MOTIVATION_DRIFT_CSV,
    MOTIVATION_REPLAY_CSV,
    ensure_out_dir,
    plt,
    read_csv_rows,
    rel_repo,
    save,
    use_style,
)

MODEL_NAME = {"sdar": "SDAR", "llada": "LLaDA", "dg": "DiffusionGemma"}
LAST_STEP = 12  # later steps have only 2-4 surviving block states per model
CURVES = (
    ("sdar", "ruler32k", "-", 0.955),
    ("llada", "ruler32k", "-", 1.0),
    ("dg", "gw45k", "-", 1.0),
    ("dg", "gw90k", (0, (2.6, 1.6)), 1.05),
)
SKIPS = (50, 75, 85, 90, 95, 97)


def panel_drift(ax, data):
    for model in ("sdar", "llada", "dg"):
        r = [x for x in data if x["model"] == model and int(x["t"]) <= LAST_STEP]
        t = [int(x["t"]) for x in r]
        stale = [float(x["call0_jaccard_5pct_mean"]) for x in r]
        fresh = [float(x["r4_jaccard_5pct_mean"]) for x in r]
        c = MODEL_COLOR[model]
        ax.plot(t, fresh, color=c, lw=0.8, alpha=0.55, zorder=2)
        ax.plot(t, stale, color=c, lw=1.7, zorder=3, label=MODEL_NAME[model])
    ax.set(xlim=(0, LAST_STEP), ylim=(0.38, 1.12), xticks=range(0, 13, 4), yticks=[0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Denoising step within the block")
    ax.set_ylabel("Overlap with best tiles")
    ax.set_title("(a) Tiles drift within a block", loc="left", pad=10.5, x=-0.02)
    ax.text(12, 1.022, "refreshed every 4 steps", ha="right", va="bottom", fontsize=6.3, color=INK2)
    ax.text(12, 0.555, "first-step tiles, kept", ha="right", va="center", fontsize=6.3, color=INK2)
    h, l = ax.get_legend_handles_labels()
    ax.legend(
        h, l, loc="lower left", bbox_to_anchor=(-0.04, 0.985), ncol=3, frameon=False,
        handlelength=0.8, handletextpad=0.3, columnspacing=0.55, borderpad=0, fontsize=6.3,
    )


def panel_reject(ax, data):
    """One curve per model and input length, never pooled. X-axis is log(1/(1-skip)) with explicit 95 tick."""
    stale_vals = {}
    for model, cohort, ls, dodge in CURVES:
        r = {x["arm"]: x for x in data if x["model"] == model and x["cohort"] == cohort}
        c, base = MODEL_COLOR[model], "geo_fp8" if model != "dg" else "geo"
        pts = [r["allkept_fa4"]] + [r[f"{base}@{s}"] for s in SKIPS]
        x = [-math.log(1 - s / 100) for s in (0,) + SKIPS]
        y = [100 * float(p["false_reject"]) for p in pts]
        ax.plot(x, y, color=c, lw=1.5 if ls == "-" else 1.2, ls=ls, zorder=3)
        if ls == "-":
            ax.plot(x, y, "o", ms=2.6, color=c, zorder=3)
        stale = r["geo_fp8_stale@95" if model != "dg" else "geo@95:stale"]
        stale_y = 100 * float(stale["false_reject"])
        stale_vals[f"{model}_{cohort}"] = round(stale_y, 3)
        ax.plot(
            [-math.log(0.05) * dodge], [stale_y], "D", ms=4.0,
            mfc="white", mec=c, mew=1.1, zorder=5,
        )
    ax.set(xlim=(-0.08, 3.65), ylim=(-0.4, 16.8), yticks=[0, 5, 10, 15])
    # Explicit 95 tick directly beneath the stale-step-0 diamonds (closes checklist §1.3)
    tick_skips = (0, 50, 75, 90, 95, 97)
    ax.set_xticks([-math.log(1 - s / 100) for s in tick_skips])
    ax.set_xticklabels([str(s) for s in tick_skips])
    ax.set_xlabel("Tiles skipped (%)")
    ax.set_ylabel("Accepted tokens lost (%)")
    ax.set_title("(b) False rejections", loc="left", pad=10.5, x=-0.02)
    keys = [
        plt.Line2D([], [], ls="", marker="D", ms=3.6, mfc="white", mec=INK2, mew=1.0, label="first-step tiles, kept"),
        plt.Line2D([], [], color=MODEL_COLOR["dg"], lw=1.2, ls=(0, (2.2, 1.3)), label="90K"),
    ]
    ax.legend(
        handles=keys, loc="lower left", bbox_to_anchor=(-0.06, 0.985), ncol=2, frameon=False,
        handlelength=1.3, handletextpad=0.25, columnspacing=0.7, borderpad=0, fontsize=6.3,
    )
    return {"xticks_skips": list(tick_skips), "stale_95_false_reject_pct": stale_vals}


def build(out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or ensure_out_dir()
    drift_rows = read_csv_rows(MOTIVATION_DRIFT_CSV)
    replay_rows = read_csv_rows(MOTIVATION_REPLAY_CSV)

    use_style()
    fig, (l, r) = plt.subplots(1, 2, figsize=(3.25, 1.62), gridspec_kw={"width_ratios": [1.12, 1]})
    panel_drift(l, drift_rows)
    panel_b_meta = panel_reject(r, replay_rows)
    for ax in (l, r):
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=GRID, lw=0.5)
        ax.xaxis.labelpad = ax.yaxis.labelpad = 2
    fig.subplots_adjust(left=0.112, right=0.985, bottom=0.205, top=0.85, wspace=0.36)
    out_pdf = out_dir / "fig_motivation_preview.pdf"
    save(fig, str(out_pdf))
    plt.close(fig)
    return {
        "figure": "fig_motivation_preview",
        "pdf": rel_repo(out_pdf),
        "width_in": 3.25,
        "height_in": 1.62,
        "sources": [rel_repo(MOTIVATION_DRIFT_CSV), rel_repo(MOTIVATION_REPLAY_CSV)],
        "summary": panel_b_meta,
    }


if __name__ == "__main__":
    build()
