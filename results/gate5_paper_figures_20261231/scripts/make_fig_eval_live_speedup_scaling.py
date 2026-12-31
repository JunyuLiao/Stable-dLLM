#!/usr/bin/env python3
"""Figure 3: Real 1755 MHz Live E2E Speedup Scaling, DG FULL Crossover L*, and Live-to-Composed Fidelity (6.75 x 2.35 in)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from matplotlib.lines import Line2D

from common import (
    AQUA,
    BLUE,
    GRID,
    INK,
    INK2,
    ORANGE,
    ensure_out_dir,
    plt,
    read_csv_rows,
    rel_repo,
    resolve_stage2_file,
    save,
    style_axes_clean,
    use_style,
)


def _panel_batched_live(ax, lv_rows: list[dict[str, str]]) -> dict[str, Any]:
    # Serving-batch configs at 95% arm (B=8 up to memory cap, B=4 at longest length)
    sdar_spec = [(8, 8192), (8, 16384), (8, 32768), (4, 65536)]
    llada_spec = [(8, 8192), (8, 16384), (8, 32768), (8, 65536), (4, 131072)]

    by_key = {
        (r["model"], int(r["batch"]), int(r["length"]), r["arm"]): r
        for r in lv_rows
    }

    sdar_pts = [(l / 1024.0, float(by_key[("sdar", b, l, "a4b:c2:r4@95")]["equal_step_speedup"]), b) for b, l in sdar_spec]
    llada_pts = [(l / 1024.0, float(by_key[("llada", b, l, "a4b:c2:r4@95")]["equal_step_speedup"]), b) for b, l in llada_spec]

    # Shade L < 16K dense-fallback zone (ERR-010 honesty)
    ax.axvspan(6.4, 16.0, color="#f6e7e5", alpha=0.85, zorder=0)
    ax.axvline(16.0, color="#cc8b86", lw=0.75, ls=(0, (2.5, 1.8)), zorder=1)
    ax.text(10.2, 1.49, "Dense\nfallback\n(<16K)", fontsize=5.7, color="#8f403a",
            ha="center", va="top", linespacing=1.05, zorder=2)

    ax.axhline(1.0, color="#9e9e9e", lw=0.75, ls=(0, (2.5, 1.8)), zorder=1)

    ax.plot([p[0] for p in sdar_pts], [p[1] for p in sdar_pts], color=BLUE, lw=1.8, marker="o",
            ms=4.5, mfc=BLUE, mec="white", mew=0.5, zorder=5, label="SDAR-8B (B=8/4)")
    ax.plot([p[0] for p in llada_pts], [p[1] for p in llada_pts], color=ORANGE, lw=1.8, marker="s",
            ms=4.3, mfc=ORANGE, mec="white", mew=0.5, zorder=5, label="LLaDA2.2 (B=8/4)")

    # Crisp callouts
    ax.annotate(f"{sdar_pts[0][1]:.2f}\u00d7", xy=(sdar_pts[0][0], sdar_pts[0][1]),
                xytext=(0, 6.5), textcoords="offset points", fontsize=5.8, color=BLUE, weight="bold", ha="center", va="bottom")
    ax.annotate(f"{llada_pts[0][1]:.2f}\u00d7", xy=(llada_pts[0][0], llada_pts[0][1]),
                xytext=(2, -9.5), textcoords="offset points", fontsize=5.8, color=ORANGE, weight="bold", ha="left", va="top")
    ax.annotate(f"{sdar_pts[2][1]:.2f}\u00d7", xy=(sdar_pts[2][0], sdar_pts[2][1]),
                xytext=(-4, 5), textcoords="offset points", fontsize=5.8, color=BLUE, weight="bold", ha="right")
    ax.annotate(f"{sdar_pts[3][1]:.2f}\u00d7\n(B=4)", xy=(sdar_pts[3][0], sdar_pts[3][1]),
                xytext=(-4, 2), textcoords="offset points", fontsize=5.7, color=BLUE, weight="bold", ha="right", linespacing=0.95)
    ax.annotate(f"{llada_pts[3][1]:.2f}\u00d7", xy=(llada_pts[3][0], llada_pts[3][1]),
                xytext=(0, -10.0), textcoords="offset points", fontsize=5.8, color=ORANGE, weight="bold", ha="center", va="top")
    ax.annotate(f"{llada_pts[4][1]:.2f}\u00d7\n(B=4)", xy=(llada_pts[4][0], llada_pts[4][1]),
                xytext=(-2, -14.5), textcoords="offset points", fontsize=5.7, color=ORANGE, weight="bold", ha="center", linespacing=0.95)

    ax.set_xscale("log", base=2)
    ax.set(xlim=(6.5, 165), ylim=(0.86, 1.56), yticks=[0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
    ax.set_xticks([8, 16, 32, 64, 128])
    ax.set_xticklabels(["8K", "16K", "32K", "64K", "128K"])
    ax.set_yticklabels([f"{y:.1f}\u00d7" for y in [0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]])
    ax.minorticks_off()
    ax.set_xlabel("Prompt length")
    ax.set_ylabel("Equal-step speedup vs. Dense")
    ax.set_title("(a) Batched live E2E (95% skip)", loc="left", pad=4.5, fontsize=7.2, weight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.92,
              fontsize=5.9, handlelength=1.35, handletextpad=0.35, borderpad=0.2)
    style_axes_clean(ax, xgrid=False, ygrid=True)
    return {
        "sdar_95": [{"length_k": l, "batch": b, "equal_step_speedup": s} for l, s, b in sdar_pts],
        "llada_95": [{"length_k": l, "batch": b, "equal_step_speedup": s} for l, s, b in llada_pts],
    }


def _panel_dg_scaling(ax, dg_rows: list[dict[str, str]]) -> dict[str, Any]:
    def series(layers: str, col: str) -> list[tuple[float, float]]:
        sub = [r for r in dg_rows if r["layers"] == layers and r["arm"] == "a2:carry:r4@95"]
        sub.sort(key=lambda r: int(r["length"]))
        return [(int(r["length"]) / 1024.0, float(r[col])) for r in sub]

    v_live = series("vllm", "live_equal_step_speedup")
    v_step = series("vllm", "equal_step_speedup")
    n_live = series("native", "live_equal_step_speedup")
    n_step = series("native", "equal_step_speedup")

    dark_teal = "#007360"
    # Shade L < 4K crossover boundary
    ax.axvspan(3.0, 4.0, color="#f6e7e5", alpha=0.85, zorder=0)
    ax.axvline(4.0, color="#009e7f", lw=0.75, ls=(0, (2.5, 1.8)), zorder=1)
    ax.text(4.45, 2.13, "$L^* \\leq 4\\mathrm{K}$", fontsize=6.1, color="#007360", weight="bold", ha="left", va="top")

    ax.axhline(1.0, color="#9e9e9e", lw=0.75, ls=(0, (2.5, 1.8)), zorder=1)

    # Native subtle dashed
    ax.plot([p[0] for p in n_step], [p[1] for p in n_step], color=dark_teal, lw=1.0, ls=(0, (2.6, 1.6)), alpha=0.75, zorder=3)
    ax.plot([p[0] for p in n_live], [p[1] for p in n_live], color=AQUA, lw=1.0, ls=(0, (2.6, 1.6)), alpha=0.85, zorder=3)

    # Primary vLLM solid
    ax.plot([p[0] for p in v_step], [p[1] for p in v_step], color=dark_teal, lw=1.75, marker="s",
            ms=3.8, mfc=dark_teal, mec="white", mew=0.45, zorder=5)
    ax.plot([p[0] for p in v_live], [p[1] for p in v_live], color=AQUA, lw=1.85, marker="o",
            ms=4.3, mfc=AQUA, mec="white", mew=0.45, zorder=6)

    # Clean non-overlapping right-side endpoint labels at 128K + 4K crossover callout
    ax.annotate(f"{n_step[-1][1]:.2f}\u00d7", xy=n_step[-1], xytext=(4, 0), textcoords="offset points",
                fontsize=5.55, color=dark_teal, ha="left", va="center", style="italic")
    ax.annotate(f"{v_step[-1][1]:.2f}\u00d7", xy=v_step[-1], xytext=(4, 0), textcoords="offset points",
                fontsize=5.75, color=dark_teal, weight="bold", ha="left", va="center")
    ax.annotate(f"{n_live[-1][1]:.2f}\u00d7", xy=n_live[-1], xytext=(4, 0), textcoords="offset points",
                fontsize=5.55, color="#008f73", ha="left", va="center", style="italic")
    ax.annotate(f"{v_live[-1][1]:.2f}\u00d7", xy=v_live[-1], xytext=(4, 0), textcoords="offset points",
                fontsize=5.75, color="#008f73", weight="bold", ha="left", va="center")
    ax.annotate(f"{v_live[0][1]:.2f}\u00d7", xy=v_live[0], xytext=(5, -8.5), textcoords="offset points",
                fontsize=5.65, color="#008f73", weight="bold")

    ax.set_xscale("log", base=2)
    ax.set(xlim=(3.1, 265), ylim=(0.90, 2.20), yticks=[1.0, 1.25, 1.5, 1.75, 2.0])
    ax.set_xticks([4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(["4K", "8K", "16K", "32K", "64K", "128K"])
    ax.set_yticklabels(["1.0\u00d7", "1.25\u00d7", "1.5\u00d7", "1.75\u00d7", "2.0\u00d7"])
    ax.minorticks_off()
    ax.set_xlabel("Prompt length")
    ax.set_title("(b) DiffusionGemma FULL (B=1, 95%)", loc="left", pad=4.5, fontsize=7.2, weight="bold")

    handles = [
        Line2D([], [], color=dark_teal, lw=1.6, marker="s", ms=3.5, label="Equal-step (vLLM)"),
        Line2D([], [], color=AQUA, lw=1.6, marker="o", ms=3.8, label="Live E2E (vLLM)"),
        Line2D([], [], color=INK2, lw=1.0, ls=(0, (2.6, 1.6)), label="Native layers"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.84), frameon=True,
              facecolor="white", edgecolor="none", framealpha=0.92,
              fontsize=5.6, handlelength=1.4, handletextpad=0.35, labelspacing=0.25, borderpad=0.2)
    style_axes_clean(ax, xgrid=False, ygrid=True)
    return {
        "vllm_live_4k_to_128k": v_live,
        "vllm_step_4k_to_128k": v_step,
        "native_live_128k": n_live[-1][1],
        "native_step_128k": n_step[-1][1],
    }


def _panel_fidelity(ax, lv_rows: list[dict[str, str]]) -> dict[str, Any]:
    # All >= 32K live configs for SDAR and LLaDA across 85%, 90%, 95% (exact ERR-001 closure)
    configs = [
        ("sdar", 1, 32768, "SDAR 1\u00d732K"),
        ("sdar", 4, 32768, "SDAR 4\u00d732K"),
        ("sdar", 8, 32768, "SDAR 8\u00d732K"),
        ("sdar", 4, 65536, "SDAR 4\u00d764K"),
        ("llada", 1, 32768, "LLaDA 1\u00d732K"),
        ("llada", 8, 32768, "LLaDA 8\u00d732K"),
        ("llada", 8, 65536, "LLaDA 8\u00d764K"),
        ("llada", 4, 131072, "LLaDA 4\u00d7128K"),
    ]
    by_key = {
        (r["model"], int(r["batch"]), int(r["length"]), r["arm"]): r
        for r in lv_rows
    }

    ax.axvspan(0.99, 1.02, color="#edf6f2", alpha=0.8, zorder=0)
    ax.axvline(1.0, color="#666666", lw=0.85, ls=(0, (2.5, 1.8)), zorder=1)

    y_pos = list(range(len(configs) - 1, -1, -1))
    sdar_vals, llada_vals, skips_95 = [], [], []

    for y, (m, b, l, label) in zip(y_pos, configs):
        color = BLUE if m == "sdar" else ORANGE
        r95 = by_key[(m, b, l, "a4b:c2:r4@95")]
        r90 = by_key[(m, b, l, "a4b:c2:r4@90")]
        r85 = by_key[(m, b, l, "a4b:c2:r4@85")]
        w95 = float(r95["W_over_composed"])
        w90 = float(r90["W_over_composed"])
        w85 = float(r85["W_over_composed"])
        skips_95.append(float(r95["realized_skip_sparse_steps"]))
        if m == "sdar":
            sdar_vals.extend([w85, w90, w95])
        else:
            llada_vals.extend([w85, w90, w95])

        # Stem from 1.00 to w95
        ax.plot([1.0, w95], [y, y], color=color, lw=1.2, alpha=0.75, zorder=2)
        # 85% and 90% subtle open circles
        ax.plot([w85, w90], [y, y], "o", ms=3.1, mfc="white", mec=color, mew=0.85, zorder=4)
        # 95% bold filled circle
        ax.plot([w95], [y], "o", ms=4.6, mfc=color, mec="white", mew=0.5, zorder=5)
        if max(w85, w90) > w95 + 0.008:
            # Place 95% value directly above filled dot so it never visually attaches to an open 85/90% dot
            ax.text(w95, y + 0.34, f"{w95:.3f}\u00d7", fontsize=5.35, color=INK, va="bottom", ha="center")
        else:
            ax.text(max(w85, w90, w95) + 0.0028, y, f"{w95:.3f}\u00d7", fontsize=5.5,
                    color=INK, va="center", ha="left")

    # Separator between SDAR and LLaDA
    ax.axhline(3.5, color="#dddddd", lw=0.65, ls="-", zorder=1)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([c[3] for c in configs], fontsize=5.85)
    ax.set(xlim=(0.992, 1.092), ylim=(-0.6, len(configs) - 0.35), xticks=[1.00, 1.02, 1.04, 1.06, 1.08])
    ax.set_xticklabels(["1.00\u00d7", "1.02\u00d7", "1.04\u00d7", "1.06\u00d7", "1.08\u00d7"])
    ax.set_xlabel("Live wall / composed time")
    ax.set_title("(c) Live-to-composed fidelity (\u226532K)", loc="left", pad=4.5, fontsize=7.2, weight="bold")

    ax.text(
        0.98, 0.96,
        f"Live skip @95%:\n{100*min(skips_95):.1f}\u2013{100*max(skips_95):.1f}%",
        transform=ax.transAxes,
        fontsize=5.55,
        color=INK2,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#d8d8d8", lw=0.5),
    )

    handles = [
        Line2D([], [], ls="", marker="o", ms=4.2, mfc=INK2, mec="white", mew=0.4, label="95% skip"),
        Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec=INK2, mew=0.85, label="85% / 90%"),
    ]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.72), frameon=True, facecolor="white", edgecolor="none",
              framealpha=0.92, fontsize=5.55, handlelength=0.9, handletextpad=0.3, borderpad=0.15)
    style_axes_clean(ax, xgrid=True, ygrid=False)
    return {
        "sdar_w_over_composed_range": [round(min(sdar_vals), 4), round(max(sdar_vals), 4)],
        "llada_w_over_composed_range": [round(min(llada_vals), 4), round(max(llada_vals), 4)],
        "live_skip_95_range_pct": [round(100 * min(skips_95), 2), round(100 * max(skips_95), 2)],
    }


def build(out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or ensure_out_dir()
    lv_csv = resolve_stage2_file("live_vs_composed_1755mhz.csv")
    dg_csv = resolve_stage2_file("dg_full_crossover_1755mhz.csv")
    lv_rows = read_csv_rows(lv_csv)
    dg_rows = read_csv_rows(dg_csv)

    use_style()
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(6.75, 2.35), gridspec_kw={"width_ratios": [1.05, 1.05, 1.02]}
    )

    meta = {
        "panel_a_batched_live": _panel_batched_live(ax_a, lv_rows),
        "panel_b_dg_scaling": _panel_dg_scaling(ax_b, dg_rows),
        "panel_c_fidelity": _panel_fidelity(ax_c, lv_rows),
    }

    fig.subplots_adjust(left=0.068, right=0.988, bottom=0.175, top=0.885, wspace=0.40)
    out_pdf = out_dir / "fig_eval_live_speedup_scaling.pdf"
    save(fig, str(out_pdf))
    plt.close(fig)
    return {
        "figure": "fig_eval_live_speedup_scaling",
        "pdf": rel_repo(out_pdf),
        "width_in": 6.75,
        "height_in": 2.35,
        "sources": [rel_repo(lv_csv), rel_repo(dg_csv)],
        "summary": meta,
    }


if __name__ == "__main__":
    build()
