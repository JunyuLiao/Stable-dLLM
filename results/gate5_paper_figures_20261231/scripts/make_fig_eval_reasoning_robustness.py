#!/usr/bin/env python3
"""Figure 5: Track 2 Math & Code Reasoning Robustness Below L* (6.75 x 2.48 in)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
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
    ensure_out_dir,
    parse_arm_family,
    plot_dense_star,
    plt,
    read_csv_rows,
    read_json,
    rel_repo,
    resolve_stage2_bundle_file,
    save,
    style_axes_clean,
    use_style,
)


def _lookup_ci_vs_dense(ci_json: dict[str, Any], panel: str, arm: str) -> tuple[float, float] | None:
    p = ci_json["panels"][panel]
    for entry in p.get("tests", []) + p.get("described", []):
        if entry["arm"] == arm and entry["versus"] == "native_dense":
            return (float(entry["ci_lo"]), float(entry["ci_hi"]))
    return None


def _plot_model_shaped_point(ax, x: float, y: float, fam: str, color: str, zorder: int = 4, ms_scale: float = 1.0):
    if fam == "stable_dllm":
        ax.plot(x, y, "o", ms=5.1 * ms_scale, mfc=color, mec="white", mew=0.6, zorder=zorder)
    else:
        st = SOTA_STYLE[fam]
        ax.plot(
            x, y,
            marker=st["marker"], ms=st["ms"] * 0.92 * ms_scale, ls="",
            mfc=color, mec="white", mew=0.45, alpha=0.82,
            zorder=zorder,
        )


def build(out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or ensure_out_dir()
    l1_csv = resolve_stage2_bundle_file("lease1", "lease1_headline_table.csv")
    l2_csv = resolve_stage2_bundle_file("lease2", "lease2_headline_table.csv")
    lcb_dg_csv = resolve_stage2_bundle_file("lease3b", "dg_lcb_v6_complete_table.csv")
    l1_ci_json = resolve_stage2_bundle_file("lease1", "paired_bootstrap_ci.json")
    l3b_ci_json = resolve_stage2_bundle_file("lease3b", "paired_bootstrap_ci.json")

    l1_rows = read_csv_rows(l1_csv)
    l2_rows = read_csv_rows(l2_csv)
    lcb_dg_rows = read_csv_rows(lcb_dg_csv)
    l1_ci = read_json(l1_ci_json)
    l3b_ci = read_json(l3b_ci_json)

    use_style()
    fig = plt.figure(figsize=(6.75, 2.52))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.08, 1.0], wspace=0.25,
                     left=0.072, right=0.988, bottom=0.165, top=0.775)
    ax_a = fig.add_subplot(outer[0, 0])
    inner_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[1.48, 1.0], hspace=0.12)
    ax_b_dg = fig.add_subplot(inner_b[0, 0])
    ax_b_ll = fig.add_subplot(inner_b[1, 0], sharex=ax_b_dg)

    # --- Panel (a): MATH-500 (500 items, All 3 Models) ---
    ax_a.axhline(0.0, color="#9e9e9e", lw=0.8, ls=(0, (2.6, 1.8)), zorder=1)
    plot_dense_star(ax_a, 0.0, 0.0, zorder=7, ms=7.4)

    math_summary: dict[str, Any] = {}
    y_floor = -5.2

    def plot_math_model(rows: list[dict[str, str]], model: str, panel_name: str, skip_is_pct: bool):
        color = MODEL_COLOR[model]
        for r in rows:
            arm = r["arm"]
            if arm == "native_dense":
                continue
            fam, _ = parse_arm_family(arm)
            skip_pct = float(r["realized_skip_pct"]) if skip_is_pct else 100.0 * float(r["realized_skip"])
            delta = float(r["delta_vs_dense_pp"])

            if delta < y_floor:
                # Candid off-scale indicator at bottom margin (SDAR FlashBlock = -32.8 pp)
                ax_a.plot(skip_pct, y_floor + 0.35, marker="v", ms=4.8, mfc=color, mec="white", mew=0.45, zorder=6)
                ax_a.annotate(
                    f"FlashBlock ({delta:.1f} pp \u2193)",
                    xy=(skip_pct, y_floor + 0.35),
                    xytext=(5, 0),
                    textcoords="offset points",
                    fontsize=5.5,
                    color=color,
                    va="center",
                    ha="left",
                    style="italic",
                )
                continue

            if fam == "stable_dllm":
                if skip_is_pct:
                    ci_lo, ci_hi = float(r["ci95_lo_pp"]), float(r["ci95_hi_pp"])
                else:
                    ci = _lookup_ci_vs_dense(l1_ci, panel_name, arm)
                    assert ci is not None
                    ci_lo, ci_hi = ci
                ax_a.errorbar(
                    [skip_pct], [delta],
                    yerr=[[delta - ci_lo], [ci_hi - delta]],
                    fmt="none", ecolor=color, elinewidth=1.1, capsize=2.2, capthick=0.9, alpha=0.85, zorder=6,
                )
                _plot_model_shaped_point(ax_a, skip_pct, delta, fam, color, zorder=8, ms_scale=1.08)
                math_summary[model] = {
                    "skip_pct": round(skip_pct, 2),
                    "delta_pp": round(delta, 2),
                    "ci95": [round(ci_lo, 2), round(ci_hi, 2)],
                }
            else:
                _plot_model_shaped_point(ax_a, skip_pct, delta, fam, color, zorder=4)

    plot_math_model([r for r in l1_rows if r["panel"] == "sdar_math500"], "sdar", "sdar_math500", False)
    plot_math_model([r for r in l1_rows if r["panel"] == "llada_math500"], "llada", "llada_math500", False)
    plot_math_model([r for r in l2_rows if r["panel"] == "dg_math500"], "dg", "dg_math500", True)

    # Concise callouts anchored cleanly above each arm's upper 95% CI cap (zero bar or line crossings)
    ax_a.annotate("SDAR @50", xy=(math_summary["sdar"]["skip_pct"], math_summary["sdar"]["ci95"][1]),
                  xytext=(0, 3.5), textcoords="offset points", fontsize=5.55, weight="bold", color=BLUE, ha="center", va="bottom")
    ax_a.annotate("LLaDA @50", xy=(math_summary["llada"]["skip_pct"], math_summary["llada"]["ci95"][1]),
                  xytext=(0, 3.5), textcoords="offset points", fontsize=5.55, weight="bold", color=ORANGE, ha="center", va="bottom")
    ax_a.annotate("DG @50", xy=(math_summary["dg"]["skip_pct"], math_summary["dg"]["ci95"][1]),
                  xytext=(2, 3.5), textcoords="offset points", fontsize=5.55, weight="bold", color="#00896e", ha="center", va="bottom")

    ax_a.set(xlim=(-2.5, 55.5), ylim=(y_floor, 5.2), xticks=[0, 10, 20, 30, 40, 50], yticks=[-4, -2, 0, 2, 4])
    ax_a.set_xticklabels(["0%", "10%", "20%", "30%", "40%", "50%"])
    ax_a.set_yticklabels(["\u22124", "\u22122", "0", "+2", "+4"])
    ax_a.set_xlabel("Realized physical tile skip (%)")
    ax_a.set_ylabel("Accuracy \u0394 vs. Dense (pp)")
    ax_a.set_title("(a) MATH-500 (500 items, all 3 models)", loc="left", pad=4.5, fontsize=7.2, weight="bold")
    style_axes_clean(ax_a, xgrid=True, ygrid=True)

    # --- Panel (b) Top: DiffusionGemma LiveCodeBench v6 (175 items) ---
    dg_dense = [r for r in lcb_dg_rows if r["arm"] == "native_dense"][0]
    dg_dense_score = float(dg_dense["score"])
    dg_dense_kv = float(dg_dense["eff_kv_per_canvas"])

    # Compute exact rounding-noise scale from FlashBlock zero-reuse flips (24/175)
    fb_row = [r for r in lcb_dg_rows if r["arm"] == "sota:flashblock@tau2"][0]
    fb_flips = int(fb_row["gained_vs_dense"]) + int(fb_row["lost_vs_dense"])
    n_lcb = int(fb_row["items"])
    noise_pp = 100.0 * math.sqrt(fb_flips) / n_lcb

    ax_b_dg.axhspan(dg_dense_score - noise_pp, dg_dense_score + noise_pp, color="#edf2f7", alpha=0.9, zorder=0)
    ax_b_dg.axhline(dg_dense_score, color="#9e9e9e", lw=0.75, ls=(0, (2.6, 1.8)), zorder=1)
    ax_b_dg.axvline(1.0, color="#d6d6d6", lw=0.65, ls=(0, (2.2, 1.8)), zorder=1)

    dg_stable_pts = []
    dg_by_arm = {}
    for r in lcb_dg_rows:
        arm = r["arm"]
        kv_red = dg_dense_kv / float(r["eff_kv_per_canvas"])
        sc = float(r["score"])
        dg_by_arm[arm] = (kv_red, sc)
        fam, var = parse_arm_family(arm)
        if fam == "dense":
            plot_dense_star(ax_b_dg, kv_red, sc, zorder=7, ms=7.2)
        elif fam == "stable_dllm":
            ci = _lookup_ci_vs_dense(l3b_ci, "dg_lcb_v6", arm)
            assert ci is not None
            delta = sc - dg_dense_score
            ax_b_dg.errorbar(
                [kv_red], [sc],
                yerr=[[delta - ci[0]], [ci[1] - delta]],
                fmt="none", ecolor=AQUA, elinewidth=1.1, capsize=2.2, capthick=0.9, alpha=0.9, zorder=6,
            )
            dg_stable_pts.append((var, kv_red, sc, ci))
        else:
            _plot_model_shaped_point(ax_b_dg, kv_red, sc, fam, AQUA, zorder=4)

    dg_stable_pts.sort(key=lambda t: int(t[0]))
    ax_b_dg.plot([p[1] for p in dg_stable_pts], [p[2] for p in dg_stable_pts], color=AQUA, lw=1.7, zorder=7)
    for var, px, py, _ in dg_stable_pts:
        _plot_model_shaped_point(ax_b_dg, px, py, "stable_dllm", AQUA, zorder=8)
        off = (6, 4) if var == "50" else (-6, 5)
        ha = "left" if var == "50" else "right"
        ax_b_dg.annotate(f"@{var}%", xy=(px, py), xytext=off, textcoords="offset points",
                         fontsize=5.7, weight="bold", color="#00896e", ha=ha, va="bottom")

    # Candid callouts on RISA & BLASST (65.7%) cleanly left of @50% CI bar + rounding-noise band in bottom-left whitespace
    ax_b_dg.annotate("RISA / BLASST (65.7%)", xy=dg_by_arm["sota:risa@paper_def"],
                     xytext=(-8, 9), textcoords="offset points", fontsize=5.35, color=INK2,
                     ha="right", va="bottom",
                     arrowprops=dict(arrowstyle="-", color="#999999", lw=0.55, shrinkA=1, shrinkB=2))
    ax_b_dg.text(
        0.84, 55.1,
        f"\u00b1{noise_pp:.1f} pp noise band (FlashBlock: {fb_flips}/{n_lcb} flips)",
        fontsize=5.15, color=INK2, ha="left", va="bottom", style="italic",
    )
    ax_b_dg.text(0.97, 0.93, "DiffusionGemma-26B", transform=ax_b_dg.transAxes,
                 fontsize=5.95, weight="bold", color="#00896e", va="top", ha="right")

    ax_b_dg.set(xlim=(0.78, 3.34), ylim=(54.2, 72.2), yticks=[56, 60, 64, 68])
    ax_b_dg.set_title("(b) LiveCodeBench v6 (175 items, 0/14 resolved)", loc="left", pad=4.5, fontsize=7.2, weight="bold")
    ax_b_dg.set_ylabel("Pass@1 (%)")
    ax_b_dg.tick_params(labelbottom=False)
    style_axes_clean(ax_b_dg, xgrid=True, ygrid=True)

    # --- Panel (b) Bottom: LLaDA2.2-mini LiveCodeBench v6 (175 items) ---
    ll_lcb_rows = [r for r in l1_rows if r["panel"] == "llada_lcb_v6"]
    ll_dense = [r for r in ll_lcb_rows if r["arm"] == "native_dense"][0]
    ll_dense_score = float(ll_dense["score"])
    ll_dense_kv = float(ll_dense["eff_kv_per_canvas"])

    ax_b_ll.axhline(ll_dense_score, color="#9e9e9e", lw=0.75, ls=(0, (2.6, 1.8)), zorder=1)
    ax_b_ll.axvline(1.0, color="#d6d6d6", lw=0.65, ls=(0, (2.2, 1.8)), zorder=1)

    ll_lcb_summary = {}
    for r in ll_lcb_rows:
        arm = r["arm"]
        kv_red = ll_dense_kv / float(r["eff_kv_per_canvas"])
        sc = float(r["score"])
        fam, var = parse_arm_family(arm)
        if fam == "dense":
            plot_dense_star(ax_b_ll, kv_red, sc, zorder=7, ms=7.0)
        elif fam == "stable_dllm":
            ci = _lookup_ci_vs_dense(l1_ci, "llada_lcb_v6", arm)
            assert ci is not None
            delta = sc - ll_dense_score
            ax_b_ll.errorbar(
                [kv_red], [sc],
                yerr=[[delta - ci[0]], [ci[1] - delta]],
                fmt="none", ecolor=ORANGE, elinewidth=1.1, capsize=2.2, capthick=0.9, alpha=0.9, zorder=6,
            )
            _plot_model_shaped_point(ax_b_ll, kv_red, sc, fam, ORANGE, zorder=8)
            ax_b_ll.annotate("@50%", xy=(kv_red, sc), xytext=(5, -5.5), textcoords="offset points",
                             fontsize=5.6, weight="bold", color=ORANGE, ha="left")
            ll_lcb_summary = {"kv_reduction": round(kv_red, 3), "score": sc, "ci95": [round(ci[0], 2), round(ci[1], 2)]}
        else:
            _plot_model_shaped_point(ax_b_ll, kv_red, sc, fam, ORANGE, zorder=4)

    ax_b_ll.text(0.97, 0.90, "LLaDA2.2-mini", transform=ax_b_ll.transAxes,
                 fontsize=5.95, weight="bold", color=ORANGE, va="top", ha="right")
    ax_b_ll.set(ylim=(20.2, 32.8), yticks=[22, 26, 30], xticks=[1.0, 1.5, 2.0, 2.5, 3.0])
    ax_b_ll.set_xticklabels(["1.0\u00d7", "1.5\u00d7", "2.0\u00d7", "2.5\u00d7", "3.0\u00d7"])
    ax_b_ll.set_xlabel("KV-read reduction vs. Dense")
    ax_b_ll.set_ylabel("Pass@1 (%)")
    style_axes_clean(ax_b_ll, xgrid=True, ygrid=True)

    # Clean shared horizontal top legend (Row 1: Models + Stable-dLLM/Dense; Row 2: 6 SOTA shapes)
    row1 = [
        Line2D([], [], ls="", marker="o", ms=4.8, mfc=BLUE, mec="white", mew=0.4, label="SDAR-8B"),
        Line2D([], [], ls="", marker="o", ms=4.8, mfc=ORANGE, mec="white", mew=0.4, label="LLaDA2.2-mini"),
        Line2D([], [], ls="", marker="o", ms=4.8, mfc=AQUA, mec="white", mew=0.4, label="DiffusionGemma-26B"),
        Line2D([], [], ls="", marker="o", ms=4.8, mfc=INK2, mec="white", mew=0.4, label="Stable-dLLM (with 95% CI)"),
        Line2D([], [], ls="", marker="*", ms=7.0, mfc=INK, mec="white", mew=0.3, label="Dense"),
    ]
    row2 = [
        Line2D([], [], ls="", marker=SOTA_STYLE[f]["marker"], ms=SOTA_STYLE[f]["ms"] * 0.88,
               mfc=INK2, mec="white", mew=0.35, label=SOTA_LABEL[f])
        for f in SOTA_FAMILIES
    ]

    fig.legend(
        handles=row1, loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=5,
        frameon=False, fontsize=6.0, handlelength=0.95, handletextpad=0.3, columnspacing=0.95, borderpad=0.05,
    )
    fig.legend(
        handles=row2, loc="upper center", bbox_to_anchor=(0.52, 0.915), ncol=6,
        frameon=False, fontsize=6.0, handlelength=0.9, handletextpad=0.3, columnspacing=1.1, borderpad=0.05,
    )

    out_pdf = out_dir / "fig_eval_reasoning_robustness.pdf"
    save(fig, str(out_pdf))
    plt.close(fig)
    return {
        "figure": "fig_eval_reasoning_robustness",
        "pdf": rel_repo(out_pdf),
        "width_in": 6.75,
        "height_in": 2.52,
        "sources": [
            rel_repo(l1_csv),
            rel_repo(l2_csv),
            rel_repo(lcb_dg_csv),
            rel_repo(l1_ci_json),
            rel_repo(l3b_ci_json),
        ],
        "summary": {
            "math500_stable_dllm": math_summary,
            "dg_lcb_v6": {
                "dense_score": dg_dense_score,
                "flashblock_flips": fb_flips,
                "rounding_noise_pp": round(noise_pp, 3),
                "stable_dllm": {
                    v: {"kv_reduction": round(x, 3), "score": y, "ci95": [round(c[0], 2), round(c[1], 2)]}
                    for v, x, y, c in dg_stable_pts
                },
            },
            "llada_lcb_v6": ll_lcb_summary,
        },
    }


if __name__ == "__main__":
    build()
