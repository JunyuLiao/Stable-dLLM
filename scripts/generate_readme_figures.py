"""Draw the two README figures.

    python scripts/generate_readme_figures.py [--out assets] [--dpi 400]

``fig_overview.png`` is a schematic; its tile patterns are illustrative. ``fig_pareto_results.png`` plots measured accuracy and
decode speedup, listed in ``RESULTS`` below.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                                              # noqa: E402
from matplotlib.lines import Line2D                                                                          # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle                           # noqa: E402

INK, INK2, GRID, MUTED = "#191919", "#5c5c5c", "#e8e8e8", "#8d8d8d"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
DENSE, DENSE_EDGE = "#fde3d5", ORANGE
SEL, SEL_EDGE = BLUE, BLUE
REUSE, REUSE_EDGE = "#dcebfc", "#84b9f3"
EMPTY, LINE = "#ffffff", "#b5b5b5"
RAMP = ["#f4f8fe", "#cce3fd", "#9dc8f7", "#519ced", "#1b64be"]
W, H = 6.75, 2.46

# (decode speedup over dense, accuracy) on RULER-32K, all at a locked 1755 MHz clock with power headroom. The first entries of
# a baseline skip 95% and 90% of the tiles like Stable-dLLM; the others are its published settings.
RESULTS = {
    "SDAR-8B": dict(
        note="8 requests \u00d7 32K, decode time", dense=67.22, ours=[(1.378, 65.18)],
        baselines={
            "SparseD": [(1.500, 53.19), (1.314, 57.18), (1.011, 61.22)],
            "FlashBlock": [(1.398, 50.91), (1.283, 54.47), (0.955, 60.65), (1.006, 33.01)],
            "MAGE": [(1.347, 46.28), (1.221, 49.78), (1.426, 39.63), (1.364, 45.33), (1.341, 41.74)],
            "Step-dLLM": [(1.137, 52.10), (1.074, 56.49), (1.047, 57.46)],
            "RISA": [(1.197, 41.15), (1.104, 48.40), (0.901, 57.83)],
            "BLASST": [(0.928, 64.15), (0.938, 64.17), (1.028, 68.23)]}),
    "LLaDA2.2-mini": dict(
        note="8 requests \u00d7 32K, decode time", dense=89.15, ours=[(1.225, 89.97)],
        baselines={
            "SparseD": [(1.170, 86.46), (1.169, 90.36), (1.098, 89.21)],
            "FlashBlock": [(1.072, 85.13), (1.141, 87.72), (1.016, 87.49), (1.020, 88.36)],
            "MAGE": [(1.139, 86.45), (1.137, 87.95), (1.170, 85.59), (1.166, 86.13), (1.158, 85.38)],
            "Step-dLLM": [(1.113, 83.44), (1.119, 84.74), (1.124, 85.13)],
            "RISA": [(1.077, 86.13), (1.084, 88.67), (1.017, 88.28)],
            "BLASST": [(1.015, 88.85), (0.978, 85.97), (1.043, 87.79)]}),
    "DiffusionGemma-26B": dict(
        note="32K, global attention in denoising steps", dense=89.83, ours=[(3.198, 91.54), (2.498, 89.01)],
        baselines={
            "SparseD": [(2.124, 85.49), (1.648, 89.55)],
            "FlashBlock": [(1.944, 82.55), (1.509, 86.91), (1.006, 90.17)],
            "MAGE": [(2.147, 88.38), (1.748, 87.46), (2.166, 87.69), (1.747, 86.73)],
            "Step-dLLM": [(1.792, 86.60), (1.540, 87.49)],
            "RISA": [(1.955, 71.19), (1.710, 88.60)],
            "BLASST": [(1.977, 90.00)]}),
}
MARKERS = {"SparseD": "o", "FlashBlock": "s", "MAGE": "^", "Step-dLLM": "v", "RISA": "D", "BLASST": "P"}


def use_style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.8, "axes.titlesize": 8.4,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.2,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#9a9a9a", "xtick.color": INK2, "ytick.color": INK2,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.2,
        "ytick.major.size": 2.2, "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------------------------------------------ overview figure
def box(ax, x, y, w, h, fc, ec, text="", color=INK, fs=7, lw=0.8, r=0.03, weight="normal", ls="-"):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=3))
    if text:
        ax.text(x + w / 2, y + h / 2 - 0.005, text, ha="center", va="center", fontsize=fs, color=color,
                weight=weight, zorder=4, linespacing=1.0)


def cell(ax, x, y, s, fc, ec=LINE, lw=0.5, z=3):
    ax.add_patch(Rectangle((x, y), s, s, fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(ax, p, q, color=INK2, lw=0.9, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=6, lw=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=5))


def timeline(ax):
    """Top half: passes across the boundary between block c and block c+1."""
    gap, h = 0.05, 0.25
    y32, y256, ytop = 1.79, 1.43, 2.13
    x = 1.30
    slots = [("", 0.50), ("0", 1.44), ("1", 0.66), ("2", 0.50), ("3", 0.50), ("4", 0.50), ("5", 0.66)]
    pos = []
    for name, w in slots:
        pos.append((name, x, w))
        x += w + gap
    for y, l1, l2 in ((y32, "Short blocks", "$b=32$: SDAR, LLaDA"), (y256, "Long blocks", "$b=256$: DiffusionGemma")):
        ax.text(0.04, y + h / 2 + 0.055, l1, ha="left", va="center", fontsize=7.2, weight="bold")
        ax.text(0.04, y + h / 2 - 0.065, l2, ha="left", va="center", fontsize=6.6, color=INK2)
    decoded = {"0": 0, "1": 3, "2": 4, "3": 5, "4": 6, "5": 7}
    ax.text(0.04, ytop + 0.045, "Block $c{+}1$", ha="left", va="center", fontsize=7.2, weight="bold")
    s = 0.056
    cell(ax, 0.60, ytop + 0.018, s, INK2, ec="#8a8a8a", lw=0.45)
    ax.text(0.685, ytop + 0.045, "decoded", ha="left", va="center", fontsize=6.6, color=INK2)
    for name, px, w in pos:
        if name == "":
            ax.text(px + w / 2, ytop + 0.19, "block $c$", ha="center", va="center", fontsize=6.8, color=INK2)
            for y in (y32, y256):
                box(ax, px, y, w, h, REUSE, REUSE_EDGE, "reuse")
            continue
        cx = px + w / 2 if name != "0" else px + 0.75 * w
        ax.text(cx, ytop + 0.19, f"step {name}", ha="center", va="center", fontsize=6.8, color=INK2)
        order = [2, 6, 4, 0, 7, 3, 5, 1][: decoded[name]]
        for i in range(8):
            cell(ax, cx - 4 * s + i * s, ytop + 0.018, s, INK2 if i in order else EMPTY, ec="#8a8a8a", lw=0.45)
        for y in (y32, y256):
            if name == "0" and y == y32:
                box(ax, px, y, w, h, DENSE, DENSE_EDGE, "commit block $c$  +  step 0", fs=7)
            elif name == "0":
                half = (w - gap) / 2
                box(ax, px, y, half, h, DENSE, DENSE_EDGE, "commit $c$")
                box(ax, px + half + gap, y, half, h, REUSE, REUSE_EDGE, "carry tiles", ls=(0, (3, 1.5)))
            elif name in ("1", "5"):
                box(ax, px, y, w, h, SEL, SEL_EDGE, "select", color="white", weight="bold")
            else:
                box(ax, px, y, w, h, REUSE, REUSE_EDGE, "reuse")
    ax.text(pos[1][1] + 0.25 * pos[1][2], ytop + 0.045, "one dense pass", ha="center", va="center",
            fontsize=6.6, color=INK2, style="italic")
    ax.text(x + 0.03, y32 + h / 2, "\u2026", ha="left", va="center", fontsize=9, color=INK2)
    ax.text(x + 0.03, y256 + h / 2, "\u2026", ha="left", va="center", fontsize=9, color=INK2)
    _, sx, sw = pos[2]
    return sx, sx + sw, y256


def estimate(ax, x, y):
    vals = [[0, 1, 0, 4, 0, 1, 0, 0, 2], [0, 0, 0, 4, 1, 0, 0, 0, 1], [1, 0, 0, 3, 0, 0, 3, 0, 0],
            [0, 0, 1, 1, 0, 0, 4, 0, 0], [0, 1, 0, 3, 0, 0, 2, 0, 1]]
    s = 0.128
    cell(ax, x, y + 2 * s, s, AQUA, ec=AQUA)
    ax.text(x + s / 2, y + 1.75 * s, "BOS", ha="center", va="top", fontsize=6, color=INK2)
    gx = x + 0.29
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            cell(ax, gx + j * s, y + (4 - i) * s, s, RAMP[v], ec="white", lw=0.6)
    ax.add_patch(Rectangle((gx, y), 9 * s, 5 * s, fc="none", ec=LINE, lw=0.6, zorder=4))
    ax.text(gx + 4.5 * s, y - 0.035, "prefix tiles (64 keys each)", ha="center", va="top", fontsize=6.4, color=INK2)
    ax.text(gx + 9 * s + 0.045, y + 2.5 * s, "positions", ha="left", va="center", rotation=270, fontsize=6.4, color=INK2)


def allocate(ax, x, y):
    s, x0 = 0.128, x + 0.52
    heads = [("sharp", [4, 0, 0, 0, 0, 0, 0, 0, 0], 1), ("diffuse", [3, 3, 3, 3, 2, 2, 2, 1, 1], 4),
             ("typical", [3, 2, 1, 0, 0, 0, 0, 0, 0], 3), ("inactive", [0] * 9, 0)]
    pitch = 0.168
    for n, (name, vals, keep) in enumerate(heads):
        yy = y + (3 - n) * pitch
        ax.text(x0 - 0.05, yy + s / 2, name, ha="right", va="center", fontsize=6.8)
        for j, v in enumerate(vals):
            cell(ax, x0 + j * s, yy, s, RAMP[v], ec=LINE, lw=0.4)
        if keep:
            ax.add_patch(Rectangle((x0, yy), keep * s, s, fc="none", ec=INK, lw=1.2, zorder=6))
    cx = x0 + 4 * s
    ax.plot([cx, cx], [y - 0.03, y + 4 * pitch - 0.01], color=INK2, lw=0.9, ls=(0, (3, 2)), zorder=7)
    ax.text(cx, y - 0.045, "cap: twice the average", ha="center", va="top", fontsize=6.4, color=INK2)
    return x0 + 9 * s


def execute(ax, x, y):
    """Every head's kept tiles are dealt over parallel partitions, which one merge combines with the exact BOS token."""
    s, pitch, step = 0.128, 0.168, 0.235
    heads = [[4], [3, 3, 3, 3], [3, 2, 1], []]
    for p in range(4):
        px = x + p * step
        ax.add_patch(FancyBboxPatch((px, y - 0.03), 0.18, 4 * pitch + 0.02, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc="#f3f3f3", ec=LINE, lw=0.7, zorder=2))
        for n, tiles in enumerate(heads):
            if p < len(tiles):
                cell(ax, px + 0.026, y + (3 - n) * pitch, s, RAMP[tiles[p]], ec=INK, lw=0.9)
    ax.text(x + 0.44, y - 0.045, "parallel split-KV partitions", ha="center", va="top", fontsize=6.4, color=INK2)
    mid, mx = y + 0.35, x + 1.07
    arrow(ax, (x + 0.91, mid), (mx - 0.01, mid))
    box(ax, mx, mid - 0.16, 0.42, 0.32, "white", INK, "merge", fs=7)
    cell(ax, mx + 0.146, y - 0.03, s, AQUA, ec=AQUA)
    ax.text(mx + 0.146 + s + 0.03, y - 0.03 + s / 2, "BOS", ha="left", va="center", fontsize=6.2, color=INK2)
    arrow(ax, (mx + 0.21, y + 0.105), (mx + 0.21, mid - 0.165))
    arrow(ax, (mx + 0.42, mid), (mx + 0.55, mid))
    ax.text(mx + 0.565, mid, "$\\hat{o}$", ha="left", va="center", fontsize=8.5)


def overview(path: Path, dpi: int) -> None:
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    x0, x1, yb = timeline(ax)
    top, bot = 1.17, 0.02
    ax.add_patch(Polygon([(x0, yb), (x1, yb), (W - 0.03, top), (0.03, top)], closed=True, fc="#eef5fe", ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((0.03, bot), W - 0.06, top - bot, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="#ffffff", ec=REUSE_EDGE, lw=0.9, zorder=1))
    for hx, title, sub in ((0.13, "1  Estimate", "FP8 keys only, all positions"),
                           (2.12, "2  Allocate", "largest normalized missing mass first"),
                           (4.72, "3  Execute", "exact, tiles of each head split evenly")):
        ax.text(hx, top - 0.115, title, ha="left", va="center", fontsize=7.8, weight="bold", zorder=5)
        ax.text(hx, top - 0.245, sub, ha="left", va="center", fontsize=6.8, color=INK2, zorder=5)
    estimate(ax, 0.16, 0.19)
    arrow(ax, (1.83, 0.51), (2.04, 0.51), lw=1.1)
    end = allocate(ax, 2.12, 0.19)
    ax.add_patch(Rectangle((end + 0.10, 0.715), 0.128, 0.128, fc="none", ec=INK, lw=1.2, zorder=6))
    ax.text(end + 0.27, 0.775, "kept", ha="left", va="center", fontsize=6.6)
    arrow(ax, (end + 0.12, 0.51), (end + 0.33, 0.51), lw=1.1)
    execute(ax, 4.72, 0.19)
    fig.savefig(path, dpi=dpi, facecolor="white", metadata={"Software": None})
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------- results figure
def frontier(points):
    """Points that no other point beats in both speedup and accuracy, sorted by speedup."""
    return sorted(p for p in points if not any(q != p and q[0] >= p[0] and q[1] >= p[1] for q in points))


def pareto(path: Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.75))
    fig.subplots_adjust(left=0.062, right=0.992, top=0.875, bottom=0.255, wspace=0.2)
    limits = {"SDAR-8B": ((0.87, 1.58), (31, 76)), "LLaDA2.2-mini": ((0.955, 1.285), (82.6, 92.0)),
              "DiffusionGemma-26B": ((0.7, 3.75), (69.5, 97))}
    for ax, (model, data) in zip(axes, RESULTS.items()):
        (x0, x1), (y0, y1) = limits[model]
        points = [(1.0, data["dense"])] + data["ours"] + [p for v in data["baselines"].values() for p in v]
        front = frontier(points)
        xs, ys = [x0], [front[0][1]]
        for px, py in front:                                                          # staircase through the frontier
            xs += [xs[-1], px]
            ys += [py, py]
        ax.fill_between(xs, ys, y0, color="#f0f6fe", lw=0, zorder=0)
        ax.plot(xs + [xs[-1]], ys + [y0], color=REUSE_EDGE, lw=0.9, zorder=1)
        ax.axvline(1.0, color="#cfcfcf", lw=0.7, zorder=1)
        ax.grid(color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for name, values in data["baselines"].items():
            ax.scatter(*zip(*values), marker=MARKERS[name], s=19, color=MUTED, ec="white", lw=0.5, zorder=3)
        ax.scatter([1.0], [data["dense"]], marker="o", s=30, fc="white", ec=INK, lw=1.2, zorder=4)
        for i, point in enumerate(data["ours"]):
            ax.scatter(*point, marker="*", s=150 if i == 0 else 95, color=BLUE, ec="white", lw=0.7, zorder=6)
        ax.set(xlim=(x0, x1), ylim=(y0, y1), title=None)
        ax.set_title(model, loc="left", weight="bold", pad=13)
        ax.text(0, 1.03, data["note"], transform=ax.transAxes, ha="left", va="bottom", fontsize=6.9, color=INK2)
        ax.set_xlabel("speedup over dense (\u00d7)", labelpad=2)
    axes[0].set_ylabel("RULER-32K accuracy (%)", labelpad=2)

    def note(ax, text, xy, dxy, color=INK2, weight="normal", ha="left", va="center"):
        ax.annotate(text, xy, xytext=dxy, textcoords="offset points", fontsize=7.0, color=color, weight=weight, ha=ha, va=va,
                    zorder=7)
    sdar, llada, gemma = axes
    note(sdar, "Stable-dLLM\n1.38\u00d7", (1.378, 65.18), (1, 7), INK, "bold", ha="center", va="bottom")
    note(sdar, "Dense", (1.0, 67.22), (-5, 4), INK, ha="right", va="bottom")
    note(sdar, "BLASST", (1.028, 68.23), (4, 3), va="bottom")
    note(sdar, "SparseD", (1.5, 53.19), (0, 5), ha="center", va="bottom")
    note(sdar, "MAGE", (1.426, 39.63), (0, -6), ha="center", va="top")
    note(llada, "Stable-dLLM\n1.23\u00d7", (1.225, 89.97), (0, 7), INK, "bold", ha="center", va="bottom")
    note(llada, "Dense", (1.0, 89.15), (-1, 6), INK, ha="center", va="bottom")
    note(llada, "SparseD", (1.169, 90.36), (-4, 4), ha="right", va="bottom")
    note(gemma, "Stable-dLLM\n3.2\u00d7", (3.198, 91.54), (0, 7), INK, "bold", ha="center", va="bottom")
    note(gemma, "90% skipped", (2.498, 89.01), (10, -7), ha="center", va="top")
    note(gemma, "Dense", (1.0, 89.83), (0, -7), INK, ha="center", va="top")
    note(gemma, "RISA", (1.955, 71.19), (6, 0))
    sdar.annotate("better", (0.985, 0.80), (0.87, 0.70), xycoords="axes fraction", textcoords="axes fraction", fontsize=7,
                  color=INK2, ha="center", va="top", arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8, mutation_scale=7))
    handles = [Line2D([], [], ls="", marker="*", ms=11, color=BLUE, mec="white", label="Stable-dLLM (ours)"),
               Line2D([], [], ls="", marker="o", ms=5.2, mfc="white", mec=INK, mew=1.2, label="Dense attention")]
    handles += [Line2D([], [], ls="", marker=m, ms=5, color=MUTED, mec="white", mew=0.4, label=n) for n, m in MARKERS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.52, -0.005), handletextpad=0.25,
               columnspacing=1.15)
    fig.savefig(path, dpi=dpi, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "assets")
    parser.add_argument("--dpi", type=int, default=400)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    use_style()
    for draw, name in ((overview, "fig_overview.png"), (pareto, "fig_pareto_results.png")):
        draw(args.out / name, args.dpi)
        print("wrote", args.out / name)


if __name__ == "__main__":
    main()
