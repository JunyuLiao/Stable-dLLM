"""Shared data loading, publication styling, and provenance helpers for Gate 5 figures.

Imports paper/scripts/figstyle.py read-only and resolves all Stage 2 inputs from
stage2_master_index.json so zero plotted numbers are hardcoded.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
PAPER_SCRIPTS_DIR = REPO_ROOT / "paper" / "scripts"
if str(PAPER_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_SCRIPTS_DIR))

import figstyle  # noqa: E402
from figstyle import AQUA, BLUE, GRID, INK, INK2, MODEL_COLOR, ORANGE, plt, save, use_style  # noqa: E402

OUT_ROOT = REPO_ROOT / "results" / "gate5_paper_figures_20261231"
FIG_DIR = OUT_ROOT / "figures"

MASTER_INDEX_PATH = (
    REPO_ROOT
    / "results"
    / "gate5_stage2_official_eval_20261228"
    / "final_report"
    / "lease3b_attempt001"
    / "stage2_master_index.json"
)
STAGE1B_KMIN_CSV = (
    REPO_ROOT
    / "results"
    / "gate5_stage1b_dev_freeze_20261227"
    / "final_report"
    / "attempt001"
    / "option_a_kmin_dev_sweep.csv"
)
MOTIVATION_DRIFT_CSV = (
    REPO_ROOT
    / "results"
    / "gate2m_motivation_ablation_20261217"
    / "final_report"
    / "attempt001"
    / "m1_midcanvas_drift.csv"
)
MOTIVATION_REPLAY_CSV = (
    REPO_ROOT
    / "results"
    / "gate2k_paper_hardening_20261223"
    / "stage1"
    / "c2_multibudget_replay.csv"
)

# Clean publication names for models
MODEL_LABEL = {
    "sdar": "SDAR-8B",
    "llada": "LLaDA2.2-mini",
    "dg": "DiffusionGemma-26B",
}
MODEL_SHORT = {
    "sdar": "SDAR-8B",
    "llada": "LLaDA2.2-mini",
    "dg": "DiffusionGemma",
}

# Colorblind-safe, muted categorical palette & unique shapes for the 6 published baselines.
# Distinct from BLUE (#257de0), ORANGE (#f47230), AQUA (#00b894) reserved for Stable-dLLM models.
SOTA_FAMILIES = ("mage", "sparse_d", "step_dllm", "flashblock", "risa", "blasst")
SOTA_LABEL = {
    "mage": "MAGE",
    "sparse_d": "SparseD",
    "step_dllm": "Step-dLLM",
    "flashblock": "FlashBlock",
    "risa": "RISA",
    "blasst": "BLASST",
}
SOTA_STYLE = {
    "mage":       {"color": "#7b52ab", "marker": "^", "ms": 4.9},
    "sparse_d":   {"color": "#8c564b", "marker": "s", "ms": 4.3},
    "step_dllm":  {"color": "#c93b6b", "marker": "D", "ms": 4.2},
    "flashblock": {"color": "#6b7c8c", "marker": "v", "ms": 4.9},
    "risa":       {"color": "#9b8212", "marker": "P", "ms": 5.0},
    "blasst":     {"color": "#3f4a5a", "marker": "X", "ms": 4.8},
}


def load_master_index() -> dict[str, Any]:
    with open(MASTER_INDEX_PATH, encoding="utf-8") as f:
        return json.load(f)


def resolve_stage2_file(filename: str) -> Path:
    """Resolve a Stage 2 file strictly via stage2_master_index.json."""
    idx = load_master_index()
    for t in idx.get("timing", {}).get("files", []):
        p = REPO_ROOT / t["file"]
        if p.name == filename:
            return p
    for b in idx.get("bundles", []):
        if filename in b.get("files", []):
            return REPO_ROOT / b["folder"] / filename
    raise FileNotFoundError(f"{filename} not listed in {MASTER_INDEX_PATH}")


def resolve_stage2_bundle_file(lease: str, filename: str) -> Path:
    idx = load_master_index()
    for b in idx.get("bundles", []):
        if b["lease"] == lease:
            if filename not in b.get("files", []):
                raise FileNotFoundError(f"{filename} not in bundle {lease}")
            return REPO_ROOT / b["folder"] / filename
    raise KeyError(f"Unknown bundle lease: {lease}")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_arm_family(arm: str) -> tuple[str, str]:
    """Classify an internal CSV arm key into (family, variant) without leaking raw keys."""
    if arm in ("native_dense", "dense_fused", "dense_full_fix51994"):
        return ("dense", arm)
    if arm == "allkept_fa4":
        return ("allkept", "allkept")
    if arm.startswith("a4b:") or arm.startswith("a2:"):
        skip = arm.split("@")[-1]
        return ("stable_dllm", skip)
    if arm.startswith("sota:"):
        body = arm[len("sota:"):]
        fam, tag = body.split("@", 1)
        is_matched95 = tag in ("nom95", "cal95")
        return (fam, "matched95" if is_matched95 else "paper")
    raise ValueError(f"Unrecognized arm: {arm}")


def compute_pareto_frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return undominated (x, y) points where larger x AND larger y are both better, sorted by x."""
    pts = sorted(points, key=lambda p: (-p[0], -p[1]))
    front: list[tuple[float, float]] = []
    best_y = float("-inf")
    for x, y in pts:
        if y > best_y + 1e-9:
            front.append((x, y))
            best_y = y
    front.sort(key=lambda p: p[0])
    return front


def draw_pareto_step(ax, points: list[tuple[float, float]], x_min: float, y_min: float, color: str = "#c5ced8"):
    """Draw a clean, subtle upper-right Pareto frontier step curve behind data points."""
    front = compute_pareto_frontier(points)
    if not front:
        return front
    xs = [x_min]
    ys = [front[0][1]]
    for i, (fx, fy) in enumerate(front):
        xs.append(fx)
        ys.append(fy)
        if i + 1 < len(front):
            xs.append(fx)
            ys.append(front[i + 1][1])
    xs.append(front[-1][0])
    ys.append(y_min)
    ax.plot(xs, ys, color=color, lw=1.0, ls=(0, (3.0, 2.0)), zorder=1)
    return front


def plot_sota_point(ax, x: float, y: float, fam: str, variant: str, zorder: int = 4, ms_scale: float = 1.0):
    st = SOTA_STYLE[fam]
    ms = st["ms"] * ms_scale
    if variant == "matched95":
        ax.plot(
            x, y,
            marker=st["marker"], ms=ms, ls="",
            mfc="white", mec=st["color"], mew=1.15,
            zorder=zorder,
        )
    else:
        ax.plot(
            x, y,
            marker=st["marker"], ms=ms, ls="",
            mfc=st["color"], mec="white", mew=0.45,
            zorder=zorder,
        )


def plot_dense_star(ax, x: float, y: float, zorder: int = 7, ms: float = 7.6):
    ax.plot(
        x, y,
        marker="*", ms=ms, ls="",
        mfc=INK, mec="white", mew=0.4,
        zorder=zorder,
    )


def plot_allkept_marker(ax, x: float, y: float, zorder: int = 6, ms: float = 4.6):
    ax.plot(
        x, y,
        marker="s", ms=ms, ls="",
        mfc="white", mec=INK, mew=0.95,
        zorder=zorder,
    )


def style_axes_clean(ax, xgrid: bool = False, ygrid: bool = True):
    ax.set_axisbelow(True)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.5)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.xaxis.labelpad = 2.2
    ax.yaxis.labelpad = 2.2


def rel_repo(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT.resolve()))


def ensure_out_dir() -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    return FIG_DIR
