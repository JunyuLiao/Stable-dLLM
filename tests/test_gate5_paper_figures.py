"""Provenance, font hygiene, dimension, jargon-free, and read-only tests for Gate 5 paper figures (D-124)."""
from __future__ import annotations

import ast
import csv
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "results" / "gate5_paper_figures_20261231"
FIG_DIR = OUT_ROOT / "figures"
SCRIPTS_DIR = OUT_ROOT / "scripts"
MANIFEST_PATH = OUT_ROOT / "figure_manifest.json"
AUDIT_PATH = OUT_ROOT / "font_and_audit_check.json"
GUIDE_PATH = OUT_ROOT / "FIGURES_GUIDE.md"
MASTER_INDEX_PATH = (
    REPO_ROOT
    / "results"
    / "gate5_stage2_official_eval_20261228"
    / "final_report"
    / "lease3b_attempt001"
    / "stage2_master_index.json"
)
KMIN_CSV_PATH = (
    REPO_ROOT
    / "results"
    / "gate5_stage1b_dev_freeze_20261227"
    / "final_report"
    / "attempt001"
    / "option_a_kmin_dev_sweep.csv"
)

EXPECTED_FIGURES = {
    "fig_eval_pareto_ruler": 6.75,
    "fig_eval_longbench_v1": 6.75,
    "fig_eval_live_speedup_scaling": 6.75,
    "fig_eval_official_kernels": 6.75,
    "fig_eval_reasoning_robustness": 6.75,
    "fig_eval_task_breakdown_and_kmin": 6.75,
    "fig_motivation_preview": 3.25,
}

FORBIDDEN_JARGON = (
    "a4b:c2:r4",
    "a2:carry:r4",
    "geo@95",
    "gate5",
    "lease1",
    "lease2",
    "lease3",
    "vllm_ms_per_step",
)
# Word-boundary-checked host/hardware codenames (avoid matching numbers like 1260 or 128K)
FORBIDDEN_WORD_RE = re.compile(r"\b(mpk|host\s*126|server\s*126)\b", re.IGNORECASE)

READ_ONLY_PREFIXES = (
    "paper/",
    "src/",
    "results/gate5_stage2_official_eval_20261228/",
    "results/gate5_stage1b_dev_freeze_20261227/",
    "HANDOFF.md",
    "docs/",
    "Global_Supervisor/",
    "oss_contributions/",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_all_seven_pdfs_and_pngs_exist_and_nonempty():
    for name in EXPECTED_FIGURES:
        pdf = FIG_DIR / f"{name}.pdf"
        png = FIG_DIR / f"{name}.png"
        assert pdf.is_file(), f"Missing PDF: {pdf}"
        assert png.is_file(), f"Missing PNG: {png}"
        assert pdf.stat().st_size > 10_000, f"PDF unexpectedly small: {pdf}"
        assert png.stat().st_size > 30_000, f"PNG unexpectedly small: {png}"
        # Verify PNG signature
        with open(png, "rb") as f:
            assert f.read(8) == b"\x89PNG\r\n\x1a\n"


def test_pdffonts_zero_type3_and_all_embedded():
    for name in EXPECTED_FIGURES:
        pdf = FIG_DIR / f"{name}.pdf"
        out = subprocess.check_output(["pdffonts", str(pdf)], text=True)
        lines = [ln for ln in out.splitlines() if ln.strip()]
        assert len(lines) >= 3, f"No fonts found in {pdf}:\n{out}"
        for ln in lines[2:]:
            assert "Type 3" not in ln, f"Type 3 font found in {pdf}: {ln}"
            parts = ln.split()
            # Locate emb/sub/uni triplet (yes/no)
            triplet_idx = next(
                i
                for i in range(len(parts) - 2)
                if parts[i] in ("yes", "no")
                and parts[i + 1] in ("yes", "no")
                and parts[i + 2] in ("yes", "no")
            )
            assert parts[triplet_idx] == "yes", f"Unembedded font in {pdf}: {ln}"


def test_pdf_dimensions_match_icml_targets():
    for name, target_w in EXPECTED_FIGURES.items():
        pdf = FIG_DIR / f"{name}.pdf"
        out = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
        m = re.search(r"Page size:\s+([0-9.]+)\s+x\s+([0-9.]+)\s+pts", out)
        assert m, f"Could not parse Page size for {pdf}:\n{out}"
        w_in = float(m.group(1)) / 72.0
        h_in = float(m.group(2)) / 72.0
        assert abs(w_in - target_w) <= 0.05, f"{name}: width {w_in:.3f} in != {target_w} in"
        assert 1.4 <= h_in <= 4.5, f"{name}: unexpected height {h_in:.3f} in"


def test_manifest_and_audit_json_complete_and_consistent():
    assert MANIFEST_PATH.is_file()
    assert AUDIT_PATH.is_file()
    assert GUIDE_PATH.is_file()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    assert manifest["n_figures"] == 7
    assert {f["figure"] for f in manifest["figures"]} == set(EXPECTED_FIGURES)
    assert audit["all_figures_passed"] is True
    assert audit["zero_type3_fonts"] is True
    assert audit["all_fonts_embedded"] is True
    assert audit["all_widths_matched"] is True

    for entry in manifest["figures"]:
        for src in entry["sources"]:
            assert (REPO_ROOT / src).is_file(), f"Missing source file in manifest: {src}"


def test_provenance_matches_stage2_master_index_csvs():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_fig = {f["figure"]: f for f in manifest["figures"]}
    idx = json.loads(MASTER_INDEX_PATH.read_text(encoding="utf-8"))

    def resolve_from_index(fname: str) -> Path:
        for t in idx["timing"]["files"]:
            p = REPO_ROOT / t["file"]
            if p.name == fname:
                return p
        for b in idx["bundles"]:
            if fname in b["files"]:
                return REPO_ROOT / b["folder"] / fname
        raise AssertionError(f"{fname} not found in stage2_master_index.json")

    # 1. RULER Pareto exact match against CSVs
    sl_pareto = _read_csv(resolve_from_index("pareto_e2e_sdar_llada_1755mhz.csv"))
    dg_pareto = _read_csv(resolve_from_index("pareto_e2e_dg_1755mhz.csv"))
    fig1 = by_fig["fig_eval_pareto_ruler"]["summary"]

    sdar95 = [r for r in sl_pareto if r["model"] == "sdar" and r["batch"] == "8" and r["length"] == "32768" and r["arm"] == "a4b:c2:r4@95"][0]
    assert fig1["panel_a_sdar_32k"]["stable_dllm"]["95"]["score"] == pytest.approx(float(sdar95["score"]))
    assert fig1["panel_a_sdar_32k"]["stable_dllm"]["95"]["speedup"] == pytest.approx(float(sdar95["per_canvas_speedup"]))

    dg128_95 = [r for r in dg_pareto if r["cell"] == "128K" and r["arm"] == "a2:carry:r4@95"][0]
    assert fig1["panel_e_dg_128k"]["stable_dllm"]["95"]["score"] == pytest.approx(float(dg128_95["score"]))
    assert fig1["panel_e_dg_128k"]["stable_dllm"]["95"]["speedup"] == pytest.approx(float(dg128_95["vllm_per_canvas_speedup"]))

    # 2. LongBench-v1 exact match against lease1 & lease2 headline tables
    l1 = _read_csv(resolve_from_index("lease1_headline_table.csv"))
    l2 = _read_csv(resolve_from_index("lease2_headline_table.csv"))
    fig2 = by_fig["fig_eval_longbench_v1"]["summary"]
    ll_lb_95 = [r for r in l1 if r["panel"] == "llada_longbench_v1" and r["arm"] == "a4b:c2:r4@95"][0]
    dg_lb_95 = [r for r in l2 if r["panel"] == "dg_longbench_v1" and r["arm"] == "a2:carry:r4@95"][0]
    assert fig2["llada_longbench_v1"]["stable_dllm"]["95"]["score"] == pytest.approx(float(ll_lb_95["score"]))
    assert fig2["dg_longbench_v1"]["stable_dllm"]["95"]["score"] == pytest.approx(float(dg_lb_95["headline_score"]))

    # 3. Live scaling & ERR-001 fidelity exact match
    lv = _read_csv(resolve_from_index("live_vs_composed_1755mhz.csv"))
    dg_x = _read_csv(resolve_from_index("dg_full_crossover_1755mhz.csv"))
    fig3 = by_fig["fig_eval_live_speedup_scaling"]["summary"]
    sdar_8k = [r for r in lv if r["model"] == "sdar" and r["batch"] == "8" and r["length"] == "8192" and r["arm"] == "a4b:c2:r4@95"][0]
    assert fig3["panel_a_batched_live"]["sdar_95"][0]["equal_step_speedup"] == pytest.approx(float(sdar_8k["equal_step_speedup"]))
    dg_128_v = [r for r in dg_x if r["layers"] == "vllm" and r["length"] == "131072" and r["arm"] == "a2:carry:r4@95"][0]
    assert fig3["panel_b_dg_scaling"]["vllm_live_4k_to_128k"][-1][1] == pytest.approx(float(dg_128_v["live_equal_step_speedup"]))
    assert fig3["panel_c_fidelity"]["live_skip_95_range_pct"][0] >= 94.9

    # 4. Official kernels 12/12 real-overlap wins match CSV
    kern = _read_csv(resolve_from_index("official_kernels_1755mhz.csv"))
    fig4 = by_fig["fig_eval_official_kernels"]["summary"]
    assert fig4["n_real_overlap_cells"] == 12
    assert fig4["vs_mage_real_range"][0] > 1.0
    assert fig4["vs_sparsed_real_range"][0] > 1.5
    by_k = {(r["cell"], r["skip"], r["kernel"]): float(r["us"]) for r in kern if r["calls_per_graph"] == "8"}
    expected_max_sp = max(
        by_k[(c, s, "sparsed_flex")] / by_k[(c, s, "ours_real")]
        for c in ("sdar_8x32768", "sdar_4x65536", "llada_8x32768", "llada_4x131072")
        for s in ("0.7", "0.9", "0.95")
    )
    assert fig4["vs_sparsed_real_range"][1] == pytest.approx(expected_max_sp, rel=1e-3)

    # 5. Track 2 LCB v6 exact match
    lcb_dg = _read_csv(resolve_from_index("dg_lcb_v6_complete_table.csv"))
    fig5 = by_fig["fig_eval_reasoning_robustness"]["summary"]
    dg_lcb_75 = [r for r in lcb_dg if r["arm"] == "a2:carry:r4@75"][0]
    assert fig5["dg_lcb_v6"]["stable_dllm"]["75"]["score"] == pytest.approx(float(dg_lcb_75["score"]))
    assert fig5["dg_lcb_v6"]["flashblock_flips"] == 24

    # 6. k_min floor ablation exact match against Stage 1B dev sweep CSV
    km = _read_csv(KMIN_CSV_PATH)
    fig6 = by_fig["fig_eval_task_breakdown_and_kmin"]["summary"]
    sdar_k1536 = [r for r in km if r["model"] == "sdar" and r["cohort"] == "lbv1_exposed_dev" and r["skip_pct"] == "95" and r["k_min"] == "1536"][0]
    assert fig6["kmin_sweep_95"]["sdar_delta_all"][2] == pytest.approx(float(sdar_k1536["delta_all_vs_dense_pp"]))
    assert fig6["kmin_sweep_95"]["sdar_32k_overhead_pct"][2] == 0.0

    # 7. Motivation preview has explicit 95 tick
    fig7 = by_fig["fig_motivation_preview"]["summary"]
    assert 95 in fig7["xticks_skips"]


def test_zero_internal_jargon_in_rendered_pdfs_and_guide():
    # Check pdftotext output of every rendered PDF
    for name in EXPECTED_FIGURES:
        pdf = FIG_DIR / f"{name}.pdf"
        txt = subprocess.check_output(["pdftotext", str(pdf), "-"], text=True)
        low = txt.lower()
        for bad in FORBIDDEN_JARGON:
            assert bad not in low, f"Forbidden codename {bad!r} found in rendered PDF {name}"
        assert not FORBIDDEN_WORD_RE.search(txt), f"Forbidden host codename found in {name}: {txt}"

    # Check FIGURES_GUIDE.md
    guide_txt = GUIDE_PATH.read_text(encoding="utf-8")
    guide_low = guide_txt.lower()
    for bad in FORBIDDEN_JARGON:
        assert bad not in guide_low, f"Forbidden codename {bad!r} found in FIGURES_GUIDE.md"
    assert not FORBIDDEN_WORD_RE.search(guide_txt), "Forbidden host codename found in FIGURES_GUIDE.md"

    # Check plot-facing label/title/text string literals in generator scripts via AST
    plot_calls = {"set_title", "set_xlabel", "set_ylabel", "text", "annotate", "suptitle"}
    for script in SCRIPTS_DIR.glob("make_fig_*.py"):
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fname = node.func.attr if isinstance(node.func, ast.Attribute) else ""
                if fname in plot_calls:
                    for arg in list(node.args) + [kw.value for kw in node.keywords]:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            val_low = arg.value.lower()
                            for bad in FORBIDDEN_JARGON:
                                assert bad not in val_low, f"Forbidden jargon {bad!r} in {script.name} {fname}()"
                # Also check label=... keyword anywhere
                for kw in node.keywords:
                    if kw.arg == "label" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value if hasattr(kw.value, "value") else None, str):
                        val_low = kw.value.value.lower()
                        for bad in FORBIDDEN_JARGON:
                            assert bad not in val_low, f"Forbidden jargon {bad!r} in {script.name} label="


def test_read_only_directories_untouched():
    status = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        text=True,
    )
    for ln in status.splitlines():
        if not ln.strip():
            continue
        path = ln[3:].strip()
        for ro in READ_ONLY_PREFIXES:
            assert not path.startswith(ro), f"Read-only path modified or untracked: {path}"
