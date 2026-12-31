#!/usr/bin/env python3
"""Build all 7 Gate 5 publication figures, rasterize 300-DPI PNGs, run font/size audits, and emit manifests."""
from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Enforce CPU-only
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import make_fig_eval_live_speedup_scaling
import make_fig_eval_longbench_v1
import make_fig_eval_official_kernels
import make_fig_eval_pareto_ruler
import make_fig_eval_reasoning_robustness
import make_fig_eval_task_breakdown_and_kmin
import make_fig_motivation_preview
from common import FIG_DIR, MASTER_INDEX_PATH, OUT_ROOT, REPO_ROOT, rel_repo, sha256_file

BUILDERS = [
    make_fig_eval_pareto_ruler.build,
    make_fig_eval_longbench_v1.build,
    make_fig_eval_live_speedup_scaling.build,
    make_fig_eval_official_kernels.build,
    make_fig_eval_reasoning_robustness.build,
    make_fig_eval_task_breakdown_and_kmin.build,
    make_fig_motivation_preview.build,
]


def parse_pdffonts(pdf_path: Path) -> dict[str, Any]:
    out = subprocess.check_output(["pdffonts", str(pdf_path)], text=True)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    fonts = []
    type3_count = 0
    unembedded_count = 0
    for ln in lines[2:]:
        # Columns: name, type, encoding, emb, sub, uni, object ID
        m = re.match(r"^(\S+)\s+(Type \d[A-Za-z0-9]*|TrueType|CID \S+|OpenType)\s+(\S+)\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+(.*)$", ln)
        if m:
            fname, ftype, enc, emb, sub, uni, _ = m.groups()
        else:
            parts = ln.split()
            fname = parts[0]
            # Find emb/sub/uni triplet (yes/no)
            idx = next(i for i in range(len(parts) - 2) if parts[i] in ("yes", "no") and parts[i + 1] in ("yes", "no") and parts[i + 2] in ("yes", "no"))
            ftype = " ".join(parts[1:idx - 1])
            enc = parts[idx - 1]
            emb, sub, uni = parts[idx], parts[idx + 1], parts[idx + 2]
        if "Type 3" in ftype:
            type3_count += 1
        if emb != "yes":
            unembedded_count += 1
        fonts.append({"name": fname, "type": ftype, "encoding": enc, "embedded": emb == "yes", "subset": sub == "yes"})
    return {
        "fonts": fonts,
        "font_count": len(fonts),
        "type3_count": type3_count,
        "unembedded_count": unembedded_count,
        "passed": type3_count == 0 and unembedded_count == 0 and len(fonts) > 0,
    }


def parse_pdf_size_in(pdf_path: Path) -> tuple[float, float]:
    out = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    m = re.search(r"Page size:\s+([0-9.]+)\s+x\s+([0-9.]+)\s+pts", out)
    if not m:
        raise RuntimeError(f"Could not parse Page size from pdfinfo for {pdf_path}")
    return (round(float(m.group(1)) / 72.0, 4), round(float(m.group(2)) / 72.0, 4))


def rasterize_png(pdf_path: Path) -> Path:
    prefix = pdf_path.with_suffix("")
    subprocess.check_call(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_path), str(prefix)])
    png_path = pdf_path.with_suffix(".png")
    if not png_path.exists() or png_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to rasterize {png_path}")
    return png_path


def git_info() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "-C", str(REPO_ROOT), "branch", "--show-current"], text=True).strip()
    return {"branch": branch, "head_commit": commit}


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    manifest_entries = []
    audit_entries = []

    for builder in BUILDERS:
        info = builder(FIG_DIR)
        pdf_path = REPO_ROOT / info["pdf"]
        png_path = rasterize_png(pdf_path)
        w_in, h_in = parse_pdf_size_in(pdf_path)
        font_chk = parse_pdffonts(pdf_path)

        target_w = info["width_in"]
        width_ok = abs(w_in - target_w) <= 0.05

        info["png"] = rel_repo(png_path)
        info["measured_width_in"] = w_in
        info["measured_height_in"] = h_in
        info["pdf_bytes"] = pdf_path.stat().st_size
        info["png_bytes"] = png_path.stat().st_size
        info["pdf_sha256"] = sha256_file(pdf_path)
        info["font_audit"] = {
            "type3_count": font_chk["type3_count"],
            "unembedded_count": font_chk["unembedded_count"],
            "font_count": font_chk["font_count"],
            "passed": font_chk["passed"],
        }
        manifest_entries.append(info)

        audit_entries.append({
            "figure": info["figure"],
            "pdf": info["pdf"],
            "png": info["png"],
            "target_width_in": target_w,
            "measured_width_in": w_in,
            "measured_height_in": h_in,
            "width_within_0p05in": width_ok,
            "font_check": font_chk,
            "all_passed": width_ok and font_chk["passed"],
        })

    ts = datetime.now(timezone.utc).isoformat()
    ginfo = git_info()

    manifest = {
        "decision": "D-124",
        "generated_utc": ts,
        "git": ginfo,
        "canonical_master_index": rel_repo(MASTER_INDEX_PATH),
        "n_figures": len(manifest_entries),
        "figures": manifest_entries,
    }
    audit = {
        "decision": "D-124",
        "generated_utc": ts,
        "git": ginfo,
        "all_figures_passed": all(e["all_passed"] for e in audit_entries),
        "zero_type3_fonts": all(e["font_check"]["type3_count"] == 0 for e in audit_entries),
        "all_fonts_embedded": all(e["font_check"]["unembedded_count"] == 0 for e in audit_entries),
        "all_widths_matched": all(e["width_within_0p05in"] for e in audit_entries),
        "figures": audit_entries,
    }

    with open(OUT_ROOT / "figure_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(OUT_ROOT / "font_and_audit_check.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(f"Built {len(manifest_entries)} figures. All passed font+size audit: {audit['all_figures_passed']}")
    for e in audit_entries:
        fc = e["font_check"]
        print(f"  {e['figure']:34s} {e['measured_width_in']:.2f}x{e['measured_height_in']:.2f} in | "
              f"fonts={fc['font_count']} type3={fc['type3_count']} unemb={fc['unembedded_count']} ok={e['all_passed']}")


if __name__ == "__main__":
    main()
