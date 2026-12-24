"""Gate 2I (D-092) final tables, hygiene, privacy scan, receipt and completion marker (CPU)."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import stat
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2i_common as c  # noqa: E402

FORBIDDEN_PATTERNS = [
    ("private_path", re.compile(r"/home/exouser|/data/mw_finetune|E:/dlm|/mnt/|/root/")),
    ("credential", re.compile(r"\bhf_[A-Za-z0-9]{12,}|\bsk-[A-Za-z0-9]{16,}|BEGIN [A-Z ]*PRIVATE KEY")),
    # panels opened by the Stage 2 lock are allowed; the reserves that stay sealed are not
    ("sealed_ref", re.compile("sealed_cohort_inventory|" + "|".join(re.escape(x) for x in c.ALWAYS_SEALED))),
]
FORBIDDEN_JSON_KEYS = {
    "prompt", "prompts", "gold", "_gold", "reference", "raw_text", "completion",
    "output_ids", "token_ids", "input_ids", "tokens", "text",
}


def _scan_json_obj(obj, rel, findings, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_JSON_KEYS:
                findings.append(dict(file=rel, kind="forbidden_json_key", key=f"{path}.{k}" if path else k))
            _scan_json_obj(v, rel, findings, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, x in enumerate(obj[:50]):
            _scan_json_obj(x, rel, findings, f"{path}[{i}]")


def privacy_scan(study_root: Path):
    """Run canonical ``gate2d_common.scan_tree`` plus strict Gate 2I path/credential/key/sealed-data checks."""
    base = c.scan_tree(study_root)
    findings = list(base.get("findings") or [])
    scanned = 0
    for p in sorted(study_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(study_root).as_posix()
        if rel.startswith("private/") or rel.startswith("private_cache/") or rel.startswith("reservation/"):
            continue
        if p.name == "privacy_scan.json":
            continue
        scanned += 1
        raw = p.read_text(errors="replace")
        for kind, rx in FORBIDDEN_PATTERNS:
            if kind == "sealed_ref" and (rel.startswith("protocol/") or p.name in ("summary.md", "receipt.json")):
                # Protocol blocklist and prose disclosures state which sealed files were refused / never opened
                continue
            m = rx.search(raw)
            if m:
                findings.append(dict(file=rel, kind=kind, match=m.group(0)[:80]))
        if p.suffix == ".json":
            try:
                _scan_json_obj(json.loads(raw), rel, findings)
            except Exception as e:
                findings.append(dict(file=rel, kind="json_parse_error", detail=str(e)))
        elif p.suffix == ".jsonl":
            for ln, line in enumerate(raw.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    _scan_json_obj(json.loads(line), f"{rel}:{ln}", findings)
                except Exception as e:
                    findings.append(dict(file=f"{rel}:{ln}", kind="jsonl_parse_error", detail=str(e)))
    return dict(
        gate="2I",
        study=c.rel(study_root),
        files_scanned=scanned,
        canonical_scan_tree_findings=len(base.get("findings") or []),
        finding_count=len(findings),
        findings=findings,
        passed=(len(findings) == 0),
        utc=c.utc(),
    )


REQUIRED = ["summary.md", "stage1_predicated_kernels_1755mhz.csv", "stage2_dev_ablation_and_lock.csv",
            "stage3_unseen_confirmation.csv", "stage4_e2e_h100_1755mhz.csv", "receipt.json", "privacy_scan.json",
            "gpu_release_verification.json"]


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    c.write_csv(path, [{k: r.get(k, "") for k in keys} for r in rows])


def tables(final_dir):
    """Collect the public stage tables into the final report directory."""
    s1 = []
    for d, tag in ((c.STAGE1 / "parity", "parity"), (c.STAGE1 / "parity_fa4fix", "parity_pinned_fa4"),
                   (c.STAGE1 / "timing", "timing")):
        for f in sorted(d.glob("*.csv")):
            s1 += [dict(section="parity_failed_first_attempt" if "failed" in f.name else tag, **r) for r in _rows(f)]
    _write(final_dir / REQUIRED[1], s1)
    summ = c.read(c.STAGE2 / "analysis/stage2_summary.json")["summary"]
    lock = c.read(c.STAGE2_LOCK)
    s2 = [dict(section="cohort", **r) for r in _rows(c.STAGE2 / "analysis/stage2_cells.csv")]
    s2 += [dict(section="all10", **{k: ("" if v is None else v) for k, v in r.items()}) for r in summ]
    s2.append(dict(section="lock", unified=lock["c3_unified"], arm=lock["ablation"], cohort=" | ".join(lock["reasons"])))
    _write(final_dir / REQUIRED[2], s2)
    _write(final_dir / REQUIRED[3], [dict(section="panel", **r) for r in _rows(c.STAGE3 / "analysis/stage3_panels.csv")] +
           [dict(section="pooled_descriptive", **r) for r in _rows(c.STAGE3 / "analysis/stage3_pooled.csv")])
    s4 = [dict(section="decode_composition", **r) for r in _rows(c.STAGE4 / "analysis/stage4_decode.csv")]
    for f in sorted(c.STAGE4.glob("stage4_*.csv")):
        s4 += [dict(section="step_costs", timing="as_run", **r) for r in _rows(f)]
    for f in sorted(c.STAGE4.parent.glob("clockcheck_*_gap150/stage4_*.csv")):
        s4 += [dict(section="step_costs", timing="power_headroom", **r) for r in _rows(f)]
    s4 += [dict(section="clock_check", **r) for r in _rows(c.STAGE4.parent / "clockcheck_summary.csv")]
    live = c.STAGE3 / "analysis/dg_gw90k_live_w.csv"
    if live.exists():
        s4 += [dict(section="live_wall_clock", **r) for r in _rows(live)]
    _write(final_dir / REQUIRED[4], s4)
    return dict(stage1_rows=len(s1), stage2_rows=len(s2), stage4_rows=len(s4))


def finalize(final_dir: Path, meta: dict):
    final_dir.mkdir(parents=True, exist_ok=True)
    ro = c.read_only_clean()
    assert ro["unchanged"], f"Frozen read-only paths modified: {ro['changed']}"

    # Check private dir mode and private_cache removal
    priv_mode = oct(stat.S_IMODE(c.PRIVATE.stat().st_mode)) if c.PRIVATE.exists() else None
    cache_exists = c.PRIVATE_CACHE.exists()

    # Check GPU release verification
    gpu_rel_p = final_dir / "gpu_release_verification.json"
    gpu_rel = json.loads(gpu_rel_p.read_text()) if gpu_rel_p.exists() else None

    # Write receipt first (so privacy scan scans it too!)
    receipt = dict(
        gate="2I",
        decision="D-092",
        status="complete",
        utc=c.utc(),
        **c.git_identity(),
        read_only_clean=ro,
        private_dir_mode=priv_mode,
        private_cache_purged=(not cache_exists),
        gpu_release_verified=bool(gpu_rel and gpu_rel.get("verified")),
        **meta,
    )
    c.write_public(final_dir / "receipt.json", c.scrub_paths(receipt))

    scan = privacy_scan(c.STUDY)
    c.write_public(final_dir / "privacy_scan.json", scan)

    required = REQUIRED
    present = {f: (final_dir / f).exists() and (final_dir / f).stat().st_size > 0 for f in required}
    all_ok = (
        all(present.values())
        and scan["passed"]
        and ro["unchanged"]
        and (not cache_exists)
        and (priv_mode in (None, "0o700"))
        and bool(gpu_rel and gpu_rel.get("verified"))
    )
    fin = dict(
        gate="2I",
        decision="D-092",
        complete=all_ok,
        utc=c.utc(),
        **c.git_identity(),
        deliverables=present,
        privacy_findings=scan["finding_count"],
        gpu_release_verified=bool(gpu_rel and gpu_rel.get("verified")),
        private_cache_purged=(not cache_exists),
        private_dir_mode=priv_mode,
        read_only_unchanged=ro["unchanged"],
    )
    c.write_public(final_dir / "final_complete.json", fin)
    print(json.dumps(fin, indent=2), flush=True)
    if not all_ok:
        raise SystemExit("Gate 2I finalization checks failed — inspect final_complete.json")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("tables", "finalize"))
    p.add_argument("--meta", default="{}", help="extra public JSON fields for receipt.json")
    args = p.parse_args(argv)
    os.umask(0o022)
    c.FINAL.mkdir(parents=True, exist_ok=True)
    if args.cmd == "tables":
        print(json.dumps(tables(c.FINAL)))
    else:
        finalize(c.FINAL, json.loads(args.meta))


if __name__ == "__main__":
    main()
