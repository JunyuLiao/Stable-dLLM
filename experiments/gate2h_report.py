"""Gate 2H (D-090) final hygiene, privacy scan, receipt, and completion-marker builder."""
from __future__ import annotations

import argparse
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
from experiments import gate2h_common as c  # noqa: E402

FORBIDDEN_PATTERNS = [
    ("private_path", re.compile(r"/home/exouser|/data/mw_finetune|E:/dlm|/mnt/|/root/")),
    ("credential", re.compile(r"\bhf_[A-Za-z0-9]{12,}|\bsk-[A-Za-z0-9]{16,}|BEGIN [A-Z ]*PRIVATE KEY")),
    ("sealed_ref", re.compile(r"sealed_cohort_inventory|ruler32k_unseen|ruler128k_unseen|gw90k_bfs|\baime26\b")),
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
    """Run canonical ``gate2d_common.scan_tree`` plus strict Gate 2H path/credential/key/sealed-data checks."""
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
        gate="2H",
        study=c.rel(study_root),
        files_scanned=scanned,
        canonical_scan_tree_findings=len(base.get("findings") or []),
        finding_count=len(findings),
        findings=findings,
        passed=(len(findings) == 0),
        utc=c.utc(),
    )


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
        gate="2H",
        decision="D-090",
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

    required = [
        "summary.md",
        "phase1_drift_and_microbench.csv",
        "phase2_live_refresh_results.csv",
        "phase3_e2e_h100_1755mhz.csv",
        "receipt.json",
        "privacy_scan.json",
        "gpu_release_verification.json",
    ]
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
        gate="2H",
        decision="D-090",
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
        raise SystemExit("Gate 2H finalization checks failed — inspect final_complete.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--final-dir", default=str(c.FINAL))
    ap.add_argument("--scan-only", action="store_true")
    ap.add_argument("--meta-json", default="{}")
    args = ap.parse_args(argv)
    fdir = Path(args.final_dir).resolve()
    if args.scan_only:
        scan = privacy_scan(c.STUDY)
        print(json.dumps(scan, indent=2))
        sys.exit(0 if scan["passed"] else 1)
    finalize(fdir, json.loads(args.meta_json))


if __name__ == "__main__":
    main()
