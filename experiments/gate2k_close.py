"""Gate 2K closeout on the CPU, after the GPU release: privacy scan, frozen-path check, ``receipt.json``, ``final_complete.json``.

Refuses to write the completion marker if the release is not verified, a private field or host path is found in a public file,
frozen code or an earlier result changed, or the unit tests did not all pass.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2k_common as c  # noqa: E402
from experiments.gate2m_common import scan_file, scan_tree  # noqa: E402

DELIVERABLES = ("summary.md", "verdicts.json", "gpu_release_verification.json", "privacy_scan.json", "receipt.json")
TABLES = ("stage1/roofline_bg_sweep.csv", "stage1/live_32k_multiblock.csv", "stage1/adakv_fm_ablation.csv", "stage1/c2_multibudget_replay.csv",
          "stage1/c2_logit_asymmetry_stats.csv", "stage2/c3ab_allocator_keys_beta.csv", "stage2/c3c_dg_factorial.csv", "stage2/c3d_value_norms.csv",
          "stage2/c4_cap_monotonicity_replay.csv", "stage3/c5a_sdar_code_recovery.csv", "stage3/c5b_masked_rows_r1.csv", "stage3/c5c_drift_tightness.csv")


def main():
    release = c.read(c.FINAL / "gpu_release_verification.json")
    assert release["verified"] and release["released_before_hard_cap"], "GPU release not verified"
    assert not (c.FINAL / "summary.md").read_text().count("@@"), "summary has unfilled gaps"
    missing = [t for t in TABLES if not (c.STUDY / t).exists()]
    assert not missing, missing
    frozen = c.assert_read_only() or c.read_only_clean()
    test = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_gate2k.py"], cwd=REPO, capture_output=True, text=True,
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    tests = test.stdout.strip().splitlines()[-1]
    assert test.returncode == 0, tests
    scan = scan_tree(c.STUDY)
    code = [f for p in [*sorted((REPO / "experiments").glob("gate2k_*.py")), REPO / "tests/test_gate2k.py"] for f in scan_file(p, c.rel(p))
            if f["rule"] in ("credential_pattern",)]
    c.write_public(c.FINAL / "privacy_scan.json", dict(gate="2K", study=c.rel(c.STUDY), utc=c.utc(), finding_count=len(scan["findings"]) + len(code),
                   code_files_checked_for_credentials=True, **dict(scan, findings=scan["findings"] + code)), exist_ok=True)
    assert scan["passed"] and not code, scan["findings"] + code
    verdicts = c.read(c.FINAL / "verdicts.json")
    receipt = dict(gate="2K", decision="D-099", status="complete", utc=c.utc(), **c.git_identity(), protocol="protocol/gate2k_protocol.json",
                   verdicts={k: v["verdict"] for k, v in verdicts.items() if isinstance(v, dict) and "verdict" in v},
                   lease_started_utc=release["lease_started_utc"], lease_hours=release["lease_hours_at_release"], gpu_release_verified=True,
                   hard_limit_met=release["released_before_hard_cap"], unit_tests=re.sub(r" in .*", "", tests), read_only_clean=frozen,
                   private_cache_purged=not c.PRIVATE_CACHE.exists(), private_dir_mode=oct(c.PRIVATE.stat().st_mode & 0o777),
                   peer_interruption="receipts/peer_interruption_20261223.json", deviations="receipts/run_notes.md",
                   sealed_reserves_opened=[], pushed=False)
    c.write_public(c.FINAL / "receipt.json", receipt, exist_ok=True)
    c.write_public(c.FINAL / "final_complete.json", dict(gate="2K", decision="D-099", complete=True, utc=c.utc(), git_commit=receipt["git_commit"],
                   branch=receipt["branch"], deliverables=list(DELIVERABLES), tables=list(TABLES), privacy_findings=0, gpu_release_verified=True,
                   private_cache_purged=receipt["private_cache_purged"], private_dir_mode=receipt["private_dir_mode"]), exist_ok=True)
    print("complete", receipt["verdicts"], tests, "files scanned", scan["files_scanned"])


if __name__ == "__main__":
    main()
