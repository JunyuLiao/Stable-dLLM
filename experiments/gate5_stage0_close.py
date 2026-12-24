"""Gate 5 Stage 0 (D-104) closeout on the CPU after the GPU release: unit tests, frozen-path check, privacy scan, ``receipt.json``, ``final_complete.json``.

Refuses to write the completion marker if the release is not verified, a private field or host path is in a public file, frozen files changed,
a scorer check failed or a unit test failed.
"""
import os
from pathlib import Path
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage0_common as c  # noqa: E402
from experiments.gate2m_common import scan_file  # noqa: E402

DELIVERABLES = ("summary.md", "cost_projection.json", "stage1_recommendation.md", "dataset_audit.json", "scorer_smoke.json", "dense_probe_table.json",
                "gpu_release_verification.json", "privacy_scan.json", "receipt.json")


def main():
    os.umask(0o022)
    release = c.read(c.FINAL / "gpu_release_verification.json")
    assert release["verified"] and release["released_before_hard_cap"], "GPU release not verified"
    assert c.read(c.FINAL / "scorer_smoke.json")["all_passed"]
    missing = [d for d in DELIVERABLES[:7] if not (c.FINAL / d).exists()]
    assert not missing, missing
    assert not any("@@" in (c.FINAL / d).read_text() for d in ("summary.md", "stage1_recommendation.md")), "unfilled gaps"
    frozen = c.assert_read_only() or c.read_only_clean()
    test = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_gate5_stage0.py"], cwd=REPO, capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    tests = re.sub(r" in .*", "", test.stdout.strip().splitlines()[-1])
    assert test.returncode == 0, tests
    scan = c.scan_tree(c.STUDY)
    code = [f for p in [*sorted((REPO / "experiments").glob("gate5_stage0_*.py")), REPO / "tests/test_gate5_stage0.py"] for f in scan_file(p, c.rel(p)) if f["rule"] == "credential_pattern"]
    c.write_public(c.FINAL / "privacy_scan.json", dict(gate=c.GATE, study=c.rel(c.STUDY), utc=c.utc(), finding_count=len(scan["findings"]) + len(code), code_files_checked_for_credentials=True,
                   **dict(scan, findings=scan["findings"] + code)), exist_ok=True)
    assert scan["passed"] and not code, scan["findings"] + code
    mode = oct(c.PRIVATE.stat().st_mode & 0o777)
    assert mode == "0o700" and not c.PRIVATE_CACHE.exists()
    n = {m: {p: sum(1 for _ in open(f)) for p in c.PANELS if (f := c.PROBE / "dense" / m / f"{p}.jsonl").exists()} for m in c.MODELS}
    receipt = dict(gate=c.GATE, decision=c.DECISION, status="complete", utc=c.utc(), **c.git_identity(), protocol="protocol/gate5_stage0_protocol.json", dense_items=n,
                   timing_requests={m: sum(1 for _ in open(f)) for m in c.MODELS if (f := c.PROBE / "timing" / f"{m}.jsonl").exists()}, timing_outputs_scored=False,
                   arms=dict(dense=c.DENSE, stable=c.STABLE, sota=c.MAGE, sota_longbench=c.SPARSED), lease_started_utc=release["lease_started_utc"], lease_hours=release["lease_hours_at_release"],
                   gpu_release_verified=True, hard_limit_met=release["released_before_hard_cap"], unit_tests=tests, read_only_clean=frozen, private_cache_purged=True, private_dir_mode=mode,
                   deviations="receipts/run_notes.md", sealed_reserves_opened=[], pushed=False)
    c.write_public(c.FINAL / "receipt.json", receipt, exist_ok=True)
    c.write_public(c.FINAL / "final_complete.json", dict(gate=c.GATE, decision=c.DECISION, complete=True, utc=c.utc(), git_commit=receipt["git_commit"], branch=receipt["branch"],
                   deliverables=list(DELIVERABLES), privacy_findings=0, gpu_release_verified=True, private_cache_purged=True, private_dir_mode=mode), exist_ok=True)
    print("complete", tests, "files scanned", scan["files_scanned"], n)


if __name__ == "__main__":
    main()
