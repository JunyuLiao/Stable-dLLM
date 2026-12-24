"""Gate 1.16 Stage 0A: clean, privacy-scanned local Git commits of the verified Gate 1.14 / 1.15 work (no push).

``python -m experiments.gate1_16_git select <1|2>``
    Print the pre-registered path set of Commit 1 (Gate 1.14 / 1.15 production code and tests) or Commit 2
    (governance docs and the sanitized public Gate 1.14 attempt002 / Gate 1.15 attempt001 reports).
``python -m experiments.gate1_16_git scan <label>``
    Zero-finding privacy scan of every *staged* file -> ``stage0_prep/attempt001/privacy_scan_<label>.json``.
``python -m experiments.gate1_16_git receipt <sha1> <sha2>``
    ``stage0_prep/attempt001/git_commits.json`` (commit SHAs, files, scans, frozen hashes, GS identity).

Report selection (the Gate 1.14 Stage 0 rule, ``experiments/gate1_14_stage0.py``, restricted to the two studies):
every non-ignored file under the verified ``final_report`` attempt (Gate 1.14 ``attempt002``, Gate 1.15
``attempt001``) plus the stage-level receipts, frozen specs, decisions, protocols and summaries directly in
``<study>/<stage>/attemptNNN/``. Per-request JSONL, queue scripts and logs, reservation leases and every ``private`` /
``private_cache`` / ``cache`` path are never staged. Unrelated dirty files are left untouched.
"""
import argparse
import fnmatch
import json
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]

C1_PATTERNS = ("experiments/gate1_14_*.py", "experiments/gate1_15_*.py", "tests/test_gate1_14_*.py",
               "tests/test_gate1_15_*.py")
C2_GS = ("Global_Supervisor/DECISION_LOG.md", "Global_Supervisor/README.md",
         "Global_Supervisor/GATE1_15_PROTOCOL_SOTA_AUDIT_HANDOFF.md", "Global_Supervisor/GATE2_3_EXECUTION_PLAN.md",
         "Global_Supervisor/GATE1_16_DUAL_TOPP_HANDOFF.md")
C2_STUDIES = {"gate1_14_model3_sdar_onboard_20261209": "attempt002",
              "gate1_15_protocol_sota_audit_20261209": "attempt001"}
STAGE_NAMES = ("receipt.json", "final_complete.json", "summary.md", "README.md", "go_no_go.json")
STAGE_GLOBS = ("frozen_*.json", "*spec*.json", "*protocol*.json", "*decision*.json", "*plan*.json",
               "*adoption*.json", "*verdict*.json", "*summary*.json", "*summary*.md", "*audit*.md",
               "*audit*.json", "*identity*.json", "*inventory*.json", "*matrix*.json")
STAGE_SKIP_DIRS = {"queue", "reservation", "logs", "worker", "stage0_git_commit"}
SELECT_MAX_BYTES = 4 << 20


def git(*args, check=True):
    return subprocess.run(["git", *args], cwd=REPO, check=check, capture_output=True, text=True).stdout


def candidates():
    untracked = git("ls-files", "--others", "--exclude-standard").splitlines()
    modified = git("diff", "--name-only").splitlines()
    return sorted(set(untracked) | set(modified))


def _match(path, patterns):
    return any(fnmatch.fnmatchcase(path, p) for p in patterns)


def commit1(paths=None):
    paths = candidates() if paths is None else paths
    return [p for p in paths if _match(p, C1_PATTERNS) and p.count("/") == 1]


def report_file(path):
    from experiments.gate1_16_common import BINARY_SUFFIX, PRIVATE_PARTS
    parts = path.split("/")
    if len(parts) < 3 or parts[0] != "results" or parts[1] not in C2_STUDIES:
        return False
    if PRIVATE_PARTS & set(parts) or Path(path).suffix in BINARY_SUFFIX or Path(path).suffix == ".log":
        return False
    if (REPO / path).is_file() and (REPO / path).stat().st_size > SELECT_MAX_BYTES:
        return False
    rest = parts[2:]
    if rest[0] == "final_report":
        return len(rest) >= 3 and rest[1] == C2_STUDIES[parts[1]]
    if len(rest) == 1:
        return rest[0] in STAGE_NAMES or _match(rest[0], STAGE_GLOBS)
    if len(rest) == 3 and re.fullmatch(r"attempt\d{3}", rest[1]) and rest[0] not in STAGE_SKIP_DIRS:
        return rest[2] in STAGE_NAMES or _match(rest[2], STAGE_GLOBS)
    return False


def commit2(paths=None, *, with_conflicts=False):
    from experiments.gate1_16_common import scan_file
    paths = candidates() if paths is None else paths
    out = [p for p in paths if p in C2_GS or report_file(p)]
    conflicts = sorted({f["file"] for p in out if p.startswith("results/") for f in scan_file(REPO / p, p)})
    out = sorted(p for p in out if p not in conflicts)
    return (out, conflicts) if with_conflicts else out


def staged():
    return git("diff", "--cached", "--name-only").splitlines()


def gs_identity():
    from experiments.gate1_16_common import sha
    files = sorted(p for p in (REPO / "Global_Supervisor").rglob("*") if p.is_file())
    return {str(p.relative_to(REPO)): sha(p) for p in files}


def main():
    from experiments import gate1_16_common as g
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("which", choices=("1", "2"))
    s = sub.add_parser("scan")
    s.add_argument("label")
    s = sub.add_parser("receipt")
    s.add_argument("sha1")
    s.add_argument("sha2")
    args = ap.parse_args()
    frozen = g.assert_frozen()
    if args.cmd == "select":
        print("\n".join(commit1() if args.which == "1" else commit2()))
        return
    g.S0P.mkdir(parents=True, exist_ok=True)
    if args.cmd == "scan":
        paths = staged()
        findings = []
        for rel in paths:
            if (REPO / rel).exists():
                findings += g.scan_file(REPO / rel, rel)
                if (REPO / rel).stat().st_size > (8 << 20):
                    findings.append(dict(file=rel, rule="oversize"))
        res = dict(label=args.label, staged_files=len(paths), findings=findings, passed=not findings,
                   rules=["gate1_7 raw-text/token field regex", "forbidden public keys (json/jsonl)",
                          "credential patterns", "no private/cache paths", "no tensors/datasets/binaries",
                          "<= 8 MiB", "no symlinks"], frozen_kernels=frozen, global_supervisor_sha256=gs_identity())
        g.write(g.S0P / f"privacy_scan_{args.label}.json", res)
        print(json.dumps(dict(label=args.label, staged=len(paths), findings=len(findings)), indent=1))
        for f in findings[:50]:
            print(f)
        if findings:
            raise SystemExit(1)
        return
    scans = {lab: g.read(g.S0P / f"privacy_scan_{lab}.json") for lab in ("commit1", "commit2")}
    commits = {}
    for name, ref in (("commit1", args.sha1), ("commit2", args.sha2)):
        files = git("show", "--name-only", "--format=", ref).split()
        commits[name] = dict(sha=git("rev-parse", ref).strip(), files=len(files), paths=files,
                             subject=git("log", "-1", "--format=%s", ref).strip())
    receipt = dict(gate="1.16", stage="stage0A_git_commit", branch=git("branch", "--show-current").strip(),
                   base_commit="6e961444a", commits=commits, pushed=False,
                   privacy_scans={k: dict(staged_files=v["staged_files"], findings=len(v["findings"]),
                                          passed=v["passed"]) for k, v in scans.items()},
                   privacy_findings_total=sum(len(v["findings"]) for v in scans.values()),
                   frozen_kernels=frozen, frozen_kernels_match=True,
                   global_supervisor_working_tree_matches_commit=git("status", "--porcelain",
                                                                     "Global_Supervisor/").strip() == "",
                   global_supervisor_sha256=gs_identity(), head_after=git("rev-parse", "HEAD").strip(),
                   reports_kept_local_scanner_conflict=commit2(with_conflicts=True)[1],
                   selection_rule=dict(commit1=list(C1_PATTERNS), commit2_gs=list(C2_GS),
                                       commit2_studies=C2_STUDIES, stage_names=list(STAGE_NAMES),
                                       stage_globs=list(STAGE_GLOBS)))
    g.write(g.S0P / "git_commits.json", receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("global_supervisor_sha256", "commits")}, indent=1))


if __name__ == "__main__":
    main()
