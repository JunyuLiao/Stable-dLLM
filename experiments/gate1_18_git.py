"""Gate 1.18 Stage 0A: clean, privacy-scanned local Git commits of the verified Gate 1.17 work (no push).

``python -m experiments.gate1_18_git select <1|2>``
    Print the pre-registered path set of Commit 1 (Gate 1.17 production code and tests ``experiments/gate1_17_*.py``,
    ``tests/test_gate1_17_*.py``) or Commit 2 (governance docs ``Global_Supervisor/{DECISION_LOG.md, README.md,
    GATE1_17_COND_TOPP_FRONTIER_HANDOFF.md, GATE1_18_RCE_BALANCED_CO_DESIGN_HANDOFF.md}`` that differ from HEAD, every
    file of the public Gate 1.17 report ``results/gate1_17_cond_topp_20261210/final_report/attempt001/`` and the two
    independent design reviews ``results/gate1_18_design_reviews_20261211/{reviewer1.md, reviewer2.md}``).
``python -m experiments.gate1_18_git scan <label>``
    Zero-finding privacy scan of every *staged* file -> ``stage0_prep/attempt001/privacy_scan_<label>.json``.
``python -m experiments.gate1_18_git receipt <sha1> <sha2>``
    ``stage0_prep/attempt001/git_commits.json`` (commit SHAs, files, scans, frozen hashes, GS identity, no push) and
    ``stage0_prep/attempt001/readonly_snapshot.json`` (Global_Supervisor + review memo SHA-256 asserted later).

Private / private_cache / cache paths, tensors, logs and files > 4 MiB are never selected; unrelated dirty files
(``HANDOFF.md``, ``docs/``, other studies) are left untouched.
"""
import argparse
import fnmatch
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

BASE = "daaeabc0d"
C1_PATTERNS = ("experiments/gate1_17_*.py", "tests/test_gate1_17_*.py")
C2_GS = ("Global_Supervisor/DECISION_LOG.md", "Global_Supervisor/README.md",
         "Global_Supervisor/GATE1_17_COND_TOPP_FRONTIER_HANDOFF.md",
         "Global_Supervisor/GATE1_18_RCE_BALANCED_CO_DESIGN_HANDOFF.md")
C2_REPORT = "results/gate1_17_cond_topp_20261210/final_report/attempt001/"
C2_REVIEWS = ("results/gate1_18_design_reviews_20261211/reviewer1.md",
              "results/gate1_18_design_reviews_20261211/reviewer2.md")
SELECT_MAX_BYTES = 4 << 20


def git(*args, check=True):
    return subprocess.run(["git", *args], cwd=REPO, check=check, capture_output=True, text=True).stdout


def candidates():
    untracked = git("ls-files", "--others", "--exclude-standard").splitlines()
    modified = git("diff", "--name-only").splitlines()
    return sorted(set(untracked) | set(modified))


def commit1(paths=None):
    paths = candidates() if paths is None else paths
    return [p for p in paths if any(fnmatch.fnmatchcase(p, pat) for pat in C1_PATTERNS) and p.count("/") == 1]


def report_file(path):
    from experiments.gate1_16_common import BINARY_SUFFIX, PRIVATE_PARTS
    if not path.startswith(C2_REPORT):
        return False
    parts = set(path.split("/"))
    if PRIVATE_PARTS & parts or Path(path).suffix in BINARY_SUFFIX or Path(path).suffix == ".log":
        return False
    return (REPO / path).is_file() and (REPO / path).stat().st_size <= SELECT_MAX_BYTES


def commit2(paths=None, *, with_conflicts=False):
    from experiments.gate1_16_common import scan_file
    paths = candidates() if paths is None else paths
    out = [p for p in paths if p in C2_GS or p in C2_REVIEWS or report_file(p)]
    conflicts = sorted({f["file"] for p in out if p.startswith("results/") for f in scan_file(REPO / p, p)})
    out = sorted(p for p in out if p not in conflicts)
    return (out, conflicts) if with_conflicts else out


def staged():
    return git("diff", "--cached", "--name-only").splitlines()


def main():
    from experiments import gate1_18_common as g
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
                if any(part in ("private", "private_cache", "cache") for part in Path(rel).parts):
                    findings.append(dict(file=rel, rule="private_path_staged"))
        res = dict(label=args.label, staged_files=len(paths), staged_paths=paths, findings=findings,
                   passed=not findings,
                   rules=["gate1_7 raw-text/token field regex", "forbidden public keys (json/jsonl)",
                          "credential patterns", "no private/cache paths", "no tensors/datasets/binaries",
                          "<= 8 MiB", "no symlinks"], frozen_kernels=frozen, global_supervisor_sha256=g.gs_identity())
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
                             subject=git("log", "-1", "--format=%s", ref).strip(),
                             parent=git("rev-parse", f"{ref}^").strip())
    remote = git("for-each-ref", "--format=%(refname)", "refs/remotes/").split()
    gs = g.gs_identity()
    receipt = dict(gate="1.18", stage="stage0a_git_commit", branch=git("branch", "--show-current").strip(),
                   base_commit=git("rev-parse", BASE).strip(), commits=commits, pushed=False,
                   head_contained_in_any_remote_ref=any(
                       subprocess.run(["git", "merge-base", "--is-ancestor", args.sha2, r], cwd=REPO).returncode == 0
                       for r in remote),
                   privacy_scans={k: dict(staged_files=v["staged_files"], findings=len(v["findings"]),
                                          passed=v["passed"]) for k, v in scans.items()},
                   privacy_findings_total=sum(len(v["findings"]) for v in scans.values()),
                   private_files_committed=[p for c in commits.values() for p in c["paths"]
                                            if any(x in ("private", "private_cache", "cache") for x in Path(p).parts)],
                   frozen_kernels=frozen, frozen_kernels_match=True,
                   gate117_sources_match=True,
                   global_supervisor_working_tree_matches_commit=git("status", "--porcelain",
                                                                     "Global_Supervisor/").strip() == "",
                   global_supervisor_sha256=gs, review_sha256=g.review_hashes(),
                   head_after=git("rev-parse", "HEAD").strip(),
                   reports_kept_local_scanner_conflict=commit2(with_conflicts=True)[1],
                   selection_rule=dict(commit1=list(C1_PATTERNS), commit2_gs=list(C2_GS), commit2_report=C2_REPORT,
                                       commit2_reviews=list(C2_REVIEWS), max_bytes=SELECT_MAX_BYTES))
    g.write(g.S0P / "git_commits.json", receipt)
    g.write(g.S0P / "readonly_snapshot.json", dict(utc=g.utc(), global_supervisor_sha256=gs,
                                                    review_sha256=g.review_hashes(), frozen_kernels=frozen,
                                                    frozen_gate117=dict(g.FROZEN17)))
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("global_supervisor_sha256", "commits")}, indent=1))


if __name__ == "__main__":
    main()
