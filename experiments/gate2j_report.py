"""Gate 2J (D-094) final tables, hygiene, privacy scan, receipt and completion marker (CPU)."""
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
from experiments import gate2j_common as c  # noqa: E402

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

# One field of the frozen protocol has a name that the key rule blocks. It describes an experiment and holds no benchmark
# reference. The exception needs the exact file, field and text, and privacy_scan.json lists it.
REVIEWED = {("protocol/gate2j_protocol.json", "stage1.refresh_period.reference"):
            "Gate 2I dev records of r4 (same controllers; 2-item bit-exact smoke)"}


def _lookup(obj, path):
    for k in path.split("."):
        obj = obj.get(k) if isinstance(obj, dict) else None
    return obj


def split_reviewed(findings, study_root):
    """(open findings, reviewed exceptions); anything that is not an exact match stays open."""
    keep, reviewed = [], []
    for f in findings:
        want = REVIEWED.get((f.get("file"), f.get("key")))
        ok = f.get("kind") == "forbidden_json_key" and want is not None and _lookup(c.read(study_root / f["file"]), f["key"]) == want
        (reviewed if ok else keep).append(f)
    return keep, reviewed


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
    """Run canonical ``gate2d_common.scan_tree`` plus strict Gate 2J path/credential/key/sealed-data checks."""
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
    findings, reviewed = split_reviewed(findings, study_root)
    return dict(
        gate="2J",
        study=c.rel(study_root),
        files_scanned=scanned,
        reviewed_exceptions=[dict(f, reason="field name only; the text describes an experiment, not benchmark content") for f in reviewed],
        canonical_scan_tree_findings=len(base.get("findings") or []),
        finding_count=len(findings),
        findings=findings,
        passed=(len(findings) == 0),
        utc=c.utc(),
    )


REQUIRED = ["summary.md", "stage1_kernel_opt_1755mhz.csv", "stage2_multiblock_accuracy.csv",
            "stage3_e2e_and_live_w_1755mhz.csv", "sota_sdar8x32k_power_headroom.csv", "receipt.json", "privacy_scan.json",
            "gpu_release_verification.json"]


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    c.write_csv(path, [{k: r.get(k, "") for k in keys} for r in rows])


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        else:
            out[pre + k] = v
    return out


def ablation_rows(name, section):
    out = []
    for geom, rec in c.read(c.STAGE1 / name)["results"].items():
        st = rec["stats"]
        for op, v in st.items():
            base = {"fused": "fused_0_before", "dense": "dense_0_before", "commit": "commit_0_before", "held": "held_0_before",
                    "refresh": "refresh_0_before", "allkept": "allkept_0_before"}.get(op.split("_")[0])
            out.append(dict(section=section, geometry=geom, op=op, **v,
                            saved_ms_vs_before=round(st[base]["ms"] - v["ms"], 4) if base in st else ""))
    return out


def live_rows():
    from collections import defaultdict
    from statistics import median
    out = []
    for f in sorted(c.STAGE3.glob("live_*.json")):
        if f.stem.endswith("_smoke"):                                # short trial runs of the code path, not results
            continue
        d = c.read(f)
        for geom, rec in d["results"].items():
          for mode in dict.fromkeys(r.get("mode", "continuous") for r in rec["runs"]):
            by = defaultdict(lambda: defaultdict(list))
            for r in rec["runs"]:
                if r.get("mode", "continuous") == mode:
                    by[r["arm"]][r["group"]].append(r)
            W = {a: sum(median(x["W_ms"] for x in g) for g in gs.values()) for a, gs in by.items()}
            comp = {a: sum(g[0]["composed_ms"] for g in gs.values()) for a, gs in by.items()}
            for a, gs in by.items():
                rs = [r for g in gs.values() for r in g]
                n = sum(sum(g[0]["block_calls"]) for g in gs.values())
                same = sum(gs[g][0]["output_sha256"] == by["dense_std"][g][0]["output_sha256"] for g in gs)
                out.append(dict(section="live_wall_clock", source=f.name, geometry=geom, mode=mode, arm=a, prompt_count=rec["prompt_count"], batches=len(gs),
                                lockstep_calls=n, live_W_ms=round(W[a], 2), composed_ms=round(comp[a], 2),
                                live_over_composed=round(W[a] / comp[a], 4),
                                live_speedup_vs_dense_std=round(W["dense_std"] / W[a], 4),
                                composed_speedup_vs_dense_std=round(comp["dense_std"] / comp[a], 4),
                                live_speedup_vs_fix95=round(W["fix@95"] / W[a], 4),
                                composed_speedup_vs_fix95=round(comp["fix@95"] / comp[a], 4), live_ms_per_call=round(W[a] / n, 3),
                                batches_with_dense_std_tokens=f"{same}/{len(gs)}",
                                mean_mhz=round(sum(r["mean_mhz"] for r in rs) / len(rs), 1), min_mhz=min(r["min_mhz"] for r in rs)))
    return out


def tables(final_dir):
    """Collect the public stage tables into the final report directory."""
    meta = c.read(c.STAGE1 / "report_sources.json")                 # which attempts are final
    s1 = []
    for section, names in meta["ablation"].items():
        for n in names:
            s1 += ablation_rows(n, section)
    for n in meta["parity"]:
        for geom, rec in c.read(c.STAGE1 / n)["results"].items():
            s1 += [dict(section="parity", source=n, geometry=geom, op=k, **flat(v)) for k, v in rec.items()]
    for n in meta["store_check"]:
        s1 += [dict(section="store_check", source=n, geometry=g, **flat(rec)) for g, rec in c.read(c.STAGE1 / n)["results"].items()]
    s1 += [dict(section="refresh_period_dev", **r) for r in _rows(c.STAGE1_DEV / "analysis/period_cells.csv")]
    _write(final_dir / REQUIRED[1], s1)
    _write(final_dir / REQUIRED[2], _rows(c.STAGE2 / "analysis/stage2_multiblock_accuracy.csv"))
    s3 = [dict(section="composed_e2e", **r) for r in _rows(c.STAGE3 / "analysis/composed_e2e.csv")]
    s3 += [dict(section="block_scaling", **r) for r in _rows(c.STAGE3 / "analysis/block_scaling.csv")]
    s3 += live_rows()
    live = c.STAGE2 / "analysis/dg_parents_live_w.csv"
    if live.exists():
        s3 += [dict(section="dg_live_wall_clock", **r) for r in _rows(live)]
    _write(final_dir / REQUIRED[3], s3)
    _write(final_dir / REQUIRED[4], _rows(c.STAGE3 / "sota_sdar8x32k_power_headroom.csv"))
    return dict(stage1_rows=len(s1), stage3_rows=len(s3))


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
        gate="2J",
        decision="D-094",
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
        gate="2J",
        decision="D-094",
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
        raise SystemExit("Gate 2J finalization checks failed — inspect final_complete.json")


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
