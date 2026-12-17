"""Gate 2S-4 (D-070) CPU merge of the public request records into ``merged/attempt001/dg_lbv2_strat60/<phase>/<arm>/``
(read-only sources; run after Stage 3, before Stage 4, and again at closeout).

* audit ``dense_full_fix51994``: Gate 2S-2 60/60;
* audit ``allkept_fa4`` / ``em:2`` / ``geo@90`` / ``geo@95``: Gate 2S-2 items 0..40 + Gate 2S-4 Stage 1 items 41..59;
* audit 9 ``LB_SOTA9`` arms: Gate 2S-4 Stage 3 (0..59, or the guard-stopped prefix);
* clean ``dense_full_fix51994``: Gate 2S-4 Stage 2A (same-lease 1755 MHz); clean ``dense_piecewise`` / ``em:2`` /
  ``geo@90`` / ``geo@95``: Gate 2S-4 Stage 2B. Gate 2S-2's clean30 dense_full stays a parity reference only.

Each merged record carries ``source_gate`` ("2S-2" / "2S-4"); a duplicate item key across sources is refused. Private
output shards are read in place (``shard_of``).
"""
import argparse
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s4_common as c  # noqa: E402


def sources(phase, arm):
    """[(source_gate, {item_key: record})] feeding a merged (phase, arm)."""
    if phase == "audit":
        if arm == c.DENSE_FULL:
            return [("2S-2", c.g2s2_records("audit", arm))]
        if arm in c.STAGE1_ARMS:
            return [("2S-2", c.g2s2_records("audit", arm)), ("2S-4", c.own_records("stage1", "audit", arm))]
        if arm in c.LB_SOTA9:
            return [("2S-4", c.own_records("stage3", "audit", arm))]
        raise KeyError(arm)
    if arm == c.DENSE_FULL:
        return [("2S-4", c.own_records("stage2a", "clean", arm))]
    if arm in c.STAGE2B_ARMS:
        return [("2S-4", c.own_records("stage2b", "clean", arm))]
    raise KeyError(arm)


def merged(phase, arm):
    out = {}
    for gate, recs in sources(phase, arm):
        for k, r in recs.items():
            if k in out:
                raise ValueError(f"duplicate item {r['idx']} for {phase} {arm}")
            out[k] = dict(r, source_gate=gate)
    return sorted(out.values(), key=lambda r: r["idx"])


def shard_of(phase, arm, key, source_gate):
    if source_gate == "2S-2":
        return c.G2S2_SHARDS / phase / c.arm_dir(arm) / f"{key}.json"
    return c.shard_path(phase, arm, key)


def plan():
    return [("audit", a) for a in c.SCORED_AUDIT14] + [("clean", a) for a in c.CLEAN5]


def cmd_merge(args):
    os.umask(0o077)
    man = dict(gate="2S-4", utc=c.utc(), **c.git_identity(), panel=c.PANEL, leaves={})
    for phase, arm in plan():
        rows = merged(phase, arm)
        path = c.MERGED / c.PANEL / phase / c.arm_dir(arm) / "records.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for r in rows:
                if c.forbidden_keys_in(r):
                    raise ValueError("forbidden public key in a merged record")
                f.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
        os.replace(tmp, path)
        idx = [r["idx"] for r in rows]
        man["leaves"][f"{phase}|{arm}"] = dict(
            n=len(rows), idx=[min(idx), max(idx)] if idx else None,
            by_source={g: sum(r["source_gate"] == g for r in rows) for g in ("2S-2", "2S-4")},
            contiguous_prefix=idx == list(range(len(idx))))
    c.write_public(c.MERGED / "merge_manifest.json", man, exist_ok=True)
    print(json.dumps({k: v["n"] for k, v in man["leaves"].items()}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("merge")
    args = ap.parse_args(argv)
    {"merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
