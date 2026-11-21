"""Reconstruct historical V31 pool membership and verify the published checksums."""

import argparse
import json
from pathlib import Path

from .prepare import digest, graph_digest, save
from .evaluator import PARQUET_SHA256

WINDOWS = {"22k": (20000, 26000), "45k": (40000, 56000), "90k": (76000, 116000)}


def map_exposure(parquet, inventory, summary, output):
    import pyarrow.parquet as pq

    if digest(parquet.read_bytes()) != PARQUET_SHA256:
        raise ValueError("Pinned source checksum mismatch")
    rows = json.loads(inventory.read_text())
    sources = pq.read_table(parquet, columns=["prompt", "answer_nodes"]).to_pylist()
    pools = json.loads(summary.read_text())["graphwalks_b16k"]["bins"]
    mapped = set()
    checks = {}
    for name, (lo, hi) in WINDOWS.items():
        stem = f"graphwalks_{name}"

        def row_id(row):
            return f"{stem}/row{row['source_row']:03d}"

        selected = []
        for problem in ("bfs", "parents"):
            candidates = [row for row in rows if row["problem_type"] == problem and lo <= row["prompt_tokens"] < hi]
            candidates.sort(key=lambda row: digest(row_id(row).encode()))
            selected.extend(candidates[:12])
        gold = {row_id(row): sources[row["source_row"]]["answer_nodes"] for row in selected}
        computed = digest((json.dumps(gold, sort_keys=True) + "\n").encode())
        expected = pools[f"{stem}_b16k"]["source_gold_sha256"]
        if len(gold) != 24 or computed != expected:
            raise ValueError(f"Historical {name} source-row membership did not match")
        for row in selected:
            if graph_digest(sources[row["source_row"]]["prompt"]) != row["graph_sha256"]:
                raise ValueError("Historical row did not match canonical graph")
            mapped.add(row["graph_sha256"])
        checks[name] = {"historical_rows": len(selected), "source_membership_sha256": expected}
    unexposed = {row["graph_sha256"] for row in rows} - mapped
    save(output, {
        "source": "The checksum-verified V31 source pools registered for the original GraphWalks stage A. "
                  "The documented cap pilot, screening and follow-up suites use subsets of these same pools.",
        "historical_pools": checks,
        "historical_summary_sha256": digest(summary.read_bytes()),
        "exposed_graphs": sorted(mapped),
        "unexposed_graphs": sorted(unexposed),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("parquet", "inventory", "summary", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    map_exposure(args.parquet, args.inventory, args.summary, args.output)
