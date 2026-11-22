"""Shared count-only scalar trials for the four 45K budgets."""

import argparse
import math
from pathlib import Path

from .calibrate import CENTERS, TOLERANCE, pooled
from .campaign import load, manifests
from .checkpoints import file_hash, seal_json
from .prepare import digest, json_bytes, save
from .runner import Worker, verify_sources

BUDGETS = (512, 256, 128, 64)
LIMITS = {"blasst_cti_r4": 4, "v2_cti_r4": 8, "cgate_v2_cti_r4": 8}


def nearest(points, target):
    return min(points, key=lambda p: abs(p["sparsity"] - target))


def next_probe(points, center, target):
    if not points:
        return center
    closest = nearest(points, target)
    ordered = sorted(points, key=lambda p: p["log_parameter"])
    brackets = [(left, right) for left, right in zip(ordered, ordered[1:])
                if (left["sparsity"] - target) * (right["sparsity"] - target) < 0]
    if brackets:
        left, right = min(brackets, key=lambda pair:
                          min(abs(p["sparsity"] - target) for p in pair))
        ratio = (target - left["sparsity"]) / (right["sparsity"] - left["sparsity"])
        ratio = max(0.15, min(0.85, ratio))
        return left["log_parameter"] + ratio * (right["log_parameter"] - left["log_parameter"])
    # Expand from the best measured point. Try the expected direction first,
    # while allowing the search to discover a nonmonotone response.
    direction = 1 if closest["sparsity"] < target else -1
    used = {p["log_parameter"] for p in points}
    for distance in (4.0, -4.0, 8.0, -8.0, 12.0, -12.0, 2.0, -2.0, 1.0, -1.0):
        candidate = closest["log_parameter"] + direction * distance
        if center - 14 <= candidate <= center + 14 and candidate not in used:
            return candidate
    return None


def calibrate(config_path, out):
    config = load(config_path)
    verify_sources(config)
    prepared = Path(config["prepared"])
    rows = manifests(prepared, "calibration")
    if len(rows) != 8 or digest(json_bytes(rows)) != config["manifest_sha256"]:
        raise ValueError("Count-only graph manifest changed")
    tokens = [load(prepared / "private" / f"{row['id']}.json") for row in rows]
    if any(digest(json_bytes(ids)) != row["input_sha256"] for row, ids in zip(rows, tokens, strict=True)):
        raise ValueError("Count-only rendered inputs changed")
    arm = config["arm"]
    if config["limit"] != LIMITS[arm]:
        raise ValueError("Count-only search limit changed")
    targets = {budget: config["targets"][str(budget)] for budget in BUDGETS}
    archived = config["previous"]
    points = [item["point"] for item in archived]
    for item in archived:
        source = Path(item["source"])
        if file_hash(source) != item["sha256"] or load(source)["point"] != item["point"]:
            raise ValueError("Archived scalar changed")
    out.mkdir(exist_ok=False)
    runtime = None
    # Round-robin refinements give every level a chance to use the common
    # scalar cache. All adaptation is driven by observed physical counts.
    for index in range(config["limit"]):
        unmatched = [budget for budget in BUDGETS if not points
                     or abs(nearest(points, targets[budget])["sparsity"] - targets[budget]) > TOLERANCE]
        if not unmatched:
            break
        budget = unmatched[index % len(unmatched)]
        log_parameter = next_probe(points, CENTERS[arm], targets[budget])
        if log_parameter is None or log_parameter in {p["log_parameter"] for p in points}:
            break
        parameter = log_parameter if arm == "blasst_cti_r4" else math.exp(log_parameter)
        if runtime is None:
            runtime = Worker(Path(config["reservation"]), arm, parameter, 128, config["optimization"])
            save(out / "runtime_receipt.json", runtime.receipt)
        runtime.rt.parameter = parameter
        counts = []
        name = f"trial{index + 1:03}"
        for row, ids in zip(rows, tokens, strict=True):
            print(f"{name} {row['id']} started", flush=True)
            audit, _ = runtime.request(row, ids, clean=False, collect_spans=False)
            if audit["allocation_retries"]:
                raise ValueError("Calibration request retried allocation")
            work = {field: audit["counts"][field] for field in (
                "global_eligible", "global_kept", "global_mandatory", "N", "C",
                "refresh_layer_calls", "held_layer_calls")}
            counts.append({"id": row["id"], **work})
            print(f"{name} {row['id']} complete", flush=True)
        point = {"log_parameter": log_parameter, "parameter": parameter, **pooled(counts)}
        path = out / f"{name}.json"
        save(path, {"point": point, "counts_manifest_order": counts})
        seal_json(out / f"{name}_complete.json", {"sha256": file_hash(path),
                                                  "config_sha256": file_hash(config_path)})
        points.append(point)
    trials = sorted(out.glob("trial[0-9][0-9][0-9].json"))
    seal_json(out / "final_complete.json", {
        "status": "complete_count_calibration", "arm": arm, "targets": targets,
        "selected": {b: nearest(points, target) for b, target in targets.items()},
        "tolerance": TOLERANCE, "imported_distinct_scalars": len(archived),
        "new_count_only_requests": 8 * len(trials),
        "config_sha256": file_hash(config_path),
        "trial_hashes": {path.name: file_hash(path) for path in trials},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    calibrate(args.config, args.out)
