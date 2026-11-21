"""Calibrate consumed GLOBAL tile counts on frozen calibration graphs."""

import argparse
import json
import math
from pathlib import Path

from .prepare import CONTEXT, LOOKAHEAD_RESERVE, MAX_OUTPUT, digest, json_bytes, save
from .checkpoints import seal_json
from .runner import Worker, verify_sources
from experiments.diffusiongemma_longbench_20261117.calibration import choose, next_log_parameter

CENTERS = {"blasst_cti_r4": 0.0, "v2_cti_r4": math.log(0.021), "cgate_v2_cti_r4": math.log(0.084)}
TOLERANCE = 0.005


def load(path):
    return json.loads(path.read_text())


def pooled(rows):
    eligible = sum(row["global_eligible"] for row in rows)
    kept = sum(row["global_kept"] for row in rows)
    if not 0 <= kept <= eligible or eligible == 0:
        raise ValueError("Invalid consumed work")
    return {"eligible": eligible, "kept": kept, "sparsity": 1 - kept / eligible}


def calibrate(config_path, out, previous=()):
    import os

    config = load(config_path)
    verify_sources(config)
    os.umask(0o077)
    base = Path(config["prepared"]) / "private"
    manifest = load(base / "calibration.json")
    if digest(json_bytes(manifest)) != config["manifest_sha256"]:
        raise ValueError("Calibration manifest mismatch")
    arm, bin_name, budget = config["arm"], config["bin"], config["budget"]
    chosen = [row for row in manifest if row["bin"] == bin_name]
    if len(chosen) != 8 or len({row["graph_sha256"] for row in chosen}) != 8:
        raise ValueError("Calibration needs eight independent graphs per bin")
    if arm != "mass_prefix_r4":
        reference = Path(config["mass_reference"])
        mass = load(reference)
        if (mass["status"] != "complete_count_calibration"
                or (mass["budget"], mass["bin"], mass["arm"]) != (budget, bin_name, "mass_prefix_r4")
                or mass["manifest_sha256"] != config["manifest_sha256"]
                or mass["source_commit"] != config["source_commit"]):
            raise ValueError("Mass reference identity changed")
        target = mass["selected"]["sparsity"]
        reference_sha = digest(reference.read_bytes())
    else:
        target = reference_sha = None

    out.mkdir(parents=True, exist_ok=False)
    identity = dict(config)
    if "mass_reference" in identity:
        identity["mass_reference"] = reference_sha
    identity_sha = digest(json_bytes(identity))
    save(out / "config_binding.json", {"config_sha256": digest(config_path.read_bytes()),
                                       "identity_sha256": identity_sha,
                                       "mass_reference_sha256": reference_sha})
    for leaf in previous:
        if load(leaf / "config_binding.json").get("identity_sha256") != identity_sha:
            raise ValueError("Calibration trial source has a different identity")
    worker = None
    points = []
    for trial in range(1 if target is None else 10):
        if target is None:
            log_parameter = parameter = 0.0
        else:
            center = CENTERS[arm]
            log_parameter = next_log_parameter(points, center, target)
            log_parameter = min(center + 14.0, max(center - 14.0, log_parameter))
            if log_parameter in {point["log_parameter"] for point in points}:
                break
            parameter = log_parameter if arm == "blasst_cti_r4" else math.exp(log_parameter)
        name = f"trial{trial + 1:03}"
        counts = None
        for leaf in previous:
            verified = leaf / f"{name}_complete.json"
            if not verified.is_file():
                continue
            old = leaf / (name + ".json")
            if load(verified) != {"sha256": digest(old.read_bytes()), "identity_sha256": identity_sha}:
                raise ValueError("Calibration trial checksum differs")
            prior = load(old)
            if prior["point"]["log_parameter"] != log_parameter or prior["point"]["parameter"] != parameter:
                raise ValueError("Archived calibration trial search order differs")
            counts = prior["counts_manifest_order"]
            if len(counts) != len(chosen) or [r["id"] for r in counts] != [r["id"] for r in chosen]:
                raise ValueError("Archived calibration trial graph pairing differs")
            break
        if counts is None:
            if worker is None:
                worker = Worker(Path(config["reservation"]), arm, 0.0, budget, config.get("optimization"))
                save(out / "runtime_receipt.json", worker.receipt)
            worker.rt.parameter = parameter
            counts = []
            for row in chosen:
                tokens = load(base / (row["id"] + ".json"))
                if digest(json_bytes(tokens)) != row["input_sha256"] or len(tokens) + MAX_OUTPUT + LOOKAHEAD_RESERVE > CONTEXT:
                    raise ValueError("Calibration input verification failed")
                print(f"{name} {row['id']} started", flush=True)
                record, _ = worker.request(row, tokens, clean=False, collect_spans=False)
                if record["allocation_retries"]:
                    raise ValueError("Calibration request retried allocation")
                work = {key: record["counts"][key] for key in (
                    "global_eligible", "global_kept", "global_mandatory", "N", "C",
                    "refresh_layer_calls", "held_layer_calls")}
                counts.append({"id": row["id"], **work})
                print(f"{name} {row['id']} complete", flush=True)
        point = {"trial": trial + 1, "log_parameter": log_parameter, "parameter": parameter, **pooled(counts)}
        record_path = out / (name + ".json")
        save(record_path, {"point": point, "counts_manifest_order": counts})
        seal_json(out / f"{name}_complete.json", {"sha256": digest(record_path.read_bytes()), "identity_sha256": identity_sha})
        points.append(point)
        print(json.dumps(point), flush=True)
        if target is None or abs(point["sparsity"] - target) <= TOLERANCE:
            break
    selected = points[0] if target is None else choose(points, target)
    save(out / "final_complete.json", {
        "status": "complete_count_calibration", "arm": arm, "bin": bin_name, "budget": budget,
        "source_commit": config["source_commit"], "manifest_sha256": config["manifest_sha256"],
        "selected": selected, "target": target, "tolerance": TOLERANCE,
        "mass_reference_sha256": reference_sha, "requests": len(chosen) * len(points), "candidates": len(points),
        "trials": {file.name: digest(file.read_bytes()) for file in sorted(out.glob("trial*.json"))},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--import-trials", type=Path, action="append", default=[])
    args = parser.parse_args()
    calibrate(args.config, args.out, args.import_trials)
