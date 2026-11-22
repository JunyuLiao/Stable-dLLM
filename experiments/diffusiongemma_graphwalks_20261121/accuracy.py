"""Run and independently validate the frozen 30-graph 45K accuracy panel."""

import argparse
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

from .accuracy_calibrate import BUDGETS, LIMITS, TOLERANCE
from .accuracy_prepare import PREPARED, PREVIOUS
from .calibrate import pooled
from .campaign import CONTROLS, STUDY, Campaign, load, manifests, names
from .checkpoints import Checkpoints, file_hash, seal_json
from .prepare import digest, json_bytes, save
from .runner import replay_key, request_seed
from .runtime_identity import runtime_identity

OLD = STUDY / "attempt002"
RESERVATION = STUDY / "reservation/attempt003"
QUALIFICATION = STUDY / "qualification/attempt003"
PROTOCOL = STUDY / "ACCURACY_45K_PROTOCOL.md"
MASS = "mass_prefix_r4"


def sha(value):
    return digest(json_bytes(value))


def verify_files(directory, files):
    for name, expected in files.items():
        if file_hash(directory / name) != expected:
            raise ValueError(f"Archive checksum differs: {directory / name}")


class Accuracy(Campaign):
    def __init__(self, root):
        self.root = root
        self.prepared = PREPARED
        self.reservation = RESERVATION
        self.card = STUDY / "source/attempt001/private/README.md"
        self.receipt = load(PREPARED / "receipt.json")
        self.rows = manifests(PREPARED, "development")
        self.calibration_rows = manifests(PREPARED, "calibration")
        self.old = load(OLD / "restart_binding.json")
        self.execution = self.old["identity"]
        self.commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        self.runtime = runtime_identity()
        if (sha(self.execution) != self.old["identity_sha256"] or self.runtime != self.execution["runtime"]
                or file_hash(RESERVATION / "lease.json") != self.execution["reservation_sha256"]
                or file_hash(QUALIFICATION / "controls_complete.json") != self.execution["controls_complete_sha256"]
                or file_hash(PREVIOUS / "receipt.json") != self.execution["preparation_sha256"]
                or self.receipt["original_preparation_sha256"] != self.execution["preparation_sha256"]
                or file_hash(PREPARED / "private/gold.json") != self.receipt["panel_gold_sha256"]):
            raise ValueError("Deployed source, runtime, preparation, controls or lease changed")
        self.sources = dict(self.execution["sources"])
        for path in sorted(Path(__file__).parent.glob("accuracy*.py")) + [PROTOCOL]:
            path = path.relative_to(Path.cwd()) if path.is_absolute() else path
            if path.read_bytes() != subprocess.check_output(["git", "show", f"{self.commit}:{path}"]):
                raise ValueError(f"Uncommitted panel source: {path}")
            self.sources[str(path)] = file_hash(path)
        verify_files(Path.cwd(), self.sources)
        deploy = load(OLD / "refresh_deploy.json")
        if (deploy["runtime"] != self.runtime or deploy["source_commit"] != self.execution["source_commit"]
                or deploy["prep_sha256"] != self.execution["preparation_sha256"]):
            raise ValueError("Refresh deployment identity changed")
        self.optimization = deploy["arms"]
        for arm, choices in self.optimization.items():
            marker = OLD / "refresh_qualification" / arm / "attempt001/final_complete.json"
            if (choices["receipt_sha256"] != file_hash(marker) or choices["page_native_refresh"]
                    or choices["cache_gate_weights"] or load(marker)["promote"]):
                raise ValueError("Expected the qualified reference refresh")
        self.old_manifests = {split: {r["id"]: r for r in manifests(PREVIOUS, split)}
                              for split in ("development", "calibration")}
        for split, entries in (("development", self.rows), ("calibration", self.calibration_rows),
                               ("confirmation_reserve", manifests(PREPARED, "confirmation_reserve"))):
            if sha(entries) != self.receipt["splits"][split]["sha256"]:
                raise ValueError(f"Frozen {split} manifest differs")
        self.identity = {
            "source_commit": self.commit, "sources": self.sources, "runtime": self.runtime,
            "previous_execution_sha256": self.old["identity_sha256"],
            "preparation_sha256": file_hash(PREPARED / "receipt.json"),
            "refresh_deploy_sha256": file_hash(OLD / "refresh_deploy.json"),
            "reservation_sha256": self.execution["reservation_sha256"],
        }

    def old_config(self, directory, split):
        cfg = load(directory / "protocol.json")
        if (cfg["split"] != split or cfg["prepared"] != str(PREVIOUS)
                or cfg["reservation"] != str(RESERVATION)
                or cfg["source_commit"] != self.execution["source_commit"]
                or cfg["source_hashes"] != self.execution["sources"]
                or cfg["manifest_sha256"] != sha(list(self.old_manifests[split].values()))
                or cfg["optimization"] != self.optimization.get(cfg["arm"], {})):
            raise ValueError(f"Incompatible archived execution: {directory}")
        return cfg

    def old_stage(self, directory, settings):
        path = directory / "stage_complete.json"
        seal = load(path)
        if (seal["stage"] != str(directory.relative_to(OLD))
                or seal["settings_sha256"] != sha(settings)
                or seal["identity_sha256"] != self.old["identity_sha256"]):
            raise ValueError(f"Archived stage seal disagrees: {directory}")
        verify_files(directory, seal["files"])
        return file_hash(path)

    def count_archive(self):
        targets, archive, evidence = {}, {}, []
        for arm in (MASS, "blasst_cti_r4"):
            for budget in BUDGETS:
                directory = OLD / "calibration" / names((arm, budget)) / "45k"
                leaf = directory / "attempt001"
                cfg = self.old_config(directory, "calibration")
                if (cfg["arm"], cfg["budget"], cfg["bin"]) != (arm, budget, "45k"):
                    raise ValueError("Unexpected calibration cell")
                bound = load(leaf / "config_binding.json")
                settings = dict(cfg)
                if arm != MASS:
                    expected = OLD / "calibration" / names((MASS, budget)) / "45k/attempt001/final_complete.json"
                    if Path(settings["mass_reference"]) != expected:
                        raise ValueError("Archived mass target path changed")
                    settings["mass_reference"] = file_hash(expected)
                if (bound["config_sha256"] != file_hash(directory / "protocol.json")
                        or bound["identity_sha256"] != sha(settings)):
                    raise ValueError("Archived count identity changed")
                if (directory / "stage_complete.json").is_file():
                    self.old_stage(directory, settings)
                for seal in sorted(leaf.glob("trial*_complete.json")):
                    trial = leaf / (seal.name.replace("_complete", ""))
                    trial_hash = file_hash(trial)
                    if load(seal) != {"sha256": trial_hash, "identity_sha256": sha(settings)}:
                        raise ValueError("Count trial seal changed")
                    result = load(trial)
                    counts = result["counts_manifest_order"]
                    if [c["id"] for c in counts] != [r["id"] for r in self.calibration_rows]:
                        raise ValueError("Count-only graph pairing changed")
                    for row in self.calibration_rows:
                        if row != self.old_manifests["calibration"][row["id"]]:
                            raise ValueError("Count-only graph identity changed")
                    point = result["point"]
                    if any(point[key] != value for key, value in pooled(counts).items()):
                        raise ValueError("Archived pooled counts changed")
                    entry = {"source": str(trial), "point": point, "sha256": trial_hash,
                             "seal_sha256": file_hash(seal), "budget": budget, "arm": arm}
                    evidence.append(entry)
                    if arm == MASS:
                        final = load(leaf / "final_complete.json")
                        if final["selected"] != point or final["requests"] != 8:
                            raise ValueError("Mass target seal mismatch")
                        targets[budget] = point["sparsity"]
                    else:
                        scalar = point["parameter"]
                        if scalar in archive and load(Path(archive[scalar]["source"]))["counts_manifest_order"] != counts:
                            raise ValueError("Identical BLASST scalars showed different trajectories")
                        archive.setdefault(scalar, entry)
        if tuple(targets) != BUDGETS:
            raise ValueError("Missing exact-mass target")
        return targets, list(archive.values()), evidence

    def old_row_archive(self, arm, budget):
        directory = OLD / "development" / names(arm if arm in CONTROLS else (arm, budget))
        if arm not in CONTROLS:
            directory /= "45k"
        if not (directory / "stage_complete.json").is_file():
            return None
        cfg = self.old_config(directory, "development")
        if (cfg["arm"], cfg["budget"]) != (arm, budget or 128):
            raise ValueError("Archived selector or budget changed")
        return directory, cfg, self.old_stage(directory, cfg)

    def row_receipts(self, directory, cfg, rows, imported):
        leaf = directory / "attempt001"
        score = load(directory / "scores.json")
        original_gold = (PREVIOUS if imported else PREPARED) / "private/gold.json"
        old_gold = load(original_gold)
        current_gold = load(PREPARED / "private/gold.json")
        if (score["grader_sha256"] != self.receipt["grader_sha256"]
                or score["tokenizer_sha256"] != self.receipt["tokenizer_sha256"]
                or score["shard_sha256"] != file_hash(leaf / "final_complete.json")):
            raise ValueError("Archived score receipt identity changed")
        answers = {row["id"]: row for row in score["rows"]}
        binding = load(leaf / "config_binding.json")
        if binding != {"sha256": file_hash(directory / "protocol.json"), "expected_requests": len(cfg["ids"])}:
            raise ValueError("Shard config differs")
        runtime = load(leaf / "runtime_receipt.json")
        if (runtime["gpu_uuid"] != load(RESERVATION / "lease.json")["gpu_uuid"]
                or runtime["global_layers"] != [5, 11, 17, 23, 29] or runtime["local_dense"] is not True
                or runtime["page_native_refresh"] or runtime["cache_gate_weights"]):
            raise ValueError("Runtime failed GLOBAL-only reference attestation")
        result = {}
        for row in rows:
            question = row["id"]
            audit_path = leaf / f"{question}_audit.json"
            token_path = leaf / "private" / f"{question}.json"
            audit, tokens = load(audit_path), load(token_path)
            counts = audit["counts"]
            if (question not in cfg["ids"] or audit["id"] != question or audit["arm"] != cfg["arm"]
                    or audit["rng_seed"] != request_seed(question)
                    or (audit["bin"], audit["problem_type"]) != (row["bin"], row["problem_type"])
                    or audit["input_sha256"] != row["input_sha256"]
                    or sha(tokens) != audit["output_sha256"] or len(tokens) != audit["T"]
                    or old_gold[question] != current_gold[question]
                    or (imported and row != self.old_manifests["development"][question])
                    or counts["local_kept"] != counts["local_eligible"] or audit["allocation_retries"]
                    or sum(audit["canvas_calls"]) != counts["N"]
                    or len(audit["canvas_calls"]) != counts["C"]
                    or not 0 < counts["global_kept"] <= counts["global_eligible"]):
                raise ValueError(f"Incompatible generation or row identity: {directory}/{question}")
            if cfg["arm"] not in CONTROLS[:2]:
                refreshes = 5 * sum((n + 3) // 4 for n in audit["canvas_calls"])
                if (counts["consumer_paged_calls"] != 5 * counts["N"]
                        or counts["refresh_layer_calls"] != refreshes
                        or counts.get("global_dense_fallback") or counts.get("mass_quota_violations")):
                    raise ValueError(f"Sparse dispatch disagrees: {directory}/{question}")
            result[question] = {
                "question": question, "graph_sha256": row["graph_sha256"], "input_sha256": row["input_sha256"],
                "seed": audit["rng_seed"], "arm": cfg["arm"], "parameter": cfg["parameter"],
                "archive": imported, "directory": str(directory), "score": answers[question],
                "audit_sha256": file_hash(audit_path), "tokens_sha256": file_hash(token_path),
                "score_sha256": file_hash(directory / "scores.json"),
                "stage_sha256": file_hash(directory / "stage_complete.json"),
                "trajectory_sha256": sha([replay_key(audit), audit["input_sha256"], audit["rng_seed"]]),
            }
        return result

    def execute(self):
        from .accuracy_report import publish, release
        from scripts.gpu_reservation import environment

        environment(self.reservation)
        targets, archive, evidence = self.count_archive()
        original = {}
        cells = [(arm, None) for arm in CONTROLS] + [
            (arm, budget) for arm in (MASS, *LIMITS) for budget in BUDGETS]
        for arm, budget in cells:
            archived = self.old_row_archive(arm, budget)
            if archived:
                directory, cfg, _ = archived
                selected = [r for r in self.rows if r["id"] in cfg["ids"]]
                original[(arm, budget)] = self.row_receipts(directory, cfg, selected, imported=True)
        self.root.mkdir(exist_ok=False)
        self.checkpoints = Checkpoints(self.root, (), self.identity)
        save(self.root / "protocol.json", {
            **self.identity, "budgets": BUDGETS, "controls": CONTROLS,
            "graphs": 30, "untouched_45k_graphs": 62, "expected_scored": 570, "clean": False,
            "calibration_limits": LIMITS, "count_only_max": 8 * sum(LIMITS.values()),
            "calibration_targets": targets, "work_tolerance": TOLERANCE,
        })
        save(self.root / "import_calibration.json", {"targets": targets, "trials": evidence})
        parameters = {}
        count_requests = 0
        for arm, limit in LIMITS.items():
            directory = self.root / "calibration" / arm
            directory.mkdir(parents=True)
            config = self.config("calibration", arm=arm, targets={str(b): s for b, s in targets.items()},
                                 previous=archive if arm == "blasst_cti_r4" else [], limit=limit)
            save(directory / "protocol.json", config)
            leaf = directory / "attempt001"
            self.call("accuracy_calibrate", directory, "worker", directory / "protocol.json", leaf)
            self.checkpoints.seal(directory, config)
            fit = load(leaf / "final_complete.json")
            count_requests += fit["new_count_only_requests"]
            for budget, point in fit["selected"].items():
                parameters[arm, int(budget)] = point["parameter"]
        imports = {}
        for arm, budget in cells:
            parameter = parameters.get((arm, budget), 0.0)
            imports[names(arm if budget is None else (arm, budget))] = {
                q: row for q, row in original.get((arm, budget), {}).items() if row["parameter"] == parameter}
        reused = sum(map(len, imports.values()))
        durations = []
        for cell in imports.values():
            for row in cell.values():
                audit = Path(row["directory"]) / "attempt001" / f"{row['question']}_audit.json"
                durations.append(load(audit)["instrumented_W_seconds"])
        save(self.root / "import_scored.json", imports)
        seal_json(self.root / "generation_plan.json", {
            "scored_matrix": 570, "reused_scored": reused, "new_scored": 570 - reused,
            "new_count_only": count_requests, "imported_distinct_count_rows": 8 * (len(archive) + 4),
            "historical_mean_instrumented_seconds": mean(durations),
            "new_scored_estimated_gpu_hours_excluding_model_load": (570 - reused) * mean(durations) / 3600,
            "import_scored_sha256": file_hash(self.root / "import_scored.json"),
        })
        for arm, budget in cells:
            cell = names(arm if budget is None else (arm, budget))
            directory = self.root / "development" / cell
            missing = [r for r in self.rows if r["id"] not in imports[cell]]
            self.panel("development", arm, missing, directory, budget=budget or 128,
                       parameter=parameters.get((arm, budget), 0.0), clean=False)
            new = self.row_receipts(directory, load(directory / "protocol.json"), missing, imported=False)
            seal_json(directory / "coverage.json", {"rows": imports[cell] | new, "arm": arm, "budget": budget})
        publish(self, cells)
        release(self)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    panel = Accuracy(args.root)
    if args.preflight:
        targets, archived, _ = panel.count_archive()
        print({"targets": targets, "distinct_blasst": len(archived)})
    else:
        panel.execute()
