"""Run the source-bound 50-question GraphWalks BFS sweep."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
from statistics import mean
import subprocess

from .accuracy import OLD, sha, verify_files
from .accuracy_calibrate import BUDGETS, LIMITS
from .accuracy_report import release
from .bfs_prepare import COHORTS, PREPARED, PRIOR, RENDERED, prior_seals
from .campaign import CONTROLS, STUDY, Campaign, load, manifests, names
from .checkpoints import Checkpoints, file_hash, seal_json
from .prepare import save
from .rescore import rescore
from .runner import assert_clean, replay_key, request_seed, verify_sources
from .runtime_identity import runtime_identity
from .verify_controls import verify_controls

PROTOCOL = STUDY / "BFS_45K_PROTOCOL.md"
RESERVATION = STUDY / "reservation/attempt004"
PRIOR_LEASE = STUDY / "reservation/attempt003"
CONTROL_ARCHIVE = STUDY / "qualification/attempt003"
MASS = "mass_prefix_r4"
CELLS = [(arm, budget) for arm in (MASS, *LIMITS) for budget in BUDGETS]


def stage(path, directory):
    binding = load(path / "restart_binding.json")
    settings = load(directory / "protocol.json")
    seal = load(directory / "stage_complete.json")
    if (binding["identity_sha256"] != sha(binding["identity"])
            or seal["identity_sha256"] != binding["identity_sha256"]
            or seal["settings_sha256"] != sha(settings)
            or seal["stage"] != str(directory.relative_to(path))
            or settings["source_hashes"] != binding["identity"]["sources"]
            or settings["source_commit"] != binding["identity"]["source_commit"]):
        raise ValueError(f"Shard execution identity differs: {directory}")
    verify_files(directory, seal["files"])
    return settings


class Bfs(Campaign):
    def __init__(self, root, previous):
        self.root = root
        self.previous = previous
        self.prepared = PREPARED
        self.reservation = RESERVATION
        self.card = STUDY / "source/attempt001/private/README.md"
        self.receipt = load(PREPARED / "receipt.json")
        self.rows = manifests(PREPARED, "bfs")
        self.cohorts = load(PREPARED / "private/cohorts.json")
        self.prior, self.prior_scores = prior_seals()
        self.runtime = runtime_identity()
        self.commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        self.lease = load(RESERVATION / "lease.json")
        old_lease = load(PRIOR_LEASE / "lease.json")
        if (self.runtime != self.prior["runtime"] or self.lease["gpu_uuid"] != old_lease["gpu_uuid"]
                or self.lease["enforcement"] != old_lease["enforcement"]
                or self.lease["source_sha256"] != old_lease["source_sha256"]
                or self.lease["status"] != "held" or old_lease["status"] != "released"):
            raise ValueError("Prior and fresh lease runtime settings disagree")
        if (self.receipt["prior_completion_sha256"] != file_hash(PRIOR / "final_complete.json")
                or self.receipt["prior_preparation_sha256"] != self.prior["preparation_sha256"]
                or self.receipt["cohorts_sha256"] != file_hash(PREPARED / "private/cohorts.json")
                or self.receipt["gold_sha256"] != file_hash(PREPARED / "private/gold.json")
                or self.receipt["splits"]["bfs"]["sha256"] != sha(self.rows)
                or sha([(r["id"], request_seed(r["id"])) for r in self.rows]) != self.receipt["seed_schedule_sha256"]
                or [r["id"] for r in self.rows] != [q for name in COHORTS for q in self.cohorts[name]]):
            raise ValueError("BFS preparation binding changed")
        self.sources = dict(self.prior["sources"])
        # The verified-results commit changed only release handling here. No
        # inherited runner, selector, sampler, or scoring source may change.
        report = Path(__file__).parent.relative_to(Path.cwd()) / "accuracy_report.py"
        committed_paths = [report, PROTOCOL, *(report.parent.glob("bfs*.py"))]
        for path in committed_paths:
            if path.read_bytes() != subprocess.check_output(["git", "show", f"{self.commit}:{path}"]):
                raise ValueError(f"Uncommitted BFS experiment source: {path}")
            self.sources[str(path)] = file_hash(path)
        verify_sources({"source_commit": self.commit, "source_hashes": self.sources})
        deploy = load(OLD / "refresh_deploy.json")
        self.optimization = deploy["arms"]
        if (self.prior["refresh_deploy_sha256"] != file_hash(OLD / "refresh_deploy.json")
                or self.runtime != deploy["runtime"]):
            raise ValueError("Reference refresh identity changed")
        for arm, choice in self.optimization.items():
            receipt = OLD / "refresh_qualification" / arm / "attempt001/final_complete.json"
            if (file_hash(receipt) != choice["receipt_sha256"] or choice["page_native_refresh"]
                    or choice["cache_gate_weights"] or load(receipt)["promote"]):
                raise ValueError(f"Archived reference refresh changed for {arm}")
        self.settings, self.fits = self.calibration_archive()
        self.identity = {
            "source_commit": self.commit, "sources": self.sources, "runtime": self.runtime,
            "preparation_sha256": file_hash(PREPARED / "receipt.json"),
            "reservation_sha256": file_hash(RESERVATION / "lease.json"),
            "prior_complete_sha256": file_hash(PRIOR / "final_complete.json"),
            "settings_sha256": sha(self.fits),
        }

    def calibration_archive(self):
        fits, settings = {}, {}
        for arm in LIMITS:
            directory = PRIOR / "calibration" / arm
            cfg = stage(PRIOR, directory)
            leaf = directory / "attempt001"
            path = leaf / "final_complete.json"
            fit = load(path)
            if (fit["status"] != "complete_count_calibration" or fit["arm"] != arm
                    or fit["config_sha256"] != file_hash(directory / "protocol.json")
                    or cfg["optimization"] != self.optimization[arm]
                    or cfg["manifest_sha256"] != load(RENDERED / "receipt.json")["splits"]["calibration"]["sha256"]
                    or cfg["targets"] != fit["targets"] or fit["targets"] != self.prior["calibration_targets"]):
                raise ValueError(f"Archived selector fit differs for {arm}")
            verify_files(leaf, fit["trial_hashes"])
            fits[arm] = {"final_sha256": file_hash(path), "stage_sha256": file_hash(directory / "stage_complete.json"),
                         "selected": fit["selected"]}
            settings.update({(arm, b): fit["selected"][str(b)]["parameter"] for b in BUDGETS})
        fits[MASS] = {}
        for budget in BUDGETS:
            directory = OLD / "calibration" / names((MASS, budget)) / "45k"
            cfg = stage(OLD, directory)
            path = directory / "attempt001/final_complete.json"
            fit = load(path)
            if (fit["status"] != "complete_count_calibration" or fit["requests"] != 8
                    or fit["arm"] != MASS or cfg["budget"] != budget or fit["budget"] != budget
                    or cfg["optimization"] != self.optimization[MASS]
                    or fit["selected"]["sparsity"] != self.prior["calibration_targets"][str(budget)]):
                raise ValueError(f"Archived mass target differs at B={budget}")
            fits[MASS][budget] = {"final_sha256": file_hash(path), "selected": fit["selected"]}
            settings[MASS, budget] = 0.0
        return settings, fits

    def qualify_lease(self):
        directory = self.root / "qualification"
        gate = verify_controls(CONTROL_ARCHIVE)
        if gate != load(CONTROL_ARCHIVE / "controls_complete.json"):
            raise ValueError("Archived control gate changed")
        comparison = {}
        for arm in CONTROLS:
            archived = load(CONTROL_ARCHIVE / "private" / f"{arm}.json")
            cfg = {**archived, "reservation": str(self.reservation), "source_commit": self.commit,
                   "source_hashes": self.sources, "clean": False}
            shard = directory / arm
            if not self.checkpoints.reuse(shard, cfg):
                shard.mkdir(parents=True)
                save(shard / "protocol.json", cfg)
                self.call("runner", shard, "generation", shard / "protocol.json", shard / "attempt001")
                self.call("rescore", shard, "rescore", shard / "protocol.json", shard / "attempt001",
                          self.card, shard / "scores.json")
                self.checkpoints.seal(shard, cfg)
            prior_rt = load(CONTROL_ARCHIVE / arm / "runtime_receipt.json")
            fresh_rt = load(shard / "attempt001/runtime_receipt.json")
            if prior_rt != fresh_rt:
                raise ValueError(f"Cross-lease control runtime differs for {arm}")
            old_scores = load(CONTROL_ARCHIVE / "scores" / f"{arm}.json")
            new_scores = load(shard / "scores.json")
            for key in ("grader_sha256", "tokenizer_sha256", "rows"):
                if old_scores[key] != new_scores[key]:
                    raise ValueError(f"Cross-lease control scores differ for {arm}")
            for q in gate["ids"]:
                old, new = [load(leaf / f"{q}_audit.json")
                            for leaf in (CONTROL_ARCHIVE / arm, shard / "attempt001")]
                if any(old[k] != new[k] for k in ("input_sha256", "rng_seed", "counts", "support_sequence_sha256")) or replay_key(old) != replay_key(new):
                    raise ValueError(f"Cross-lease control output, trajectory or physical work differs for {arm}")
            comparison[arm] = {"stage_sha256": file_hash(shard / "stage_complete.json"),
                               "archived": gate["receipts"][arm]}
        seal_json(self.root / "cross_lease.json", {
            "status": "passed", "same_gpu_and_mps_mode": True, "controls": comparison,
            "requests": len(CONTROLS) * len(gate["ids"]), "questions": len(gate["ids"]),
            "prior_qualification_sha256": file_hash(CONTROL_ARCHIVE / "controls_complete.json"),
            "prior_release_sha256": file_hash(PRIOR_LEASE / "released.json"),
            "new_held_lease_sha256": self.identity["reservation_sha256"],
            "exact_output_trajectory_support_score_and_counts": True,
        })

    def audit_shard(self, directory, rows, arm, budget, parameter, score_file, archived=None):
        # A checkpoint imported on the same lease resolves back to its attempt.
        source = directory.resolve().relative_to(Path.cwd())
        owner = STUDY / source.relative_to(STUDY).parts[0]
        cfg = stage(owner, source)
        execution = load(owner / "restart_binding.json")["identity"]
        if (cfg["arm"], cfg["budget"], cfg["parameter"], cfg["optimization"], cfg["clean"]) != (
                arm, budget, parameter, self.optimization[arm], False):
            raise ValueError(f"Shard settings differ for {directory}")
        expected_lease = PRIOR_LEASE if archived is not None else self.reservation
        if (cfg["reservation"] != str(expected_lease) or execution["runtime"] != self.runtime
                or (archived is not None and owner not in (OLD, PRIOR))
                or (archived is None and cfg["source_commit"] != self.commit)):
            raise ValueError(f"Shard runtime differs for {directory}")
        manifest = {row["id"]: row for row in manifests(Path(cfg["prepared"]), cfg["split"])}
        gold = load(Path(cfg["prepared"]) / "private/gold.json")
        new_gold = load(PREPARED / "private/gold.json")
        leaf = source / "attempt001"
        rescore(source / "protocol.json", leaf, self.card, score_file)
        scores = load(score_file)
        if (scores["grader_sha256"], scores["tokenizer_sha256"]) != (
                self.receipt["grader_sha256"], self.receipt["tokenizer_sha256"]):
            raise ValueError("Pinned scorer or tokenizer changed")
        installed = load(leaf / "runtime_receipt.json")
        if (installed["gpu_uuid"] != self.lease["gpu_uuid"] or not installed["local_dense"]
                or installed["global_layers"] != [5, 11, 17, 23, 29] or installed["page_native_refresh"]
                or installed["cache_gate_weights"] or installed["sparse_kv_reduction"] != "native_global_splits_dynamic_bidirectional"
                or installed["native_model_sha256"] != self.runtime["upstream_sources"]["model_executor/models/diffusion_gemma.py"]):
            raise ValueError("Expected the pinned GLOBAL-only runtime")
        official = {row["id"]: row for row in scores["rows"]}
        prior_score_file = source / "scores.json"
        if load(prior_score_file) != scores:
            raise ValueError("Independent and saved official shard scores differ")
        result = {}
        for row in rows:
            question = row["id"]
            audit_file = leaf / f"{question}_audit.json"
            token_file = leaf / "private" / f"{question}.json"
            audit = load(audit_file)
            counts = audit["counts"]
            refreshes = 5 * sum((n + 3) // 4 for n in audit["canvas_calls"])
            if (manifest[question] != row or question not in cfg["ids"] or gold[question] != new_gold[question]
                    or audit["id"] != question or audit["arm"] != arm or audit["problem_type"] != "bfs"
                    or audit["rng_seed"] != request_seed(question) or audit["input_sha256"] != row["input_sha256"]
                    or audit["allocation_retries"] or counts["local_kept"] != counts["local_eligible"]
                    or not 0 < counts["global_kept"] <= counts["global_eligible"]
                    or sum(audit["canvas_calls"]) != counts["N"] or len(audit["canvas_calls"]) != counts["C"]
                    or counts["consumer_paged_calls"] != 5 * counts["N"]
                    or counts["refresh_layer_calls"] != refreshes or counts["global_dense_fallback"]
                    or counts.get("mass_quota_violations", 0)):
                raise ValueError(f"Graph, native trajectory or physical work differs: {directory}/{question}")
            receipt = {"arm": arm, "question": question, "directory": str(source), "parameter": parameter,
                       "graph_sha256": row["graph_sha256"], "input_sha256": row["input_sha256"],
                       "seed": audit["rng_seed"], "score": official[question],
                       "score_sha256": file_hash(prior_score_file), "audit_sha256": file_hash(audit_file),
                       "tokens_sha256": file_hash(token_file), "stage_sha256": file_hash(source / "stage_complete.json"),
                       "trajectory_sha256": sha([replay_key(audit), audit["input_sha256"], audit["rng_seed"]])}
            if archived is not None and {k: v for k, v in archived[question].items() if k != "archive"} != receipt:
                raise ValueError(f"Prior sealed score, output or work changed: {directory}/{question}")
            result[question] = {**receipt, "archive": archived is not None}
        return result

    def import_development(self):
        private = self.root / "private/import_rescore"
        private.mkdir(parents=True)
        rows = {row["id"]: row for row in self.rows if row["id"] in self.cohorts["development"]}
        imported = {}
        for arm, budget in CELLS:
            cell = names((arm, budget))
            coverage = PRIOR / "development" / cell / "coverage.json"
            if file_hash(coverage) != self.prior_scores["coverage_sha256"][cell]:
                raise ValueError(f"Prior paired coverage changed for {cell}")
            record = load(coverage)
            if (record["arm"], record["budget"]) != (arm, budget):
                raise ValueError(f"Prior coverage cell changed for {cell}")
            groups = defaultdict(list)
            for q, row in rows.items():
                groups[Path(record["rows"][q]["directory"])].append(row)
            result = {}
            for index, (source, subset) in enumerate(groups.items(), 1):
                result.update(self.audit_shard(source, subset, arm, budget, self.settings[arm, budget],
                                               private / f"{cell}_{index}.json", record["rows"]))
            if set(result) != set(rows):
                raise ValueError(f"Incomplete 15-graph import for {cell}")
            imported[cell] = result
        imports_path = self.root / "private/import_scored.json"
        seal_json(imports_path, imported)
        return imported, file_hash(imports_path)

    def run(self):
        from .bfs_report import publish
        from scripts.gpu_reservation import environment

        environment(self.reservation)
        self.root.mkdir(exist_ok=False)
        self.checkpoints = Checkpoints(self.root, self.previous, self.identity)
        save(self.root / "protocol.json", {
            **self.identity, "graphs": len(self.rows), "cohorts": COHORTS, "budgets": BUDGETS, "clean": False,
            "score_matrix": 800, "expected_reused_scored": 240, "expected_new_scored": 560,
            "frozen_calibration": self.fits, "bootstrap_draws": 10000, "bootstrap_seed": 42,
        })
        self.qualify_lease()
        imported, imports_sha = self.import_development()
        scores = self.root / "private/final_rescore"
        scores.mkdir()
        imported_count = sum(map(len, imported.values()))
        source_times = [load(Path(r["directory"]) / "attempt001" / f"{r['question']}_audit.json")["instrumented_W_seconds"]
                        for rows in imported.values() for r in rows.values()]
        plan = {"scored_matrix": 800, "reused_scored": imported_count, "new_scored": 800 - imported_count,
                "new_count_only": 0, "cross_lease_sha256": file_hash(self.root / "cross_lease.json"),
                "import_scored_sha256": imports_sha, "historical_mean_instrumented_seconds": mean(source_times)}
        if (plan["reused_scored"], plan["new_scored"]) != (240, 560):
            raise ValueError("BFS generation accounting differs from the frozen coverage")
        seal_json(self.root / "generation_plan.json", plan)
        results = {}
        (self.root / "coverage").mkdir()
        for arm, budget in CELLS:
            cell = names((arm, budget))
            directory = self.root / "development" / cell
            missing = [r for r in self.rows if r["id"] not in imported[cell]]
            self.panel("bfs", arm, missing, directory, budget=budget,
                       parameter=self.settings[arm, budget], clean=False)
            verified = self.audit_shard(directory, missing, arm, budget, self.settings[arm, budget], scores / f"{cell}.json")
            coverage = imported[cell] | verified
            if len(verified) != 35 or set(coverage) != {row["id"] for row in self.rows}:
                raise ValueError(f"Incomplete unique scored coverage for {cell}")
            seal_json(self.root / "coverage" / f"{cell}.json", {"arm": arm, "budget": budget, "rows": coverage})
            results[arm, budget] = coverage
        publish(self, results, plan)
        release(self)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--resume-from", type=Path, action="append", default=[])
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    panel = Bfs(args.root, args.resume_from)
    if args.preflight:
        print(f"Verified {len(panel.rows)} graphs and {len(panel.settings)} archived settings")
    else:
        panel.run()
