"""Coordinate serial native workers and freeze each GraphWalks stage before launch."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .analysis import BASELINES, BINS, STRATA, VALUE, bootstrap, equal_strata, estimate_confirmation_size, paired_panels, transition
from .checkpoints import Checkpoints
from .prepare import digest, json_bytes, save
from .runner import ARMS, replay_key
from .runtime_identity import runtime_identity

CONTROLS = tuple(ARMS)[:3]
STUDY = Path("results/diffusiongemma_graphwalks_global_20261121")
PACKAGE = "experiments.diffusiongemma_graphwalks_20261121"


def load(path):
    return json.loads(path.read_text())


def names(arm):
    return arm if isinstance(arm, str) else f"{arm[0]}_b{arm[1]:03}"


def manifests(prepared, split):
    return load(prepared / "private" / f"{split}.json")


def require_control_parity(controls):
    def signatures(rows):
        return {r["graph_sha256"]: (r["trajectory_sha256"], r["parsed"], r["f1"]) for r in rows}

    native = signatures(controls["dense_full_fix51994"])
    for arm in ("dense_piecewise", "allkept_paged_fa4"):
        if signatures(controls[arm]) != native:
            raise ValueError(f"{arm} diverged from corrected FULL on the expanded cohort")


class Campaign:
    def __init__(self, root, prepared, reservation, qualification, previous=()):
        self.root = root
        self.prepared = prepared
        self.qualification = qualification
        self.reservation = reservation
        self.receipt = load(prepared / "receipt.json")
        self.card = STUDY / "source/attempt001/private/README.md"
        self.commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        self.runtime = runtime_identity()
        self.optimization = {}
        self.sources = {}
        for family in ("diffusiongemma_graphwalks_20261121", "diffusiongemma_longbench_20261117", "diffusiongemma_fresh_20261113"):
            for file in sorted(Path("experiments", family).glob("*.py")):
                current = file.read_bytes()
                frozen = subprocess.check_output(["git", "show", f"{self.commit}:{file}"])
                if current != frozen:
                    raise ValueError(f"Uncommitted experiment source {file}")
                self.sources[str(file)] = digest(current)
        for file in (Path("scripts/gpu_reservation.py"), Path("scripts/dg_longbench_component_accounting.py"),
                     Path("scripts/v31_refresh_headroom_profile.py")):
            self.sources[str(file)] = digest(file.read_bytes())
        from .verify_controls import verify_controls
        gate = verify_controls(qualification)
        if gate.get("status") != "passed" or load(qualification / "controls_complete.json") != gate:
            raise ValueError("Three-control qualification acceptance failed")
        for arm in CONTROLS:
            bound = load(qualification / "private" / (arm + ".json"))
            if (bound["reservation"] != str(reservation) or bound["prepared"] != str(prepared)
                    or bound["manifest_sha256"] != self.receipt["splits"]["development"]["sha256"]):
                raise ValueError("Qualified reservation or development manifest differs from deploy")
            # Downstream analysis can be frozen after acceptance. All bound
            # execution inputs must retain the bytes used for qualification.
            for name, expected in bound["source_hashes"].items():
                if digest(Path(name).read_bytes()) != expected:
                    raise ValueError(f"Qualified source changed: {name}")
        self.control_gate = digest((qualification / "controls_complete.json").read_bytes())
        self.checkpoints = Checkpoints(root, previous, {
            "source_commit": self.commit, "sources": self.sources, "runtime": self.runtime,
            "preparation_sha256": digest((prepared / "receipt.json").read_bytes()),
            "reservation_sha256": digest((reservation / "lease.json").read_bytes()),
            "controls_complete_sha256": self.control_gate,
        })

    def config(self, split, **settings):
        return {
            "prepared": str(self.prepared),
            "manifest_sha256": self.receipt["splits"][split]["sha256"],
            "split": split,
            "reservation": str(self.reservation),
            "source_commit": self.commit,
            "source_hashes": self.sources,
            "optimization": self.optimization.get(settings.get("arm"), {}),
            **settings,
        }

    def call(self, module, directory, suffix, *args):
        private = directory / "private"
        private.mkdir(parents=True, exist_ok=True)
        log = private / f"{suffix}.log"
        def event(state, **fields):
            with (self.root / "events.jsonl").open("a") as stream:
                stream.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(),
                    "stage": str(directory.relative_to(self.root)), "module": module, "state": state, **fields}) + "\n")
        event("starting")
        with log.open("xb") as stream:
            command = [sys.executable, "-m", f"{PACKAGE}.{module}", *(str(arg) for arg in args)]
            if module == "rescore":
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
                event("exited", returncode=result.returncode)
                result.check_returncode()
                return
            # Host-side telemetry stays outside the measured request process.
            # Missing utilization samples remain missing. Exclusive worker
            # allocation time and estimated busy time have different meanings.
            with (private / f"{suffix}_gpu.jsonl").open("x") as telemetry:
                start = previous = time.monotonic()
                child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
                event("running", pid=child.pid)
                try:
                    while True:
                        try:
                            status = child.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            status = None
                        now = time.monotonic()
                        try:
                            usage = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu",
                                                    "--format=csv,noheader,nounits"], capture_output=True,
                                                   text=True, timeout=15)
                            value = usage.stdout.strip() if usage.returncode == 0 else ""
                        except (OSError, subprocess.TimeoutExpired):
                            value = ""
                        telemetry.write(json.dumps({"worker_pid": child.pid, "elapsed_seconds": now - start,
                            "interval_seconds": now - previous,
                            "utilization_pct": int(value) if value.isdigit() else None,
                            "exit": status}) + "\n")
                        telemetry.flush()
                        previous = now
                        if status is not None:
                            event("exited", returncode=status)
                            break
                finally:
                    if child.poll() is None:
                        child.terminate()
                        child.wait()
                if status != 0:
                    raise subprocess.CalledProcessError(status, command)

    def qualify(self):
        operator = self.root / "qualification_sparse_operator"
        settings = self.config("development", stage="sparse_operator")
        operator_gate = operator / "final_complete.json"
        if not self.checkpoints.reuse(operator, settings):
            operator.mkdir()
            self.call("check_refresh", operator, "operators", operator_gate, self.reservation)
            self.checkpoints.seal(operator, settings)
        if load(operator_gate)["status"] != "pass":
            raise ValueError("Partial or heterogeneous sparse operator qualification failed")
        ids = load(self.qualification / "private/dense_full_fix51994.json")["ids"]
        manifest = {r["id"]: r for r in manifests(self.prepared, "development")}
        rows = [manifest[q] for q in ids]
        parameters = {"mass_prefix_r4": 0.0, "blasst_cti_r4": 0.0, "v2_cti_r4": 0.021, "cgate_v2_cti_r4": 0.084}
        for arm, parameter in parameters.items():
            result = self.panel("development", arm, rows, self.root / "qualification_sparse" / arm,
                                parameter=parameter)
            for row in result:
                if row["global_kept"] >= row["global_eligible"] or row.get("held_layer_calls", 0) == 0:
                    raise ValueError(f"{arm} did not dispatch reduced support and reuse on {row['id']}")
        save(self.root / "qualification_complete.json", {"status": "passed_for_next_qualification_stage",
             "controls_complete_sha256": self.control_gate, "sparse_families": list(parameters),
             "operator_gate_sha256": digest(operator_gate.read_bytes()), "source_commit": self.commit})
        headroom = self.root / "dense_headroom"
        settings = self.config("development", ids=ids, arm="dense_piecewise")
        if not self.checkpoints.reuse(headroom, settings):
            headroom.mkdir()
            config = headroom / "protocol.json"
            save(config, settings)
            self.call("headroom", headroom, "native", config, self.qualification, headroom / "attempt001")
            self.checkpoints.seal(headroom, settings)

    def qualify_refresh(self):
        directory = self.root / "refresh_qualification"
        directory.mkdir(exist_ok=False)
        parameters = {"mass_prefix_r4": 0.0, "blasst_cti_r4": 0.0, "v2_cti_r4": 0.021, "cgate_v2_cti_r4": 0.084}
        for arm, parameter in parameters.items():
            path = directory / arm
            settings = self.config("development", arm=arm, parameter=parameter)
            if not self.checkpoints.reuse(path, settings):
                path.mkdir()
                config = path / "protocol.json"
                save(config, settings)
                self.call("qualify_refresh", path, arm, config, path / "attempt001")
                self.checkpoints.seal(path, settings)
            result_path = path / "attempt001/final_complete.json"
            result = load(result_path)
            if (result.get("arm") != arm
                    or result.get("status") not in {"qualified_refresh_comparison", "rejected_candidate_parity"}):
                raise ValueError(f"Unrecognized refresh qualification receipt for {arm}")
            if result["status"] == "rejected_candidate_parity" and result["promote"]:
                raise ValueError("Rejected refresh candidate has promotion flag")
            self.optimization[arm] = {
                "page_native_refresh": result["promote"],
                "cache_gate_weights": arm == "cgate_v2_cti_r4" and result["promote"],
                "receipt_sha256": digest(result_path.read_bytes()),
            }
        save(self.root / "refresh_deploy.json", {
            "source_commit": self.commit, "runtime": self.runtime, "arms": self.optimization,
            "prep_sha256": digest((self.prepared / "receipt.json").read_bytes()),
        })

    def calibration(self, arm, budget, bin_name):
        directory = self.root / "calibration" / names((arm, budget)) / bin_name
        config = directory / "protocol.json"
        settings = {}
        if arm != "mass_prefix_r4":
            settings["mass_reference"] = str(self.root / "calibration" / names(("mass_prefix_r4", budget))
                                             / bin_name / "attempt001/final_complete.json")
        binding = self.config("calibration", arm=arm, budget=budget, bin=bin_name, **settings)
        # Normalize the path across fresh attempts, retaining exact reference identity.
        key = dict(binding)
        if "mass_reference" in key:
            key["mass_reference"] = digest(Path(key["mass_reference"]).read_bytes())
        leaf = directory / "attempt001"
        if not self.checkpoints.reuse(directory, key):
            directory.mkdir(parents=True)
            save(config, binding)
            imports = []
            for previous in self.checkpoints.previous:
                old_leaf = previous / leaf.relative_to(self.root)
                if (old_leaf / "config_binding.json").is_file():
                    imports.extend(("--import-trials", old_leaf))
            self.call("calibrate", directory, "worker", config, leaf, *imports)
            self.checkpoints.seal(directory, key)
        return load(leaf / "final_complete.json")

    def panel(self, split, arm, rows, directory, budget=128, parameter=0.0, clean=True):
        binding = self.config(split, arm=arm, budget=budget, parameter=parameter, clean=clean,
                              ids=[row["id"] for row in rows])
        if self.checkpoints.reuse(directory, binding):
            return load(directory / "joined.json")
        directory.mkdir(parents=True, exist_ok=False)
        config = directory / "protocol.json"
        save(config, binding)
        leaf = directory / "attempt001"
        self.call("runner", directory, "generation", config, leaf)
        self.call("rescore", directory, "rescore", config, leaf, self.card, directory / "scores.json")
        score_items = load(directory / "scores.json")["rows"]
        joined = []
        for row, scorer in zip(rows, score_items, strict=True):
            if scorer["id"] != row["id"]:
                raise ValueError("Score did not join to the frozen question list")
            question = row["id"]
            audit = load(leaf / f"{question}_audit.json")
            timing = load(leaf / f"{question}_clean.json") if clean else None
            joined.append({
                "id": question, "graph_sha256": row["graph_sha256"],
                "bin": row["bin"], "problem_type": row["problem_type"],
                "parsed": scorer["parsed"], "f1": scorer["f1"], "T": audit["T"], "finish_reason": audit["finish_reason"],
                "W_seconds": timing["clean_W_seconds"] if clean else None,
                "S_seconds": audit["S_seconds"], "counts": audit["counts"], **audit["counts"],
                "component_work_model": audit.get("component_work_model", {}),
                "captures_inside_clean": timing["captures_inside"] if clean else None,
                "support_sequence_sha256": audit["support_sequence_sha256"],
                "trajectory_sha256": digest(json_bytes([replay_key(audit), audit["input_sha256"], audit["rng_seed"]])),
            })
        save(directory / "joined.json", joined)
        self.checkpoints.seal(directory, binding)
        return joined

    def adaptive_panel(self, split, arm, budget, rows, directory, parameters, clean):
        result = []
        for name in BINS:
            result.extend(self.panel(split, arm, [r for r in rows if r["bin"] == name],
                                     directory / name, budget, parameters[name], clean=clean))
        return result

    def development(self):
        rows = manifests(self.prepared, "development")
        controls = {arm: self.panel("development", arm, rows, self.root / "development" / arm)
                    for arm in CONTROLS}
        require_control_parity(controls)
        save(self.root / "development_controls.json", {"status": "passed", "graphs": len(rows),
             "requirement": "FULL, PIECEWISE and all-kept agree on every output, trajectory and official score"})
        by_arm = dict(controls)
        parameters = {}

        def measure(arm, budget, clean):
            settings = {name: self.calibration(arm, budget, name)["selected"]["parameter"] for name in BINS}
            parameters[arm, budget] = settings
            by_arm[arm, budget] = self.adaptive_panel("development", arm, budget, rows,
               self.root / "development" / names((arm, budget)), settings, clean=clean)

        budgets = [256, 128, 64]
        for budget, arm in product(budgets, BASELINES):
            measure(arm, budget, False)
        result = transition(paired_panels(by_arm), budgets)
        save(self.root / "initial_transition.json", result)
        if result["extension"] is not None:
            budgets.append(result["extension"])
            for arm in BASELINES:
                measure(arm, budgets[-1], False)
            result = transition(paired_panels(by_arm), budgets)
        save(self.root / "baseline_transition.json", result)
        mild, stressed = result["mild"], result["stressed"]
        for budget, arm in product(budgets, VALUE):
            measure(arm, budget, budget in (mild, stressed))
        return by_arm, parameters, sorted(budgets, reverse=True), mild, stressed

    def confirm(self, by_arm, parameters, budgets, mild, stressed):
        dev = paired_panels(by_arm)
        reserve = defaultdict(list)
        for row in manifests(self.prepared, "confirmation_reserve"):
            if row["exposure"] != "unexposed":
                raise ValueError("Reserve unexpectedly overlaps historical graph")
            reserve[row["bin"], row["problem_type"]].append(row)
        requested = estimate_confirmation_size(dev, mild, stressed, reserve)
        rows = [row for key in STRATA for row in reserve[key][:requested["per_stratum"]]]
        candidates = [(arm, budget) for arm, budget in product(VALUE, (mild, stressed))]
        baseline_f1 = equal_strata(dev["dense_full_fix51994"], "f1")
        # Freeze one selection from development. Prefer the fastest arm that
        # preserves observed F1 and otherwise select the highest observed F1.
        deployment = min(candidates, key=lambda candidate: (
            equal_strata(dev[candidate], "f1") < baseline_f1,
            -equal_strata(dev[candidate], "f1") if equal_strata(dev[candidate], "f1") < baseline_f1 else 0,
            equal_strata(dev[candidate], "W_seconds"),
        ))
        cells = [*CONTROLS, *product((*BASELINES, *VALUE), budgets)]
        order = sorted(cells, key=lambda cell: hashlib.sha256(f"42|{names(cell)}".encode()).hexdigest())
        block_size = 8
        save(self.root / "confirmation_freeze.json", {
            "source_commit": self.commit, "source_hashes": self.sources,
            "runtime": self.runtime, "refresh_deploy_sha256": digest((self.root / "refresh_deploy.json").read_bytes()),
            "preparation_receipt_sha256": digest((self.prepared / "receipt.json").read_bytes()),
            "transition_sha256": digest((self.root / "baseline_transition.json").read_bytes()),
            "confirmation_rows_sha256": digest(json_bytes(rows)), "confirmation_size": requested,
            "confirmation_manifest_sha256": self.receipt["splits"]["confirmation_reserve"]["sha256"],
            "mild": mild, "stressed": stressed, "budgets": budgets,
            "cells": [names(cell) for cell in cells], "scalar_parameters": {names(k): v for k, v in parameters.items()},
            "initial_timing_order": [names(cell) for cell in order], "block_size_per_bin": block_size,
            "timing_order": "rotate by matched question block, reverse on alternating blocks; exact audit support replay and clean warmup",
            "deployment": names(deployment), "bootstrap_seed": 42, "bootstrap_draws": 10000,
            "latency_comparison": "strict preservation and speed on FULL, with each sparse baseline assessed for strict quality",
        })
        results = defaultdict(list)
        for bin_name in BINS:
            bin_rows = [row for row in rows if row["bin"] == bin_name]
            for block, offset in enumerate(range(0, len(bin_rows), block_size)):
                rotate = block % len(order)
                current = order[rotate:] + order[:rotate]
                if block % 2:
                    current = current[::-1]
                selected = bin_rows[offset:offset + block_size]
                for cell in current:
                    wing = self.root / "confirmation" / bin_name / f"block{block + 1:03}" / names(cell)
                    arm = cell if isinstance(cell, str) else cell[0]
                    budget = 128 if isinstance(cell, str) else cell[1]
                    parameter = 0.0 if isinstance(cell, str) else parameters[cell][bin_name]
                    results[cell].extend(self.panel("confirmation_reserve", arm, selected, wing, budget, parameter))
                require_control_parity(results)
        confirm = paired_panels(results)
        baselines = [(arm, budget) for arm, budget in product(BASELINES, budgets)]
        comparisons = bootstrap(confirm, mild, stressed, deployment, ["dense_full_fix51994", *baselines])
        save(self.root / "paired_inference.json", comparisons)
        save(self.root / "confirmation_joined.json", {names(cell): items for cell, items in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("root", "prepared", "reservation", "qualification"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--resume-from", type=Path, action="append", default=[],
                        help="Previous immutable campaign attempt; repeat to recover sealed leaves.")
    args = parser.parse_args()
    os.umask(0o077)
    args.root.mkdir(parents=True, exist_ok=False)
    campaign = Campaign(args.root, args.prepared, args.reservation, args.qualification, args.resume_from)
    campaign.qualify()
    campaign.qualify_refresh()
    campaign.confirm(*campaign.development())
    from .report import publish
    publish(campaign.root, campaign.root / "publication" / "attempt001")
    from .release import release
    release(campaign.root, campaign.reservation)

