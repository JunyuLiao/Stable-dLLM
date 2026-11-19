"""Verify the frozen RULER4K panel and account for work outside the report."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess

from cohort import STUDY, cohort, digest, write
from review import ADAPTIVE, MASS, REFERENCE, stats


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def checksum(path):
    return digest(path.read_bytes())


def audit(root):
    phase_a = read(root / "stage_A/final_complete.json")
    protocol_file = root / "protocol.json"
    protocol = read(protocol_file)
    freeze = read(root / "generation_source_freeze.json")
    assert freeze["protocol_sha256"] == checksum(protocol_file)
    assert freeze["qualification_sha256"] == checksum(Path(protocol["qualification_receipt"]))
    for path, expected in protocol["source_sha256"].items():
        contents = subprocess.check_output(["git", "show", f"{protocol['source_commit']}:{path}"])
        assert digest(contents) == checksum(Path(path)) == expected, path
    assert tuple(protocol["arms"]) == REFERENCE + ADAPTIVE and protocol["prefix_cache"] is False
    assert phase_a["requests"] == 520
    assert phase_a["independent_review_sha256"] == checksum(root / "reference_review/attempt001/analysis.json")
    reference_file = root / "reference_work.json"
    reference = read(reference_file)
    assert reference["stage_a_sha256"] == checksum(root / "stage_A/final_complete.json")
    for path, sha in reference["mass_leaf_hashes"].items():
        assert checksum(root / path / "final_complete.json") == sha
    run = read(root / "coordinator/attempt001/final_complete.json")
    reviewed_path = root / "independent_review/attempt001/analysis.json"
    assert run["independent_review_sha256"] == checksum(reviewed_path)
    reviewed = read(reviewed_path)
    assert reviewed["primary_requests"] == 910
    assert run["audit_requests"] == run["clean_requests"] == 910

    manifest = {r["id"]: r for r in read(STUDY / "inputs/attempt001/private/final.json")}
    calibration = {r["id"] for r in cohort("calibration")}
    assert len(manifest) == 130 and len(calibration) == 26
    assert set(manifest).isdisjoint(calibration)
    for row in manifest.values():
        assert checksum(Path(row["input_file"])) == row["input_sha256"]
    stage_b = read(root / "stage_B_thresholds.json")
    assert stage_b["reference_work_sha256"] == checksum(reference_file)
    assert set(stage_b["parameter_receipts"]) == set(ADAPTIVE)
    calibration_summary = {}
    for arm, bound in stage_b["parameter_receipts"].items():
        path = root / "calibration" / arm
        select = read(path / "selected.json")
        assert not select["quality_used"] and select["target"] == reference["sparsity"]
        assert checksum(path / "selected.json") == bound
        assert select["reference_work_sha256"] == stage_b["reference_work_sha256"]
        assert select["counts_sha256"] == checksum(path / "counts.jsonl")
        assert select["trials_sha256"] == checksum(path / "trials.jsonl")
        by_trial = defaultdict(list)
        for row in records(path / "counts.jsonl"):
            assert 0 <= row["kept"] <= row["eligible"]
            assert set(row) == {"id", "task", "eligible", "kept", "trial", "parameter"}
            by_trial[row["trial"]].append(row)
        trials = records(path / "trials.jsonl")
        assert len(trials) <= protocol["calibration"]["candidate_limit"] and len(trials) == len(by_trial)
        for trial in trials:
            rows = by_trial[trial["candidate"]]
            assert len(rows) == 26 and {r["id"] for r in rows} == calibration
            assert all(r["parameter"] == trial["parameter"] for r in rows)
            eligible, kept = (sum(r[k] for r in rows) for k in ("eligible", "kept"))
            assert (eligible, kept) == (trial["eligible"], trial["kept"])
            assert 1 - kept / eligible == trial["sparsity"]
        best = min(trials, key=lambda t: (abs(t["sparsity"] - reference["sparsity"]), t["candidate"]))
        assert all(select[k] == v for k, v in best.items())
        calibration_summary[arm] = {"parameter": select["parameter"], "requests": select["requests"],
                                    "sparsity": select["sparsity"], "points": len(trials)}

    join = {}
    native_comparisons = {}
    paired_same_calls = {}
    for path, bound in reviewed["sources"].items():
        assert checksum(root / path) == bound
    for arm in REFERENCE + ADAPTIVE:
        result = reviewed["arms"][arm]
        score = read(root / "scores" / arm / "official.json")
        assert score["n"] == 130
        assert abs(score["score_out_of_100"] - result["official_score"]) < 1e-10
        assert score["per_task"] == result["per_task"]
        audit_rows, clean_rows = {}, {}
        for phase, merged in (("audit", audit_rows), ("clean", clean_rows)):
            leaves = sorted((root / "panels" / arm / phase).glob("shard*/attempt*/final_complete.json"))
            assert len(leaves) == 2
            for path in leaves:
                leaf = read(path)
                config = read(path.parent / "config.json")
                assert checksum(path.parent / "config.json") == leaf["config_sha256"]
                assert config["protocol_sha256"] == freeze["protocol_sha256"]
                if arm in ADAPTIVE:
                    assert config["parameter"] == calibration_summary[arm]["parameter"]
                saved = records(path.parent / "records.jsonl")
                assert leaf["requests"] == len(saved) == 65
                for r in saved:
                    key = r["id"]
                    assert key not in merged
                    assert r["input_sha256"] == manifest[key]["input_sha256"]
                    assert r["task"] == manifest[key]["task"] and r["budget"] == manifest[key]["max_tokens"]
                    assert r["captures_inside"] == r["compiles_inside"] == r["dynamo_stat_delta"] == r["allocation_retries"] == 0
                    merged[key] = r
            assert merged.keys() == manifest.keys()
        counts = Counter()
        model = Counter()
        request_work = defaultdict(list)
        phase_spans = defaultdict(list)
        trajectory = Counter()
        for key, a in audit_rows.items():
            c = clean_rows[key]
            assert a["canvas_call_histogram"] == c["canvas_call_histogram"]
            assert a["output_sha256"] == c["output_sha256"]
            counts.update(a["counts"])
            for metric, value in a["component_work_model"].items():
                if not metric.endswith("_dimension"):
                    model[metric] += value
            for metric in ("global_kept", "global_eligible", "local_eligible"):
                request_work[metric].append(a["counts"][metric])
            for phase in ("prefill", "denoise", "commit"):
                phase_spans[phase].append(a["audit_step_cuda_seconds"].get(phase, 0))
            trajectory.update(a["canvas_call_histogram"])
            if arm in ADAPTIVE or arm == MASS:
                assert a["counts"]["consumer_paged_calls"] == 5 * a["counts"]["N"]
                assert a["counts"]["consumer_full_kv_gathers"] == 0
                assert a["counts"]["global_invalid_full_support_units"] == 0
                assert sum(a["allocation"].get("phase/" + p, {}).get("kept", 0)
                           for p in ("first", "history", "held")) == a["counts"]["global_kept"]
        if arm == MASS:
            assert (reference["eligible"], reference["kept"]) == (counts["global_eligible"], counts["global_kept"])
            assert 1 - counts["global_kept"] / counts["global_eligible"] == reference["sparsity"]
        join[arm] = dict(input_hashes_verified=130, audit_clean_trajectory_matches=130,
                         phase_span_seconds={k: stats(v) for k,v in phase_spans.items()},
                         source_level_component_work=dict(model),
                         request_work_statistics={k: stats(v) for k,v in request_work.items()},
                         canvas_call_histogram=dict(trajectory), counts=dict(counts))
        if arm == REFERENCE[0]:
            full = audit_rows
            full_clean = clean_rows
        elif arm in REFERENCE[1:3]:
            parity = sum(r["output_sha256"] == full[k]["output_sha256"] for k, r in audit_rows.items())
            count_parity = sum(r["canvas_call_histogram"] == full[k]["canvas_call_histogram"]
                               for k, r in audit_rows.items())
            native_comparisons[arm] = dict(output_hash_matches=parity, canvas_histogram_matches=count_parity)
            if arm == REFERENCE[1]:
                assert parity == count_parity == len(full)
        if arm != REFERENCE[0]:
            comparable = [k for k, r in audit_rows.items()
                          if r["canvas_call_histogram"] == full[k]["canvas_call_histogram"]]
            if comparable:
                a = [clean_rows[k]["clean_seconds"] for k in comparable]
                b = [full_clean[k]["clean_seconds"] for k in comparable]
                paired_same_calls[arm] = dict(requests=len(comparable),
                                              clean_W_ratio=sum(a)/sum(b),
                                              paired_delta_W_seconds=stats([x-y for x,y in zip(a,b)]))
    events = records(root / "coordinator/attempt001/events.jsonl")
    assert all(r["code"] == 0 for r in events if r["event"] == "exit")
    gpu_worker_s = sum(r["worker_wall_seconds"] for r in events
                       if r["event"] == "exit" and "review" not in r["stage"])
    return dict(status="passed_before_release", primary_requests=910, clean_replays=910,
                protocol_sha256=checksum(protocol_file), review_sha256=checksum(reviewed_path),
                calibration=calibration_summary, reference_sparsity=reference["sparsity"],
                gpu_worker_process_wall_seconds=gpu_worker_s, per_arm=join,
                versus_corrected_full=native_comparisons,
                same_canvas_call_histogram_description="Outcome-conditioned descriptive comparison",
                same_canvas_call_histogram=paired_same_calls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = audit(args.attempt)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "verification.json", summary)
    print(summary["status"])
