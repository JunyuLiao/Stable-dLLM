"""Build sanitized Gate 0.5 score and completion artifacts from sealed inputs."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np


BASE = Path("results/gate0_5_sota_validation_20261127")
V1 = BASE / "v1_llada15/attempt001"
V2 = BASE / "v2_llada22_he/attempt001"
V3 = BASE / "v3_blasst_diag/attempt001"
OUT = BASE / "final_report/attempt001"
sys.path.insert(0, str(V3))
from analyze import key, partial_rows, references, repaired, rows, sha  # noqa: E402


OLD = Path("results/gate0_baseline_defect_20261123")
ARMS = ("mage_sparse_s0", "sparse_d", "step_dllm", "step_dllm_dense_anchor")
V1_ARMS = ("dense_llada15", "sparsed_official", "sparsed_reimpl", "step_dllm_paper")
REFS = ("native_dense", "allkept_fa4", "exact_mass", "blasst_cti", "v2_cti")
FIELDS = ("track", "status", "arm", "target_percent", "requests", "correct", "pass_at_1_percent",
          "published_pass_at_1_percent", "physical_skip_percent", "N", "C", "N_per_C", "T",
          "parse_failure", "missing_final", "syntax_error", "stub_failure", "functional_failure", "timeout",
          "floor_layer_calls", "floor_sparse_layer_calls", "timed_requests", "clean_W_seconds",
          "instrumented_W_seconds", "logical_attention_skip_percent", "sparse_step_only_skip_percent",
          "masked_suffix_physical_skip_percent", "prompt_physical_skip_percent",
          "unmasked_response_physical_skip_percent", "masked_suffix_fraction_of_physical_kept",
          "paper_delta_pp", "within_2pp_candidate")
FORBIDDEN = {"text", "tokens", "token_ids", "prompt", "gold", "raw_completion", "completion",
             "entry_point", "canonical_solution", "test_program", "prediction"}


def read(path):
    return json.loads(path.read_text())


def dump(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def ratio(a, b):
    return a / b if b else None


def percent(value):
    return 100 * value if value is not None else None


def audited_before():
    report = OLD / "final_report/attempt004"
    receipt = read(report / "receipt.json")
    matrix = report / "baseline_matrix.csv"
    assert sha(matrix) == receipt["files"][matrix.name]
    rescored = OLD / "gate0b_sota/attempt004/llada22_humaneval/rescored/scored_records.jsonl"
    assert sha(rescored) == receipt["b2_rescored_sha256"][rescored.name]
    old_rows = rows(rescored)
    output, per_task = [], {}
    source_hashes = {str(matrix): sha(matrix), str(rescored): sha(rescored)}
    with matrix.open() as stream:
        for row in csv.DictReader(stream):
            if row["track"] != "B2" or row["row_type"] != "external" or row["arm"] not in ARMS:
                continue
            name, target = row["arm"], int(row["target_skip_percent"])
            items = [r for r in old_rows if (r["arm"], r["target_skip_percent"]) == (name, target)]
            retry = 1 if target == 50 and name != "step_dllm" else 2
            native_records = rescored.parent.parent / f"{name}_{target}_retry{retry:03}" / "records.jsonl"
            source_hashes[str(native_records)] = sha(native_records)
            assert source_hashes[str(native_records)] == receipt["sealed_input_sha256"][str(native_records)]
            native_by_task = {key(row): row for row in rows(native_records)}
            assert set(native_by_task) == {key(row) for row in items}
            per_task[name, target] = [
                item | {"prompt_sha256": native_by_task[key(item)]["prompt_sha256"],
                        "generation_cap": 1024}
                for item in items
            ]
            assert len(items) == 164 and sum(x["correct"] for x in items) == int(float(row["correct"]))
            extraction = Counter(item["extraction"] for item in items)
            output.append(dict(track="V2", status="sealed_attempt004_before", arm=name, target_percent=target,
                               requests=164, correct=int(float(row["correct"])),
                               pass_at_1_percent=float(row["official_score"]),
                               physical_skip_percent=float(row["global_skip_percent"]),
                               **{k: float(row[k]) for k in ("N", "C", "N_per_C", "T")},
                               parse_failure=sum(x["parse_failure"] for x in items),
                               missing_final=extraction["no_final_response"], syntax_error=extraction["syntax_error"],
                               stub_failure=sum(x["stub"] and not x["correct"] for x in items),
                               functional_failure=sum(x["test_result"] == "test_failed" and not x["stub"] for x in items),
                               timeout=sum(x["test_result"] == "timeout" for x in items),
                               instrumented_W_seconds=float(row["mean_audit_W_s"])))
    return output, per_task, source_hashes


def v2_cell(name, cohort, control=False):
    totals = Counter()
    for row in cohort:
        totals.update(row["counts"])
    eligible, kept = totals["eligible_tiles"], totals["kept_tiles"]
    n, c = totals["denoising_forwards"], totals["canvases"]
    length_field, quality = ("output_tokens", "quality") if control else ("T", "passed")
    detail = "score_detail" if control else "extraction"
    correct = sum(int(row[quality]) for row in cohort)
    timed = [r["clean_W_seconds"] for r in cohort if "clean_W_seconds" in r]
    if timed:
        assert len(timed) == 33 and all(not any(r["timed_compile_capture"].values())
                                        for r in cohort if "clean_W_seconds" in r)
    label, target = (name, None) if control else name.rsplit("_", 1)
    return dict(track="V2", status="sealed_control" if control else "repaired_official",
                arm=label, target_percent=target, requests=len(cohort), correct=correct,
                pass_at_1_percent=100 * correct / len(cohort), physical_skip_percent=100 * (eligible-kept)/eligible,
                N=n, C=c, N_per_C=n/c, T=sum(r[length_field] for r in cohort),
                parse_failure=sum(r[detail] != "parsed" for r in cohort),
                missing_final=sum(r[detail] == "no_final_response" for r in cohort),
                syntax_error=sum(r[detail] == "syntax_error" for r in cohort),
                stub_failure=None if control else sum(r["stub"] and not r["passed"] for r in cohort),
                functional_failure=None if control else sum(r["test_result"] == "test_failed" and not r["stub"] for r in cohort),
                timeout=None if control else sum(r["test_result"] == "timeout" for r in cohort),
                floor_layer_calls=None if control else totals["floor_layer_calls"],
                floor_sparse_layer_calls=None if control else totals["floor_sparse_layer_calls"],
                timed_requests=len(timed), clean_W_seconds=mean(timed) if timed else None,
                instrumented_W_seconds=mean(r["instrumented_seconds"] for r in cohort))


def paired(new, other, *, ref_field, check_prompt):
    a, b = {key(r): r for r in new}, {key(r): r for r in other}
    assert a.keys() == b.keys() and len(a) == len(b) == 164
    if check_prompt:
        assert all(a[k]["prompt_sha256"] == b[k]["prompt_sha256"] for k in a)
        assert all(b[k]["generation_cap"] == 1024 for k in b)
    delta = np.array([int(a[k]["passed"]) - int(b[k][ref_field]) for k in sorted(a)])
    indices = np.random.default_rng(738).integers(len(delta), size=(10000, len(delta)))
    ci = np.quantile(delta[indices].mean(axis=1), [.025, .975])
    return {"paired_tasks": len(delta), "delta_pp": float(100 * delta.mean()),
            "ci95_pp": (100 * ci).tolist(), "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum())}


def risa_scope(current):
    result = {}
    for target in (50, 70):
        cohort = current.get(f"mage_sparse_s0_{target}")
        if cohort:
            canvases = [canvas for row in cohort for canvas in row["canvases"]]
            affected = [c for c in canvases if math.ceil(c["tiles"] * (1 - target / 100) - 1e-9) - 1 >= 10]
            result[str(target)] = {"canvases": len(canvases), "canvases_with_budget_at_least_10": len(affected),
                                   "denoising_calls_with_budget_at_least_10": sum(c["N"] for c in affected)}
    return result


def v1_results():
    paper = read(V1 / "paper_spec.json")["papers"]
    target = {"dense_llada15": 40.85, "sparsed_official": 40.85,
              "sparsed_reimpl": 40.85, "step_dllm_paper": paper["step_dllm"]["published_pass_at_1_percent"]["90"]["step_dllm"]}
    results = []
    for arm in V1_ARMS:
        leaf = V1 / arm
        marker = leaf / "final_complete.json"
        records = leaf / "records.jsonl"
        complete = marker.exists()
        if complete:
            receipt = read(marker)
            assert receipt["records_sha256"] == sha(records) and receipt["requests"] == 164
        smoke = V1 / (arm + "_qualification") / "smoke_complete.json"
        qualification_only = not complete and not records.exists() and smoke.exists()
        if qualification_only:
            records = smoke.parent / "records.jsonl"
            assert read(smoke)["records_sha256"] == sha(records)
        cohort = (rows(records) if complete or qualification_only else partial_rows(records)) if records.is_file() else []
        result = dict(track="V1", arm=arm, status="candidate_complete" if complete else
                      "qualification_only" if qualification_only else "partial" if cohort else "unavailable",
                      target_percent=90 if arm == "step_dllm_paper" else 50 if arm.startswith("sparsed") else 0,
                      requests=len(cohort), published_pass_at_1_percent=target[arm])
        if complete:
            result["correct"] = sum(row["passed"] for row in cohort)
            result["pass_at_1_percent"] = 100 * result["correct"] / len(cohort)
            result["paper_delta_pp"] = result["pass_at_1_percent"] - target[arm]
            result["within_2pp_candidate"] = abs(result["paper_delta_pp"]) <= 2
        if cohort:
            bins = {size: {label: Counter() for label in ("masked_suffix", "prompt", "unmasked_response")}
                    for size in cohort[0]["work_by_block_size"]}
            for row in cohort:
                for size, groups in row["work_by_block_size"].items():
                    for label, counts in groups.items():
                        bins[size][label].update(counts)
            by_size = [sum(bins[size].values(), Counter()) for size in sorted(bins, key=int)]
            logic, phys = by_size[0], by_size[-1]
            physical = bins[max(bins, key=int)]
            result.update(physical_skip_percent=100 * (1 - phys["kept"] / phys["eligible"]),
                          logical_attention_skip_percent=100 * (1 - logic["kept"] / logic["eligible"]),
                          instrumented_W_seconds=mean(row["seconds"] for row in cohort),
                          masked_suffix_fraction_of_physical_kept=physical["masked_suffix"]["kept"] / phys["kept"])
            if phys["eligible_sparse_steps"]:
                result["sparse_step_only_skip_percent"] = 100 * (1 - phys["kept_sparse_steps"] / phys["eligible_sparse_steps"])
            for label, count in physical.items():
                if count["eligible"]:
                    result[f"{label}_physical_skip_percent"] = 100 * (1 - count["kept"] / count["eligible"])
        results.append(result)
    return results


def display(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def table_line(row):
    n = row["requests"]
    correct = row.get("correct")
    score = "—" if correct is None else f"{correct}/{n} ({row['pass_at_1_percent']:.2f}%)"
    return ("| {status} | {arm} | {target} | {score} | {skip} | {n_calls} | {c} | {nc} | {t} | "
            "{parse} | {stub} | {floor} | {w} |").format(
                status=row["status"], arm=row["arm"], target=row.get("target_percent") or "—", score=score,
                skip=display(row.get("physical_skip_percent")), n_calls=display(row.get("N"), 0),
                c=display(row.get("C"), 0), nc=display(row.get("N_per_C"), 3), t=display(row.get("T"), 0),
                parse=display(row.get("parse_failure"), 0), stub=display(row.get("stub_failure"), 0),
                floor=display(row.get("floor_sparse_layer_calls"), 0), w=display(row.get("clean_W_seconds"), 3))


def privacy_check(paths):
    def walk(value):
        if isinstance(value, dict):
            for field, x in value.items():
                if field == "prompt" and isinstance(x, dict):
                    assert set(x) == {"eligible", "kept", "eligible_sparse_steps", "kept_sparse_steps"}
                    assert all(isinstance(count, int) for count in x.values())
                else:
                    assert field not in FORBIDDEN, field
                walk(x)
        elif isinstance(value, list):
            for x in value:
                walk(x)
        elif isinstance(value, str):
            assert not value.startswith(("/home/", "/tmp/", "file://"))
    checked = []
    for path in paths:
        if path.suffix in (".json", ".jsonl"):
            walk(read(path) if path.suffix == ".json" else partial_rows(path))
            checked.append(str(path.relative_to(BASE)))
    return checked


def main():
    sealed, ref_hashes = references()
    current, current_hashes = repaired()
    independent_count = sum(1 for name in current if (
        V2 / f"{name}_strict_schedule" / "official_rescore_receipt.json").is_file())
    before, before_tasks, before_hashes = audited_before()
    v1 = v1_results()
    v2 = [v2_cell(label, sealed[label], control=True) for label in REFS]
    v2 += before
    contrasts = {}
    for name, cohort in current.items():
        cell = v2_cell(name, cohort)
        v2.append(cell)
        contrasts[name] = {label: paired(cohort, sealed[label], ref_field="quality", check_prompt=True)
                           for label in REFS}
        orig = before_tasks.get((cell["arm"], int(cell["target_percent"])))
        if orig:
            contrasts[name]["sealed_attempt004_before"] = paired(
                cohort, orig, ref_field="correct", check_prompt=True)
    all_rows = [*v1, *v2]
    risa = risa_scope(current)
    with (OUT / "validation_table.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    dump(OUT / "paired_comparisons.json", {"seed": 738, "replicates": 10000,
                                           "intervals": "pointwise paired percentile, 95%",
                                           "contrasts": contrasts, "risa_equivalence_scope": risa})
    release = read(OUT / "gpu_release_verification.json")
    v1_run_status = read(V1 / "execution_status.json")
    v3 = read(V3 / "length_stratified_diag.json")
    lines = [
        "# Gate 0.5 validation — Supervisor handoff", "",
        f"The repaired LLaDA2.2-mini sweep officially scored {len(current)}/8 full 164-task cells. "
        f"Independent decoding and rescoring verified {independent_count} cells. "
        "The sealed controls join on task, seed, and prompt hash.", "",
        "## V1 · LLaDA-1.5", "",
        "SparseD Table 1 reports 40.85% for both dense and SparseD, with 512 steps, 512 generation tokens, "
        "32-token generation blocks, 32-token attention tiles, 20% warmup and 50% sparse-step keep. "
        "Step-dLLM Table 1 reports 40.24% dense, 30.49% SparseD, and 34.76% Step-dLLM at nominal 90% skip. "
        "Step-dLLM specifies 16-token attention tiles, 32-token generation blocks, a 0.2×S refresh interval, "
        "and an additive minimum of one tile per head. HumanEval-specific steps, output length and harness are undisclosed. "
        "[SparseD paper](https://arxiv.org/pdf/2509.24014v1) · [Step-dLLM paper](https://arxiv.org/pdf/2611.01320v1)", "",
        "| Arm | Status | Completed tasks | Published % | Candidate % | Overall physical skip % | Mask suffix skip % | Prompt skip % | Unmasked response skip % |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in v1:
        lines.append(f"| {r['arm']} | {r['status']} | {r['requests']} | {r['published_pass_at_1_percent']:.2f} | "
                     f"{display(r.get('pass_at_1_percent'))} | {display(r.get('physical_skip_percent'))} | "
                     f"{display(r.get('masked_suffix_physical_skip_percent'))} | "
                     f"{display(r.get('prompt_physical_skip_percent'))} | {display(r.get('unmasked_response_physical_skip_percent'))} |")
    lines.extend(["", v1_run_status["summary"], "",
                  "The candidate harness uses the model publisher's OpenCompass prompt and extraction, the "
                  "SparseD sampler, and isolated functional tests. Candidate scores cannot establish exact paper reproduction. "
                  "[Paper spec](../../v1_llada15/attempt001/paper_spec.json) · [Execution binding](../../v1_llada15/attempt001/execution_binding.json)",
                  "", "## V2 · LLaDA2.2-mini", "",
                  "Skip pools physically consumed GLOBAL denoising tiles. N, C, and T are cohort totals. "
                  "Clean W is the synchronized mean in seconds on the same 33 prespecified tasks per repaired cell, with "
                  "token and trajectory replay and zero counted captures or compiles. Sealed control timing is unavailable.", "",
                  "| Cohort | Arm | Nominal skip % | Pass@1 | Achieved skip % | N | C | N/C | T | Parse failures | Stubs | Floor active on sparse layer calls | Clean W |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    lines.extend(table_line(r) for r in v2)
    lines.extend(["", "Paired deltas use 10,000 task bootstrap resamples. The historical sparse controls occupy different "
                  "physical skip points from some repaired cells. The dense-anchor port uses true maxima, a local "
                  "four-call schedule and the budget-preserving head floor specified for this track.",
                  "", "| Repaired cell | Dense | All-kept FA4 | Exact Mass | BLASST-CTI | V2-CTI | Before |",
                  "| --- | --- | --- | --- | --- | --- | --- |"])
    for name, comparisons in contrasts.items():
        values = []
        for ref in (*REFS, "sealed_attempt004_before"):
            if ref in comparisons:
                entry = comparisons[ref]
                lo, hi = entry["ci95_pp"]
                values.append(f"{entry['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            else:
                values.append("—")
        lines.append(f"| {name} | " + " | ".join(values) + " |")
    if risa:
        counts = [f"{entry['canvases_with_budget_at_least_10']}/{entry['canvases']} canvases at nominal {target}%"
                  for target, entry in risa.items()]
        lines.extend(["", "RISA and sparse step-0 MAGE select identically when the optional budget is below ten. "
                      "The budget permits a nonzero RISA grace window in " + " and ".join(counts) + "."])
    if len(current) == 8:
        fresh = [row for row in v2 if row["status"] == "repaired_official"]
        lo = min(row["physical_skip_percent"] for row in fresh)
        hi = max(row["physical_skip_percent"] for row in fresh)
        lines.extend(["", f"The repaired cells achieved {lo:.2f}–{hi:.2f}% physical skip across both targets. "
                      "The nominal 70% cells reached 38.78–58.58% achieved skip. BLASST-CTI is a "
                      "50.10%-skip reference here, and the sealed V2-CTI reference achieved 55.67%."])
    lines.extend(["", "## V3 · Length and canvas allocation", "",
                  "Among the 141 tasks that start with at most four KV64 tiles, sealed BLASST-CTI passed 119 "
                  "versus Exact Mass's 70 and retained 1.859 versus 1.298 prefix tiles per head-layer call "
                  "across those trajectories. It passed 9/23 versus 13/23 among tasks with larger initial canvases. "
                  "The sealed traces support bounds on per-canvas allocation. The 45-task net score gap cannot be "
                  "attributed quantitatively to density allocation versus tile ranking from these runs. "
                  "[Length-stratified diagnostic](../../v3_blasst_diag/attempt001/length_stratified_diag.md)",
                  "", "## H100 and provenance", "",
                  f"Release verification status is {release['status']}. Git metadata is read-only in the workspace. "
                  "The receipt binds source, output, scoring, and dataset hashes."])
    if len(current) != 8 or not v1_run_status["paper_reproduction_verified"]:
        lines.extend(["", "Gate 0.5 is partial. V1 does not resolve baseline-fidelity causation on the native LLaDA2.2 substrate."])
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")

    evidence = {"v1_paper_reproduction": v1_run_status["paper_reproduction_verified"],
                "v2_complete_cells": len(current), "v2_expected_cells": 8,
                "v2_independently_rescored_cells": independent_count,
                "v2_official_requests": sum(len(v) for v in current.values()),
                "v3_status": v3["status"], "gpu_release": release["status"]}
    dump(OUT / "final_complete.json", {
        "status": "complete" if independent_count == 8 and evidence["v1_paper_reproduction"] and release["status"] == "verified" else "partial",
        "evidence": evidence,
        "validation_table_sha256": sha(OUT / "validation_table.csv"), "summary_sha256": sha(OUT / "summary.md"),
    })
    public = sorted(p for p in BASE.rglob("*") if p.is_file() and "private" not in p.parts
                    and p.parent.name != "reservation" and p.name != "receipt.json"
                    and not p.parent.is_symlink() and not p.is_symlink())
    # Lease files contain host-specific paths. Hash them separately.
    reservation = BASE / "reservation/attempt001"
    private_headers = {"lease.json", "release_requested.json", "released.json", "failure.json"}
    safe_public = [p for p in public if p.parent != reservation or p.name not in private_headers]
    audited = privacy_check(safe_public)
    for path in safe_public:
        if path.suffix in (".md", ".csv", ".txt"):
            assert "/home/exouser/" not in path.read_text(), path
    binding = read(V2 / "strict_schedule_binding.json")
    model_identity = Path("results/multi_model_value_20261030/attempt001/llada22_model_identity.json")
    dump(OUT / "receipt.json", {
        "base_commit": "e182b410", "git_metadata_read_only": True,
        "source_sha256": binding["source_sha256"],
        "llada22_model_identity_sha256": sha(model_identity),
        "llada22_model_revision": read(model_identity)["revision"],
        "data_sha256": {"llada22_humaneval": read(V2 / "protocol.json")["dataset_sha256"],
                        "llada15_humaneval": read(V1 / "execution_binding.json")["dataset_sha256"]},
        "sealed_sha256": {**ref_hashes, **before_hashes},
        "run_files_sha256": {str(p.relative_to(BASE)): sha(p) for p in public},
        "pytest": {"passed": int((V2 / "pytest_strict_schedule.txt").read_text().splitlines()[-1].split()[0]),
                   "receipt_sha256": sha(V2 / "pytest_strict_schedule.txt")},
        "privacy": {"sanitized_json_files_checked": audited, "private_fields_found": 0, "absolute_private_paths_found": 0,
                    "excluded_operational_reservation_files": sorted(name for name in private_headers
                                                                    if (reservation / name).is_file())},
    })


if __name__ == "__main__":
    main()
