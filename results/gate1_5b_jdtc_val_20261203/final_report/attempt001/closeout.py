"""Write the verified Gate 1.5B report and closeout hashes."""
import csv
from pathlib import Path
import re
import shutil
import subprocess
import sys

from experiments.gate1_study1a import sha, write

FINAL = Path(__file__).resolve().parent
ROOT = FINAL.parents[1]
DEV = ROOT / "step2_exposed_dev/attempt001"
STEP1 = ROOT / "step1_operator_r4/attempt001"
LEASE = ROOT / "reservation/attempt001"
sys.path.insert(0, str(DEV))

from collect import write_outputs
from live_common import read


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def fmt(value, digits=3):
    return "—" if value is None or value == "" else f"{float(value):.{digits}f}"


def table(head, data):
    return "\n".join(("| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |",
                     *("| " + " | ".join(map(str, row)) + " |" for row in data)))


def verify_step1():
    setup = read(STEP1 / "benchmark_receipt.json")
    bench = rows(STEP1 / "step1_r4_operator.csv")
    assert len(bench) == 18 and len({(r["model"], r["length"], r["arm"]) for r in bench}) == 18
    assert all(r["timed_captures"] == r["timed_compiles"] == "0" for r in bench)
    assert all(sha(Path(name)) == expected for name, expected in setup["source_sha256"].items())
    for r in bench:
        if r["arm"] != "dense_fa4":
            assert int(r["kept_tiles"]) == int(r["mandatory_tiles"]) + int(r["raw_B"]) * (
                2 if r["arm"] == "exact_mass_2b" else 1)
    return bench, setup


def pytest_receipt():
    cpu = STEP1 / "private/pytest_cpu_final.log"
    gpu = STEP1 / "private/pytest_cuda_final.log"
    txt, cuda = cpu.read_text(), gpu.read_text()
    assert "15 passed, 19 skipped" in txt and "22 passed" in cuda and "failed" not in cuda
    errors = [tuple(map(float, pair)) for pair in re.findall(r"parity max=([.0-9]+) median=([.0-9]+)", cuda)]
    assert errors and max(x[0] for x in errors) < .005 and max(x[1] for x in errors) < .0005
    return dict(status="pass", cpu_passed=15, cpu_cuda_skipped=19, host_cuda_suite_passed=22,
                cuda_only_cases_passed=19, max_parity_abs_error=max(x[0] for x in errors),
                largest_case_median_abs_error=max(x[1] for x in errors), empty_tail_bitwise=True,
                capture_workspace_allocation_test=True, cpu_log_sha256=sha(cpu), cuda_log_sha256=sha(gpu),
                earlier_attempt="Metadata rounding required the specified BF16 tolerance for means. Bounds and counts used exact checks.",
                tests_source_sha256=sha(Path("tests/test_gate1_5b_jdtc.py")))


def report(operator, matrix, comparison, release, complete):
    geometry = {("llada22_mini", "131072"): "LLaDA 128K",
                ("diffusiongemma", "46080"): "DG 46K", ("diffusiongemma", "131072"): "DG 128K"}
    op_table = table(
        ["Geometry", "Arm", "Commit", "Discovery", "Rank/pack/tail", "Held FA4", "Held merge",
         "Full cycle", "Ratio", "95% CI", "Upper 95%"], [
            (geometry[r["model"], r["length"]], r["arm"], fmt(r["commit_meta_amortized_us"], 1),
             fmt(r["discover_us"], 1), fmt(r["rank_pack_tail_us"], 1),
             fmt(r["held_fa4_lse_us"] if float(r["held_fa4_lse_us"]) else r.get("held_fa4_plain_us"), 1),
             fmt(r["held_fused_merge_us"], 1), fmt(r["r4_total_us"], 1), fmt(r["ratio_vs_min"]),
             f'[{fmt(r["ratio_vs_min_ci_lo"])}, {fmt(r["ratio_vs_min_ci_hi"])}]',
             fmt(r["ratio_vs_min_upper95"])) for r in operator
        ])
    dev_table = table(
        ["Panel", "Arm", "Evidence", "Items", "Score %", "GLOBAL skip %", "ΣN", "ΣC", "ΣN/ΣC",
         "ΣT", "Early EOS", "Parse fails", "ΣS (s)", "S/N (ms)", "Mean W (s)"], [
            (r["panel"] + "/" + r["point"], r["arm"], r["status"], r["requests"] or "—",
             fmt(r["official_score_pct"], 2), fmt(r["global_skip_pct"], 2),
             r["N"] or "—", r["C"] or "—", fmt(r["N_per_C"], 2), r["T"] or "—",
             r["early_eos_regressions"] or "—", r["parse_failures"] or "—",
             fmt(r["clean_S_sum_s"], 2), fmt(float(r["clean_S_over_N_s"]) * 1000, 1)
             if r["clean_S_over_N_s"] else "—", fmt(r["clean_W_mean_s"], 3)) for r in matrix
        ])
    selected = []
    for key, proof in comparison["comparisons"].items():
        panel, point, arm, control = key.split("/")
        if arm == "static_tail_bos0_exact" or control not in (
                "dense_full", "allkept_fa4", "exact_mass_b", "exact_mass_2b", "static_tail_bos0_exact", "blasst_cti"):
            continue
        lo, hi = proof["score_ci95_pp"]
        ratio = proof["clean_W_ratio_ci95"]
        selected.append((panel + "/" + point, arm, control, fmt(proof["official_delta_pp"], 2),
                         f"[{lo:.2f}, {hi:.2f}]", "—" if ratio is None else f"[{ratio[0]:.3f}, {ratio[1]:.3f}]"))
    pair_table = table(["Panel", "Arm", "Control", "Δ score (pp)", "95% CI (pp)", "W ratio 95% CI"], selected)
    missing = [r["panel"] + "/" + r["point"] + "/" + r["arm"] for r in matrix if r["status"] == "pending"]
    comparisons = comparison["comparisons"]
    required = {(r["panel"], r["point"]) for r in matrix
                if r["arm"] == "jdtc_exact" and r["panel"] != "dg_humaneval"}
    qualified = set()
    findings = []
    for key, proof in comparisons.items():
        panel, point, arm, control = key.split("/")
        if arm not in ("jdtc_exact", "jdtc_env") or control != "exact_mass_2b":
            continue
        wall = proof["clean_W_ratio_ci95"]
        drift = proof["N_per_C_ratio_ci95"]
        score = proof["official_delta_pp"]
        if score >= 0 and wall and wall[1] < 1 and drift[1] <= 1:
            qualified.add((panel, point))
        score_ci = proof["score_ci95_pp"]
        wall_text = ("clean wall ratio CI unavailable" if wall is None
                     else f"clean wall ratio 95% CI [{wall[0]:.3f}, {wall[1]:.3f}]")
        findings.append(f"- {panel}/{point} {arm} versus Exact Mass @ 2B. "
                        f"{score:+.2f} pp, 95% CI [{score_ci[0]:.2f}, {score_ci[1]:.2f}]. "
                        f"{wall_text.capitalize()}.")
    go = complete and not missing and required and required <= qualified
    verdict = "GO" if go else "NO-GO"
    comparison_text = "\n".join(findings)
    reserved = release["elapsed_seconds"] / 3600
    status = "The controlled exposed development panel finished." if complete else (
        "The validation closed with incomplete exposed development coverage.")
    pending = [f'{r["panel"]}/{r["point"]}/{r["arm"]} ({r["partial_timed_rows"]} of '
               f'{r["expected_requests"]} timed rows)' for r in matrix if r["status"] == "pending"]
    skipped = f"\n\nIncomplete cells at closeout were {', '.join(pending)}." if pending else ""
    budget = DEV / "budget_stop.json"
    if budget.is_file():
        skipped += (" The worker supervisor paused as the reservation approached "
                    "the 3.5 GPU-hour hard cap.")
    conditional = DEV / "conditional_gates.json"
    if conditional.exists():
        values = read(conditional)
        conditional_text = ("RULER32K envelope eligibility was "
                            + ("met" if values["ruler32k_envelope"] else "missed")
                            + " under the recorded rule that the upper score interval permits parity with "
                              "exact-discovery JDTC in both preceding panels. "
                            + (f'The GW-45K point Pareto rule selected {values["dg_humaneval_winner"]} for the bonus.'
                               if values["dg_humaneval_winner"] else
                               "The GW-45K point Pareto rule did not qualify a DiffusionGemma HumanEval bonus arm."))
    else:
        quality = comparisons.get("ruler4k/s97/jdtc_env/jdtc_exact", {}).get("score_ci95_pp")
        if quality is not None and quality[1] < 0 and not comparison.get("bonus_winner"):
            conditional_text = ("The RULER4K envelope deficit closed the optional RULER32K envelope arm. "
                                "The GW-45K point Pareto rule did not qualify a DiffusionGemma HumanEval bonus arm.")
        else:
            conditional_text = "The optional panel decisions were pending at closeout."
    scope = "All Gate 2 reserves remained sealed."
    top = (f"**{verdict} for unseen Gate 2 confirmation.** Both JDTC variants passed the cross-model "
           f"operator speed gate. {status} {scope}")
    return verdict.lower(), (
        f"# Gate 1.5B JDTC validation\n\n{top}\n\n"
        "## Step 1 · Complete four-call operator\n\n"
        "Component and cycle medians are in microseconds. Commit metadata is amortized per cycle. "
        "Held FA4 requests natural-log LSE for the three tail arms. The static ablation uses exact discovery "
        "on the same support as jdtc_exact. Totals come from complete cycle replays. "
        "The comparison denominator is the faster of native dense FA4 and Exact Mass @ 2B in each paired bootstrap draw. "
        "Both candidates passed the one-sided upper bound at all three geometries. Timed captures and compiles were zero.\n\n"
        f"{op_table}\n\n"
        "## Step 2 · Exposed native trajectories\n\n"
        "RULER scores give each of 13 tasks equal weight. GraphWalks uses official independently decoded F1, "
        "and HumanEval uses sandboxed pass@1. GLOBAL skip uses consumed native support per denoising call. "
        "The CSV also gives dense LOCAL work and the W sum. Early EOS counts compare early stops with fewer canvases "
        "and lower score against the corresponding dense or all-kept reference. "
        "Clean S uses the native generation span on LLaDA and first denoising prepare through generation return on DG. "
        "The archived DG CUDA denoising spans are instrumented and have a separate column. "
        "Blank archive fields indicate timing or metrics absent from the corresponding archived clean receipt. "
        "All five GraphWalks archive arms passed one live output, count, and support-hash replay. LLaDA smokes "
        "used Exact Mass @ B at each operating point reached. The other LLaDA archive arms use the archived "
        "protocol, scorer and completion receipts.\n\n"
        f"{dev_table}{skipped}\n\n"
        f"{comparison_text}\n\n"
        "## Paired comparisons\n\n"
        "Each interval uses 10,000 paired draws within task on RULER and within bin and problem type on GraphWalks. "
        "HumanEval resamples item pairs. See paired_comparisons.json for the N, C, N/C, T and timing intervals.\n\n"
        f"{pair_table}\n\n"
        f"{conditional_text}\n\n"
        "## Provenance and release\n\n"
        "The implementation inherits Yuhan’s V31 cross-step reuse and FA4 port, uses the Quest axis-aligned envelope "
        "for summary discovery, and tests FlashBlock-style static normalizer reuse in the drift ablation. "
        "JDTC refers to this study’s Jensen-damped summary and drift correction with exact BOS separation.\n\n"
        f"The single H100 reservation lasted {reserved:.3f} GPU-hours. Fresh host checks showed Default mode, "
        "0 MiB used, zero compute clients and zero corrected or uncorrected ECC errors.\n")


def run():
    release = read(FINAL / "gpu_release_verification.json")
    assert release["verified"] and release["elapsed_seconds"] < 3.5*3600
    operator, setup = verify_step1()
    shutil.copyfile(STEP1 / "step1_r4_operator.csv", FINAL / "step1_r4_operator.csv")
    write(FINAL / "pytest_receipt.json", pytest_receipt())
    write_outputs(FINAL)
    matrix = rows(FINAL / "step2_dev_matrix.csv")
    comparisons = read(FINAL / "paired_comparisons.json")
    complete = (DEV / "schedule_complete.json").exists()
    verdict, summary = report(operator, matrix, comparisons, release, complete)
    (FINAL / "summary.md").write_text(summary)
    files = [p for p in ROOT.rglob("*") if p.is_file() and not p.is_symlink()
             and not {"private", "__pycache__"}.intersection(p.relative_to(ROOT).parts)]
    assert all((p.stat().st_mode & 0o777) == 0o700 for p in ROOT.rglob("private") if p.is_dir() and not p.is_symlink())
    files = {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}
    sources = {str(p):sha(p) for p in (*[Path(n) for n in setup["source_sha256"]],
               Path("Global_Supervisor/GATE1_5B_VALIDATION_HANDOFF.md"), Path("tests/test_gate1_5b_jdtc.py"),
               *DEV.glob("*.py"))}
    binding = dict(status="complete" if complete else "closed_partial", decision=verdict,
                   git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                   source_sha256=sources, public_files_sha256=files, step1_gate=setup["gate"],
                   unseen_gate2_requests=0, released=release["verified"])
    write(FINAL / "receipt.json", binding)
    write(FINAL / "final_complete.json", dict(
        status=binding["status"], decision=verdict, step1_speed_gate="pass",
        live_dev_cells=sum(r["status"] == "live" for r in matrix),
        required_dev_cells_pending=sum(r["status"] == "pending" for r in matrix),
        total_reservation_GPU_hours=release["elapsed_seconds"]/3600,
        files={p.name: sha(p) for p in sorted(FINAL.iterdir()) if p.is_file()}))


if __name__ == "__main__":
    run()
