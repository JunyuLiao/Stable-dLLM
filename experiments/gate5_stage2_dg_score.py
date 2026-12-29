"""Gate 5 Stage 2 — Lease 2 official scorers (CPU-safe, identical to Stage 0 / official LongBench).

* ``dg_math500``: ``math_verify`` symbolic equivalence on ``last_box(final_text_dg(raw, thinking=True))`` inside a
  spawned ``ProcessPoolExecutor`` (isolating ``SIGALRM`` cleanly from any GPU/vLLM main process).
* ``dg_longbench_v1``: official ``reference/LongBench/LongBench/metrics.py`` with first-line rule for
  ``trec / triviaqa / samsum`` on ``final_text_dg(raw, thinking=False)``.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import runpy
import sys
from concurrent.futures import ProcessPoolExecutor

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage2_dg_common as c  # noqa: E402

FIRST_LINE = ("trec", "triviaqa", "samsum")
LB_METRIC = {
    **dict.fromkeys(("narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", "triviaqa"), "qa_f1_score"),
    **dict.fromkeys(("gov_report", "qmsum", "multi_news", "samsum"), "rouge_score"),
    "trec": "classification_score",
    "passage_retrieval_en": "retrieval_score",
    "passage_count": "count_score",
    "lcc": "code_sim_score",
    "repobench-p": "code_sim_score",
}
_LB_FUNCS = {}
_MATH_METRIC = []


def final_text_dg(raw: str, *, thinking: bool) -> str:
    """Extract DiffusionGemma final response text (identical to ``gate5_stage0_score.final_text('dg', ...)``)."""
    if "<channel|>" in raw:
        raw = raw.rsplit("<channel|>", 1)[1]
    elif thinking:
        return ""
    for stop in ("<turn|>", "<|endoftext|>", "<eos>"):
        raw = raw.split(stop, 1)[0]
    return raw.strip()


def last_box(text: str) -> str:
    """Last complete ``\\boxed{...}`` expression, or the whole text if none."""
    for start in [i for i in range(len(text)) if text.startswith("\\boxed{", i)][::-1]:
        depth = 0
        for j in range(start + 6, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                return text[start:j + 1]
    return text


def _math_worker(job: tuple[str, str]) -> tuple[bool, bool]:
    """Worker function for ``math_verify`` (runs in spawned process main thread so SIGALRM is safe)."""
    from math_verify.metric import math_metric
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig
    if not _MATH_METRIC:
        _MATH_METRIC.append(math_metric(
            gold_extraction_target=(LatexExtractionConfig(),),
            pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
        ))
    answer, text = job[0], last_box(job[1])
    if not text.strip():
        return False, False
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            score, got = _MATH_METRIC[0]([f"\\boxed{{{answer}}}"], [text])
        return bool(score == 1), bool(got and got[1])
    except BaseException as exc:  # noqa: BLE001 (math_verify raises TimeoutException(BaseException))
        if isinstance(exc, KeyboardInterrupt):
            raise
        return False, False


def score_math_batch(jobs: list[tuple[str, str]], *, workers: int = 8) -> list[tuple[bool, bool]]:
    """Score a batch of ``(gold_answer, extracted_final_text)`` pairs using spawned worker processes."""
    if not jobs:
        return []
    n_workers = max(1, min(int(workers), len(jobs)))
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(n_workers, mp_context=ctx) as pool:
        return list(pool.map(_math_worker, jobs))


def lb_score_one(task: str, text: str, gold: dict) -> float:
    """Official ``THUDM/LongBench`` per-item score (0.0 to 100.0)."""
    if not _LB_FUNCS:
        _LB_FUNCS.update(runpy.run_path(str(c.LB_REF / "metrics.py")))
    if task in FIRST_LINE:
        text = text.lstrip("\n").split("\n")[0]
    fn = _LB_FUNCS[LB_METRIC[task]]
    return 100.0 * max(float(fn(text, a, all_classes=gold.get("all_classes"))) for a in gold["answers"])


def score_math_batch_isolated(jobs: list[tuple[str, str]], *, workers: int = 4) -> list[tuple[bool, bool]]:
    """Run ``score_math_batch`` in a clean ``CUDA_VISIBLE_DEVICES=""`` CPU subprocess (safe to call from a GPU process)."""
    if not jobs:
        return []
    import subprocess
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("CUDA_MPS_PIPE_DIRECTORY", None)
    env.pop("CUDA_MPS_LOG_DIRECTORY", None)
    out = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "score-math-stdin", "--workers", str(workers)],
        input=json.dumps(jobs), env=env, capture_output=True, text=True, check=True, timeout=600,
    )
    return [tuple(x) for x in json.loads(out.stdout.strip().splitlines()[-1])]


def score_math_arm_subprocess(panel: str, arm: str, *, workers: int = 8) -> dict:
    """Invoke this module in a clean CPU-only subprocess (``CUDA_VISIBLE_DEVICES=""``) to score a finished
    ``dg_math500`` arm and atomically update its public ``records.jsonl`` + ``arm_summary.json``."""
    import subprocess
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("CUDA_MPS_PIPE_DIRECTORY", None)
    env.pop("CUDA_MPS_LOG_DIRECTORY", None)
    out = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "score-arm", "--panel", panel, "--arm", arm,
         "--workers", str(workers)],
        env=env, capture_output=True, text=True, check=True, timeout=600,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def score_arm_inplace(panel: str, arm: str, *, workers: int = 8) -> dict:
    """Score (or re-score) one arm from ``private/outputs/<panel>/<arm_dir>.jsonl`` and atomically update
    ``runs/<panel>/<arm_dir>/records.jsonl`` and ``arm_summary.json``."""
    from experiments import gate5_stage2_dg_cohorts as co
    c.sealed_guard(panel)
    rows, gold = co.load_cohort(panel)
    row_by_key = {r["item_key"]: r for r in rows}
    ad = c.arm_dir(arm)
    priv_path = c.PRIVATE / "outputs" / panel / f"{ad}.jsonl"
    pub_path = c.RUNS / panel / ad / "records.jsonl"
    assert priv_path.exists() and pub_path.exists(), (priv_path, pub_path)
    priv_by_key = {x["item_key"]: x for x in c.load_jsonl(priv_path)}
    pub_rows = c.load_jsonl(pub_path)
    # Deduplicate by item_key keeping latest, sorted by idx
    dedup = {}
    for rec in pub_rows:
        dedup[rec["item_key"]] = rec
    ordered = sorted(dedup.values(), key=lambda x: int(x["idx"]))

    if panel == "dg_math500":
        jobs = []
        finals = []
        for rec in ordered:
            ik = rec["item_key"]
            raw = priv_by_key[ik]["raw"]
            ft = final_text_dg(raw, thinking=True)
            finals.append(ft)
            g = gold[row_by_key[ik]["id"]]
            jobs.append((g["answer"], ft))
        results = score_math_batch(jobs, workers=workers)
        for rec, ft, (ok, parsed) in zip(ordered, finals, results):
            rec["score"] = 100.0 if ok else 0.0
            rec["parsed"] = bool(parsed)
            rec["empty"] = not bool(ft.strip())
    elif panel == "dg_longbench_v1":
        for rec in ordered:
            ik = rec["item_key"]
            raw = priv_by_key[ik]["raw"]
            ft = final_text_dg(raw, thinking=False)
            g = gold[row_by_key[ik]["id"]]
            rec["score"] = round(float(lb_score_one(rec["task"], ft, g)), 4)
            rec["empty"] = not bool(ft.strip())
    else:
        raise KeyError(panel)

    c.atomic_write_jsonl(pub_path, ordered, private=False)
    summary = summarize_arm_records(panel, arm, ordered)
    c.write_public(c.RUNS / panel / ad / "arm_summary.json", c.scrub_paths(summary), exist_ok=True)
    return summary


def summarize_arm_records(panel: str, arm: str, records: list[dict]) -> dict:
    """Compute sanitized per-arm headline summary from scored per-item records."""
    n = len(records)
    assert n > 0, (panel, arm)
    n_tot = sum(int(r["N"]) for r in records)
    c_tot = sum(int(r["C"]) for r in records)
    elig_tot = sum(float(r.get("eligible_tiles", 0.0)) for r in records)
    kept_tot = sum(float(r.get("kept_tiles", 0.0)) for r in records)
    ref_opt_tot = sum(float(r.get("refresh_opt_tiles", 0.0)) for r in records)
    elig_rows = sum(float(r.get("eligible_rows", 0.0)) for r in records)
    read_k_rows = sum(float(r.get("read_k_rows", 0.0)) for r in records)
    read_v_rows = sum(float(r.get("read_v_rows", 0.0)) for r in records)
    pv_tiles = sum(float(r.get("pv_tiles", 0.0)) for r in records)

    spec = c.arm_spec(panel, arm)
    realized_skip = (1.0 - kept_tot / elig_tot) if elig_tot > 0 else 0.0
    eff_call = c.effkv_from_counts(
        spec["kind"],
        eligible_tiles=elig_tot, kept_tiles=kept_tot, refresh_opt_tiles=ref_opt_tot,
        eligible_rows=elig_rows, read_k_rows=read_k_rows, read_v_rows=read_v_rows,
    )
    n_over_c = n_tot / max(1, c_tot)
    item_mean = sum(float(r["score"]) for r in records) / n

    out = dict(
        panel=panel,
        arm=arm,
        mode=spec["mode"],
        kind=spec["kind"],
        n=n,
        score_item_mean=round(item_mean, 4),
        N_mean=round(n_tot / n, 3),
        C_mean=round(c_tot / n, 3),
        N_over_C=round(n_over_c, 4),
        T_mean=round(sum(int(r["T"]) for r in records) / n, 2),
        eligible_tiles=round(elig_tot, 1),
        kept_tiles=round(kept_tot, 1),
        realized_skip=round(realized_skip, 5),
        eff_kv_per_call=round(eff_call, 5),
        eff_kv_per_canvas=round(n_over_c * eff_call, 4),
        empty_count=sum(bool(r["empty"]) for r in records),
        empty_rate=round(sum(bool(r["empty"]) for r in records) / n, 5),
        hit_cap_count=sum(bool(r["hit_cap"]) for r in records),
        hit_cap_rate=round(sum(bool(r["hit_cap"]) for r in records) / n, 5),
        wall_s_total=round(sum(float(r["wall_s"]) for r in records), 2),
        wall_s_mean=round(sum(float(r["wall_s"]) for r in records) / n, 3),
        S_seconds_total=round(sum(float(r.get("S_seconds") or 0.0) for r in records), 2),
        captures_inside=sum(int(r.get("captures_inside", 0)) for r in records),
        compiles_inside=sum(int(r.get("compiles_inside", 0)) for r in records),
        nonfinite_layer_calls=sum(int(r.get("nonfinite_layer_calls", 0)) for r in records),
        utc=c.utc(),
        lease_hours=round(c.lease_hours(), 4),
        **c.host_identity(),
    )
    if spec["kind"] == "sota" and elig_rows > 0:
        out["native_v_row_skip"] = round(1.0 - read_v_rows / elig_rows, 5)
        out["native_k_row_skip"] = round(1.0 - read_k_rows / elig_rows, 5)
        if elig_tot > 0:
            out["pv_tile_skip"] = round(1.0 - pv_tiles / elig_tot, 5)
    if panel == "dg_longbench_v1":
        by_task = {}
        for t in c.LB_TASKS:
            sub = [r for r in records if r["task"] == t]
            if sub:
                by_task[t] = round(sum(float(r["score"]) for r in sub) / len(sub), 4)
        out["per_task_score"] = by_task
        out["score_macro_16task"] = round(sum(by_task.values()) / max(1, len(by_task)), 4)
        out["score_by_category"] = {
            cat: round(sum(by_task[t] for t in ts if t in by_task) / max(1, sum(t in by_task for t in ts)), 4)
            for cat, ts in c.LB_CATEGORIES.items()
        }
        out["headline_score"] = out["score_macro_16task"]
    else:
        by_lv = {}
        for lv in range(1, 6):
            sub = [r for r in records if int(r["level"]) == lv]
            if sub:
                by_lv[str(lv)] = round(sum(float(r["score"]) for r in sub) / len(sub), 4)
        out["per_level_score"] = by_lv
        out["headline_score"] = out["score_item_mean"]
    return out


def smoke_check() -> dict:
    math_cases = [
        ("\\frac{1}{2}", "Reasoning... \\boxed{0.5}.", True),
        ("\\frac{1}{2}", "\\boxed{\\frac{2}{4}}", True),
        ("204", "Thus \\boxed{205}.", False),
        ("7", "", False),
        ("10", "first \\boxed{9}, actually \\boxed{10}", True),
    ]
    mgot = [ok for ok, _ in score_math_batch([(a, t) for a, t, _ in math_cases], workers=2)]
    m_ok = [g == w for g, (_, _, w) in zip(mgot, math_cases)]

    lb_cases = [
        ("hotpotqa", "the red fox", dict(answers=["red fox"]), 100.0),
        ("hotpotqa", "blue whale", dict(answers=["red fox"]), 0.0),
        ("gov_report", "the cat sat on the mat", dict(answers=["the cat sat on the mat"]), 100.0),
        ("trec", "Food\nExtra line", dict(answers=["Food"], all_classes=["Food", "Date"]), 100.0),
        ("passage_count", "There are 7", dict(answers=["7"]), 100.0),
        ("passage_retrieval_en", "Paragraph 12", dict(answers=["Paragraph 12"]), 100.0),
        ("lcc", "x = a + b\n", dict(answers=["x = a + b"]), 100.0),
        ("repobench-p", "# note\nreturn foo", dict(answers=["return foo"]), 100.0),
    ]
    l_ok = [abs(lb_score_one(t, p, g) - w) < 0.01 for t, p, g, w in lb_cases]
    return dict(
        math_passed=sum(m_ok), math_total=len(m_ok),
        lb_passed=sum(l_ok), lb_total=len(l_ok),
        all_passed=all(m_ok) and all(l_ok),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke")
    sm = sub.add_parser("score-math-stdin")
    sm.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("score-arm")
    s.add_argument("--panel", choices=("dg_math500", "dg_longbench_v1"), required=True)
    s.add_argument("--arm", required=True)
    s.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "smoke":
        res = smoke_check()
        print(json.dumps(res))
        sys.exit(0 if res["all_passed"] else 1)
    if a.cmd == "score-math-stdin":
        jobs = [tuple(x) for x in json.loads(sys.stdin.read())]
        print(json.dumps(score_math_batch(jobs, workers=a.workers)))
        return
    res = score_arm_inplace(a.panel, a.arm, workers=a.workers)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
