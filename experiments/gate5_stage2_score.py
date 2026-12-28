"""Gate 5 Stage 2 (D-112) official scorers and per-arm records, CPU only.

``score``   scores the finished requests of an arm and writes two files: the public per-item metrics
            ``lease1_sdar_llada/<panel>/<arm>.jsonl`` (numbers only) and the private completions under ``private/``.
            For RULER panels it then runs ``check`` and exits with status 5 if a guard fires.
``check``   compares a RULER panel with the records of Gates 2A-2, 2S-1 and 2I.

Scorers: RULER ``string_match_all / part``; LongBench ``metrics.py``; ``math_verify`` on the final boxed answer; LiveCodeBench
``check_correctness`` in a sandbox without network. All are the functions that the earlier gates used.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_common as c  # noqa: E402
from experiments import gate5_stage2_cohorts as co  # noqa: E402
from experiments.gate5_stage2_common import TALLY, eff_kv, kind_of  # noqa: E402

GUARD_FIRED = 5


def private_path(panel, arm):
    return c.PRIVATE_OUT / panel / f"{c.slug(arm)}.jsonl"


def public_path(panel, arm):
    return c.PUBLIC_OUT / panel / f"{c.slug(arm)}.jsonl"


# ------------------------------------------------------------------------------------------------ one answer
def judge(job):
    """``(kind, model, task, text, gold)`` -> ``(score 0 - 100, nothing to grade, extra)``."""
    kind, model, task, raw, gold = job
    from experiments import gate5_stage0_score as s0
    from experiments import gate5_stage1b_methods as m
    if kind == "ruler":
        return m.ruler_score(raw, gold), not raw.strip(), {}
    text = m.final_text(model, raw, thinking=kind != "longbench")
    if kind == "longbench":
        return m.lb_score(task, text, gold), not text.strip(), {}
    if kind == "math":
        right, parsed = s0.math_score((gold["answer"], text))
        return 100. * right, not text.strip(), dict(parsed=parsed)
    got = s0.lcb_score(gold, text)
    return 100. * got["passed"], not text.strip(), dict(status=got["status"])


def judge_all(kind, jobs, workers):
    """LiveCodeBench starts one sandbox per problem, so threads are enough; the others need spawned processes (``math_verify`` uses signals)."""
    if kind == "lcb":
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(judge, jobs))
    if len(jobs) < 40:
        return [judge(j) for j in jobs]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(judge, jobs, chunksize=max(1, len(jobs) // (8 * workers))))


# ------------------------------------------------------------------------------------------------ records
def public_record(row, rec, points, empty, arm):
    """The numbers of one request. ``rec``: tokens, steps per block, stop flag, read counts and time from the runner."""
    t = dict(zip(TALLY, rec["log"]))
    N, C, T = sum(rec["calls"]), len(rec["calls"]), len(rec["tokens"])
    assert t["dense_steps"] + t["select_steps"] + t["sparse_steps"] == N and t["kept_tiles"] <= t["tiles"], "the read counts miss a step"
    call = eff_kv(kind_of(arm), t)
    out = dict(idx=row["idx"], task=row["task"], split_part=row["split_part"], prompt_len=len(row["ids"]), score=round(float(points), 4), N=N, C=C,
               N_over_C=round(N / C, 4), T=T, eligible_tiles=t["tiles"], kept_tiles=t["kept_tiles"], realized_skip=round(1 - t["kept_tiles"] / t["tiles"], 6),
               eff_kv_per_call=round(call, 6), eff_kv_per_canvas=round(call * N / C, 6), empty=bool(empty), hit_cap=not rec["finished"], wall_s=round(rec["wall"], 4))
    assert tuple(out) == c.PUBLIC_FIELDS
    return out


def merged(panel, arm):
    """Finished requests by item (the first record of an item counts; a resumed run never repeats one)."""
    out = {}
    for r in c.read_jsonl(c.PRIVATE_OUT / panel / "partial" / f"{c.slug(arm)}.jsonl"):
        assert r["idx"] not in out, "an item was run twice"
        out[r["idx"]] = r
    return out


def score_arms(panel, arms, workers, tok=None):
    spec = c.PANELS[panel]
    rows, gold = co.load(spec["cohort"], spec["model"]), co.gold(spec["cohort"])
    tok = tok or co.tokenizer(spec["model"])
    state = c.read(c.PRIVATE_OUT / panel / "partial/_state.json")
    for arm in arms:
        got = merged(panel, arm)
        assert len(got) == spec["n"] == len(rows), f"{panel} {arm}: {len(got)} of {spec['n']} items"
        raw = [tok.decode(got[r["idx"]]["tokens"], skip_special_tokens=True) for r in rows]
        points = judge_all(spec["kind"], [(spec["kind"], spec["model"], r["task"], x, gold[r["id"]]) for r, x in zip(rows, raw)], workers)
        pub = [public_record(r, got[r["idx"]], p, empty, arm) for r, (p, empty, _) in zip(rows, points)]
        c.private_dir(private_path(panel, arm).parent)
        c.write_atomic(private_path(panel, arm), "".join(json.dumps(dict(idx=r["idx"], id=r["id"], text=x, extra=e, **{k: got[r["idx"]][k] for k in ("tokens", "calls", "finished", "log")})) + "\n"
                                                         for r, x, (_, _, e) in zip(rows, raw, points)), 0o600)
        public_path(panel, arm).parent.mkdir(parents=True, exist_ok=True)
        c.write_atomic(public_path(panel, arm), "".join(json.dumps(x) + "\n" for x in pub), 0o644)
        s = summary(spec["kind"], pub)
        total = {k: sum(got[i]["log"][j] for i in got) for j, k in enumerate(TALLY)}
        c.write_atomic(c.PUBLIC_OUT / panel / f"{c.slug(arm)}.receipt.json", json.dumps(c.scrub_paths(dict(
            gate=c.GATE, panel=panel, arm=arm, items=len(pub), k_min_tokens=0 if kind_of(arm) != "stable" else c.K_MIN[spec["track"]], summary=s,
            steps={k: total[k] for k in ("dense_steps", "select_steps", "sparse_steps")}, value_rows_read=round(total["v_rows"] / total["rows"], 6),
            key_rows_read=round(total["k_rows"] / total["rows"], 6), run={k: round(v, 3) if isinstance(v, float) else v for k, v in state[arm].items()},
            grading=dict(sorted(count(x[2].get("status") or ("parsed" if x[2].get("parsed") else "not_parsed") for x in points if x[2]).items())),
            utc=c.utc(), **c.git_identity())), indent=1) + "\n", 0o644)
        print(f"{panel} {arm:28s} score {s['score']:6.2f}  skip {s['realized_skip']:.3f}  EffKV/call {s['eff_kv_per_call']:.3f}  N {s['N']:7.1f}  N/C {s['N_over_C']:5.2f}  "
              f"T {s['T']:7.1f}  empty {100 * s['empty']:.1f}%  at cap {100 * s['hit_cap']:.1f}%", flush=True)


def count(values):
    out = defaultdict(int)
    for v in values:
        out[v] += 1
    return out


def load_public(panel, arm):
    return c.read_jsonl(public_path(panel, arm))


def by_task(rows, key="score"):
    out = {}
    for r in rows:
        out.setdefault(r["task"], []).append(r[key])
    return {t: sum(v) / len(v) for t, v in out.items()}


def summary(kind, rows):
    """Panel numbers of one arm. Score: mean over tasks for RULER and LongBench (official), mean over items otherwise."""
    n, N, C = len(rows), sum(r["N"] for r in rows), sum(r["C"] for r in rows)
    tasks = by_task(rows)
    mean = lambda k: sum(r[k] for r in rows) / n
    tiles = sum(r["eligible_tiles"] for r in rows)
    call = sum(r["eff_kv_per_call"] * r["eligible_tiles"] for r in rows) / tiles      # weighted by the work of each request
    return dict(items=n, score=sum(tasks.values()) / len(tasks) if kind in ("ruler", "longbench") else mean("score"), score_item_mean=mean("score"),
                realized_skip=1 - sum(r["kept_tiles"] for r in rows) / tiles, eff_kv_per_call=call, eff_kv_per_canvas=call * N / C, N=N / n, C=C / n, N_over_C=N / C,
                T=mean("T"), empty=mean("empty"), hit_cap=mean("hit_cap"))


# ------------------------------------------------------------------------------------------------ parity with earlier gates
def historical(panel, arm):
    """``item number -> record`` of the same prompts in Gates 2A-2 / 2S-1 (published methods, controls) and 2I (Stable-dLLM at 95%)."""
    from experiments import gate2s1_common as g1
    c.bind_study()
    old = dict(sdar_ruler32k="sdar_ruler32k", llada_ruler32k="llada_ruler32k", llada_ruler128k="llada_ruler128k")[panel]
    if arm.startswith("a4b"):
        root = c.REPO / "results/gate2i_dynamic_refresh_confirm_20261221/stage3_unseen"
        files = sorted(root.glob(f"*/{old}/a4b_c2_r4/records.jsonl")) if arm.endswith("@95") else []
        rows = c.read_jsonl(files[-1]) if files else []
    else:
        path = g1.PANEL_OUT[old] / g1.arm_dir(arm) / "records.jsonl"
        rows = c.read_jsonl(path if path.exists() else g1.reference_paths(old, arm)[0])
    return {r["idx"]: r for r in rows}


def check(panel, write=True):
    """Compare with the earlier records and test the guards of the handoff. Returns ``(record, reasons to stop)``."""
    spec, out, stop = c.PANELS[panel], {}, []
    part = [r["idx"] for r in co.load(spec["cohort"], spec["model"]) if r["split_part"] in ("unseen130", "orig65")]
    for arm in spec["arms"]:
        now, old = {r["idx"]: r for r in load_public(panel, arm)}, historical(panel, arm)
        rec = dict(score_all_items=summary("ruler", list(now.values()))["score"], items_all=len(now))
        if old:
            assert set(part) <= set(old), (panel, arm, len(old))
            a, b = [now[i] for i in part], [old[i] for i in part]
            assert all(x["task"] == y["task"] and x["prompt_len"] == y["prompt_tokens"] for x, y in zip(a, b)), "not the same prompts"
            rec.update(items_compared=len(part), score_now=summary("ruler", a)["score"], score_before=sum(by_task(b).values()) / len(by_task(b)),
                       same_score_items=sum(abs(x["score"] - y["score"]) < .01 for x, y in zip(a, b)), better_worse=[sum(x["score"] > y["score"] for x, y in zip(a, b)), sum(x["score"] < y["score"] for x, y in zip(a, b))],
                       N_over_C_now=sum(x["N"] for x in a) / sum(x["C"] for x in a), N_over_C_before=sum(y["N"] for y in b) / sum(y["C"] for y in b),
                       eff_kv_per_call_now=summary("ruler", a)["eff_kv_per_call"], eff_kv_per_call_before=before_kv(arm, b))
            rec["difference_pp"] = rec["score_now"] - rec["score_before"]
        out[arm] = rec
    dense, kept = out["native_dense"], out["allkept_fa4"]
    if abs(dense["difference_pp"]) > c.GUARDS["dense_vs_historical_pp"]:
        stop.append(f"native_dense differs from the earlier gates by {dense['difference_pp']:.2f} pp")
    gap = kept["score_all_items"] - dense["score_all_items"]
    if abs(gap) > c.GUARDS["allkept_vs_dense_pp"]:
        stop.append(f"allkept_fa4 differs from native_dense by {gap:.2f} pp")
    rec = dict(gate=c.GATE, panel=panel, utc=c.utc(), guards=c.GUARDS, allkept_minus_dense_pp=gap, stop=stop, arms=out, sources="Gate 2A-2 / 2S-1 records; Stable-dLLM at 95%: Gate 2I")
    if write:
        c.write_public(c.RECEIPTS / f"parity_{panel}.json", c.scrub_paths(rec), exist_ok=True)
    return rec, stop


def before_kv(arm, rows):
    num = sum(r["effkv_per_call"] * r["accounting"]["eligible_tiles"] for r in rows if r.get("effkv_per_call") is not None and r.get("accounting"))
    den = sum(r["accounting"]["eligible_tiles"] for r in rows if r.get("effkv_per_call") is not None and r.get("accounting"))
    return num / den if den else None


def show(rec):
    for arm, r in rec["arms"].items():
        if "score_before" in r:
            kv = f"EffKV {r['eff_kv_per_call_now']:.3f} (before {r['eff_kv_per_call_before']:.3f})" if r["eff_kv_per_call_before"] else ""
            print(f"{arm:28s} {r['score_now']:6.2f} before {r['score_before']:6.2f}  {r['difference_pp']:+6.2f} pp  better/worse {r['better_worse'][0]}/{r['better_worse'][1]}  "
                  f"N/C {r['N_over_C_now']:5.2f} (before {r['N_over_C_before']:5.2f})  {kv}")
        else:
            print(f"{arm:28s} {r['score_all_items']:6.2f} no earlier record")
    print("STOP:" if rec["stop"] else "guards passed", "; ".join(rec["stop"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("score", "check"))
    p.add_argument("--panel", choices=list(c.PANELS), required=True)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    os.umask(0o022)
    c.cpu_env()
    c.tripwire()
    spec = c.PANELS[a.panel]
    if a.cmd == "score":
        score_arms(a.panel, a.arms or spec["arms"], a.workers)
    if spec["kind"] == "ruler" and all(public_path(a.panel, x).exists() for x in spec["arms"]):
        rec, stop = check(a.panel)
        show(rec)
        if stop:
            sys.exit(GUARD_FIRED)


if __name__ == "__main__":
    main()
