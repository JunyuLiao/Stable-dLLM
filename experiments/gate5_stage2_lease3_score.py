"""Gate 5 Stage 2, Lease 3 (D-117): official scorers and per-arm records of the DiffusionGemma panels, CPU only.

``score``   scores finished arms and writes the public per-item numbers ``dg/<panel>/<arm>.jsonl`` and the private completions.
            After the FULL arms of a RULER panel it runs ``check`` and exits with status 5 if a guard fires.
``check``   RULER-32K: item by item against Gate 2S-2, which ran the same prompts. RULER-128K: against the panel means of Gate 2S-2,
            because that gate ran 65 other prompts of the same tasks and length.

RULER uses the official ``string_match_all / part``; LiveCodeBench the official ``check_correctness``, one ``bwrap`` sandbox per problem.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_lease3_common as c  # noqa: E402
from experiments import gate5_stage2_lease3_cohorts as co  # noqa: E402

GUARD_FIRED = 5
GATE2S2 = c.REPO / "results/gate2s2_dg_fair_sota_20261216"
OLD_ARM = {"native_dense": "dense_full_fix51994"}
OLD_ROOT = {"dg_ruler32k": GATE2S2 / "stage1_ruler32k/attempt001/dg_ruler32k/audit", "dg_ruler128k": GATE2S2 / "stage2_ruler128k/attempt001/dg_ruler128k/audit"}


def partial(panel, arm):
    return c.PRIVATE / "dg" / panel / "partial" / f"{c.slug(arm)}.jsonl"


def private_path(panel, arm):
    return c.PRIVATE / "dg" / panel / f"{c.slug(arm)}.jsonl"


def public_path(panel, arm):
    return c.STUDY / "dg" / panel / f"{c.slug(arm)}.jsonl"


# ------------------------------------------------------------------------------------------------ records
def eff_kv(kind, r):
    """EffKV per denoising step (D-062): dense = 1; Stable-dLLM: tiles read plus a quarter per tile that a refresh scans; published methods: rows of K and V read, half each."""
    if kind == "control":
        return 1.
    if kind == "stable":
        return (r["kept"] + c.REFRESH_WEIGHT * r["refresh_tiles"]) / r["tiles"]
    return .5 * (r["k_rows"] + r["v_rows"]) / r["rows"]


def public_record(row, rec, points, empty, arm):
    """The numbers of one request, no text and no token ids."""
    r, N, C, T = rec["reads"], sum(rec["calls"]), len(rec["calls"]), len(rec["tokens"])
    assert 0 < r["kept"] <= r["tiles"]
    call = eff_kv(c.kind_of(arm), r)
    out = dict(idx=row["idx"], task=row["task"], split_part=row["split_part"], difficulty=row["difficulty"], prompt_len=len(row["ids"]), score=round(float(points), 4), N=N, C=C,
               N_over_C=round(N / C, 4), T=T, eligible_tiles=r["tiles"], kept_tiles=r["kept"], realized_skip=round(1 - r["kept"] / r["tiles"], 6), eff_kv_per_call=round(call, 6),
               eff_kv_per_canvas=round(call * N / C, 6), empty=bool(empty), hit_cap=not rec["finished"], wall_s=round(rec["wall"], 4))
    assert tuple(out) == c.PUBLIC_FIELDS
    return out


def judge(job):
    """``(kind, final text, gold)`` -> ``(score 0 - 100, grading status)``."""
    kind, text, gold = job
    if kind == "ruler":
        from experiments.gate5_stage1b_methods import ruler_score
        return ruler_score(text, gold), None
    from experiments import gate5_stage0_score as s0
    got = s0.lcb_score(gold, text)
    return 100. * got["passed"], got["status"]


def merged(panel, arm):
    out = {}
    for r in c.read_jsonl(partial(panel, arm)):
        assert r["idx"] not in out, "an item was run twice"
        out[r["idx"]] = r
    return out


def score_arms(panel, arms, workers):
    from experiments.gate5_stage1b_methods import final_text
    from experiments.gate5_stage2_cohorts import tokenizer
    spec, rows, gold, tok = c.PANELS[panel], co.load(panel), co.gold(panel), tokenizer("dg")
    if spec["kind"] == "lcb":
        from experiments import gate5_stage0_score as s0  # noqa: F401  (imported before the threads start)
        s0.lcb_extract("")
    c.bind_study()
    for arm in arms:
        got = merged(panel, arm)
        assert len(got) == spec["n"] == len(rows), f"{panel} {arm}: {len(got)} of {spec['n']} items"
        raw = [tok.decode(got[r["idx"]]["tokens"], skip_special_tokens=False) for r in rows]
        text = [final_text("dg", x, thinking=spec["thinking"]) for x in raw]
        jobs = [(spec["kind"], x, gold[r["id"]]) for r, x in zip(rows, text)]
        if spec["kind"] == "lcb":
            with ThreadPoolExecutor(workers) as pool:
                points = list(pool.map(judge, jobs))
        else:
            points = list(map(judge, jobs))
        pub = [public_record(r, got[r["idx"]], p, not x.strip(), arm) for r, x, (p, _) in zip(rows, text, points)]
        c.private_dir(private_path(panel, arm).parent)
        c.write_atomic(private_path(panel, arm), "".join(json.dumps(dict(idx=r["idx"], id=r["id"], text=x, status=s)) + "\n" for r, x, (_, s) in zip(rows, raw, points)), 0o600)
        c.write_atomic(public_path(panel, arm), "".join(json.dumps(x) + "\n" for x in pub), 0o644)
        s, reads = summary(spec["kind"], pub), Counter()
        for r in got.values():
            reads.update({k: v for k, v in r["reads"].items() if k not in ("tiles", "kept")})
        kind = c.kind_of(arm)
        c.write_atomic(public_path(panel, arm).with_suffix(".receipt.json"), json.dumps(c.scrub_paths(dict(
            c.stamp(), panel=panel, arm=arm, items=len(pub), build=next(m for m, x in spec["arms"].items() if arm in x), layers="vllm", schedule=c.STABLE if kind == "stable" else None,
            requested_skip=c.skip_of(arm) if kind == "stable" else None, k_min_tokens=c.K_MIN[spec["track"]] if kind == "stable" else None, summary=s, reads=dict(reads),
            grading=dict(sorted(Counter(p[1] for p in points if p[1]).items())), captures_inside_requests=sum(r["captures"] for r in got.values()),
            compiles_inside_requests=sum(r["compiles"] for r in got.values()), allocator_retries=sum(r["retries"] for r in got.values()))), indent=1) + "\n", 0o644)
        print(f"{panel} {arm:28s} score {s['score']:6.2f}  skip {s['realized_skip']:.3f}  EffKV/call {s['eff_kv_per_call']:.3f}  N {s['N']:7.1f}  N/C {s['N_over_C']:5.2f}  T {s['T']:7.1f}  "
              f"empty {100 * s['empty']:.1f}%  at cap {100 * s['hit_cap']:.1f}%", flush=True)


def load_public(panel, arm):
    return c.read_jsonl(public_path(panel, arm))


def by_task(rows, key="score"):
    out = {}
    for r in rows:
        out.setdefault(r["task"], []).append(r[key])
    return {t: sum(v) / len(v) for t, v in out.items()}


def summary(kind, rows):
    """Panel numbers of one arm. Score: mean over tasks for RULER (official), over problems otherwise. EffKV per call is weighted by the work of each request."""
    n, N, C = len(rows), sum(r["N"] for r in rows), sum(r["C"] for r in rows)
    tasks, tiles = by_task(rows), sum(r["eligible_tiles"] for r in rows)
    mean = lambda key: sum(r[key] for r in rows) / n
    call = sum(r["eff_kv_per_call"] * r["eligible_tiles"] for r in rows) / tiles
    return dict(items=n, score=sum(tasks.values()) / len(tasks) if kind == "ruler" else mean("score"), score_item_mean=mean("score"), realized_skip=1 - sum(r["kept_tiles"] for r in rows) / tiles,
                eff_kv_per_call=call, eff_kv_per_canvas=call * N / C, N=N / n, C=C / n, N_over_C=N / C, T=mean("T"), empty=mean("empty"), hit_cap=mean("hit_cap"))


# ------------------------------------------------------------------------------------------------ Gate 2S-2
def historical(panel, arm):
    """Records and scores of the same arm in Gate 2S-2 by item number, or an empty dict. Its Stable-dLLM predecessor used another schedule, so those arms have no counterpart."""
    old = OLD_ARM.get(arm, arm).replace(":", "_").replace("@", "_at_")
    path, scores = OLD_ROOT[panel] / old / "records.jsonl", GATE2S2 / f"private/scores/{panel}__{old}.json"
    if c.kind_of(arm) == "stable" or not path.exists() or not scores.exists():
        return {}
    points = c.read(scores)["scores"]
    return {r["idx"]: dict(r, score=points[r["item_key"]]["score"]) for r in c.read_jsonl(path)}


def check(panel, arms):
    """Compare with Gate 2S-2 and test the guards. Returns ``(record, reasons to stop)``."""
    out, stop, same_prompts = {}, [], panel == "dg_ruler32k"
    for arm in arms:
        now, old = {r["idx"]: r for r in load_public(panel, arm)}, historical(panel, arm)
        rec = dict(score=summary("ruler", list(now.values()))["score"], items=len(now))
        parts = {p: [r for r in now.values() if r["split_part"] == p] for p in sorted({r["split_part"] for r in now.values()})}
        if len(parts) > 1:
            rec["score_by_part"] = {p: summary("ruler", v)["score"] for p, v in parts.items()}
        if old:
            tasks = by_task(old.values())
            rec.update(gate2s2_score=sum(tasks.values()) / len(tasks), gate2s2_items=len(old), gate2s2_N_over_C=sum(r["N"] for r in old.values()) / sum(r["C"] for r in old.values()),
                       N_over_C=summary("ruler", list(now.values()))["N_over_C"])
            rec["difference_pp"] = (rec["score_by_part"]["orig65"] if not same_prompts else rec["score"]) - rec["gate2s2_score"]
            if same_prompts:
                mine = merged(panel, arm)
                assert set(old) == set(now) and all(now[i]["prompt_len"] == old[i]["prompt_tokens"] and now[i]["task"] == old[i]["task"] for i in now), "not the same prompts"
                rec.update(identical_outputs=sum(mine[i]["output_sha256"] == old[i]["output_sha256"] for i in now), same_score=sum(abs(now[i]["score"] - old[i]["score"]) < .01 for i in now),
                           same_steps=sum(now[i]["N"] == old[i]["N"] for i in now))
        out[arm] = rec
    dense = out["native_dense"]
    if abs(dense["difference_pp"]) > c.GUARDS["dense_vs_historical_pp"] and same_prompts:
        stop.append(f"native_dense differs from Gate 2S-2 by {dense['difference_pp']:.2f} pp on the same prompts")
    gap = out["allkept_fa4"]["score"] - dense["score"]
    if abs(gap) > c.GUARDS["allkept_vs_dense_pp"] and same_prompts:
        stop.append(f"allkept_fa4 differs from native_dense by {gap:.2f} pp")
    rec = dict(c.stamp(), panel=panel, comparison="same 130 prompts, item by item" if same_prompts else
               "panel means only: Gate 2S-2 ran 65 other prompts from its own generator run (none is shared), so this is no parity test; difference_pp takes the orig65 half",
               guards=c.GUARDS, allkept_minus_dense_pp=gap, stop=stop, arms=out)
    c.write_public(c.RECEIPTS / f"parity_{panel}.json", c.scrub_paths(rec), exist_ok=True)
    return rec, stop


def show(rec):
    for arm, r in rec["arms"].items():
        old = f"Gate 2S-2 {r['gate2s2_score']:6.2f} ({r['difference_pp']:+.2f} pp), N/C {r['N_over_C']:.2f} / {r['gate2s2_N_over_C']:.2f}" if "gate2s2_score" in r else "no earlier record"
        same = f", identical outputs {r['identical_outputs']}/{r['items']}, same score {r['same_score']}" if "identical_outputs" in r else ""
        print(f"{arm:28s} {r['score']:6.2f}  {old}{same}")
    print("STOP: " + "; ".join(rec["stop"]) if rec["stop"] else "guards passed")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("score", "check"))
    p.add_argument("--panel", choices=list(c.PANELS), required=True)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    os.umask(0o022)
    c.cpu_env()
    c.tripwire(f"score_{a.panel}")
    code = 0
    if a.cmd == "score":
        score_arms(a.panel, a.arms or c.arms_of(a.panel), a.workers)
    done = [x for x in c.arms_of(a.panel) if public_path(a.panel, x).exists()]
    if c.PANELS[a.panel]["kind"] == "ruler" and set(c.CONTROLS) <= set(done):
        rec, stop = check(a.panel, done)
        show(rec)
        code = GUARD_FIRED if stop else 0
    c.save_tripwire()
    sys.exit(code)


if __name__ == "__main__":
    main()
