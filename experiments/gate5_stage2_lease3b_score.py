"""Gate 5 Stage 2, Lease 3B (D-120): scoring and the check between the two hosts, CPU only.

``score``   official LiveCodeBench grading of finished arms (``bwrap`` sandbox per problem), with Lease 3's scorer; then ``audit_arm`` on the raw records
``parity``  this host's outputs of 10 dense and 2 SparseD requests against what host 126 published in Lease 3; exit status 6 if a single one differs
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_lease3b_common as c  # noqa: E402  (binds Lease 3's module before the next two are imported)
from experiments import gate5_stage2_lease3_cohorts as co  # noqa: E402
from experiments import gate5_stage2_lease3_score as sc  # noqa: E402

DIFFERENT = 6
GLOBAL_LAYERS = 5


def parity_path(arm):
    return c.PRIVATE / "parity" / f"{c.slug(arm)}.jsonl"


# ------------------------------------------------------------------------------------------------ one arm
def audit_arm(records, n):
    """The read counts and counters of an arm's raw records. Stops at the first violation, returns the totals."""
    assert sorted(records) == list(range(n)), f"{len(records)} of {n} items"
    out = dict(items=n, captures_inside=0, compiles_inside=0, nonfinite_layer_calls=0, denoise_layer_calls=0, eligible_tiles=0, allocator_retries=0)
    for i, r in records.items():
        a, steps = r["accounting"], sum(r["calls"])
        assert a["eligible_tiles"] == r["reads"]["tiles"], f"item {i}: the route saw other tiles than the runtime"
        assert a["kept_tiles"] == r["reads"]["kept"] and a["eligible_rows"] == r["reads"]["rows"], f"item {i}: the stored read counts differ from the route's"
        assert a["denoise_layer_calls"] == GLOBAL_LAYERS * steps, f"item {i}: {a['denoise_layer_calls']} layer calls for {steps} steps"
        for key, value in (("captures_inside", r["captures"]), ("compiles_inside", r["compiles"]), ("nonfinite_layer_calls", a["nonfinite_layer_calls"]), ("denoise_layer_calls", a["denoise_layer_calls"]),
                           ("eligible_tiles", r["reads"]["tiles"]), ("allocator_retries", r["retries"])):
            out[key] += int(value)
    assert out["captures_inside"] == 0, f"{out['captures_inside']} CUDA graph captures inside requests"
    assert out["nonfinite_layer_calls"] == 0, f"{out['nonfinite_layer_calls']} layer calls with values that are not finite"
    return dict(out, passed=True, checks=["every item once", "eligible_tiles == tiles counted by the runtime", "denoise_layer_calls == 5 N", "no capture inside a request", "no value that is not finite"])


def score(arms, workers):
    for arm in arms:
        assert arm in c.ARMS, f"{arm} is not an arm of this lease"
        checks = audit_arm(sc.merged(c.PANEL, arm), c.PANELS[c.PANEL]["n"])
        sc.score_arms(c.PANEL, [arm], workers)
        path = c.public_path(c.PANEL, arm).with_suffix(".receipt.json")
        c.write_atomic(path, json.dumps(dict(c.read(path), accounting_audit=checks), indent=1) + "\n", 0o644)


# ------------------------------------------------------------------------------------------------ the two hosts
def compare_dense(reference, mine):
    """``reference``: Lease 3's list of 10 items; ``mine``: raw records of this host by item."""
    out = []
    for r in reference:
        assert r["output_sha256"][0] == r["output_sha256"][1] and r["N"][0] == r["N"][1] and r["T"][0] == r["T"][1], "the reference itself is not unique"
        m = mine.get(r["idx"])
        got = dict(output_sha256=m["output_sha256"], N=sum(m["calls"]), T=len(m["tokens"])) if m else {}
        want = {x: r[x][0] for x in ("output_sha256", "N", "T")}
        out.append(dict(idx=r["idx"], identical=got == want, host126=want, mpk=got))
    return out


def compare_sparse(reference, mine):
    """Public numbers of the SparseD items: ``reference`` from Lease 3's file, ``mine`` computed here with the same function."""
    out = []
    for i in c.PARITY_SPARSE_ITEMS:
        want, got = ({x: rows[i][x] for x in c.PARITY_SPARSE_FIELDS} if i in rows else {} for rows in (reference, mine))
        out.append(dict(idx=i, identical=bool(want) and got == want, host126=want, mpk=got))
    return out


def verdict(dense, sparse):
    same = lambda rows: sum(x["identical"] is True for x in rows)
    return dict(passed=len(dense) == same(dense) == c.PARITY_DENSE_ITEMS and len(sparse) == same(sparse) == len(c.PARITY_SPARSE_ITEMS), dense_identical=same(dense), dense_items=len(dense),
                sparse_identical=same(sparse), sparse_items=len(sparse))


def score_few(arm, records):
    """Public numbers of single items, with the official grading."""
    from experiments.gate5_stage1b_methods import final_text
    from experiments.gate5_stage2_cohorts import tokenizer
    rows, gold, tok, out = {r["idx"]: r for r in co.load(c.PANEL)}, co.gold(c.PANEL), tokenizer("dg"), {}
    c.bind()
    for i, rec in records.items():
        text = final_text("dg", tok.decode(rec["tokens"], skip_special_tokens=False), thinking=True)
        points, _ = sc.judge(("lcb", text, gold[rows[i]["id"]]))
        out[i] = sc.public_record(rows[i], rec, points, not text.strip(), arm)
    return out


def parity():
    reference = c.read(c.LEASE3_FINAL / "full_vs_piecewise_parity.json")["panels"][c.PANEL]["per_item"]
    raw = {arm: {r["idx"]: r for r in c.read_jsonl(parity_path(arm))} for arm in ("native_dense", c.PARITY_SPARSE_ARM)}
    dense = compare_dense(reference, raw["native_dense"])
    sparse = compare_sparse({r["idx"]: r for r in c.read_jsonl(c.public_path(c.PANEL, c.PARITY_SPARSE_ARM))}, score_few(c.PARITY_SPARSE_ARM, raw[c.PARITY_SPARSE_ARM]))
    v = verdict(dense, sparse)
    c.write_public(c.PARITY, c.scrub_paths(dict(c.stamp(), **v, panel=c.PANEL, layers="vllm", build=c.PIECEWISE, rule="all 10 + 2 requests must agree exactly, otherwise nothing else runs",
                   meaning="12 requests of this host agree with host 126 in every compared number; that is a test on a sample of requests, not a proof for all of them",
                   native_dense=dict(compared=["output_sha256", "N", "T"], reference="final_report/lease3_attempt001/full_vs_piecewise_parity.json", longest_output_tokens=max(r["T"][0] for r in reference), items=dense),
                   sparse_d=dict(arm=c.PARITY_SPARSE_ARM, compared=list(c.PARITY_SPARSE_FIELDS), reference="lease3_dg_lcb_ruler_timing/dg/dg_lcb_v6/sota_sparse_d_paper_short.jsonl", items=sparse))), exist_ok=True)
    print(json.dumps(v), flush=True)
    return v["passed"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("score", "parity"))
    p.add_argument("--arms", nargs="+", default=list(c.ARMS), choices=c.ARMS)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    os.umask(0o022)
    c.bind()
    c.cpu_env()
    c.tripwire(f"score_{a.cmd}")
    code = 0
    if a.cmd == "score":
        score(a.arms, a.workers)
    elif not parity():
        code = DIFFERENT
    c.save_tripwire()
    sys.exit(code)


if __name__ == "__main__":
    main()
