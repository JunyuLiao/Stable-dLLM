"""Gate 2K (D-099) CPU scoring of the MAGE first-step ablation on LLaDA HumanEval (official sandboxed tests).

Compares ``mage_sparse_first_matched`` (this gate) with the recorded dense-first-step arm ``sota:mage@nom50_d2`` of Gate 2S-3
on the same items. The first eight items of the recorded arm are scored again to confirm the scorer still agrees.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2k_common as c  # noqa: E402

ARM, REF = "mage_sparse_first_matched", "sota_mage-nom50_d2"
G3 = REPO / "results/gate2s3_humaneval164_20261216"


def main():
    os.umask(0o077)
    from experiments import gate2k_report as rp
    from experiments import gate2s3_cohorts as co
    from experiments import gate2s3_score as sc
    from experiments.gate0_llada_suite_runner import score_humaneval
    problems = {r["_idx"]: r["problem"] for r in co.gate2s1_rows("llada", problems=True)}
    recs = {r["idx"]: r for r in c.load_jsonl(c.S1 / f"mage_step0/llada/{ARM}/records.jsonl")}
    root = c.PRIVATE / "shards/stage1_mage_step0/llada" / ARM
    old = {r["idx"]: r for r in c.load_jsonl(sc.STAGE_OUT["llada"] / "merged164" / REF / "records.jsonl")}
    scored = {r["item_key"]: r["passed"] for r in c.load_jsonl(G3 / f"scoring/attempt001/llada/{REF}/scores.jsonl")}
    jobs = [(i, c.read(root / f"item_{i:03d}.json")["text"]) for i in sorted(recs)]
    jobs += [(-1 - i, c.read(sc.shard_path("llada", "sota:mage@nom50_d2", i))["text"]) for i in range(8)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        got = dict(pool.map(lambda j: (j[0], bool(score_humaneval(j[1], problems[j[0] if j[0] >= 0 else -1 - j[0]])["passed"])), jobs))
    agree = all(got[-1 - i] == scored[old[i]["item_key"]] for i in range(8))
    assert agree, "the scorer no longer reproduces the recorded scores"
    keys = sorted(recs)
    new, ref = [100. * got[i] for i in keys], [100. * scored[old[i]["item_key"]] for i in keys]
    skip = lambda rs: 1 - sum(r["accounting"]["read_v_rows"] for r in rs) / sum(r["accounting"]["eligible_rows"] for r in rs)
    doc = dict(items=len(keys), sparse_first=rp.boot_mean(new), dense_first=rp.boot_mean(ref), sparse_minus_dense=rp.boot_mean([a - b for a, b in zip(new, ref)]),
               row_skip_sparse_first=skip(list(recs.values())), row_skip_dense_first=skip([old[i] for i in keys]),
               N_over_C_sparse_first=sum(r["N"] for r in recs.values()) / sum(r["C"] for r in recs.values()),
               N_over_C_dense_first=sum(old[i]["N"] for i in keys) / sum(old[i]["C"] for i in keys), scorer_agrees_on_recorded_items=8, utc=c.utc())
    c.write_public(c.S1 / "mage_step0_scores.json", rp.clean(doc), exist_ok=True)
    print(json.dumps(rp.clean(doc)))


if __name__ == "__main__":
    main()
