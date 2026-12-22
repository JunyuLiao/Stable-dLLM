"""Gate 2J (D-094) HumanEval scoring (CPU): the locked arms' 164 outputs in the official ``v27_humaneval`` sandbox, with
the same extraction and scorer calls as Gate 2S-3 (whose recorded outputs are re-scored first as a check)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2j_common as c  # noqa: E402
from experiments import gate2s3_cohorts as co  # noqa: E402
from experiments.gate2h_runner import arm_dir  # noqa: E402

ARMS = {"sdar": ("a4b:c2:r4@50", "a4b:c2:r4@35"), "llada": ("a4b:c2:r4@50",), "dg": ("a2:carry:r4@50",)}


def shards(model, arm):
    d = c.PRIVATE / "shards" / c.run_key(c.STAGE2) / f"{model}_humaneval"
    d = (d / "audit" if model == "dg" else d) / arm_dir(arm)
    return {s["public"]["item_key"]: s for s in (c.read(f) for f in sorted(d.glob("item_*.json")))}


def write(model, arm, rows):
    p = c.STAGE2 / f"{model}_humaneval" / "scoring" / arm_dir(arm) / "scores.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(model, arm, len(rows), "pass@1", round(100 * sum(r["passed"] for r in rows) / len(rows), 2), flush=True)


def score_b32(model, workers):
    from experiments import gate2s3_score as s3
    from experiments.gate0_llada_suite_runner import score_humaneval
    rows = co.gate2s1_rows(model, problems=True)
    key = [co.c.item_key(r["id"]) for r in rows]

    def one(job):
        r, k, text = job
        s = score_humaneval(text, r["problem"])
        return dict(item_key=k, passed=bool(s["passed"]), extraction_status=s["extraction"], stub=bool(s["stub"]))
    old = {r["item_key"]: r["passed"] for r in c.load_jsonl(c.GATE2S3 / f"scoring/attempt001/{model}/native_dense/scores.jsonl")}
    texts = {}
    for i, r in enumerate(rows[:16]):
        texts[i] = c.read(s3.shard_path(model, "native_dense", i))
    with ThreadPoolExecutor(workers) as pool:
        chk = list(pool.map(one, [(rows[i], key[i], t["text"]) for i, t in texts.items()]))
        assert all(x["passed"] == old[x["item_key"]] for x in chk), "scorer does not reproduce the Gate 2S-3 scores"
        for arm in ARMS[model]:
            sh = shards(model, arm)
            assert set(sh) == set(key), (arm, len(sh))
            write(model, arm, list(pool.map(one, [(r, k, sh[k]["text"]) for r, k in zip(rows, key)])))


def score_dg(workers):
    from transformers import AutoTokenizer  # noqa: F401
    from experiments.gate1_diffusiongemma_cell import humaneval_scores
    rows = co.load_dg()
    proto = c.read(co.c.DG_ARCHIVE_PROTOCOL)
    cfg = dict(gold_sha256=proto["gold_sha256"], ids=[r["dg_id"] for r in rows])
    expected, key = {r["dg_id"]: dict(source_id=r["id"]) for r in rows}, {r["dg_id"]: r["item_key"] for r in rows}
    for arm in ARMS["dg"]:
        sh = shards("dg", arm)
        assert set(sh) == set(key.values()), len(sh)
        stage = c.private_dir(c.PRIVATE / "scoring_dg")
        c.private_dir(stage / "private")
        for r in rows:
            c.write_private(stage / "private" / f"{r['dg_id']}.json", sh[r["item_key"]]["output_ids"])
        scored = humaneval_scores(cfg, stage, expected)
        shutil.rmtree(stage)                                          # this function's own staging copy
        write("dg", arm, [dict(item_key=key[x["id"]], passed=bool(x["correct"]), extraction_status=x["extraction"],
                               stub=bool(x["stub"])) for x in scored])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="+", choices=tuple(ARMS))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    os.umask(0o077)
    c.post_lock_guard("humaneval")
    from scripts.v27_humaneval import sandbox_preflight
    sandbox_preflight()
    for m in args.models:
        score_dg(args.workers) if m == "dg" else score_b32(m, args.workers)


if __name__ == "__main__":
    main()
