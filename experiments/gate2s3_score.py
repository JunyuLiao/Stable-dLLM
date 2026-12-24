"""Gate 2S-3 (D-068) Stage 4 CPU official HumanEval scoring (after the verified H100 release).

* SDAR / LLaDA, 164 x 16 each: the Gate 2S-1 scorer ``gate0_llada_suite_runner.score_humaneval`` (=
  ``scripts/v27_humaneval`` isolated bwrap sandbox: ``extract_code`` / ``program_for`` / ``run_test``) on the merged
  shard texts (Gate 2S-1 private shards for indices < prefix, read-only; Gate 2S-3 shards after). Every shard's token
  digest is checked against its public record; the Gate 2S-1 prefix (45 SDAR + 62 LLaDA items x 16 arms) is re-scored
  and compared with the frozen Gate 2S-1 ``scores.jsonl`` (pass / extraction status): 100 % parity required (C4).
* DiffusionGemma, 164 x 17: immutable output ids (digest-checked against the public records) are scored by
  ``gate1_diffusiongemma_cell.humaneval_scores`` (AutoTokenizer ``skip_special_tokens=False`` decode asserted equal to
  the independent ``tokenizers.Tokenizer`` decode; ``gate0_attempt004_report.humaneval_score`` -> v27 sandbox) from a
  private per-arm staging directory of ``<dg_id>.json`` token files.

Public outputs: ``scoring/attempt001/<model>/<arm>/scores.jsonl`` (item key, passed, extraction status, stub flag,
source gate) and ``scoring/attempt001/scoring_receipt.json``. No code, test output, prompt or token id is public.
"""
import argparse
from collections import Counter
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
from experiments import gate2s3_common as c  # noqa: E402
from experiments import gate2s3_cohorts as co  # noqa: E402

STAGE_OUT = {"sdar": c.S1 / "sdar_humaneval", "llada": c.S2 / "llada_humaneval"}
DG_OUT = c.S3 / "dg_humaneval"
DG_SHARDS = c.PRIVATE / "shards" / "dg_humaneval"


def shard_path(model, arm, idx):
    prefix = c.GATE2S1_PREFIX[model]
    root = c.GATE2S1_PANEL[model] if idx < prefix else STAGE_OUT[model]
    return root / "private/shards" / c.arm_dir(arm) / f"item_{idx:03d}.json"


def merged_records(model, arm):
    return {r["idx"]: r for r in c.load_jsonl(STAGE_OUT[model] / "merged164" / c.arm_dir(arm) / "records.jsonl")}


def score_sdar_llada(model, workers):
    from experiments.gate0_llada_suite_runner import score_humaneval
    rows = co.gate2s1_rows(model, problems=True)
    problems = {r["_idx"]: r["problem"] for r in rows}
    keys = {r["_idx"]: c.item_key(r["id"]) for r in rows}
    prefix = c.GATE2S1_PREFIX[model]
    jobs, token_bad = [], []
    for arm in c.SDAR_LLADA_ARMS:
        recs = merged_records(model, arm)
        assert sorted(recs) == list(range(c.N_ITEMS)), (model, arm, "merged records incomplete")
        for idx in range(c.N_ITEMS):
            s = c.read(shard_path(model, arm, idx))
            assert s["idx"] == idx and s["public"]["arm"] == arm
            if c.sha_text(json.dumps(s["tokens"])) != recs[idx]["output_sha256"]:
                token_bad.append((arm, idx))
            jobs.append((arm, idx, s["text"]))

    def one(job):
        arm, idx, text = job
        sc = score_humaneval(text, problems[idx])
        return dict(item_key=keys[idx], arm=arm, idx=idx, passed=bool(sc["passed"]),
                    extraction_status=sc["extraction"], stub=bool(sc["stub"]),
                    source_gate="2S-1" if idx < prefix else "2S-3")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(one, jobs))
    by_arm = {}
    for r in out:
        by_arm.setdefault(r["arm"], []).append(r)
    summary, parity = {}, {}
    for arm, rs in by_arm.items():
        rs.sort(key=lambda r: r["idx"])
        ref = {x["item_key"]: x for x in c.load_jsonl(c.GATE2S1_PANEL[model] / c.arm_dir(arm) / "scores.jsonl")}
        pre = [r for r in rs if r["idx"] < prefix]
        mism = [r["idx"] for r in pre if ref[r["item_key"]]["passed"] != r["passed"]
                or ref[r["item_key"]]["extraction_status"] != r["extraction_status"]]
        parity[arm] = dict(prefix_items=len(pre), agree=len(pre) - len(mism), mismatched_idx=mism)
        path = c.SCORING / model / c.arm_dir(arm) / "scores.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "idx"}, sort_keys=True) + "\n"
                                for r in rs))
        summary[arm] = dict(n=len(rs), passed=sum(r["passed"] for r in rs),
                            pass_at_1=100. * sum(r["passed"] for r in rs) / len(rs),
                            extraction=dict(Counter(r["extraction_status"] for r in rs)),
                            stubs=sum(r["stub"] for r in rs))
    return dict(arms=summary, prefix_parity=parity, token_digest_mismatches=len(token_bad),
                prefix_parity_all=all(v["agree"] == v["prefix_items"] == prefix for v in parity.values()),
                scorer="gate0_llada_suite_runner.score_humaneval (scripts/v27_humaneval bwrap sandbox; Gate 2S-1 "
                       "scorer)")


def score_dg(workers):
    # transformers resolves AutoTokenizer lazily; a first import from several scoring threads at once races and raises
    # ImportError, so resolve it once on the main thread before the pool starts
    from transformers import AutoTokenizer  # noqa: F401
    from experiments.gate1_diffusiongemma_cell import humaneval_scores
    rows = co.load_dg()
    proto = c.read(c.DG_ARCHIVE_PROTOCOL)
    stage = c.SCORING / "private" / "dg"
    stage.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(stage.parent, 0o700)
    cfg = dict(gold_sha256=proto["gold_sha256"], ids=[r["dg_id"] for r in rows])
    expected = {r["dg_id"]: dict(source_id=r["id"]) for r in rows}
    key_of = {r["dg_id"]: r["item_key"] for r in rows}
    token_bad = {}

    def stage_arm(arm):
        recs = {r["item_key"]: r for r in c.load_jsonl(DG_OUT / c.arm_dir(arm) / "records.jsonl")}
        assert set(recs) == {r["item_key"] for r in rows}, (arm, "DG records incomplete", len(recs))
        d = stage / c.arm_dir(arm) / "private"
        d.mkdir(parents=True, exist_ok=True, mode=0o700)
        bad = 0
        for r in rows:
            ids = c.read(DG_SHARDS / c.arm_dir(arm) / f"{r['item_key']}.json")["output_ids"]
            bad += c.json_digest(ids) != recs[r["item_key"]]["output_sha256"]
            (d / f"{r['dg_id']}.json").write_text(json.dumps(ids))
        token_bad[arm] = bad
        return stage / c.arm_dir(arm)

    def one(arm):
        out = stage_arm(arm)
        scored = humaneval_scores(cfg, out, expected)
        return arm, [dict(item_key=key_of[x["id"]], arm=arm, passed=bool(x["correct"]),
                          extraction_status=x["extraction"], stub=bool(x["stub"]),
                          parse_failure=bool(x["parse_failure"]), source_gate="2S-3") for x in scored]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(pool.map(one, c.DG_ARMS17))
    summary = {}
    order = [r["item_key"] for r in rows]
    for arm, rs in results.items():
        assert [r["item_key"] for r in rs] == order
        path = c.SCORING / "dg" / c.arm_dir(arm) / "scores.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rs))
        summary[arm] = dict(n=len(rs), passed=sum(r["passed"] for r in rs),
                            pass_at_1=100. * sum(r["passed"] for r in rs) / len(rs),
                            extraction=dict(Counter(r["extraction_status"] for r in rs)),
                            parse_failures=sum(r["parse_failure"] for r in rs), stubs=sum(r["stub"] for r in rs))
    shutil.rmtree(stage)                                          # private staging copies removed after scoring
    return dict(arms=summary, token_digest_mismatches=sum(token_bad.values()),
                scorer="gate1_diffusiongemma_cell.humaneval_scores (skip_special_tokens=False decode; AutoTokenizer "
                       "== independent tokenizers.Tokenizer asserted per item; gate0_attempt004_report."
                       "humaneval_score -> scripts/v27_humaneval bwrap sandbox)")


def cmd_score(args):
    from scripts.v27_humaneval import sandbox_preflight
    os.umask(0o077)
    sandbox_preflight()
    rec = dict(gate="2S-3", stage="4_score", utc=c.utc(), **c.git_identity(), sandbox_preflight="passed",
               label=c.LABEL, models={})
    path = c.SCORING / "scoring_receipt.json"
    if path.exists():
        rec["models"] = c.read(path).get("models", {})
    for m in args.models:
        rec["models"][m] = score_dg(args.workers) if m == "dg" else score_sdar_llada(m, args.workers)
        c.write_public(path, rec, exist_ok=True)
        print(m, json.dumps({k: (v["n"], round(v["pass_at_1"], 2)) for k, v in rec["models"][m]["arms"].items()}),
              "prefix_parity", rec["models"][m].get("prefix_parity_all"), "token_bad",
              rec["models"][m]["token_digest_mismatches"], flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--models", nargs="*", default=list(c.MODELS), choices=c.MODELS)
    s.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    {"score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
