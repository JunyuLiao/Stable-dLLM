"""Gate 2S-3 (D-068) Stage 0B cohort binding (CPU).

* SDAR / LLaDA: the frozen Gate 2S-1 private HumanEval renders (``results/gate2s1_paper_sota_e2e_20261215/private/
  cohorts/humaneval.{sdar,llada}.json``, execution order seed 2026121501) are bound READ-ONLY: their digests are
  asserted against the Gate 2S-1 public cohort manifest and the completed Gate 2S-1 prefixes are verified from the
  frozen public records (SDAR indices 0..44 on all 16 arms -> remaining 45..163 = 119 items; LLaDA 0..61 -> remaining
  62..163 = 102 items).
* DiffusionGemma: the frozen Gate 1 archive (``dg_humaneval_s50_exact_mass_2b.json``: prepared manifest digest, per-item
  prompt-token digests, ``HE_GOLD`` digest) re-ordered into the exact same 2026121501 problem order; the
  ``enable_thinking=True`` chat render is re-derived with the DG tokenizer and compared token-for-token; request seeds
  follow the Gate 1.13 law (``GATE0_SEED_CONTEXT = "humaneval"``, seed 42) and are checked against the Gate 1.13
  ``dg/humaneval/50`` audit record of the first item. The DG render is private (mode 0600 under ``private/``); the
  public manifest carries only digests, counts, prompt-length statistics and hashed item keys.

``python experiments/gate2s3_cohorts.py prepare`` writes ``cohorts/cohort_manifest.json``.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s3_common as c  # noqa: E402


def stats(xs):
    return dict(n=len(xs), min=min(xs), median=statistics.median(xs), max=max(xs))


# ================================================================================================ Gate 2S-1 renders
def gate2s1_rows(model, *, problems=False):
    """Frozen Gate 2S-1 render of ``model`` in its execution order (read-only; digest + order asserted against the
    Gate 2S-1 public cohort manifest). ``_idx`` = position in the order. Problems (tests) are dropped unless asked."""
    man = c.read(c.GATE2S1_COHORTS)["cohorts"][f"humaneval.{model}"]
    path = c.GATE2S1_RENDERED / f"humaneval.{model}.json"
    assert c.sha(path) == man["file_sha256"], f"Gate 2S-1 {model} HumanEval render drifted from its manifest"
    rows = c.read(path)
    assert [c.item_key(r["id"]) for r in rows] == man["order_item_keys"], "Gate 2S-1 order drifted"
    assert len(rows) == c.N_ITEMS == man["n"]
    for i, r in enumerate(rows):
        r["_idx"] = i
        if not problems:
            r.pop("problem", None)
    return rows


def gate2s1_records(model, arm):
    """Frozen Gate 2S-1 public records of an arm on the model's HumanEval panel ({idx: record})."""
    p = c.GATE2S1_PANEL[model] / c.arm_dir(arm) / "records.jsonl"
    return {r["idx"]: r for r in c.load_jsonl(p)}


def gate2s1_scores(model, arm):
    """Frozen Gate 2S-1 official scores of an arm ({item key: passed})."""
    p = c.GATE2S1_PANEL[model] / c.arm_dir(arm) / "scores.jsonl"
    return {r["item_key"]: bool(r["passed"]) for r in c.load_jsonl(p)}


def verify_prefix(model):
    """Every Gate 2S-1 arm completed exactly indices ``0..prefix-1`` (records, private shards and scores agree)."""
    prefix = c.GATE2S1_PREFIX[model]
    rows = gate2s1_rows(model)
    keys = [c.item_key(r["id"]) for r in rows]
    per_arm = {}
    for arm in c.SDAR_LLADA_ARMS:
        recs = gate2s1_records(model, arm)
        shards = c.GATE2S1_PANEL[model] / "private/shards" / c.arm_dir(arm)
        have = sorted(int(p.stem.split("_")[1]) for p in shards.glob("item_*.json"))
        scores = gate2s1_scores(model, arm)
        assert sorted(recs) == list(range(prefix)), (model, arm, "records", sorted(recs)[-3:])
        assert have == list(range(prefix)), (model, arm, "shards")
        assert all(recs[i]["item_key"] == keys[i] for i in recs), (model, arm, "keys")
        assert set(scores) == set(keys[:prefix]), (model, arm, "scores")
        per_arm[arm] = dict(records=len(recs), shards=len(have), scored=len(scores))
    return dict(prefix=prefix, completed_indices=[0, prefix - 1], remaining_indices=[prefix, c.N_ITEMS - 1],
                remaining_items=c.N_ITEMS - prefix, arms=per_arm)


# ================================================================================================ DG render
def dg_archive():
    """Frozen Gate 1 DG HumanEval archive: protocol, prepared manifest (digest-checked) and gold (digest-checked)."""
    proto = c.read(c.DG_ARCHIVE_PROTOCOL)
    assert proto["suite"] == "humaneval" and proto["split"] == "evaluation" and len(proto["ids"]) == c.N_ITEMS
    prepared = Path(proto["prepared"])
    manifest = c.read(prepared / "private" / "evaluation.json")
    assert c.json_digest(manifest) == proto["manifest_sha256"], "DG HumanEval prepared manifest drifted"
    assert c.sha(c.DG_HE_GOLD) == proto["gold_sha256"], "DG HumanEval gold drifted"
    return proto, prepared, manifest


def dg_tokens(prepared, dg_id, input_sha256):
    toks = c.read(Path(prepared) / "private" / f"{dg_id}.json")
    assert c.json_digest(toks) == input_sha256, f"DG prompt tokens drifted for an item"
    return list(toks)


def dg_rows_in_order(order_ids, manifest, prepared):
    """DG rows re-ordered into the Gate 2S-1 problem order (``order_ids`` = Gate 2S-1 ids ``humaneval/N``)."""
    by_src = {r["source_id"]: r for r in manifest}
    assert len(by_src) == c.N_ITEMS and set(by_src) == set(order_ids), "DG / Gate 2S-1 problem id sets differ"
    out = []
    for i, src in enumerate(order_ids):
        r = by_src[src]
        out.append(dict(id=src, dg_id=r["id"], _idx=i, item_key=c.item_key(src), input_sha256=r["input_sha256"],
                        token_file=str((Path(prepared) / "private" / f"{r['id']}.json").relative_to(c.REPO)),
                        prompt_tokens=int(r["prompt_tokens"]), budget=c.DG_CAP, seed=c.DG_SEED,
                        rng_seed=c.dg_request_seed(r["id"]), task="humaneval"))
    return out


def verify_thinking_render(rows, prepared, problems):
    """Re-derive the ``enable_thinking=True`` DG chat render of every item from the multi-model HumanEval prompt text
    and compare it token-for-token with the frozen archive tokens."""
    from transformers import AutoTokenizer
    from experiments.gate2s2_cohorts import chat_ids
    src = c.read(c.DG_HE_GOLD.parent / "humaneval_generation_manifest.json")
    prompts = {r["id"]: r["prompt"] for r in src}
    tok = AutoTokenizer.from_pretrained(str(c.DG_MODEL), local_files_only=True)
    same_think = same_nothink = 0
    for r in rows:
        toks = dg_tokens(prepared, r["dg_id"], r["input_sha256"])
        assert len(toks) == r["prompt_tokens"]
        same_think += chat_ids(tok, prompts[r["id"]], True) == toks
        same_nothink += chat_ids(tok, prompts[r["id"]], False) == toks
    return dict(items=len(rows), identical_enable_thinking_true=same_think,
                identical_enable_thinking_false=same_nothink,
                source="multi-model HumanEval prompt text (current_tile_multimodel_20261103 DG pool) + the DG "
                       "tokenizer chat template")


def g113_seed_check(rows):
    """The first DG item's request seed equals the Gate 1.13 ``dg/humaneval/50`` audit ``rng_seed`` (seed law)."""
    out = {}
    for r in rows:
        p = c.DG_G113_REF / f"{r['dg_id']}_audit.json"
        if p.exists():
            a = c.read(p)
            out[r["item_key"]] = dict(gate1_13_rng_seed=a["rng_seed"], gate2s3_rng_seed=r["rng_seed"],
                                      input_sha256_equal=a["input_sha256"] == r["input_sha256"],
                                      equal=a["rng_seed"] == r["rng_seed"])
    return dict(items_checked=len(out), all_equal=all(v["equal"] and v["input_sha256_equal"] for v in out.values()))


def load_dg(*, private_rows=True):
    """Private DG rows (digest asserted against the public manifest)."""
    man = c.read(c.COHORTS / "cohort_manifest.json")["cohorts"]["humaneval.dg"]
    path = c.RENDERED / "humaneval.dg.json"
    assert c.sha(path) == man["file_sha256"], "DG HumanEval render drifted from its manifest"
    rows = c.read(path)
    assert [r["item_key"] for r in rows] == man["order_item_keys"]
    for i, r in enumerate(rows):
        assert r["_idx"] == i
    return rows


def tokens_of(row):
    data = c.read(c.REPO / row["token_file"])
    assert c.json_digest(data) == row["input_sha256"], "DG prompt tokens drifted"
    return list(data)


def dg_gold():
    """{Gate 2S-1 id: problem} (digest-checked ``HE_GOLD``; scoring only)."""
    proto = c.read(c.DG_ARCHIVE_PROTOCOL)
    assert c.sha(c.DG_HE_GOLD) == proto["gold_sha256"]
    return c.read(c.DG_HE_GOLD)


# ================================================================================================ prepare
def cmd_prepare(args):
    os.umask(0o077)
    c.sealed_guard(c.STUDY)
    c.private_dir(c.PRIVATE)
    c.private_dir(c.RENDERED)
    sdar = gate2s1_rows("sdar", problems=True)
    llada = gate2s1_rows("llada", problems=True)
    order = [r["id"] for r in sdar]
    assert order == [r["id"] for r in llada], "SDAR / LLaDA Gate 2S-1 orders differ"
    proto, prepared, manifest = dg_archive()
    dg = dg_rows_in_order(order, manifest, prepared)
    gold = dg_gold()
    same = {
        "sdar_vs_dg_gold": sum(json.dumps(r["problem"], sort_keys=True) == json.dumps(gold[r["id"]], sort_keys=True)
                               for r in sdar),
        "llada_vs_dg_gold": sum(json.dumps(r["problem"], sort_keys=True) == json.dumps(gold[r["id"]], sort_keys=True)
                                for r in llada)}
    assert same["sdar_vs_dg_gold"] == same["llada_vs_dg_gold"] == c.N_ITEMS, same
    for r in dg:
        dg_tokens(prepared, r["dg_id"], r["input_sha256"])               # every token file digest-checked
    think = verify_thinking_render(dg, prepared, gold) if not args.skip_render_check else None
    seeds = g113_seed_check(dg)
    data = json.dumps(dg).encode()
    path = c.RENDERED / "humaneval.dg.json"
    path.write_bytes(data)
    path.chmod(0o600)
    prefixes = {m: verify_prefix(m) for m in ("sdar", "llada")}
    s1 = c.read(c.GATE2S1_COHORTS)
    pub = dict(
        gate="2S-3", stage="0B_cohorts", utc=c.utc(), **c.git_identity(), label=c.LABEL_LONG,
        order_seed=c.GATE2S1_ORDER_SEED, n=c.N_ITEMS,
        order_item_keys=[c.item_key(i) for i in order], id_commitment=c.id_commitment(order),
        problems_identical_across_models=dict(**same, sdar_vs_llada=s1["problems_identical_across_models"],
                                              all_164=True),
        gate2s1_binding=dict(manifest=str(c.GATE2S1_COHORTS.relative_to(c.REPO)), manifest_sha256=c.sha(
            c.GATE2S1_COHORTS), renders_read_only=True, prefixes=prefixes,
            render_sha256={m: s1["cohorts"][f"humaneval.{m}"]["file_sha256"] for m in ("sdar", "llada")}),
        cohorts={
            "humaneval.sdar": dict(n=len(sdar), source="Gate 2S-1 render (read-only)", cap=c.SDAR_LLADA_CAP,
                                   file_sha256=s1["cohorts"]["humaneval.sdar"]["file_sha256"],
                                   prompt_tokens=s1["cohorts"]["humaneval.sdar"]["prompt_tokens"],
                                   order_item_keys=s1["cohorts"]["humaneval.sdar"]["order_item_keys"]),
            "humaneval.llada": dict(n=len(llada), source="Gate 2S-1 render (read-only)", cap=c.SDAR_LLADA_CAP,
                                    file_sha256=s1["cohorts"]["humaneval.llada"]["file_sha256"],
                                    prompt_tokens=s1["cohorts"]["humaneval.llada"]["prompt_tokens"],
                                    order_item_keys=s1["cohorts"]["humaneval.llada"]["order_item_keys"]),
            "humaneval.dg": dict(
                n=len(dg), file_sha256=c.sha(path), order_item_keys=[r["item_key"] for r in dg],
                id_commitment=c.id_commitment([r["id"] for r in dg]), cap=c.DG_CAP, enable_thinking=True,
                seed=c.DG_SEED, seed_context=c.DG_SEED_CONTEXT,
                seed_law="sha256(f'{seed}|humaneval|{dg_id}')[:4] mod 2^31 (GraphWalks request_seed)",
                prompt_tokens=stats([r["prompt_tokens"] for r in dg]),
                source=dict(protocol=str(c.DG_ARCHIVE_PROTOCOL.relative_to(c.REPO)),
                            protocol_sha256=c.sha(c.DG_ARCHIVE_PROTOCOL),
                            manifest_sha256=proto["manifest_sha256"], gold_sha256=proto["gold_sha256"],
                            gold_file=str(c.DG_HE_GOLD.relative_to(c.REPO))),
                thinking_render_check=think, gate1_13_seed_check=seeds,
                cap_note="cap 8192 per the D-068 pin (= the DG LongBench-v2 Gate 2S-2 cap); Gate 1.13 dg/humaneval/50 "
                         "ran under the native runner's 32768 MAX_OUTPUT (max T 8197 on one item)")},
        sealed_reserves_untouched=True)
    c.write_public(c.COHORTS / "cohort_manifest.json", pub, exist_ok=args.overwrite)
    print(json.dumps(dict(dg_prompt_tokens=pub["cohorts"]["humaneval.dg"]["prompt_tokens"], think=think,
                          seeds=seeds, same=same,
                          remaining={m: v["remaining_items"] for m, v in prefixes.items()},
                          bins=dict(Counter(r["task"] for r in dg))), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--skip-render-check", action="store_true")
    args = ap.parse_args(argv)
    {"prepare": cmd_prepare}[args.cmd](args)


if __name__ == "__main__":
    main()
