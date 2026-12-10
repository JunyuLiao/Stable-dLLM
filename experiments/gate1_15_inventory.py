"""Gate 1.15 Stage 0: metadata-only sealed / candidate Gate 2 cohort inventory and exposure audit.

Reads private manifests programmatically and emits ONLY counts, length statistics, file SHA-256s, sorted-ID / hash-set
commitments and overlap counts. It never prints or writes prompt text, gold answers, generated text or token IDs.
Exposure of an item is established mechanically: an item ID that appears in any result-artifact filename outside the
input-preparation directories (``*/preparation/*``, ``*/prepared*``, ``*/rendered/private``, ``*/inputs/private``) was
run by some arm and is therefore "previously examined".

Usage: ``python3 experiments/gate1_15_inventory.py <output.json>`` (CPU only; tokenizers load offline).
"""
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys

REPO = Path(__file__).resolve().parents[1]
GW = REPO / "results/diffusiongemma_graphwalks_global_20261121"
GW_PREP = GW / "preparation"
DEV15_PROTOCOL = REPO / "results/gate1_bvsa_poc_20261128/study1d_freeze/attempt001/protocols/dg_graphwalks45k_exposed_b64_exact_mass_b.json"
RULER4K_V19 = Path("/media/volume/new-dllm/dlm-migrated-20260921/dlm/results/diffusion_gemma_ruler4k_value_direction_s70_v19")
LLADA_RULER4K = REPO / "results/gate1_bvsa_poc_20261128/study1a_value/attempt001/cells/ruler4k/s97/exact_mass_b/inputs"
LLADA_RULER32K = REPO / "results/gate1_bvsa_poc_20261128/study1d_freeze/attempt001/private/ruler32k_rendered.json"
SDAR_RENDERED = REPO / "results/gate1_14_model3_sdar_onboard_20261209/private/rendered"
AIME26 = Path.home() / ".cache/huggingface/hub/datasets--math-ai--aime26/snapshots/79037aebdb6580008fb960d17cb21fd3099083e3/aime2026.jsonl"
LB2 = Path.home() / ".cache/huggingface/hub/datasets--THUDM--LongBench-v2/snapshots/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9/data.json"
LB2_TEMPLATE = REPO / "reference/LongBench/prompts/0shot.txt"
LLADA_LB2_MANIFEST = REPO / "results/multimodel_longbench_v2_20261104/attempt002/data/llada22_manifest.json"
TOKENIZERS = {
    "sdar": REPO / "results/gate1_14_model3_sdar_onboard_20261209/private/models/sdar_8b_chat_b32",
    "llada": REPO / "results/multi_model_value_20261030/attempt001/private/models/llada22",
    "dg": Path.home() / ".cache/huggingface/hub/models--google--diffusiongemma-26B-A4B-it/snapshots/f7f5b7f5fa82ffc52addd066915886d497f5517b",
}
INPUT_DIRS = re.compile(r"/(preparation|prepared[^/]*|rendered/private|inputs/private|sota_refs)(/|$)")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def commit(items):
    """SHA-256 commitment of a sorted string set (reveals nothing about content)."""
    return hashlib.sha256("\n".join(sorted(items)).encode()).hexdigest()


def lengths(xs):
    xs = sorted(xs)
    return dict(n=len(xs), min=xs[0], median=statistics.median(xs), max=xs[-1]) if xs else dict(n=0)


def read(path):
    return json.loads(Path(path).read_text())


def result_filenames(root):
    """(directory, filename) of every result artifact outside input-preparation directories."""
    out = []
    for d, _, files in os.walk(root):
        if INPUT_DIRS.search(d):
            continue
        out.extend((d, f) for f in files)
    return out


def exposure_index(names, pattern):
    rx = re.compile(pattern)
    hits = {}
    for d, f in names:
        m = rx.search(f)
        if m:
            hits.setdefault(m.group(1), set()).add(os.path.relpath(d, REPO).split("/")[1])
    return hits


# ------------------------------------------------------------------------------------------------ GraphWalks
def graphwalks(names):
    exposed = exposure_index(names, r"^(gw-\d+)[._]")
    dev15 = read(DEV15_PROTOCOL)
    dev_rows = {r["id"]: r for r in read(Path(dev15["prepared"]) / "private/evaluation.json")}
    assert set(dev15["ids"]) <= set(dev_rows) and len(dev15["ids"]) == 15
    dev = [dev_rows[i] for i in dev15["ids"]]
    reserve_file = GW_PREP / "attempt003/rendered/private/confirmation_reserve.json"
    reserve = read(reserve_file)
    bfs50 = read(GW_PREP / "attempt004/rendered/private/cohorts.json")
    pilot = read(GW / "attempt010/binding.json")
    strata = {}
    for key in ("45k/bfs", "45k/parents", "90k/bfs", "90k/parents"):
        b, t = key.split("/")
        rows = [r for r in reserve if r["bin"] == b and r["problem_type"] == t]
        untouched = [r for r in rows if r["id"] not in exposed]
        ov = {f: len({r[f] for r in untouched} & {r[f] for r in dev})
              for f in ("id", "input_sha256", "prompt_sha256", "graph_sha256")}
        strata[key] = dict(
            reserve_rows=len(rows), exposed_rows=len(rows) - len(untouched), untouched_rows=len(untouched),
            exposing_studies=sorted({s for r in rows for s in exposed.get(r["id"], ())}),
            untouched_prompt_tokens=lengths([r["prompt_tokens"] for r in untouched]),
            untouched_id_commitment=commit(r["id"] for r in untouched),
            untouched_input_sha256_commitment=commit(r["input_sha256"] for r in untouched),
            overlap_with_dev15=ov, zero_overlap_with_dev15=not any(ov.values()))
    bfs_reserve31 = set(bfs50["confirmation_reserve"])
    return dict(
        source_manifest=str(reserve_file.relative_to(REPO)), source_manifest_sha256=sha(reserve_file),
        dev15=dict(n=len(dev), protocol=str(DEV15_PROTOCOL.relative_to(REPO)), manifest_sha256=dev15["manifest_sha256"],
                   prompt_tokens=lengths([r["prompt_tokens"] for r in dev]),
                   id_commitment=commit(dev15["ids"]), strata=sorted({f"{r['bin']}/{r['problem_type']}" for r in dev})),
        strata=strata,
        bfs45k_sweep_reserve31=dict(n=len(bfs_reserve31), exposed=len(bfs_reserve31 & set(exposed)),
                                    note="BFS_45K_PROTOCOL.md scored all 50 BFS 45K graphs incl. this reserve "
                                         "(ledger 2026-11-23): previously examined"),
        gw90k_binding=dict(pilot_ids=len(pilot["pilot_ids"]), calibration_ids=len(pilot["calibration_ids"]),
                           confirmation_status=read(GW / "attempt013/final_complete.json")["confirmation_status"]))


# ------------------------------------------------------------------------------------------------ RULER
def ruler(names):
    out = {}
    v19 = {}
    for split in ("development", "calibration", "final"):
        f = RULER4K_V19 / f"{split}_manifest.json"
        rows = read(f)
        v19[split] = dict(n=len(rows), sha256=sha(f), prompt_hash_commitment=commit(r["prompt_hash"] for r in rows))
    out["ruler4k_v19_cohort_exposed"] = v19
    f = LLADA_RULER4K / "private/final.json"
    rows = read(f)
    out["llada_ruler4k_final130_exposed_dev"] = dict(
        n=len(rows), sha256=sha(f), prompt_tokens=lengths([len(r["ids"]) for r in rows]),
        prompt_hash_commitment=commit(r["prompt_sha256"] for r in rows),
        tasks=len({r["task"] for r in rows}))
    rows = read(LLADA_RULER32K)
    out["llada_ruler32k_26_exposed_dev"] = dict(
        n=len(rows), sha256=sha(LLADA_RULER32K), prompt_tokens=lengths([len(r["ids"]) for r in rows]),
        prompt_hash_commitment=commit(hashlib.sha256(r["prompt"].encode()).hexdigest() for r in rows),
        tasks=len({r["task"] for r in rows}), seeds=sorted({r["seed"] for r in rows}))
    for panel in ("ruler4k", "ruler32k"):
        f = SDAR_RENDERED / f"{panel}.json"
        rows = read(f)
        out[f"sdar_{panel}_exposed_dev"] = dict(
            n=len(rows), sha256=sha(f), prompt_tokens=lengths([len(r["ids"]) for r in rows]),
            input_hash_commitment=commit(hashlib.sha256(json.dumps(r["ids"]).encode()).hexdigest() for r in rows),
            tasks=len({r["task"] for r in rows}))
    unseen = [p for p in (REPO / "results").glob("*ruler*unseen*")]
    out["existing_unseen_splits_on_disk"] = [str(p.relative_to(REPO)) for p in unseen]
    out["needs_fresh_generation"] = dict(
        lengths=["4K", "32K", "128K"], generator="reference/RULER scripts/data/prepare.py @ c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a",
        reason="every RULER cohort on disk (v19 4K dev/cal/final, LLaDA/SDAR 32K, 128K historical) was run by some arm")
    return out


# ------------------------------------------------------------------------------------------------ AIME26 / HumanEval
def aime(names):
    rows = [json.loads(x) for x in AIME26.read_text().splitlines() if x.strip()]
    hits = exposure_index(names, r"aime26-(\d{3})")
    return dict(source=str(AIME26).replace(str(Path.home()), "~"), sha256=sha(AIME26), n=len(rows),
                exposed_problem_indices=len(hits), exposing_studies=sorted({s for v in hits.values() for s in v}),
                status="previously examined: all problems run by Gate 0 Track B4 (DG, seeds 42/43/44) and "
                       "earlier campaigns; not an unseen reserve")


def humaneval(names):
    return dict(n=164, status="standard open benchmark; HumanEval-164 is the exposed DG HE-50 / LLaDA development "
                              "cohort; secondary endpoint only, never unseen confirmation",
                exposing_studies_sample=sorted({os.path.relpath(d, REPO).split("/")[1] for d, f in names
                                                if "humaneval" in d.lower()})[:12])


# ------------------------------------------------------------------------------------------------ LongBench-v2
def longbench(tokenize=True):
    data = read(LB2)
    template = LB2_TEMPLATE.read_text()
    llada = read(LLADA_LB2_MANIFEST)
    out = dict(source=str(LB2).replace(str(Path.home()), "~"), sha256=sha(LB2), n=len(data),
               template=str(LB2_TEMPLATE.relative_to(REPO)), template_sha256=sha(LB2_TEMPLATE),
               exposure=dict(dg="503/503 (results/v31_v2_tau021_longbench_20261015, "
                                "results/v31_value_e2e_longbench503_20261017, results/diffusiongemma_longbench503_k8192_20261117)",
                             llada=f"{len({r['id'] for r in llada})}/503 (results/multimodel_longbench_v2_20261104)",
                             sdar="0/503 runs found"),
               llada_ids_overlap_dataset=len({r["id"] for r in llada} & {d["_id"] for d in data}))
    if not tokenize:
        return out
    from tokenizers import Tokenizer            # tokenizer.json only: no model / remote code executed
    prompts = [template.replace("$DOC$", d["context"].strip()).replace("$Q$", d["question"].strip())
               .replace("$C_A$", d["choice_A"].strip()).replace("$C_B$", d["choice_B"].strip())
               .replace("$C_C$", d["choice_C"].strip()).replace("$C_D$", d["choice_D"].strip()) for d in data]
    buckets = {}
    for name, path in TOKENIZERS.items():
        tok = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
        n = [len(e.ids) for e in tok.encode_batch(prompts, add_special_tokens=False)]
        buckets[name] = dict(
            tokenizer_sha256=sha(Path(path) / "tokenizer.json"),
            le_32k=sum(x <= 32768 - 128 for x in n), gt_32k_le_128k=sum(32768 - 128 < x <= 131072 - 128 for x in n),
            gt_128k=sum(x > 131072 - 128 for x in n), prompt_tokens=lengths(n))
        del tok
    del prompts
    out["official_0shot_prompt_token_buckets"] = buckets
    return out


def main():
    target = Path(sys.argv[1])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    names = result_filenames(REPO / "results")
    inv = dict(schema="gate1_15_sealed_cohort_inventory/v1", metadata_only=True,
               privacy="no prompt text, gold, generated text or token IDs; ID sets only as SHA-256 commitments",
               exposure_rule="item ID in any result-artifact filename outside input-preparation directories",
               graphwalks=graphwalks(names), ruler=ruler(names), aime26=aime(names), humaneval=humaneval(names),
               longbench_v2=longbench(tokenize="--no-tokenize" not in sys.argv))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as f:
        json.dump(inv, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
