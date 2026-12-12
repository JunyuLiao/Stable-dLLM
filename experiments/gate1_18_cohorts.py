"""Gate 1.18 Stage 0A (CPU, pre-lease): read-only weight manifests, fresh dev-only RULER cohorts and their
cryptographic non-overlap receipt.

``python -m experiments.gate1_18_cohorts weights``
    ``stage0_prep/attempt001/weights_manifest_start.json`` (read-only SDAR-8B-Chat-b32 / LLaDA2.2-mini manifests) and
    the frozen-kernel / Gate 1.16-1.17 / review-memo assertions.
``python -m experiments.gate1_18_cohorts generate [--jobs 12]``
    Official RULER generator (``reference/RULER`` @ ``c3f5e3b4``, ``scripts/data/prepare.py``, synthetic benchmark,
    ``base`` template, HF LLaDA2.2-mini tokenizer, validation subset) for the four dev-only cohorts of
    ``gate1_18_common.COHORTS`` with per-task generator seed ``base + 1000 * task_index`` (bases 202612110..202612113;
    never the sealed Gate 2 seed 20261215). Raw generator output in mode-0700 ``private/ruler_generated/``.
    ``max_seq_length`` = 32768 - 512 (32K: keeps SDAR prompt + cap inside its native 32K window), 65536 - 256,
    131072 - 256.
``python -m experiments.gate1_18_cohorts render``
    Mode-0700 ``private/dev_cohorts/<cohort>.<model>.json``: the official chat template of each model (single user
    turn, generation prompt) plus the RULER answer prefix (the inherited Gate 1.x rendering:
    ``multi_model_runtime.ModelHarness.encode`` / ``gate1_14_sdar_runtime.encode``), official per-task caps (niah 128,
    vt 30, cwe 120, fwe 50, qa 32), inference seed 42. Public ``stage0_prep/attempt001/dev_cohorts.json``: counts,
    token-length statistics, capacities and file SHA-256 only.
``python -m experiments.gate1_18_cohorts disjoint``
    ``stage0_prep/attempt001/dev_cohort_disjointness.json``: per-item prompt SHA-256 (``sha256(prompt)``, the Gate
    1.15 convention) pairwise across the four new cohorts, against every prior exposed RULER cohort on disk and the
    two n = 26 dev cohorts, plus set commitments against every commitment in Gate 1.15's
    ``sealed_cohort_inventory.json`` and seed-space disjointness from the sealed Gate 2 RULER seed 20261215 (whose
    items are not materialized anywhere and are not generated here). Per-item hash lists stay private.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate1_18_common as g  # noqa: E402

RULER = REPO / "reference/RULER"
RULER_PIN = "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"
TASKS = ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
         "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2")
TAG = {"ruler32k_cal": "c", "ruler32k_dev65": "d", "ruler64k_dev39": "m", "ruler128k_dev26": "l"}
INFERENCE_SEED = 42
GENERATED = g.PRIVATE / "ruler_generated"

# Prior exposed RULER cohorts on disk (read programmatically; nothing is printed). (label, path, prompt field).
PRIOR = (
    ("llada_ruler32k_26_exposed_dev", REPO / "results/gate1_bvsa_poc_20261128/study1d_freeze/attempt001/private/"
     "ruler32k_rendered.json", "prompt"),
    ("llada_ruler4k_final130_exposed_dev", REPO / "results/gate1_bvsa_poc_20261128/study1a_value/attempt001/cells/"
     "ruler4k/s97/exact_mass_b/inputs/private/final.json", "prompt"),
    ("llada22_ruler128k_historical", REPO / "results/multi_model_value_20261030/attempt001/private/data/llada22/"
     "ruler128k.json", "prompt"),
    ("llada22_calibration_ruler_historical", REPO / "results/multi_model_value_20261030/attempt001/private/data/"
     "llada22/calibration_ruler.json", "prompt"),
    ("trado_ruler32k_current_tile", REPO / "results/current_tile_multimodel_20261103/attempt001/private/data/trado/"
     "ruler32k.json", "prompt"),
    ("dg_ruler128k_current_tile", REPO / "results/current_tile_multimodel_20261103/attempt001/private/data/"
     "diffusiongemma/ruler128k.json", "prompt"),
)
V19 = Path("/media/volume/new-dllm/dlm-migrated-20260921/dlm/results/diffusion_gemma_ruler4k_value_direction_s70_v19")


def hsh(text):
    return hashlib.sha256(text.encode()).hexdigest()


def commit(items):
    return hashlib.sha256("\n".join(sorted(items)).encode()).hexdigest()


def task_base():
    import yaml
    cfg = yaml.safe_load((RULER / "scripts/synthetic.yaml").read_text())
    return {t: cfg[t]["task"] for t in TASKS}


def caps():
    import runpy
    tasks = runpy.run_path(str(RULER / "scripts/data/synthetic/constants.py"))["TASKS"]
    base = task_base()
    return {t: int(tasks[base[t]]["tokens_to_generate"]) for t in TASKS}


def ruler_identity():
    rev = subprocess.check_output(["git", "-C", str(RULER), "rev-parse", "HEAD"], text=True).strip()
    if rev != RULER_PIN:
        raise SystemExit(f"RULER checkout {rev} != pin {RULER_PIN}")
    files = ("scripts/data/prepare.py", "scripts/data/synthetic/constants.py", "scripts/synthetic.yaml",
             "scripts/data/synthetic/niah.py", "scripts/data/synthetic/variable_tracking.py",
             "scripts/data/synthetic/common_words_extraction.py", "scripts/data/synthetic/freq_words_extraction.py",
             "scripts/data/synthetic/qa.py", "scripts/data/synthetic/json/english_words.json",
             "scripts/data/synthetic/json/PaulGrahamEssays.json", "scripts/data/synthetic/json/squad.json",
             "scripts/data/synthetic/json/hotpotqa.json")
    dirty = subprocess.check_output(["git", "-C", str(RULER), "status", "--porcelain"], text=True).splitlines()
    return dict(revision=rev, files_sha256={f: g.sha(RULER / f) for f in files},
                working_tree_status=[d[:3] + d[3:] for d in dirty],
                note="english_words.json differs from the pin and the essay/QA json are downloaded data; both "
                     "pre-existed this gate and are recorded by SHA-256 (the scorer constants file equals the pin)")


# --------------------------------------------------------------------------------------------- weights / frozen
def weights(args):
    frozen = g.assert_frozen()
    out = dict(gate="1.18", stage="stage0a_weights", utc=g.utc(), frozen_kernels=frozen,
               frozen_gate117=dict(g.FROZEN17), frozen_gate116_checked=True, review_sha256=g.review_hashes(),
               manifests={"sdar_8b_chat_b32": dict(root=str(g.SDAR_WEIGHTS.relative_to(REPO)),
                                                   files=g.weights_manifest(g.SDAR_WEIGHTS)),
                          "llada22": dict(root=str(g.LLADA_WEIGHTS.relative_to(REPO)),
                                          files=g.weights_manifest(g.LLADA_WEIGHTS))})
    g.write(g.S0P / "weights_manifest_start.json", out)
    print({k: len(v["files"]) for k, v in out["manifests"].items()})


# --------------------------------------------------------------------------------------------- generation
def gen_one(name, ti, task, length, per_task, base):
    leaf = GENERATED / name
    outf = leaf / task / "validation.jsonl"
    seed = base + 1000 * ti
    if seed == g.GATE2_RULER_SEED:
        raise SystemExit("refusing the sealed Gate 2 RULER seed")
    if outf.exists() and len([x for x in outf.read_text().splitlines() if x.strip()]) == per_task:
        return dict(cohort=name, task=task, seed=seed, cached=True)
    maxlen = length - 512 if length == 32768 else length - 256
    cmd = [g.PIN_PYTHON, str(RULER / "scripts/data/prepare.py"), "--save_dir", str(leaf), "--benchmark", "synthetic",
           "--task", task, "--tokenizer_path", str(g.LLADA_WEIGHTS), "--tokenizer_type", "hf",
           "--max_seq_length", str(maxlen), "--model_template_type", "base", "--num_samples", str(per_task),
           "--random_seed", str(seed), "--subset", "validation"]
    env = dict(os.environ, PATH=str(Path(g.PIN_PYTHON).parent) + os.pathsep + os.environ.get("PATH", ""),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_MODULES_CACHE=str(g.PRIVATE_CACHE / "hf_modules"),
               TOKENIZERS_PARALLELISM="false")
    env.pop("PYTHONPATH", None)
    with (leaf / f"{task}.log").open("w") as log:
        subprocess.run(cmd, cwd=RULER / "scripts/data", env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    n = len([x for x in outf.read_text().splitlines() if x.strip()])
    assert n == per_task, (name, task, n)
    return dict(cohort=name, task=task, seed=seed, max_seq_length=maxlen, cached=False)


def generate(args):
    os.umask(0o077)
    g.assert_frozen()
    ident = ruler_identity()
    g.private_dir(g.PRIVATE)
    g.private_dir(g.PRIVATE_CACHE)
    g.private_dir(GENERATED)
    jobs = []
    for name, (length, per_task, base) in g.COHORTS.items():
        g.sealed_guard(name)
        g.private_dir(GENERATED / name)
        for ti, task in enumerate(TASKS):
            (GENERATED / name / task).mkdir(parents=True, exist_ok=True)
            jobs.append((name, ti, task, length, per_task, base))
    jobs.sort(key=lambda j: -j[3])              # longest contexts first
    with ThreadPoolExecutor(args.jobs) as pool:
        done = list(pool.map(lambda j: gen_one(*j), jobs))
    for d in done:
        print(json.dumps(d), flush=True)
    g.write(g.S0P / "ruler_generation.json", dict(gate="1.18", stage="stage0a_ruler_generation", utc=g.utc(),
                                                  ruler=ident, tokenizer=str(g.LLADA_WEIGHTS.relative_to(REPO)),
                                                  tokenizer_sha256=g.sha(g.LLADA_WEIGHTS / "tokenizer.json"),
                                                  jobs=done, cohorts={k: dict(context=v[0], per_task=v[1],
                                                                              base_seed=v[2])
                                                                      for k, v in g.COHORTS.items()},
                                                  seed_rule="per-task generator seed = base + 1000 * task_index",
                                                  gate2_seed_used=False), exist_ok=True)


# --------------------------------------------------------------------------------------------- rendering
def load_generated(name):
    per_task = g.COHORTS[name][1]
    out = []
    for ti, task in enumerate(TASKS):
        samples = [json.loads(x) for x in (GENERATED / name / task / "validation.jsonl").read_text().splitlines()
                   if x.strip()]
        assert len(samples) == per_task
        for i, s in enumerate(samples):
            out.append((ti, task, i, s))
    return out


def tokenizers():
    from transformers import AutoTokenizer
    os.environ.setdefault("HF_MODULES_CACHE", str(g.PRIVATE_CACHE / "hf_modules"))
    from experiments import gate1_14_sdar_runtime as rt
    rt.install_compat()
    return dict(llada=AutoTokenizer.from_pretrained(str(g.LLADA_WEIGHTS), trust_remote_code=True),
                sdar=AutoTokenizer.from_pretrained(str(g.SDAR_WEIGHTS), trust_remote_code=True))


def encode(tok, text, prefix):
    """Official chat template (single user turn, generation prompt) + RULER answer prefix (no special tokens)."""
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids) + tok(prefix, add_special_tokens=False).input_ids


def render(args):
    os.umask(0o077)
    g.assert_frozen()
    base, cap = task_base(), caps()
    toks = tokenizers()
    g.private_dir(g.DEV_COHORTS)
    pub = dict(gate="1.18", stage="stage0a_dev_cohorts", utc=g.utc(), per_task_caps=cap,
               inference_seed=INFERENCE_SEED, cohorts={},
               tokenizer_sha256=dict(llada=g.sha(g.LLADA_WEIGHTS / "tokenizer.json"),
                                     sdar=g.sha(g.SDAR_WEIGHTS / "tokenizer.json")),
               rendering="official chat template (single user turn, generation prompt) + RULER answer prefix",
               gate2_reserves_opened=False)
    for name, (length, per_task, seed0) in g.COHORTS.items():
        gen = load_generated(name)
        for model in g.COHORT_MODELS[name]:
            rows = []
            for ti, task, i, s in gen:
                prefix = s.get("answer_prefix", "")
                ids = encode(toks[model], s["input"], prefix)
                row = dict(id=f"{task}/{TAG[name]}{i:03d}", cohort=name, task=task, task_base=base[task],
                           seed=INFERENCE_SEED, generator_seed=seed0 + 1000 * ti, budget=cap[task], ids=ids,
                           outputs=s["outputs"], prompt_sha256=hsh(s["input"]),
                           input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
                if model == "llada":
                    row.update(prompt=s["input"], answer_prefix=prefix)
                rows.append(row)
            assert Counter(r["task"] for r in rows) == {t: per_task for t in TASKS}
            assert len({r["id"] for r in rows}) == len(rows)
            lens = [len(r["ids"]) for r in rows]
            totals = [len(r["ids"]) + r["budget"] for r in rows]
            capacity = -(-(max(totals) + 32) // 64) * 64
            path = g.cohort_path(name, model)
            data = json.dumps(rows).encode()
            path.write_bytes(data)
            path.chmod(0o600)
            pub["cohorts"][f"{name}.{model}"] = dict(
                requests=len(rows), tasks=len(TASKS), per_task=per_task, context=length,
                prompt_tokens=dict(min=min(lens), median=statistics.median(lens), max=max(lens)),
                prompt_plus_cap_max=max(totals), kv_staging_capacity=capacity,
                beyond_native_window_32768=sum(t > 32768 for t in totals) if model == "sdar" else None,
                file_sha256=hashlib.sha256(data).hexdigest())
            print(name, model, len(rows), min(lens), max(lens), capacity, flush=True)
    g.write(g.S0P / "dev_cohorts.json", pub, exist_ok=True)


# --------------------------------------------------------------------------------------------- disjointness
def prior_hashes():
    out = {}
    for label, path, field in PRIOR:
        if not path.exists():
            out[label] = dict(available=False)
            continue
        rows = json.loads(path.read_text())
        hs = sorted({hsh(r[field]) for r in rows if isinstance(r.get(field), str)})
        out[label] = dict(available=True, n=len(rows), hashes=hs, file_sha256=g.sha(path))
    for split in ("final", "calibration", "development"):
        f = V19 / f"{split}_manifest.json"
        label = f"ruler4k_v19_{split}"
        if f.exists():
            rows = json.loads(f.read_text())
            out[label] = dict(available=True, n=len(rows), hashes=sorted({r["prompt_hash"] for r in rows}),
                              file_sha256=g.sha(f))
        else:
            out[label] = dict(available=False)
    return out


def inventory_commitments(obj, acc=None):
    acc = set() if acc is None else acc
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v):
                acc.add(v)
            else:
                inventory_commitments(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            inventory_commitments(v, acc)
    return acc


def disjoint(args):
    os.umask(0o077)
    g.assert_frozen()
    new = {}
    for name in g.COHORTS:
        rows = json.loads(g.cohort_path(name, "llada").read_text())
        new[name] = dict(prompt=sorted(r["prompt_sha256"] for r in rows),
                         ids_llada=sorted(r["input_sha256"] for r in rows),
                         seeds=sorted({r["generator_seed"] for r in rows}))
        if "sdar" in g.COHORT_MODELS[name]:
            srows = json.loads(g.cohort_path(name, "sdar").read_text())
            new[name]["ids_sdar"] = sorted(r["input_sha256"] for r in srows)
            assert sorted(r["prompt_sha256"] for r in srows) == new[name]["prompt"]
    names = list(new)
    pairwise = {}
    for i, a in enumerate(names):
        assert len(set(new[a]["prompt"])) == len(new[a]["prompt"]), f"duplicate prompt inside {a}"
        for b in names[i + 1:]:
            pairwise[f"{a}|{b}"] = len(set(new[a]["prompt"]) & set(new[b]["prompt"]))
    prior = prior_hashes()
    vs_prior = {}
    for a in names:
        vs_prior[a] = {lab: (len(set(new[a]["prompt"]) & set(p["hashes"])) if p["available"] else None)
                       for lab, p in prior.items()}
    inv = g.read(g.SEALED_INVENTORY)
    inv_hex = inventory_commitments(inv)
    commitments = {a: dict(prompt_hash_commitment=commit(new[a]["prompt"]),
                           llada_input_hash_commitment=commit(new[a]["ids_llada"]),
                           **({"sdar_input_hash_commitment": commit(new[a]["ids_sdar"])} if "ids_sdar" in new[a]
                              else {}))
                   for a in names}
    all_new_hex = set()
    for a in names:
        all_new_hex |= set(new[a]["prompt"]) | set(new[a]["ids_llada"]) | set(new[a].get("ids_sdar", []))
        all_new_hex |= set(commitments[a].values())
    seeds = sorted({s for a in names for s in new[a]["seeds"]})
    gate2_family = {g.GATE2_RULER_SEED + 1000 * ti for ti in range(len(TASKS))} | {g.GATE2_RULER_SEED}
    res = dict(gate="1.18", stage="stage0a_dev_cohort_disjointness", utc=g.utc(),
               hash_convention="sha256(prompt text) per item (Gate 1.15 convention); input = sha256(json(ids))",
               cohorts={a: dict(n=len(new[a]["prompt"]), generator_seeds=new[a]["seeds"], **commitments[a])
                        for a in names},
               pairwise_prompt_overlap=pairwise,
               overlap_with_prior_exposed=vs_prior,
               prior_cohorts={lab: dict(available=p["available"], n=p.get("n"), file_sha256=p.get("file_sha256"))
                              for lab, p in prior.items()},
               sealed_inventory=dict(path=str(g.SEALED_INVENTORY.relative_to(REPO)),
                                     sha256=g.sha(g.SEALED_INVENTORY), hex_values=len(inv_hex),
                                     overlap_with_any_new_hash_or_commitment=len(all_new_hex & inv_hex)),
               gate2_ruler_seed=dict(seed=g.GATE2_RULER_SEED,
                                     generator_seed_family_checked=sorted(gate2_family),
                                     overlap_with_new_generator_seeds=len(set(seeds) & gate2_family),
                                     materialized_items_on_disk=False, generated_here=False,
                                     rule=("the sealed seed is never generated (that would open the reserve); "
                                           "disjointness is seed-space plus per-item hashes kept privately for the "
                                           "Gate 2 generation-time cross-check")),
               all_zero=(all(v == 0 for v in pairwise.values())
                         and all(v in (0, None) for d in vs_prior.values() for v in d.values())
                         and not (all_new_hex & inv_hex) and not (set(seeds) & gate2_family)),
               gate2_reserves_opened=False)
    g.write(g.S0P / "dev_cohort_disjointness.json", res, exist_ok=True)
    priv = g.private_dir(g.DEV_COHORTS)
    (priv / "per_item_hashes.json").write_text(json.dumps(new))
    (priv / "per_item_hashes.json").chmod(0o600)
    print(json.dumps(dict(all_zero=res["all_zero"], pairwise=pairwise,
                          prior_available={k: v["available"] for k, v in res["prior_cohorts"].items()},
                          inventory_overlap=res["sealed_inventory"]["overlap_with_any_new_hash_or_commitment"]),
                     indent=1))
    if not res["all_zero"]:
        raise SystemExit("dev cohort disjointness FAILED")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("weights")
    s = sub.add_parser("generate")
    s.add_argument("--jobs", type=int, default=12)
    sub.add_parser("render")
    sub.add_parser("disjoint")
    args = ap.parse_args()
    {"weights": weights, "generate": generate, "render": render, "disjoint": disjoint}[args.cmd](args)


if __name__ == "__main__":
    main()
