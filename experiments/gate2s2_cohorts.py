"""Gate 2S-2 (D-066) Stage 0B (CPU): cohort preparation with zero-overlap proofs. Never prints prompts, gold, token
IDs or generated text; every per-item artifact stays in mode-0700 ``private/``.

* ``dg_ruler32k`` (n = 130) / ``dg_ruler128k`` (n = 65): the frozen Gate 2A-2 raw unseen RULER generator outputs
  (``reference/RULER @ c3f5e3b4``, seed 20261215 / 20261215 + 50000, read-only) rendered with DiffusionGemma's
  tokenizer by the repository's DG RULER rule (``scripts/v31_official.ruler_prompt_ids``): user turn = the sample
  input under the chat template with ``enable_thinking=False``; response prefill = the empty thought block
  ``<|channel>thought\\n<channel|>`` + the official answer prefix, verbatim. Official per-task caps, request seed 42
  (the DG RULER protocol), round-robin task order. Fit check ``prompt + cap + 512 <= 131072``.
* ``dg_gw90k`` (n = 26): the untouched ``90k/bfs`` rows of the GraphWalks confirmation reserve (the 12 exposed pilot
  rows excluded), asserted against the sealed inventory's id commitment and 0 overlap with dev15 / pilot12. Only
  ``90k/bfs`` rows are retained from the parsed manifest; no other stratum's token or gold file is opened.
* ``dg_lbv2_strat60``: 20 short / 20 medium / 20 long items of the prepared DG LongBench-v2 503 manifest
  (``enable_thinking=True``, cap 8192, seed law of the historical campaign), sampled with seed 2026121601 excluding
  the 6 calibration items, interleaved s0, m0, l0, s1, ...; the first 30 are the Stage 5A clean-W subset.

Usage: ``gate2s2_cohorts.py prepare``.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s2_common as c  # noqa: E402

OPENER = "<|channel>thought\n<channel|>"
TAG = {"ruler32k_unseen": "u32", "ruler128k_unseen": "u128", "ruler128k_unseen_dg": "d128"}


def hsh(text):
    return hashlib.sha256(text.encode()).hexdigest()


def stats(xs):
    return dict(n=len(xs), min=min(xs), median=statistics.median(xs), max=max(xs)) if xs else dict(n=0)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(c.MODEL), local_files_only=True)


def chat_ids(tok, text, thinking):
    out = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
                                  enable_thinking=thinking)
    if hasattr(out, "input_ids"):
        out = out.input_ids
    if isinstance(out, dict):
        out = out["input_ids"]
    if out and isinstance(out[0], list):
        out = out[0]
    return list(out)


# ------------------------------------------------------------------------------------------------ RULER
GENERATED = c.PRIVATE / "ruler_generated"
DG128 = "ruler128k_unseen_dg"
DG128_MAXLEN = 129024
DG128_BASE_SEED = 20261215 + 50000


def gen_dg128_one(ti, task):
    """Official RULER generator (``reference/RULER @ c3f5e3b4`` ``prepare.py``, synthetic, ``base`` template,
    validation subset) with DiffusionGemma's HF tokenizer, ``--max_seq_length 129024``, seed
    ``20261215 + 50000 + 1000 * ti`` (handoff D-066 fallback for the DG-tokenized 128K split)."""
    import subprocess
    leaf = GENERATED / DG128
    outf = leaf / task / "validation.jsonl"
    seed = DG128_BASE_SEED + 1000 * ti
    if outf.exists() and len([x for x in outf.read_text().splitlines() if x.strip()]) == 5:
        return dict(task=task, seed=seed, cached=True)
    (leaf / task).mkdir(parents=True, exist_ok=True)
    cmd = [c.PIN_PYTHON, str(c.RULER / "scripts/data/prepare.py"), "--save_dir", str(leaf), "--benchmark",
           "synthetic", "--task", task, "--tokenizer_path", str(c.MODEL), "--tokenizer_type", "hf",
           "--max_seq_length", str(DG128_MAXLEN), "--model_template_type", "base", "--num_samples", "5",
           "--random_seed", str(seed), "--subset", "validation"]
    env = dict(os.environ, PATH=str(Path(c.PIN_PYTHON).parent) + os.pathsep + os.environ.get("PATH", ""),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_MODULES_CACHE=str(c.PRIVATE_CACHE / "hf_modules"),
               TOKENIZERS_PARALLELISM="false")
    env.pop("PYTHONPATH", None)
    with (leaf / f"{task}.log").open("w") as log:
        subprocess.run(cmd, cwd=c.RULER / "scripts/data", env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    n = len([x for x in outf.read_text().splitlines() if x.strip()])
    assert n == 5, (task, n)
    return dict(task=task, seed=seed, cached=False)


def generate_dg128(jobs=13):
    from concurrent.futures import ThreadPoolExecutor
    for d in (GENERATED, GENERATED / DG128):
        c.private_dir(d)
    with ThreadPoolExecutor(jobs) as pool:
        return list(pool.map(lambda j: gen_dg128_one(*j), list(enumerate(c.TASKS))))


def load_generated(cohort):
    from experiments import gate2a2_common as g22
    per_task = 5 if cohort == DG128 else g22.COHORT_SPECS[cohort][1]
    root = GENERATED if cohort == DG128 else c.GATE2A2_GENERATED
    out = []
    for ti, task in enumerate(c.TASKS):
        p = root / cohort / task / "validation.jsonl"
        samples = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        assert len(samples) == per_task, (cohort, task, len(samples))
        out += [(ti, task, i, s) for i, s in enumerate(samples)]
    return out


def round_robin(rows):
    by = {}
    for r in rows:
        by.setdefault(r["task"], []).append(r)
    per = max(len(v) for v in by.values())
    return [by[t][i] for i in range(per) for t in c.TASKS if i < len(by[t])]


def render_ruler(tok, panel, cohort=None):
    from experiments import gate2a2_common as g22
    cohort = cohort or c.RULER_COHORT[panel]
    base, cap = g22.task_base_map(), g22.official_caps()
    assert {t: cap[t] for t in c.TASKS} == {t: c.OFFICIAL_CAPS[base[t]] for t in c.TASKS}
    rows, gold = [], {}
    for ti, task, i, s in load_generated(cohort):
        prefix = s.get("answer_prefix", "")
        user = chat_ids(tok, s["input"], False)
        tail = tok.encode(OPENER + prefix, add_special_tokens=False)
        ids = user + tail
        rid = f"{task}/{TAG[cohort]}{i:03d}"
        gseed = DG128_BASE_SEED + 1000 * ti if cohort == DG128 else g22.per_task_seed(cohort, ti)
        rows.append(dict(id=rid, panel=panel, task=task, task_base=base[task], seed=42, rng_seed=42,
                         generator_seed=gseed, budget=cap[task], ids=ids,
                         prompt_sha256=hsh(s["input"]), input_sha256=hsh(json.dumps(ids)), user_tokens=len(user)))
        gold[rid] = dict(task_base=base[task], outputs=s["outputs"])
    rows = round_robin(rows)
    assert Counter(r["task"] for r in rows) == {t: c.PLANNED[panel] // 13 for t in c.TASKS}
    assert len({r["id"] for r in rows}) == len(rows) == c.PLANNED[panel]
    return rows, gold


def prior_ruler_hashes():
    """Prompt-text / rendered-ids SHA-256 sets of every historical RULER dataset on disk: the
    ``gate2a2_ruler_runner.prior_sources`` inventory (every exposed RULER render, every raw generator output under
    ``results/`` and the v19 4K manifests), minus this study's own files, plus the Gate 2A-2 raw generator outputs
    (which that inventory excludes as its own study)."""
    from experiments import gate2a2_ruler_runner as r22
    base = r22.prior_sources

    def sources():
        src = [s for s in base() if c.STUDY not in Path(s[1]).parents]
        for p in sorted(c.GATE2A2_GENERATED.glob("*/*/validation.jsonl")):
            src.append((f"gate2a2_generated:{p.parent.parent.name}/{p.parent.name}", p, "jsonl", "input"))
        return src
    r22.prior_sources = sources
    try:
        return r22.prior_hashes()
    finally:
        r22.prior_sources = base


def ruler_overlap(prior, new_prompt, new_ids, exclude=()):
    """0 SHA-256 overlap of a new cohort (prompt text and DG-rendered ids) against every historical RULER dataset on
    disk except its own declared source (``exclude`` label prefixes)."""
    out, total = {}, 0
    for label, rec in prior.items():
        if any(label.startswith(e) for e in exclude):
            out[label] = dict(excluded_as_source=True)
            continue
        if not rec.get("available"):
            out[label] = dict(available=False)
            continue
        hit = len(new_prompt & rec["prompt"]) + len(new_ids & rec["ids"])
        total += hit
        out[label] = dict(available=True, n=rec["n"], overlap=hit)
    return dict(sources=len(prior), checked=sum(v.get("available", False) for v in out.values()),
                excluded=sorted(k for k, v in out.items() if v.get("excluded_as_source")), total_overlap=total,
                per_source=out)


# ------------------------------------------------------------------------------------------------ GW-90K BFS
def render_gw90k():
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes
    reserve = c.read(c.GW_RESERVE)
    assert c.sha(c.GW_RESERVE) == c.read(c.SEALED_INVENTORY)["graphwalks"]["source_manifest_sha256"]
    rows = [r for r in reserve if r["bin"] == "90k" and r["problem_type"] == "bfs"]
    del reserve                                                   # only 90k/bfs rows are retained
    pilot = set(c.read(c.GW_PILOT / "protocol.json")["ids"])
    dev15 = set(c.read(c.GW_DEV15)["ids"])
    assert len(rows) == 38 and len(pilot) == 12 and pilot <= {r["id"] for r in rows}
    untouched = [r for r in rows if r["id"] not in pilot]
    ids = sorted(r["id"] for r in untouched)
    commitment = c.id_commitment(ids)
    assert len(untouched) == 26 and commitment == c.GW90K_COMMITMENT, commitment
    assert not (set(ids) & dev15) and not (set(ids) & pilot)
    inv = c.read(c.SEALED_INVENTORY)["graphwalks"]["strata"]["90k/bfs"]
    assert c.id_commitment(r["input_sha256"] for r in untouched) == inv["untouched_input_sha256_commitment"]
    out = []
    for r in sorted(untouched, key=lambda x: int(x["id"].split("-")[1])):
        p = c.GW_RESERVE_PREP / "private" / f"{r['id']}.json"
        if not p.exists():                                      # the pilot's preparation (same rows / digests)
            p = c.GW_ROOT / "preparation/attempt002/rendered/private" / f"{r['id']}.json"
        tokens = json.loads(p.read_text())
        assert digest(json_bytes(tokens)) == r["input_sha256"], r["id"]
        assert len(tokens) == r["prompt_tokens"] and len(tokens) + c.GW_CAP + c.RESERVE <= c.CONTEXT
        out.append(dict(id=r["id"], panel="dg_gw90k", bin=r["bin"], problem_type=r["problem_type"], seed=42,
                        budget=c.GW_CAP, token_file=str(p.relative_to(c.REPO)), input_sha256=r["input_sha256"],
                        prompt_sha256=r["prompt_sha256"], graph_sha256=r["graph_sha256"],
                        prompt_tokens=r["prompt_tokens"]))
    gold, golds = {}, {}
    for r in out:                                  # gold of the token file's own preparation (no other stratum used)
        gp = (c.REPO / r["token_file"]).parent / "gold.json"
        if gp not in golds:
            golds[gp] = c.read(gp)
        gold[r["id"]] = golds[gp][r["id"]]
    prep_dirs = dict(Counter(str((c.REPO / r["token_file"]).parent.parent.relative_to(c.REPO)) for r in out))
    del golds
    dev_rows = {x["id"]: x for x in c.read(Path(c.read(c.GW_DEV15)["prepared"]) / "private/evaluation.json")}
    ov = {f: len({r[f] for r in out} & {dev_rows[i][f] for i in dev15}) for f in ("input_sha256", "prompt_sha256",
                                                                                   "graph_sha256")}
    pub = dict(n=len(out), id_commitment=commitment, expected_commitment=c.GW90K_COMMITMENT,
               input_sha256_commitment=c.id_commitment(r["input_sha256"] for r in out),
               overlap_with_dev15=dict(id=0, **ov), overlap_with_pilot12=0,
               prompt_tokens=stats([r["prompt_tokens"] for r in out]), thinking=True, max_tokens=c.GW_CAP,
               seed_law="GraphWalks request_seed: int(sha256('42|GraphWalks|' + id)[:4], big) % 2**31",
               source_manifest=str(c.GW_RESERVE.relative_to(c.REPO)), token_preparation_dirs=prep_dirs,
               rule="untouched 90k/bfs reserve rows = the 38 90k/bfs rows minus the 12 exposed pilot IDs; only "
                    "90k/bfs rows are retained after parsing; 45k/parents and 90k/parents rows are never used and "
                    "their token / gold files are never opened")
    assert not any(ov.values())
    return out, gold, pub


# ------------------------------------------------------------------------------------------------ LongBench-v2
def render_lbv2():
    man = c.read(c.LBV2_INPUTS / "manifest.json")
    rec = c.read(c.LBV2_INPUTS / "receipt.json")
    calib = set(c.read(c.LBV2_INPUTS / "development_ids.json")["calibration"])
    assert len(calib) == 6
    rng = random.Random(c.LBV2_SEED_ORDER)
    picks = {}
    for length in ("short", "medium", "long"):
        pool = sorted((r for r in man if r["length"] == length and r["id"] not in calib), key=lambda r: r["id"])
        picks[length] = rng.sample(pool, 20)
    order = [picks[L][i] for i in range(20) for L in ("short", "medium", "long")]
    rows = []
    for k, r in enumerate(order):
        p = c.LBV2_INPUTS / r["input_file"]
        data = json.loads(p.read_text())
        ids = data["prompt_token_ids"]
        assert hsh(json.dumps(ids)) == r["input_sha256"] and data["id"] == r["id"]
        assert len(ids) == r["prompt_tokens"] and len(ids) + c.LBV2_CAP + c.RESERVE <= c.CONTEXT
        seed = int.from_bytes(hashlib.sha256(f"dg_fresh|longbench_v2|{r['id']}|42".encode()).digest()[:4],
                              "big") % (2 ** 31)
        rows.append(dict(id=r["id"], panel="dg_lbv2_strat60", length=r["length"], difficulty=r["difficulty"],
                         truncated=r["truncated"], seed=42, rng_seed=seed, budget=c.LBV2_CAP,
                         token_file=str(p.relative_to(c.REPO)), input_sha256=r["input_sha256"],
                         prompt_tokens=r["prompt_tokens"], clean_subset=k < 30))
    gold_all = c.read(c.LBV2_INPUTS / "private/gold.json")
    gold = {r["id"]: gold_all[r["id"]] for r in rows}
    del gold_all
    pub = dict(n=len(rows), strata=dict(Counter(r["length"] for r in rows)),
               clean_subset=dict(n=30, strata=dict(Counter(r["length"] for r in rows[:30]))),
               excluded_calibration_ids=len(calib), selection_seed=c.LBV2_SEED_ORDER,
               order="interleaved s0, m0, l0, s1, m1, l1, ...; the first 30 are the Stage 5A clean-W subset",
               prompt_tokens={L: stats([r["prompt_tokens"] for r in rows if r["length"] == L])
                              for L in ("short", "medium", "long")},
               truncated=sum(r["truncated"] for r in rows), thinking=True, cap=c.LBV2_CAP,
               source_receipt=dict(manifest_sha256=rec["manifest_sha256"], tokenizer_sha256=rec["tokenizer_sha256"],
                                   official_pin=rec["official_pin"], prompt_ceiling=rec["prompt_ceiling"]),
               seed_law="historical DG LongBench-v2 503 law: int(sha256('dg_fresh|longbench_v2|' + id + '|42')[:4], "
                        "big) % 2**31", label="previously_examined_stratified_60")
    return rows, gold, pub


# ------------------------------------------------------------------------------------------------ main
def save_private(name, value):
    path = c.RENDERED / name
    data = json.dumps(value).encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def cmd_prepare(args):
    os.umask(0o077)
    c.assert_read_only()
    for d in (c.PRIVATE, c.RENDERED, c.PRIVATE_CACHE):
        c.private_dir(d)
    tok = tokenizer()
    pub = dict(gate="2S-2", stage="0B_cohorts", utc=c.utc(), **c.git_identity(),
               tokenizer_sha256=c.sha(c.MODEL / "tokenizer.json"), cohorts={},
               sealed_untouched=["RULER 4K seed 20261215", "GW-45K parents (n=31)", "GW-90K parents (n=38)",
                                 "aime26"])
    from experiments import gate2a2_common as g22
    pub["ruler_source"] = dict(gate2a2_generation=str((g22.S0 / "ruler_generation.json").relative_to(c.REPO)),
                               gate2a2_disjointness=str((g22.S0 / "disjointness_receipt.json").relative_to(c.REPO)),
                               ruler_pin=c.RULER_PIN, scorer_sha256=c.sha(c.RULER_METRICS),
                               rendering="scripts/v31_official.ruler_prompt_ids rule: chat template user turn "
                                         "(enable_thinking=False) + tokenizer.encode('<|channel>thought\\n<channel|>'"
                                         " + answer_prefix)")
    all_prompt, all_ids = set(), set()
    pub["dg128_generation"] = dict(
        reason="the frozen Gate 2A-2 128K items exceed 131072 - cap - 512 under DiffusionGemma's tokenizer "
               "(handoff D-066 fallback)", jobs=generate_dg128(), max_seq_length=DG128_MAXLEN,
        seed_rule="per-task generator seed = 20261215 + 50000 + 1000 * task_index", tokenizer=str(c.MODEL.name),
        template="base", subset="validation", per_task=5)
    prior = prior_ruler_hashes()
    pub["ruler_zero_overlap"] = {}
    for panel, cohort in (("dg_ruler32k", "ruler32k_unseen"), ("dg_ruler128k", DG128)):
        rows, gold = render_ruler(tok, panel, cohort)
        lens = [len(r["ids"]) for r in rows]
        totals = [len(r["ids"]) + r["budget"] + c.RESERVE for r in rows]
        fits = max(totals) <= c.CONTEXT
        assert fits, f"{panel}: prompt + cap + 512 exceeds {c.CONTEXT} (DG-tokenized fallback required)"
        prompts, ids = {r["prompt_sha256"] for r in rows}, {r["input_sha256"] for r in rows}
        assert len(prompts) == len(rows) and not (prompts & all_prompt)
        all_prompt |= prompts
        all_ids |= ids
        excl = ("gate2a2_generated:ruler32k_unseen",) if cohort == "ruler32k_unseen" else ()
        pub["ruler_zero_overlap"][panel] = ruler_overlap(prior, prompts, ids, exclude=excl)
        assert pub["ruler_zero_overlap"][panel]["total_overlap"] == 0, panel
        fsha = save_private(f"{panel}.json", rows)
        gsha = save_private(f"{panel}.gold.json", gold)
        pub["cohorts"][panel] = dict(
            n=len(rows), per_task=c.PLANNED[panel] // 13, tasks=13, label="unseen", thinking=False, source=cohort,
            prompt_tokens=stats(lens), prompt_plus_cap_plus_512_max=max(totals), max_model_len=c.CONTEXT,
            fits_131072=fits, within_32768=max(totals) <= 32768 if panel == "dg_ruler32k" else None,
            per_task_caps={t: rows[[r["task"] for r in rows].index(t)]["budget"] for t in c.TASKS},
            request_seed=42, order_item_keys=[c.item_key(panel, r["id"]) for r in rows],
            order_tasks=[r["task"] for r in rows], file_sha256=fsha, gold_sha256=gsha,
            prompt_sha256_commitment=c.id_commitment(prompts), input_sha256_commitment=c.id_commitment(ids))
        print(panel, len(rows), min(lens), max(lens), max(totals), flush=True)
    rows, gold, gpub = render_gw90k()
    gpub.update(file_sha256=save_private("dg_gw90k.json", rows), gold_sha256=save_private("dg_gw90k.gold.json", gold),
                order_item_keys=[c.item_key("dg_gw90k", r["id"]) for r in rows], label="unseen")
    pub["cohorts"]["dg_gw90k"] = gpub
    rows, gold, lpub = render_lbv2()
    lpub.update(file_sha256=save_private("dg_lbv2_strat60.json", rows),
                gold_sha256=save_private("dg_lbv2_strat60.gold.json", gold),
                order_item_keys=[c.item_key("dg_lbv2_strat60", r["id"]) for r in rows],
                order_strata=[r["length"] for r in rows])
    pub["cohorts"]["dg_lbv2_strat60"] = lpub
    c.write_public(c.COHORTS / "cohort_manifest.json", pub)
    print("cohorts", {k: v["n"] for k, v in pub["cohorts"].items()}, "ruler overlap",
          {k: v["total_overlap"] for k, v in pub["ruler_zero_overlap"].items()}, flush=True)


def load(panel, *, gold=False):
    """Private rows of a panel (digest asserted against the public manifest); gold only after the protocol freeze."""
    man = c.read(c.COHORTS / "cohort_manifest.json")["cohorts"][panel]
    path = c.RENDERED / f"{panel}.json"
    assert c.sha(path) == man["file_sha256"], f"{panel} render drifted from its manifest"
    rows = c.read(path)
    assert [c.item_key(panel, r["id"]) for r in rows] == man["order_item_keys"]
    for i, r in enumerate(rows):
        r["_idx"] = i
        r["item_key"] = c.item_key(panel, r["id"])
    if gold:
        assert c.read(c.PROTOCOL).get("status") == "frozen", "gold before the Gate 2S-2 protocol freeze"
        gpath = c.RENDERED / f"{panel}.gold.json"
        assert c.sha(gpath) == man["gold_sha256"]
        g = c.read(gpath)
        for r in rows:
            r["gold"] = g[r["id"]]
    return rows


def tokens_of(row):
    """Prompt token ids of a row (RULER rows carry them; GW / LongBench-v2 rows point at the frozen token file)."""
    if "ids" in row:
        return list(row["ids"])
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes
    data = json.loads((c.REPO / row["token_file"]).read_text())
    if isinstance(data, dict):
        ids = data["prompt_token_ids"]
        assert hsh(json.dumps(ids)) == row["input_sha256"]
        return list(ids)
    assert digest(json_bytes(data)) == row["input_sha256"]
    return list(data)


# ================================================================================================ protocol freeze
def job_plan():
    """The frozen Gate 2S-2 process / job plan (``gate2s2_dg_runner run`` job specs, in execution order)."""
    g = c.GUARDS
    pw21 = [a for a in c.ARMS22 if a != c.DENSE_FULL]
    gw_audit = [a for a in c.GW_AUDIT if a != c.DENSE_FULL]
    gw_clean = [a for a in c.GW_CLEAN if a != c.DENSE_FULL]
    return [
        dict(process="P1_full", mode="FULL", jobs=[
            f"dg_ruler32k:audit={c.DENSE_FULL}",
            f"dg_ruler128k:audit={c.DENSE_FULL}",
            f"dg_gw90k:audit={c.DENSE_FULL};clean={c.DENSE_FULL}"]),
        dict(process="P2_piecewise", mode="PIECEWISE", jobs=[
            f"dg_ruler32k:audit={','.join(pw21)}|guard={g['stage1']}",
            f"dg_ruler128k:audit={','.join(pw21)}|guard={g['stage2']}",
            f"dg_gw90k:audit={','.join(gw_audit)};clean={','.join(gw_clean)}|guard={g['stage3']}"]),
        dict(process="P3_stage4_e2e", mode="no vLLM model (synthetic paged cache + real recorded maps)",
             jobs=["gate2s2_dg_e2e bench --lengths 32768 90000 131072 (real maps of Stage 1 / Stage 3A / Stage 2)"]),
        dict(process="P4_stage5_conditional", mode="FULL then PIECEWISE",
             condition=f"only if Stage 4 has finished before {g['stage5_start_before']} lease hours",
             jobs=[f"dg_lbv2_strat60:audit={c.DENSE_FULL}", f"dg_lbv2_strat60:clean={c.DENSE_FULL}|subset=clean30",
                   f"dg_lbv2_strat60:audit={','.join(a for a in c.LB_AUDIT if a != c.DENSE_FULL)}",
                   f"dg_lbv2_strat60:clean={','.join(a for a in c.LB_CLEAN if a != c.DENSE_FULL)}|subset=clean30",
                   f"dg_lbv2_strat60:audit={','.join(c.LB_SOTA9)}|guard={g['stage5b']}"]),
    ]


def cmd_freeze(args):
    os.umask(0o077)
    assert not c.PROTOCOL.exists(), "protocol already frozen (never edit a frozen protocol)"
    ro = c.assert_read_only()
    man = c.read(c.COHORTS / "cohort_manifest.json")
    smoke = c.read(c.S0 / "smoke" / "smoke001.json")
    assert smoke["all_ok"] and smoke["checks"]["resident_arms_nonfinite"] == 0
    assert smoke["checks"]["sota_emulation_allocation_retries"] == 0 and smoke["checks"]["allocation_retries"] == 0
    assert all(x["dense_layer_calls"] == x["expected"] for x in smoke["checks"]["mage_d5"])
    b = c.blasst_constants()
    lease = c.read(c.LEASE / "lease.json")
    doc = dict(
        gate="2S-2", decision="D-066", status="frozen", frozen_utc=c.utc(), **c.git_identity(),
        lease=dict(root=str(c.LEASE.relative_to(c.REPO)), started_utc=lease["started_utc"],
                   gpu_uuid=lease["gpu_uuid"], enforcement=lease["enforcement"],
                   original_compute_mode=lease["original_compute_mode"], frozen_at_lease_hours=round(c.lease_hours(), 4)),
        read_only_guard=dict(unchanged=ro["unchanged"], paths=sorted(ro["paths"])),
        runtime=dict(interpreter="pinned ljy_dlm python + the v31 vLLM 0.30.0 / FA4 package overlay (PYTHONPATH)",
                     FA4_LOCAL_FIX="1", FIX_51994="1", binding="gate0_diffusiongemma_runner.bind_runtime before vLLM import",
                     vllm_build=dict(max_model_len=131072, max_num_seqs=1, max_num_batched_tokens=2048,
                                     kv_cache_memory_bytes=6 * 1024 ** 3, enable_prefix_caching=False,
                                     cudagraph_capture_sizes=[256], canvas_length=256, max_denoising_steps=48, seed=42,
                                     cudagraph_mode={"dense_full_fix51994": "FULL", "every other arm": "PIECEWISE"}),
                     mps="private persistent MPS owner + EXCLUSIVE_PROCESS (scripts/gpu_reservation.py); every arm runs "
                         "under the same reservation", clean_clock_mhz=c.LOCK_MHZ,
                     native_sampler="unchanged (temperature 1.0, native proposal / acceptance / stopping, "
                                    "skip_special_tokens=False)"),
        model=dict(name="DiffusionGemma-26B-A4B-it", global_layers=list(c.GLOBAL), heads=16, kv_heads=2, head_dim=512,
                   scale=1.0, local_layers="native dense (sliding window)", prefill_commit="native dense",
                   sparse_scope="GLOBAL denoise calls only"),
        cohorts=dict(manifest="cohorts/cohort_manifest.json", manifest_sha256=c.sha(c.COHORTS / "cohort_manifest.json"),
                     **{p: dict(n=man["cohorts"][p]["n"], label=man["cohorts"][p]["label"],
                                file_sha256=man["cohorts"][p]["file_sha256"],
                                gold_sha256=man["cohorts"][p]["gold_sha256"],
                                thinking=man["cohorts"][p]["thinking"]) for p in c.PANELS}),
        request_seeds={"dg_ruler32k": "42 (historical DG RULER protocol)", "dg_ruler128k": "42",
                       "dg_gw90k": "GraphWalks law int(sha256('42|GraphWalks|<id>')[:4]) % 2**31",
                       "dg_lbv2_strat60": "historical 503 law int(sha256('dg_fresh|longbench_v2|<id>|42')[:4]) % 2**31"},
        output_caps={"ruler": "official per-task max_new_tokens (niah 128, vt 30, cwe 120, fwe 50, qa 32)",
                     "dg_gw90k": c.GW_CAP, "dg_lbv2_strat60": c.LBV2_CAP},
        arms=dict(matrix22=list(c.ARMS22), specs={a: c.Arm(a).describe() for a in c.ARMS22},
                  gw_audit=list(c.GW_AUDIT), gw_clean=list(c.GW_CLEAN), lbv2_audit=list(c.LB_AUDIT),
                  lbv2_clean=list(c.LB_CLEAN), lbv2_sota9=list(c.LB_SOTA9),
                  gw_fixed={a: dict(spec=c.Arm(a).describe()) for a in c.FIXED_BUDGET},
                  record_map_arms={k: list(v) for k, v in c.RECORD_MAP_ARMS.items()},
                  real_map_items=c.REAL_MAP_ITEMS,
                  blasst=dict(alpha=b["alpha"], beta=b["beta"], c70=b["c70"], c95=b["c95"],
                              lambda_rule="min(1, c / L) with L = prompt + generated length",
                              source="frozen Gate 1.15 DG BLASST Alg. 2 fit"),
                  refused=["@match", "max_sparse_1tile", "any sealed reserve"]),
        execution=dict(plan=job_plan(), guards=dict(c.GUARDS), worker_cutoff_hours=c.WORKER_CUTOFF_HOURS,
                       hard_release_hours=c.HARD_CAP_HOURS, order="item-major within every job; clean arms in a "
                       "seeded counterbalanced order per item after the item's audit arms; clean passes warm up on "
                       f"exposed gw-639 ({c.WARM_TOKENS} tokens, discarded) under the locked clock; a clean request "
                       "that captures / compiles / retries is discarded and replayed (<= 3 attempts, all counted)"),
        budget_basis=dict(
            smoke="stage0/smoke/smoke001.json (exposed gw-639 + synthetic 129,001-token prompt)",
            measured={"prefill_129k_s": 7.7, "dense_step_129k_ms": 45, "sota_exact_step_129k_ms": 196,
                      "build_piecewise_s": 165},
            estimate_hours={"stage1_22x130": 1.8, "stage2_22x65": 4.9, "stage3_ab": 3.0, "stage4": 0.35,
                            "stage5": 8.0},
            finding="the handoff's per-stage estimates (S1 0.85 h, S2 1.25 h) are infeasible on this host: one 128K "
                    "request costs >= 7.7 s of native prefill (no prefix caching) before denoising, so Stage 2 alone "
                    "needs ~4.9 h; S1-S5 need ~19 GPU-h against the 10.5 h hard release",
            rule="strict priority order S1 > S2 > S3 > S4 > S5 with pre-registered monotone item-boundary guards "
                 "that reserve the Stage 3 (#1 efficiency criterion C4, direct live GW-90K) and Stage 4 budgets: "
                 "Stage 2 stops before the item starting at >= 6.5 h; Stage 3 stops before the item starting at "
                 ">= 8.9 h; Stage 5 runs only if Stage 4 finishes before 8.4 h. Each guard leaves an exact "
                 "item-balanced paired prefix in which every arm has every item; C2 then fails mechanically and is "
                 "reported as such"),
        scoring={"ruler": "pinned official RULER scorer: completion cut at the first end token (<turn|>, "
                          "<|endoftext|>, <eos>), ruler_postprocess, string_match_all / string_match_part per task, "
                          "equal-task average x 100",
                 "dg_gw90k": "decode immutable output ids (skip_special_tokens=False), official final-response "
                             "extractor + GraphWalks set-F1 grader (rescore.py, card sha pinned)",
                 "dg_lbv2_strat60": "official final-channel extractor + LongBench 'The correct answer is (X)' "
                                    "matcher; accuracy x 100",
                 "reference_answers": "opened only after this freeze, from mode-0600 private cohort files"},
        statistics=dict(paired="item-paired bootstrap (10,000 draws, seed 20261215) of mean score differences, "
                               "95% percentile CI; McNemar for binary RULER / LBv2 items",
                        noninferiority="geo@90 / geo@95 vs allkept_fa4 on RULER 32K and 128K, margin -2.0 pp, "
                                       "Holm adjustment over the 4 (arm, panel) tests (one-sided alpha 0.025 each "
                                       "before adjustment)",
                        did="consumer-matched DiD (SOTA - sota:allkept_exact) - (geo - allkept_fa4), item-paired "
                            "bootstrap",
                        timing="paired clean W and S ratios with item-bootstrap 95% CI (log-ratio of sums)",
                        correlation="Spearman rho and Pearson r of EffKV/canvas vs 5-GLOBAL ms/canvas (and estimated "
                                    "full-model ms/canvas) over the timed arms of each RULER panel",
                        pareto="undominated on (accuracy up, ms/canvas down) and (accuracy up, EffKV/canvas down)"),
        effkv=dict(controls=1.0, geo="kept/elig + 0.25 refresh_opt/elig", em="kept/elig + 0.50 refresh_opt/elig",
                   sota="0.5 read_k_rows/elig_rows + 0.5 read_v_rows/elig_rows over the 5 GLOBAL layers (dense calls "
                        "and dense_layers=(5,) counted at 1.000)", per_canvas="(N/C) x EffKV/call",
                   local_skip=0.0, overall_denominator="GLOBAL eligible tiles reported next to the GLOBAL+LOCAL "
                                                       "mapped denominator"),
        stage4=dict(clock_mhz=c.LOCK_MHZ, rounds=15, repeats=10,
                    geometries={"32K": "real Stage 1 first-refresh maps (geo@90, geo@95, em:2), Stage 1 N/C, f, "
                                       "SOTA schedules",
                                "90K": "real Stage 3A maps (primal_b64, primal_b128, em2b_b128); geo@95 / geo@90 / "
                                       "em:2 are timed on the primal_b64 / primal_b128 / em2b_b128 maps (the GW-90K "
                                       "arms at the nearest fixed budget) with Stage 3 N/C, f; SOTA schedules from "
                                       "Stage 2 at the 90K geometry with the GW-90K allkept_fa4 N/C",
                                "128K": "real Stage 2 maps, Stage 2 N/C, f, SOTA schedules"},
                    inhouse="real ragged ResidentPagedFA4 held + full refresh (dg_fp8_fast_lse_discovery + "
                            "bos_phantom_inplace + select_principled_fast + resident repack + held) + FP8 commit / (N/C); "
                            "em: held + exact GQA BF16 discovery + select_fused + repack + held",
                    sota="generous lower bound: f_call_dense x dense FA4 (best split) + (1 - f_call_dense) x "
                         "min(sparse, dense); sparse = balanced KV64 ResidentPagedFA4 with ceil(p_sparse_v_opt x m0) "
                         "optional tiles per unit + mandatory; dense_layers=(5,) = 1 dense + 4 sparse layers per "
                         "call; BLASST = BF16 QK^T scan of every tile + sparse, lower bound proxy - (k/m0) scan, "
                         "floored at sparse; 0 selection overhead",
                    full_model="(S/N of dense_full_fix51994 clean GW-90K - 5-GLOBAL dense ms/step at 90K) + arm "
                               "5-GLOBAL ms/step (LOCAL / MoE cost is length-independent at a 256-token canvas)"),
        go_no_go=dict(source="Global_Supervisor/GATE2S_2_DIFFUSIONGEMMA_HANDOFF.md section 5 (C1-C5), applied "
                             "mechanically", C2_expectation="FAIL (budget infeasibility; guards)"),
        deviations=[
            "DG RULER 128K: Gemma tokenization of the Gate 2A-2 128K prompts exceeds 131072 - cap - 512, so the handoff "
            "fallback split ruler128k_unseen_dg was generated (RULER prepare.py, DG tokenizer, max_seq_length 129024, "
            "random_seed 20261215 + 50000 + 1000 ti); 0 SHA-256 overlap with every historical RULER dataset on disk. "
            "It shares the Gate 2A-2 128K seeds, so needle values may coincide with LLaDA/SDAR-exposed items; the "
            "prompts differ and DiffusionGemma never saw either",
            "DG RULER 32K: Gemma prompts are 27,899-32,972 tokens (RULER nominal 32K under the LLaDA tokenizer); "
            "served at max_model_len 131072",
            "budget infeasibility: pre-registered Stage 2 / Stage 3 guards and conditional Stage 5 (budget_basis)",
            "the dense_full_fix51994 work of Stages 1-3 runs first in one FULL process (Stage 3B clean under the "
            "same 1755 MHz lock as the PIECEWISE clean pass)",
            "LongBench-v2 5A lists 5 named audit arms (C2 says 6 x 60); dense_piecewise parity is checked on the "
            "clean 30-item subset",
            f"clean warm-up on exposed gw-639 is capped at {c.WARM_TOKENS} tokens (each clean item follows its own "
            "audit request, which compiles every shape first)"],
        privacy="no prompts / gold / token ids / completions / private paths outside mode-0700 private/",
    )
    c.write_public(c.PROTOCOL, doc)
    print("frozen", c.PROTOCOL, c.sha(c.PROTOCOL))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    sub.add_parser("freeze")
    sub.add_parser("plan")
    args = ap.parse_args(argv)
    if args.cmd == "plan":
        print(json.dumps(job_plan(), indent=1))
        return
    {"prepare": cmd_prepare, "freeze": cmd_freeze}[args.cmd](args)


if __name__ == "__main__":
    main()
