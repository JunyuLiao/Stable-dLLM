"""Gate 2A-2 (D-062) unseen RULER 32K / 128K runner (SDAR-8B-Chat-b32, LLaDA2.2-mini) and Stage 0D LLaDA
LongBench-v2 7-item completion, on the frozen Gate 3 production serving stack.

Item-major shared prefill: every prompt is prefilled ONCE (the read-only committed prefix ``[0, floor(P / 32) * 32)``)
and every arm then decodes it back-to-back from that prefix in the same process (Gate 2A-1 harness classes, imported
read-only and re-pointed at this study by ``bind_runner``; ``gputest`` proves shared == fresh prefill).

* In-house arms (``native_dense``, ``allkept_fa4``, ``em:1``, ``em:2``, ``geo:2:disc=fast@90`` / ``@95``): the
  Gate 2A-1 routes; ``geo`` = ``Policy113`` with the frozen Gate 3 kernels (``gate3_kernels.fast_lse`` +
  ``select_principled_fast``); SDAR always under the Gate 1.16 RMSNorm ``num_warps`` pin (receipt per process).
* SOTA arms (Fair SOTA Protocol, D-062): ``gate1_15_sota.SotaRoute`` (exact FP32 consumer, algorithms untouched).
  Budgets are passed through constructors / the budget rule only: ``@nom95`` / ``@nom90`` (``build(skip=knob)`` +
  ``prefix_budget(T, 1, knob)``), ``blasst@cal95`` / ``@cal90`` (frozen exposed-dev Algorithm-2 ``c``),
  ``mage@paper_k512`` (``Mage(k_tokens=512)``), ``risa@paper_def`` (``Risa(cap_pages=512, cold_pages=128)``).
  No ``@match`` / ``max_sparse_1tile`` arm exists in this gate.
* Exact effective-KV counters: in-house routes count ``optional_tiles`` / ``refresh_opt_tiles`` (every optional prefix
  tile of every refresh layer call); SOTA routes report native ``read_k_rows`` / ``read_v_rows`` / ``eligible_rows``.

Subcommands: ``generate`` / ``render`` / ``disjoint`` (Stage 0B, CPU) | ``gputest`` (Stage 0C, exposed dev) |
``lbv2`` (Stage 0D) | ``run`` (Stages 1-3) | ``timing`` (Stage 4 live B = 1) | ``e2e`` (Stage 4 Gate 3 suite).
Per-item resumable shards: ``<out>/private/shards/<arm>/item_<idx>.json``; sanitized ``<out>/<arm>/records.jsonl``.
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
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2a2_common as c  # noqa: E402

RECORD_ARMS = ("geo:2:disc=fast@90", "geo:2:disc=fast@95", "em:2")
RECORD_LAYERS = {"sdar": 36, "llada": 20}
TAG = {"ruler32k_unseen": "u32", "ruler128k_unseen": "u128"}
STATE = {}


def hsh(text):
    return hashlib.sha256(text.encode()).hexdigest()


def commit(items):
    return hashlib.sha256("\n".join(sorted(items)).encode()).hexdigest()


# ================================================================================================ Stage 0B (CPU)
def ruler_identity():
    rev = subprocess.check_output(["git", "-C", str(c.RULER), "rev-parse", "HEAD"], text=True).strip()
    if rev != c.RULER_PIN:
        raise SystemExit(f"RULER checkout {rev} != pin {c.RULER_PIN}")
    files = ("scripts/data/prepare.py", "scripts/data/synthetic/constants.py", "scripts/synthetic.yaml",
             "scripts/data/synthetic/niah.py", "scripts/data/synthetic/variable_tracking.py",
             "scripts/data/synthetic/common_words_extraction.py", "scripts/data/synthetic/freq_words_extraction.py",
             "scripts/data/synthetic/qa.py", "scripts/eval/synthetic/constants.py")
    dirty = subprocess.check_output(["git", "-C", str(c.RULER), "status", "--porcelain"], text=True).splitlines()
    return dict(revision=rev, files_sha256={f: c.sha(c.RULER / f) for f in files}, working_tree_status=dirty,
                scorer_sha256=c.sha(c.RULER_METRICS),
                note="english_words.json differs from the pin and the essay / QA json are downloaded data; all "
                     "pre-existed this gate (Gate 1.18 recorded the same state); the scorer constants equal the pin")


def gen_one(cohort, ti, task):
    context, per_task, _, maxlen, _ = c.COHORT_SPECS[cohort]
    assert context in (32768, 131072), "Gate 2A-2 generates only the unblinded 32K / 128K reserves"
    leaf = c.GENERATED / cohort
    outf = leaf / task / "validation.jsonl"
    seed = c.per_task_seed(cohort, ti)
    if outf.exists() and len([x for x in outf.read_text().splitlines() if x.strip()]) == per_task:
        return dict(cohort=cohort, task=task, seed=seed, max_seq_length=maxlen, cached=True)
    (leaf / task).mkdir(parents=True, exist_ok=True)
    cmd = [c.PIN_PYTHON, str(c.RULER / "scripts/data/prepare.py"), "--save_dir", str(leaf), "--benchmark",
           "synthetic", "--task", task, "--tokenizer_path", str(c.LLADA_DIR), "--tokenizer_type", "hf",
           "--max_seq_length", str(maxlen), "--model_template_type", "base", "--num_samples", str(per_task),
           "--random_seed", str(seed), "--subset", "validation"]
    env = dict(os.environ, PATH=str(Path(c.PIN_PYTHON).parent) + os.pathsep + os.environ.get("PATH", ""),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_MODULES_CACHE=str(c.PRIVATE_CACHE / "hf_modules"),
               TOKENIZERS_PARALLELISM="false")
    env.pop("PYTHONPATH", None)
    with (leaf / f"{task}.log").open("w") as log:
        subprocess.run(cmd, cwd=c.RULER / "scripts/data", env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    n = len([x for x in outf.read_text().splitlines() if x.strip()])
    assert n == per_task, (cohort, task, n)
    return dict(cohort=cohort, task=task, seed=seed, max_seq_length=maxlen, cached=False)


def cmd_generate(args):
    """Official RULER generator (``reference/RULER`` @ ``c3f5e3b4``, ``prepare.py``, synthetic, ``base`` template, LLaDA2.2
    HF tokenizer, validation subset) for the two unblinded Gate 2A-2 cohorts only; mode-0700 ``private/``."""
    os.umask(0o077)
    c.assert_frozen_sha()
    ident = ruler_identity()
    for d in (c.PRIVATE, c.PRIVATE_CACHE, c.GENERATED):
        c.private_dir(d)
    jobs = []
    for cohort in c.COHORT_SPECS:
        c.sealed_guard(cohort)
        c.private_dir(c.GENERATED / cohort)
        jobs += [(cohort, ti, task) for ti, task in enumerate(c.TASKS)]
    jobs.sort(key=lambda j: -c.COHORT_SPECS[j[0]][0])                    # longest contexts first
    with ThreadPoolExecutor(args.jobs) as pool:
        done = list(pool.map(lambda j: gen_one(*j), jobs))
    c.write_public(c.S0 / "ruler_generation.json", dict(
        gate="2A-2", stage="0B_ruler_generation", utc=c.utc(), **c.git_identity(), ruler=ident,
        tokenizer=str(c.LLADA_DIR.relative_to(REPO)), tokenizer_sha256=c.sha(c.LLADA_DIR / "tokenizer.json"),
        jobs=done, cohorts={k: dict(context_tokens=v[0], per_task=v[1], base_seed=v[2], max_seq_length=v[3], models=v[4])
                            for k, v in c.COHORT_SPECS.items()},
        seed_rule="per-task generator seed = base + 1000 * task_index (32K base 20261215; 128K base 20261215 + 50000)",
        sealed_not_generated=["RULER 4K seed 20261215 (Gate 2B)", "DG GW-45K parents n=31", "DG GW-90K BFS n=26"]),
        exist_ok=True)
    print(json.dumps(Counter(d["cohort"] for d in done)), flush=True)


def load_generated(cohort):
    per_task = c.COHORT_SPECS[cohort][1]
    out = []
    for ti, task in enumerate(c.TASKS):
        samples = [json.loads(x) for x in (c.GENERATED / cohort / task / "validation.jsonl").read_text().splitlines()
                   if x.strip()]
        assert len(samples) == per_task
        for i, s in enumerate(samples):
            out.append((ti, task, i, s))
    return out


def cohort_order(rows):
    """Pre-registered label-free execution order: round-robin over the 13 tasks by within-task index (item 0 of every
    task, then item 1, ...), so the first 16 items (keep maps / clean timing) cover every task and a cutoff leaves a
    task-balanced prefix."""
    by = {}
    for r in rows:
        by.setdefault(r["task"], []).append(r)
    per = max(len(v) for v in by.values())
    return [by[t][i] for i in range(per) for t in c.TASKS if i < len(by[t])]


def cmd_render(args):
    """Label-free private renders ``private/cohorts/<cohort>.<model>.json`` (official chat template + RULER answer
    prefix, per-task official caps, inference seed 42, round-robin order; no reference outputs) and the separate
    private gold file ``private/cohorts/<cohort>.gold.json`` (attached only after the protocol freeze)."""
    os.umask(0o077)
    c.assert_frozen_sha()
    from transformers import AutoTokenizer
    os.environ.setdefault("HF_MODULES_CACHE", str(c.PRIVATE_CACHE / "hf_modules"))
    from experiments import gate1_14_sdar_runtime as rt
    rt.install_compat()
    toks = dict(llada=AutoTokenizer.from_pretrained(str(c.LLADA_DIR), trust_remote_code=True),
                sdar=AutoTokenizer.from_pretrained(str(c.SDAR_DIR), trust_remote_code=True))
    base, cap = c.task_base_map(), c.official_caps()
    assert {t: cap[t] for t in c.TASKS} == {t: c.OFFICIAL_CAPS[base[t]] for t in c.TASKS}
    c.private_dir(c.RENDERED)
    pub = dict(gate="2A-2", stage="0B_render", utc=c.utc(), **c.git_identity(), per_task_caps=cap,
               inference_seed=c.INFERENCE_SEED, cohorts={},
               tokenizer_sha256={m: c.sha(d / "tokenizer.json") for m, d in (("llada", c.LLADA_DIR),
                                                                              ("sdar", c.SDAR_DIR))},
               rendering="official chat template (single user turn, generation prompt) + RULER answer prefix "
                         "(gate1_14_sdar_runtime.encode / the Gate 1.x LLaDA harness encode)",
               order="round-robin over tasks by within-task index", labels="reference outputs stored separately "
               "(private gold file), read only after the protocol freeze")
    for cohort, (context, per_task, _, maxlen, models) in c.COHORT_SPECS.items():
        gen = load_generated(cohort)
        gold = {}
        for model in models:
            rows = []
            for ti, task, i, s in gen:
                prefix = s.get("answer_prefix", "")
                ids = rt.encode(toks[model], s["input"], prefix)
                rid = f"{task}/{TAG[cohort]}{i:03d}"
                row = dict(id=rid, cohort=cohort, task=task, task_base=base[task], seed=c.INFERENCE_SEED,
                           generator_seed=c.per_task_seed(cohort, ti), budget=cap[task], ids=ids,
                           prompt_sha256=hsh(s["input"]), input_sha256=hsh(json.dumps(ids)))
                if model == "llada":
                    row.update(prompt=s["input"], answer_prefix=prefix)
                rows.append(row)
                gold[rid] = dict(task_base=base[task], outputs=s["outputs"])
            assert Counter(r["task"] for r in rows) == {t: per_task for t in c.TASKS}
            assert len({r["id"] for r in rows}) == len(rows)
            rows = cohort_order(rows)
            lens = [len(r["ids"]) for r in rows]
            totals = [len(r["ids"]) + r["budget"] for r in rows]
            window = 32768 if context == 32768 else 131072
            fits = all(t + c.BLOCK <= window for t in totals)
            assert fits, f"{cohort}.{model}: prompt + cap + 32 exceeds {window}"
            capacity = -(-(max(totals) + 32) // 64) * 64
            path = c.RENDERED / f"{cohort}.{model}.json"
            data = json.dumps(rows).encode()
            path.write_bytes(data)
            path.chmod(0o600)
            pub["cohorts"][f"{cohort}.{model}"] = dict(
                requests=len(rows), tasks=len(c.TASKS), per_task=per_task, context_tokens=context, generator_max_seq=maxlen,
                prompt_tokens=dict(min=min(lens), median=statistics.median(lens), max=max(lens)),
                prompt_plus_cap_max=max(totals), prompt_plus_cap_plus_block_max=max(totals) + c.BLOCK,
                window=window, model_limit=c.LIMITS[model], zero_truncation=fits, kv_staging_capacity=capacity,
                file_sha256=hashlib.sha256(data).hexdigest(),
                order_item_keys=[c.item_key(r["id"]) for r in rows],
                order_tasks=[r["task"] for r in rows])
            print(cohort, model, len(rows), min(lens), max(lens), capacity, flush=True)
        gpath = c.RENDERED / f"{cohort}.gold.json"
        gdata = json.dumps(gold).encode()
        gpath.write_bytes(gdata)
        gpath.chmod(0o600)
        pub["cohorts"][f"{cohort}.gold"] = dict(file_sha256=hashlib.sha256(gdata).hexdigest(), n=len(gold))
    c.write_public(c.COHORTS / "cohort_manifest.json", pub, exist_ok=args.overwrite)


# ------------------------------------------------------------------------------------------------ disjointness
V19 = Path("/media/volume/new-dllm/dlm-migrated-20260921/dlm/results/diffusion_gemma_ruler4k_value_direction_s70_v19")


def prior_sources():
    """Every prior exposed RULER cohort on disk: ``gate1_18_cohorts.PRIOR`` (rendered prompts), the Gate 1.18 dev
    cohorts, the Gate 1.14 SDAR renders, every raw RULER generator output (``*/ruler_generated/**/validation.jsonl``)
    under ``results/`` outside this study, and the v19 4K manifests (prompt hashes)."""
    from experiments import gate1_18_cohorts as g118
    src = [(lab, p, "json", f) for lab, p, f in g118.PRIOR]
    for p in sorted(c.G118_DEV_COHORTS.glob("*.json")):
        if p.name != "per_item_hashes.json":
            src.append((f"gate1_18_dev:{p.stem}", p, "json", "prompt" if p.name.endswith(".llada.json") else None))
    gate114 = REPO / "results/gate1_14_model3_sdar_onboard_20261209/private/rendered"
    for p in sorted(gate114.glob("ruler*.json")):
        src.append((f"gate1_14_sdar:{p.stem}", p, "json", None))
    for p in sorted((REPO / "results").glob("**/ruler_generated/**/validation.jsonl")):
        if c.STUDY in p.parents:
            continue
        src.append((f"generated:{p.relative_to(REPO / 'results').parent}", p, "jsonl", "input"))
    for split in ("final", "calibration", "development"):
        src.append((f"ruler4k_v19_{split}", V19 / f"{split}_manifest.json", "manifest", "prompt_hash"))
    return src


def prior_hashes():
    """{label: dict(available, n, prompt hashes, input (ids) hashes)}; nothing is printed."""
    out = {}
    for label, path, kind, field in prior_sources():
        if not path.exists():
            out[label] = dict(available=False, path=str(path))
            continue
        if kind == "jsonl":
            rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        else:
            rows = json.loads(path.read_text())
            if isinstance(rows, dict):
                rows = list(rows.values()) if all(isinstance(v, dict) for v in rows.values()) else [rows]
        ph, ih = set(), set()
        for r in rows:
            if not isinstance(r, dict):
                continue
            if kind == "manifest":
                if isinstance(r.get(field), str):
                    ph.add(r[field])
                continue
            if field and isinstance(r.get(field), str):
                ph.add(hsh(r[field]))
            if isinstance(r.get("prompt_sha256"), str):
                ph.add(r["prompt_sha256"])
            if isinstance(r.get("ids"), list):
                ih.add(hsh(json.dumps(r["ids"])))
            if isinstance(r.get("input_sha256"), str):
                ih.add(r["input_sha256"])
        out[label] = dict(available=True, n=len(rows), prompt=ph, ids=ih, file_sha256=c.sha(path))
    return out


def inventory_hex(obj, acc=None):
    acc = set() if acc is None else acc
    if isinstance(obj, dict):
        for v in obj.values():
            inventory_hex(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            inventory_hex(v, acc)
    elif isinstance(obj, str) and len(obj) == 64 and all(ch in "0123456789abcdef" for ch in obj):
        acc.add(obj)
    return acc


def cmd_disjoint(args):
    """``stage0/disjointness_receipt.json``: 0 SHA-256 prompt overlap pairwise (32K vs 128K) and against every prior
    exposed RULER cohort on disk (prompt-text and rendered-ids hashes), plus 0 overlap of every new per-item hash /
    set commitment with every hex value of ``sealed_cohort_inventory.json``. Per-item hash lists stay private."""
    os.umask(0o077)
    new = {}
    for cohort, spec in c.COHORT_SPECS.items():
        rows = {m: json.loads((c.RENDERED / f"{cohort}.{m}.json").read_text()) for m in spec[4]}
        prompts = sorted(r["prompt_sha256"] for r in rows["llada"])
        assert prompts == sorted(hsh(r["prompt"]) for r in rows["llada"])
        for m in spec[4]:
            assert sorted(r["prompt_sha256"] for r in rows[m]) == prompts
        assert len(set(prompts)) == len(prompts), f"duplicate prompt inside {cohort}"
        new[cohort] = dict(prompt=prompts, ids={m: sorted(r["input_sha256"] for r in rows[m]) for m in spec[4]},
                           seeds=sorted({r["generator_seed"] for r in rows["llada"]}))
    names = list(new)
    pairwise = {f"{a}|{b}": len(set(new[a]["prompt"]) & set(new[b]["prompt"]))
                for i, a in enumerate(names) for b in names[i + 1:]}
    pairwise_ids = {f"{a}|{b}": len({h for v in new[a]["ids"].values() for h in v} &
                                    {h for v in new[b]["ids"].values() for h in v})
                    for i, a in enumerate(names) for b in names[i + 1:]}
    prior = prior_hashes()
    vs_prior = {}
    for a in names:
        ids_a = {h for v in new[a]["ids"].values() for h in v}
        vs_prior[a] = {lab: (dict(prompt_hash_overlap=len(set(new[a]["prompt"]) & p["prompt"]),
                                  ids_hash_overlap=len(ids_a & p["ids"]))
                             if p["available"] else None) for lab, p in prior.items()}
    inv = c.read(c.SEALED_INVENTORY)
    inv_hex = inventory_hex(inv)
    commitments = {a: dict(prompt_hash_commitment=commit(new[a]["prompt"]),
                           **{f"{m}_input_hash_commitment": commit(v) for m, v in new[a]["ids"].items()})
                   for a in names}
    all_new = set()
    for a in names:
        all_new |= set(new[a]["prompt"]) | {h for v in new[a]["ids"].values() for h in v} | set(
            commitments[a].values())
    available = {lab: p["available"] for lab, p in prior.items()}
    zero_prior = all(v is None or (v["prompt_hash_overlap"] == 0 and v["ids_hash_overlap"] == 0)
                     for d in vs_prior.values() for v in d.values())
    seeds = {a: new[a]["seeds"] for a in names}
    seed_overlap = len(set(seeds[names[0]]) & set(seeds[names[1]]))
    res = dict(gate="2A-2", stage="0B_disjointness", utc=c.utc(), **c.git_identity(),
               hash_convention="sha256(prompt text) per item (Gate 1.15 / 1.18 convention); ids = sha256(json(ids))",
               cohorts={a: dict(n=len(new[a]["prompt"]), generator_seeds=seeds[a], **commitments[a]) for a in names},
               pairwise_prompt_overlap=pairwise, pairwise_ids_overlap=pairwise_ids,
               pairwise_generator_seed_overlap=seed_overlap,
               overlap_with_prior_exposed=vs_prior,
               prior_cohorts={lab: dict(available=p["available"], n=p.get("n"), prompt_hashes=len(p.get("prompt", ())),
                                        ids_hashes=len(p.get("ids", ())), file_sha256=p.get("file_sha256"))
                              for lab, p in prior.items()},
               prior_available=sum(available.values()), prior_unavailable=sorted(k for k, v in available.items()
                                                                                 if not v),
               sealed_inventory=dict(path=str(c.SEALED_INVENTORY.relative_to(REPO)), sha256=c.sha(c.SEALED_INVENTORY),
                                     hex_values=len(inv_hex),
                                     overlap_with_any_new_hash_or_commitment=len(all_new & inv_hex)),
               all_zero=(all(v == 0 for v in pairwise.values()) and all(v == 0 for v in pairwise_ids.values())
                         and zero_prior and not (all_new & inv_hex) and seed_overlap == 0),
               sealed_not_generated=["RULER 4K seed 20261215", "DG GW-45K parents n=31", "DG GW-90K BFS n=26"])
    c.write_public(c.S0 / "disjointness_receipt.json", res, exist_ok=True)
    priv = c.private_dir(c.PRIVATE / "hashes")
    (priv / "per_item_hashes.json").write_text(json.dumps(new))
    (priv / "per_item_hashes.json").chmod(0o600)
    print(json.dumps(dict(all_zero=res["all_zero"], pairwise=pairwise, prior_available=res["prior_available"],
                          prior_unavailable=res["prior_unavailable"],
                          inventory_overlap=res["sealed_inventory"]["overlap_with_any_new_hash_or_commitment"]),
                     indent=1))
    if not res["all_zero"]:
        raise SystemExit("disjointness FAILED")


def load_panel(panel, *, gold=True):
    """Private rows of a panel in the pre-registered order; reference outputs attached only after the freeze."""
    model, cohort = c.PANELS[panel]
    man = c.read(c.COHORTS / "cohort_manifest.json")["cohorts"][f"{cohort}.{model}"]
    path = c.RENDERED / f"{cohort}.{model}.json"
    assert c.sha(path) == man["file_sha256"], "private render drifted from the public manifest"
    rows = c.read(path)
    assert [c.item_key(r["id"]) for r in rows] == man["order_item_keys"]
    if gold:
        assert c.PROTOCOL.exists() and c.read(c.PROTOCOL).get("status") == "frozen", "gold before the freeze"
        gpath = c.RENDERED / f"{cohort}.gold.json"
        assert c.sha(gpath) == c.read(c.COHORTS / "cohort_manifest.json")["cohorts"][f"{cohort}.gold"]["file_sha256"]
        g = c.read(gpath)
        for r in rows:
            r["gold"] = g[r["id"]]
    return rows


# ================================================================================================ harness binding
def bind_runner():
    """Gate 2A-1 runner module with its ``c`` bound to this study (paths, lease clock, guard, writers)."""
    from experiments import gate2a1_longbench_runner as r21
    r21.c = c
    return r21


class Arm:
    """Resolved Gate 2A-2 arm: base / tag, budget skip of in-house arms, SOTA method / knob / BLASST c / constructor
    overrides (paper defaults)."""

    def __init__(self, name, model, blasst=None):
        base, tag = c.split_arm(name)
        self.name, self.base, self.tag, self.model = name, base, tag, model
        self.sota = base.startswith("sota:")
        self.method = base[5:] if self.sota else None
        self.skip, self.knob, self.blasst_c, self.kw = 0.95, 0.95, None, {}
        if name not in c.ARMS and not name.startswith("geo:2:disc=fast@"):
            raise KeyError(f"Gate 2A-2 refuses arm {name}")
        if base == c.PRIMAL:
            self.skip = int(tag) / 100
        elif self.sota:
            if self.method == "blasst":
                assert tag in ("cal95", "cal90")
                bl = blasst or c.blasst_constants()
                self.blasst_c = bl[model]["c95" if tag == "cal95" else "c90"]
                self.knob = 0.95 if tag == "cal95" else 0.90
            elif tag in ("nom95", "nom90"):
                self.knob = int(tag[3:]) / 100
            elif tag == "paper_k512":
                assert self.method == "mage"
                self.kw = dict(c.PAPER_DEFAULTS["mage"])
            elif tag == "paper_def":
                assert self.method == "risa"
                self.kw = dict(c.PAPER_DEFAULTS["risa"])
            elif tag is None:
                assert self.method == "allkept_exact"
            else:
                raise KeyError(name)

    def describe(self):
        d = dict(name=self.name, base=self.base, budget_skip=self.skip, effkv_class=c.method_class(self.name))
        if self.sota:
            d.update(method=self.method, knob=self.knob, blasst_c=self.blasst_c, constructor_overrides=self.kw,
                     consumer="exact FP32 softmax over the method's read set (gate1_15_sota; algorithmic emulation, "
                              "not a kernel-speed claim)")
        elif self.base == c.PRIMAL:
            d.update(method="Primal R1-Geo(B) + fast_lse (frozen Gate 3 kernels: gate3_kernels.fast_lse + "
                            "select_principled_fast)", refresh="r = 4 (Yuhan V31 cadence)")
        return d


def build_sota(arm, scale):
    """``gate1_15_sota.SotaRoute`` for one Fair-Protocol SOTA arm (algorithm untouched; budgets via constructors /
    the budget rule only)."""
    from experiments import gate1_15_sota as S
    from experiments.gate1_bvsa_selectors import prefix_budget
    m = arm.method
    if m == "allkept_exact":
        meth = S.AllKept()
    elif m == "blasst":
        meth = S.Blasst(c=arm.blasst_c)
        meth.calibration = arm.blasst_c
    elif m == "mage" and arm.kw:
        meth = S.Mage(k_tokens=arm.kw["k_tokens"])
    elif m == "risa" and arm.kw:
        ref = S.build("risa", model=arm.model, skip=arm.knob, block=c.BLOCK, steps_nominal=32)
        meth = S.Risa(rho=ref.rho, block=c.BLOCK, cap_pages=arm.kw["cap_pages"], cold_pages=arm.kw["cold_pages"])
    else:
        meth = S.build(m, model=arm.model, skip=arm.knob, block=c.BLOCK, steps_nominal=32)
    knob = arm.knob
    return S.SotaRoute(meth, budget_fn=lambda tiles, mand: prefix_budget(tiles, mand, knob), scale=scale, audit=True)


def count_sdar(route):
    """Exact ``optional_tiles`` / ``refresh_opt_tiles`` counters on a ``gate1_14_policy.SparseRoute`` (per-instance
    subclass; a refresh is a layer call that incremented ``acc.refresh_layer_calls``)."""
    from experiments import gate1_14_policy as p14
    cls = route.__class__

    def call(self, layer, q, k, v):
        before = self.acc.refresh_layer_calls
        out = cls.__call__(self, layer, q, k, v)
        if self.audit:
            m0 = self.start // 64
            self.g22_opt += p14.HQ * m0
            if self.acc.refresh_layer_calls > before:
                self.g22_refresh_opt += p14.HQ * m0
        return out
    route.__class__ = type("G22Counted" + cls.__name__, (cls,), {"__call__": call})
    route.g22_opt = route.g22_refresh_opt = 0
    return route


def count_llada(route):
    """Exact counters on a Gate 1.8-family LLaDA route (instance-level wrap of ``route.route``)."""
    orig = route.route
    route.g22_opt = route.g22_refresh_opt = 0

    def counted(q, k, v, layer, scale, instrument):
        out, kind, keep = orig(q, k, v, layer, scale, instrument)
        if instrument:
            m0 = route.rt.block_start // 64
            route.g22_opt += keep.shape[0] * m0
            if kind is not None:
                route.g22_refresh_opt += keep.shape[0] * m0
        return out, kind, keep
    route.route = counted
    return route


def make_route(h, r21, arm, *, audit=True, record_masks=0, policy_cls=None):
    if arm.sota:
        if h.model == "sdar":
            return r21.SdarSota(build_sota(arm, h.rt.SCALE))
        sa = h.r15.SotaArm(arm.name)
        sa.factory = lambda: build_sota(arm, 128 ** -0.5)
        return r21.LladaSota(h, sa, arm.skip)
    route = h.route(arm, audit=audit, record_masks=record_masks, policy_cls=policy_cls)
    if route is None or arm.base == "native_dense":
        return route
    return count_sdar(route) if h.model == "sdar" else count_llada(route)


def sota_rows(sr):
    s = sr.summary()
    return dict(eligible_tiles=s.get("eligible_tiles", 0.), kept_tiles=s.get("touched_tiles", 0.),
                optional_tiles=s.get("eligible_optional_tiles", 0.),
                kept_optional_tiles=s.get("touched_optional_tiles", 0.), denoise_layer_calls=s.get("layer_calls", 0),
                refresh_layer_calls=s.get("layer_calls", 0), held_layer_calls=0,
                dense_layer_calls=s.get("dense_layer_calls", 0), pv_tiles=s.get("pv_tiles", 0.),
                eligible_rows=s.get("eligible_rows", 0.), eligible_optional_rows=s.get("eligible_optional_rows", 0.),
                read_k_rows=s.get("read_k_rows", 0.), read_v_rows=s.get("read_v_rows", 0.),
                read_optional_v_rows=s.get("read_optional_v_rows", 0.),
                nonfinite_layer_calls=s.get("nonfinite_layer_calls", 0))


def accounting(h, r21, arm, route, res):
    """Public accounting of one (item, arm): Gate 2A-1 fields + the exact D-062 EffKV counters."""
    if arm.sota:
        acc = sota_rows(route.r if h.model == "sdar" else route.sota)
    else:
        acc = dict(res["accounting"])
        if route is not None and hasattr(route, "g22_refresh_opt"):
            acc.update(optional_tiles=float(route.g22_opt), refresh_opt_tiles=float(route.g22_refresh_opt))
        else:                                                        # native_dense: every tile read, no discovery
            acc.setdefault("refresh_opt_tiles", 0.)
    acc["effkv_per_call"] = c.effkv_per_call(arm.name, acc)
    return acc


# ================================================================================================ item-major loop
def public_record(row, arm, res, acc, prefill_s, panel, max_gb, score):
    T = len(res["tokens"])
    fa4_skip = 1 - acc["kept_tiles"] / acc["eligible_tiles"] if acc.get("eligible_tiles") else 0.
    rec = dict(item_key=c.item_key(row["id"]), panel=panel, cohort=row.get("cohort"), arm=arm.name,
               task=row.get("task"), task_base=row.get("task_base"), prompt_tokens=len(row["ids"]), cap=row["budget"],
               T=T, N=res["N"], C=res["C"], N_over_C=res["N"] / max(res["C"], 1), block_calls=res["block_calls"],
               eos=bool(res["finished"]), at_cap=bool(T >= row["budget"] and not res["finished"]), score=score,
               output_sha256=c.sha_text(json.dumps(res["tokens"])), accounting=acc,
               effkv_per_call=acc.get("effkv_per_call"),
               effkv_per_canvas=c.effkv_per_canvas(acc.get("effkv_per_call"), res["N"], res["C"]),
               skip=fa4_skip, fa4_tile64_skip=fa4_skip, events=res.get("events", {}), native=res.get("native", {}),
               S_audit_seconds=res["seconds"], prefill_seconds=prefill_s, W_audit_seconds=prefill_s + res["seconds"],
               S_over_N_ms=1000 * res["seconds"] / max(res["N"], 1), max_alloc_gb=max_gb,
               timing="instrumented audit pass (audit=True); not the Stage 4 clean timing")
    if arm.sota:
        e = acc.get("eligible_rows") or 0.
        rec["native_v_row_skip"] = 1 - acc["read_v_rows"] / e if e else 0.
        rec["native_k_row_skip"] = 1 - acc["read_k_rows"] / e if e else 0.
    else:
        rec["native_v_row_skip"] = fa4_skip
    return rec


class TierGuard:
    """Pre-registered monotone Stage 3 guard (protocol ``execution.tier_guard``): Tiers 1-3 always run on every item;
    before item ``i`` the Tier 4 arms run only while ``lease_now + remaining_items x (c_123 + c_4) <= 8.75 h``
    (running-mean per-item costs, seeded from the Stage 2 per-item costs scaled by the context ratio). Once dropped,
    Tier 4 stays dropped (the Tier 4 subset is a prefix of the pre-registered order). Decisions are public in
    ``tier_guard.json``."""

    def __init__(self, out, *, limit_h, c123_init, c4_init):
        self.path = Path(out) / "tier_guard.json"
        st = c.read(self.path) if self.path.exists() else {}
        self.stopped_at = st.get("stopped_at")
        self.decisions = st.get("decisions", [])
        self.limit_h = limit_h
        self.c123, self.c4 = st.get("c123_s", c123_init), st.get("c4_s", c4_init)
        self.n123, self.n4 = st.get("n123", 0), st.get("n4", 0)

    def select(self, idx, pending, remaining):
        t4 = [a for a in pending if a.name in c.TIER4]
        if not t4:
            return pending
        rest = [a for a in pending if a.name not in c.TIER4]
        if self.stopped_at is not None:
            return rest
        proj = c.lease_hours() + remaining * (self.c123 + self.c4) / 3600
        ok = proj <= self.limit_h
        self.decisions.append(dict(idx=idx, tier4=ok, projected_stage3_end_h=round(proj, 4),
                                   lease_h=round(c.lease_hours(), 4), remaining_items=remaining))
        if not ok:
            self.stopped_at = idx
        self.save()
        return pending if ok else rest

    def observe(self, t123, t4):
        if t123 is not None:
            self.c123 = (self.c123 * self.n123 + t123) / (self.n123 + 1) if self.n123 else t123
            self.n123 += 1
        if t4 is not None:
            self.c4 = (self.c4 * self.n4 + t4) / (self.n4 + 1) if self.n4 else t4
            self.n4 += 1
        self.save()

    def save(self):
        c.write_public(self.path, dict(stopped_at=self.stopped_at, decisions=self.decisions, c123_s=self.c123,
                                       c4_s=self.c4, n123=self.n123, n4=self.n4, limit_h=self.limit_h,
                                       rule=TierGuard.__doc__.replace("\n", " ")), exist_ok=True)


def make_harness(r21, model, rows, out):
    if model == "sdar":
        cap = max(((len(r["ids"]) + r["budget"] + 31) // 32) * 32 for r in rows)
        return r21.SdarHarness(cap)
    cap = max(-(-(len(r["ids"]) + r["budget"] + 32) // 64) * 64 for r in rows)
    work = c.private_dir(out / "private") / f"worker_{int(time.time())}_{os.getpid()}"
    work.mkdir()
    return r21.LladaHarness(work, cap)


def run_items(h, r21, rows, arms, out, panel, *, stop_hours, record_items=0, map_root=None, label="run",
              judge=None, record_fn=None, key_fn=None, guard=None, idx_of=None):
    """Item-major shared-prefill loop with per-(arm, item) resumable shards. ``judge(text, row) -> score``;
    ``record_fn`` builds the public record; ``idx_of(row)`` the shard index (default: position)."""
    import torch
    shard_root = c.private_dir(out / "private" / "shards")
    for a in arms:
        c.private_dir(shard_root / c.arm_dir(a.name))
        (out / c.arm_dir(a.name)).mkdir(parents=True, exist_ok=True)

    def missing(i, a):
        return not (shard_root / c.arm_dir(a.name) / f"item_{i:03d}.json").exists()
    order = [(idx_of(r) if idx_of else j, r) for j, r in enumerate(rows)]
    for pos, (idx, row) in enumerate(order):
        pending = [a for a in arms if missing(idx, a)]
        if not pending:
            continue
        c.checkpoint(stop_hours)
        if guard is not None:
            pending = guard.select(idx, pending, sum(1 for i, _ in order[pos:] if any(missing(i, a) for a in arms
                                                                                      if a.name not in c.TIER4)))
        torch.cuda.reset_peak_memory_stats()
        t_item = time.perf_counter()
        prefill_s = h.prefill(row)
        if pos < 2 and h.model == "llada" and row.get("prompt"):
            assert h.encode_orig(row["prompt"], answer_prefix=row.get("answer_prefix", "")) == row["ids"], \
                "cached ids differ from the harness encode"
        t123, t4 = time.perf_counter() - t_item, 0.
        line = {}
        for a in pending:
            rm = RECORD_LAYERS[h.model] if (pos < record_items and a.name in RECORD_ARMS) else 0
            t_arm = time.perf_counter()
            route = make_route(h, r21, a, audit=True, record_masks=rm)
            res = h.generate(row, route)
            acc = accounting(h, r21, a, route, res)
            score = judge(res["text"], row) if judge else None
            rec = (record_fn or public_record)(row, a, res, acc, prefill_s, panel,
                                               torch.cuda.max_memory_allocated() / 2 ** 30, score)
            if rm:
                m = r21.masks_of(route)
                if m:
                    mdir = c.private_dir(c.private_dir(map_root) / c.arm_dir(a.name))
                    torch.save(m, mdir / f"masks_{idx:03d}.pt")
            c.write(shard_root / c.arm_dir(a.name) / f"item_{idx:03d}.json",
                    dict(id=row["id"], idx=idx, tokens=res["tokens"], text=res["text"], score=score, public=rec),
                    exist_ok=True)
            c.append_public(out / c.arm_dir(a.name) / "records.jsonl", dict(rec, idx=idx))
            shown = score.get("correct") if isinstance(score, dict) else score      # never a parsed answer
            line[a.name] = (round(shown, 1) if isinstance(shown, float) else shown,
                            round(acc.get("effkv_per_call") or 0, 3), res["N"], round(res["seconds"], 1))
            dt = time.perf_counter() - t_arm
            if a.name in c.TIER4:
                t4 += dt
            else:
                t123 += dt
        if guard is not None:
            guard.observe(t123 if any(a.name not in c.TIER4 for a in pending) else None,
                          t4 if any(a.name in c.TIER4 for a in pending) else None)
        print(label, idx, f"P={len(row['ids'])}", f"prefill={prefill_s:.1f}s", f"lease={c.lease_hours():.3f}h",
              json.dumps(line), flush=True)


def finalize(out, arms, n_planned, meta, idxs=None):
    shard_root = out / "private" / "shards"
    status = {}
    want = set(idxs) if idxs is not None else set(range(n_planned))
    for a in arms:
        have = {int(p.stem.split("_")[1]) for p in (shard_root / c.arm_dir(a.name)).glob("item_*.json")} & want
        done = len(have) == len(want)
        status[a.name] = dict(items=len(have), of=len(want), complete=done)
        rec = dict(meta, arm=a.name, items_complete=len(have), items_planned=len(want),
                   status="complete" if done else "partial", utc=c.utc(), **c.git_identity())
        c.write_public(out / c.arm_dir(a.name) / ("final_complete.json" if done else "partial.json"), rec,
                       exist_ok=True)
    return status


def ruler_judge(text, row):
    return c.judge(text, row["gold"])["score"] if "gold" in row else None


def cmd_run(args):
    """Stages 1-3: every pre-registered arm of the panel, item-major, shared prefill, resumable."""
    os.umask(0o077)
    c.sealed_guard(args.panel, args.out)
    protocol = c.read(c.PROTOCOL)
    assert protocol.get("status") == "frozen", "Gate 2A-2 runs require the frozen protocol"
    model, cohort = c.PANELS[args.panel]
    allowed = protocol["arms"][args.panel]
    arms_req = args.arms or allowed
    bad = [a for a in arms_req if a not in allowed]
    if bad:
        raise SystemExit(f"arms {bad} not pre-registered for {args.panel}")
    arms_req = [a for a in c.ARMS if a in arms_req]                 # strict tier order
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY)
    rows = load_panel(args.panel)
    if args.limit:
        rows = rows[:args.limit]
    bl = {m: dict(c95=protocol["blasst"][m]["c95"], c90=protocol["blasst"][m]["c90"]) for m in c.MODELS}
    arms = [Arm(a, model, bl) for a in arms_req]
    c.checkpoint(args.stop_hours)
    c.lease_env()
    import torch
    torch.set_grad_enabled(False)
    r21 = bind_runner()
    r21.STATE["model"] = model
    from scripts.llada_value_compile_gate import Gate
    out.mkdir(parents=True, exist_ok=True)
    c.private_dir(out / "private")
    h = make_harness(r21, model, rows, out)
    meta = dict(gate="2A-2", panel=args.panel, model=model, cohort=cohort, protocol_sha256=c.sha(c.PROTOCOL),
                gate3=h.gate3, rmsnorm_pin=h.pin_receipt() if model == "sdar" else None,
                read_only=c.read_only_clean()["unchanged"], arms={a.name: a.describe() for a in arms})
    c.write_public(out / f"binding_{int(time.time())}.json", dict(meta, rows=len(rows), started_utc=c.utc(),
                                                                  lease_hours=c.lease_hours()))
    guard = None
    if args.tier_guard:
        g = protocol["execution"]["tier_guard"]
        guard = TierGuard(out, limit_h=g["limit_h"], c123_init=args.c123_init or g["c123_init_s"],
                          c4_init=args.c4_init or g["c4_init_s"])
    status = "complete"
    map_root = c.REAL_MAPS / args.panel.replace("_ruler", "_")
    try:
        with Gate() as gate:
            run_items(h, r21, rows, arms, out, args.panel, stop_hours=args.stop_hours,
                      record_items=args.record_items, map_root=map_root, label=args.panel, judge=ruler_judge,
                      guard=guard)
            meta["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
    if model == "sdar":
        meta["rmsnorm_pin"] = h.pin_receipt()
    st = finalize(out, arms, len(rows), dict(meta, run_status=status))
    print("run", args.panel, status, json.dumps({k: v["items"] for k, v in st.items()}), flush=True)


# ================================================================================================ Stage 0D (LBv2)
def cmd_lbv2(args):
    """Stage 0D: the 7 unrun items (cohort indices 388-394) of LLaDA LongBench-v2 previously_examined_395, the 6
    in-house arms, under the exact frozen Gate 2A-1 protocol (rendering, cap 128, official ``pred.py`` scorer,
    Gate 3 kernels). Reads the frozen Gate 2A-1 cohort / protocol read-only; writes only under ``stage0_lbv2_complete``."""
    import torch
    from experiments import gate2a1_common as g21
    os.umask(0o077)
    assert c.read(c.PROTOCOL).get("status") == "frozen"
    p21 = c.read(c.GATE2A1_PROTOCOL)
    assert p21["status"] == "frozen"
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.S0D)
    from experiments import gate2a1_longbench_runner as r21
    r21.c = g21
    rows_all = r21.load_cohort("llada_seen395")                        # gold attached (Gate 2A-1 frozen)
    shard21 = c.GATE2A1_SEEN395 / "private" / "shards"
    missing = sorted(i for i in range(len(rows_all))
                     if any(not (shard21 / g21.arm_dir(a) / f"item_{i:03d}.json").exists() for a in c.LBV2_ARMS))
    assert missing == list(range(388, 395)), missing
    rows = [dict(rows_all[i], budget=g21.MAX_NEW, _idx=i) for i in missing]
    c.lease_env()
    torch.set_grad_enabled(False)
    r21 = bind_runner()                                                # paths / lease / writers -> Gate 2A-2
    r21.STATE["model"] = "llada"
    from scripts.llada_value_compile_gate import Gate
    out.mkdir(parents=True, exist_ok=True)
    c.private_dir(out / "private")
    arms = [Arm(a, "llada") for a in c.LBV2_ARMS]
    h = make_harness(r21, "llada", rows, out)

    def judge(text, row):
        return g21.judge(text, row["gold"])

    def record(row, arm, res, acc, prefill_s, panel, max_gb, sc):
        label_free = {k: v for k, v in row.items() if k != "gold"}      # scored below with the LongBench judge
        rec = r21.public_record(label_free, arm, dict(res, accounting=acc), prefill_s, "llada_seen395", max_gb)
        rec.update(item_key=g21.item_key(row["id"]), correct=sc["correct"], parsed=sc["parsed"],
                   effkv_per_call=acc.get("effkv_per_call"),
                   effkv_per_canvas=c.effkv_per_canvas(acc.get("effkv_per_call"), res["N"], res["C"]),
                   source="Gate 2A-2 Stage 0D completion of Gate 2A-1 llada_seen395 (frozen Gate 2A-1 protocol)")
        return rec
    meta = dict(gate="2A-2", stage="0D_lbv2_completion", model="llada", cohort="llada_seen395",
                gate2a1_protocol=str(c.GATE2A1_PROTOCOL.relative_to(REPO)), gate2a1_protocol_sha256=c.sha(
                    c.GATE2A1_PROTOCOL), protocol_sha256=c.sha(c.PROTOCOL), gate3=h.gate3, items=missing,
                read_only=c.read_only_clean()["unchanged"], arms={a.name: a.describe() for a in arms})
    c.write_public(out / f"binding_{int(time.time())}.json", dict(meta, started_utc=c.utc(),
                                                                  lease_hours=c.lease_hours()))
    status = "complete"
    try:
        with Gate() as gate:
            run_items(h, r21, rows, arms, out, "llada_seen395", stop_hours=args.stop_hours, label="lbv2",
                      judge=judge, record_fn=record, idx_of=lambda r: r["_idx"])
            meta["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
    st = finalize(out, arms, len(rows), dict(meta, run_status=status), idxs=missing)
    print("lbv2", status, json.dumps({k: v["items"] for k, v in st.items()}), flush=True)


# ================================================================================================ Stage 0C GPU tests
def cmd_gputest(args):
    """Exposed RULER-32K dev only (label-free): SDAR RMSNorm pin + bit-identical repeated runs, shared- vs fresh-
    prefill parity, Gate 3 kernel parity (fast_lse lse 0.0 diff, 0 keep mismatches, tokens identical vs frozen
    Policy113), plus one real pass of every Fair-Protocol SOTA constructor (non-degenerate read sets, finite output)."""
    import torch
    os.umask(0o077)
    c.lease_env()
    torch.set_grad_enabled(False)
    model = args.model
    c.sealed_guard(args.out)
    odir = Path(args.out).resolve().parent
    assert odir.is_relative_to(c.STUDY)
    odir.mkdir(parents=True, exist_ok=True)
    r21 = bind_runner()
    r21.STATE["model"] = model
    rows, input_sha = r21.dev_rows(model, 1)
    row = rows[0]
    h = make_harness(r21, model, rows, odir)
    from experiments import gate1_13_policy as p13
    geo = Arm("geo:2:disc=fast@95", model)
    rec = dict(gate="2A-2", stage="0C_gputest", model=model, utc=c.utc(), input_sha256=input_sha,
               dev_item_key=c.item_key(row["id"]), **c.git_identity(), gate3=h.gate3, exposed_dev=True)
    if model == "sdar":
        rec["rmsnorm_pin"] = h.pin_receipt()
    h.prefill(row)
    shared = h.generate(row, make_route(h, r21, geo))
    if model == "sdar":
        k_shared = h.engine.kv.k[:, :, :(len(row["ids"]) // 32) * 32].clone()
        fresh = h.generate(row, make_route(h, r21, geo), prefilled=False)
        k_fresh = h.engine.kv.k[:, :, :(len(row["ids"]) // 32) * 32]
        kv_equal = bool(torch.equal(k_shared, k_fresh))
        del k_shared
    else:
        h.prefill(row, shared=False)
        fresh = h.generate(row, make_route(h, r21, geo))
        kv_equal = None
        h.prefill(row)
    rec["shared_prefill_parity"] = dict(
        arm=geo.name, shared_sha=c.sha_text(json.dumps(shared["tokens"])),
        fresh_sha=c.sha_text(json.dumps(fresh["tokens"])), tokens_equal=shared["tokens"] == fresh["tokens"],
        N_equal=shared["N"] == fresh["N"], prefix_k_bitwise_equal=kv_equal,
        max_abs_diff=0.0 if shared["tokens"] == fresh["tokens"] else None)
    if model == "sdar":
        h.prefill(row)
    runs = [h.generate(row, make_route(h, r21, geo)) for _ in range(2)]
    rec["determinism"] = dict(runs=[c.sha_text(json.dumps(r["tokens"])) for r in [shared] + runs],
                              identical=len({json.dumps(r["tokens"]) for r in [shared] + runs}) == 1)

    class Par(h.Policy3):
        pass
    Par.parity = []
    g3run = h.generate(row, make_route(h, r21, geo, policy_cls=Par))
    frz = h.generate(row, make_route(h, r21, geo, policy_cls=p13.Policy113))
    lse = [p for p in Par.parity if p["kind"] == "lse"]
    keep = [p for p in Par.parity if p["kind"] == "keep"]
    rec["gate3_kernel_parity"] = dict(
        refresh_events=len(keep), lse_max_abs_diff=max((p["max_abs"] for p in lse), default=None),
        lse_same_nonfinite=all(p["same_nonfinite"] for p in lse),
        keep_mismatched_tiles=sum(p["mismatched_tiles"] for p in keep),
        fast_commits=dict(Counter(p["fast_commit"] for p in keep)),
        tokens_equal_vs_frozen_policy113=g3run["tokens"] == frz["tokens"],
        gate3_sha=c.sha_text(json.dumps(g3run["tokens"])), frozen_sha=c.sha_text(json.dumps(frz["tokens"])))
    # every Fair-Protocol arm once on the exposed dev item (label-free): finite, non-degenerate, exact counters
    bl = c.blasst_constants()
    arms_rec = {}
    for name in c.ARMS:
        a = Arm(name, model, bl)
        route = make_route(h, r21, a)
        res = h.generate(row, route)
        acc = accounting(h, r21, a, route, res)
        e = acc.get("eligible_rows") or 0.
        arms_rec[name] = dict(N=res["N"], C=res["C"], T=len(res["tokens"]), effkv_per_call=acc["effkv_per_call"],
                              fa4_tile64_skip=1 - acc["kept_tiles"] / acc["eligible_tiles"] if acc.get(
                                  "eligible_tiles") else 0.,
                              native_v_row_skip=(1 - acc["read_v_rows"] / e) if e else None,
                              refresh_opt_tiles=acc.get("refresh_opt_tiles"),
                              nonfinite_layer_calls=acc.get("nonfinite_layer_calls", 0),
                              output_sha256=c.sha_text(json.dumps(res["tokens"])))
    rec["arm_smoke"] = arms_rec
    if model == "sdar":
        rec["rmsnorm_pin"] = h.pin_receipt()
    gp = rec["gate3_kernel_parity"]
    eff = {k: v["effkv_per_call"] for k, v in arms_rec.items()}
    rec["arm_smoke_ok"] = bool(all(v["nonfinite_layer_calls"] == 0 for v in arms_rec.values()) and
                               all(0 < eff[k] < 1 for k in c.FAITHFUL_SOTAS + (c.GEO90, c.GEO95, "em:1", "em:2")) and
                               all(eff[k] == 1.0 for k in c.CONTROLS) and
                               arms_rec["sota:mage@paper_k512"]["output_sha256"] is not None)
    rec["passed"] = bool(rec["shared_prefill_parity"]["tokens_equal"] and rec["determinism"]["identical"]
                         and gp["lse_max_abs_diff"] == 0.0 and gp["lse_same_nonfinite"]
                         and gp["keep_mismatched_tiles"] == 0 and gp["tokens_equal_vs_frozen_policy113"]
                         and (kv_equal is not False) and rec["arm_smoke_ok"])
    c.write_public(Path(args.out).resolve(), rec, exist_ok=False)
    print(json.dumps({k: rec[k] for k in ("shared_prefill_parity", "determinism", "gate3_kernel_parity", "passed")},
                     indent=1), json.dumps({k: (round(v["effkv_per_call"], 4), v["N"]) for k, v in arms_rec.items()}),
          flush=True)


# ================================================================================================ Stage 4 live timing
def cmd_timing(args):
    """Clean ``B = 1`` live generation timing (``audit=False``): first 16 items of the panel order, 2 warm-up items
    untimed, 14 timed; each item prefilled once (timed, synced) then every in-house arm decodes it (timed, synced);
    ``Gate`` asserts 0 compiles / captures inside every timed span (else the span is retried, at most 3 times)."""
    import torch
    os.umask(0o077)
    protocol = c.read(c.PROTOCOL)
    assert protocol["status"] == "frozen"
    model, _ = c.PANELS[args.panel]
    out = Path(args.out).resolve()
    rows = load_panel(args.panel)[:args.items]
    arms = [Arm(a, model) for a in args.arms]
    c.lease_env()
    torch.set_grad_enabled(False)
    from scripts.llada_value_compile_gate import Gate
    from experiments.gate3_stage1 import locked_clocks
    import experiments.gate1_18_e2e  # noqa: F401  (locked_clocks' lazy smi() import, before the harness swap)
    c.sealed_guard(args.out)
    assert out.is_relative_to(c.STUDY)
    out.mkdir(parents=True, exist_ok=True)
    r21 = bind_runner()
    r21.STATE["model"] = model
    h = make_harness(r21, model, rows, out)
    ref = {}
    for a in arms:
        p = Path(args.audit_dir) / c.arm_dir(a.name) / "records.jsonl"
        if p.exists():
            for l in p.read_text().splitlines():
                r = json.loads(l)
                ref[(a.name, r["item_key"])] = r["output_sha256"]
    recs = []
    status = "complete"
    with Gate() as gate, locked_clocks(args.lock_mhz) as clk:
        try:
            for idx, row in enumerate(rows):
                c.checkpoint(args.stop_hours)
                prefill_s = h.prefill(row)
                for a in arms:
                    for attempt in range(3):
                        route = make_route(h, r21, a, audit=False)
                        before = gate.snapshot()
                        res = h.generate(row, route) if model == "sdar" else h.generate(row, route, mode="clean")
                        after = gate.snapshot()
                        if before == after:
                            break
                    else:
                        raise RuntimeError("repeated compile / capture in a timed span")
                    sha_ = c.sha_text(json.dumps(res["tokens"]))
                    recs.append(dict(item_key=c.item_key(row["id"]), idx=idx, arm=a.name, warmup=idx < 2,
                                     task=row["task"], prompt_tokens=len(row["ids"]), prefill_seconds=prefill_s,
                                     S_seconds=res["seconds"], W_seconds=prefill_s + res["seconds"], N=res["N"],
                                     C=res["C"], T=len(res["tokens"]),
                                     S_over_N_ms=1000 * res["seconds"] / max(res["N"], 1),
                                     timed_compile_capture={k: after[k] - before[k] for k in after},
                                     discarded_compiling_replays=attempt, output_sha256=sha_,
                                     matches_audit=(ref.get((a.name, c.item_key(row["id"]))) == sha_) if ref else None))
                print("timing", idx, f"P={len(row['ids'])}", f"prefill={prefill_s:.2f}",
                      {r["arm"]: round(r["S_seconds"], 2) for r in recs if r["idx"] == idx}, flush=True)
        except TimeoutError:
            status = "cutoff"
        snap = gate.snapshot()
    c.write_public(out / f"live_timing_{args.panel}.json", dict(
        gate="2A-2", stage="4_live_timing", panel=args.panel, model=model, utc=c.utc(), **c.git_identity(),
        lock_mhz=args.lock_mhz, clock=clk, audit=False, status=status, items=len(rows),
        items_completed=len({r["idx"] for r in recs}), warmup_items=2, gate_cumulative=snap,
        rmsnorm_pin=h.pin_receipt() if model == "sdar" else None, records=recs), exist_ok=True)


# ================================================================================================ Stage 4 E2E suite
E2E_CONFIGS = {"sdar": [(1, 32768, "real"), (4, 32768, "real"), (8, 32768, "real")],
               "llada": [(1, 32768, "real"), (4, 32768, "real"), (8, 32768, "real"), (1, 131072, "real"),
                         (4, 131072, "real")]}
E2E_PANEL = {("sdar", 32768): "sdar_ruler32k", ("llada", 32768): "llada_ruler32k",
             ("llada", 131072): "llada_ruler128k"}


def e2e_repoint(model):
    """Bind the frozen Gate 3 suite (``gate3_e2e_suite``, imported read-only) to this study: lease / guard / paths;
    per config length the REAL unseen RULER Primal keep maps (first 16 items' first full refresh event) and the
    measured (f, N/C) of the same panel's ``geo@90`` / ``geo@95`` records."""
    from experiments import gate3_common as g3
    from experiments import gate3_e2e_suite as es
    from experiments import gate2a1_e2e as e21
    g3.STUDY, g3.LEASE, g3.PRIVATE, g3.PRIVATE_CACHE = c.STUDY, c.LEASE, c.PRIVATE, c.PRIVATE_CACHE
    g3.S3, g3.FINAL, g3.QUEUE = c.S4, c.FINAL, c.QUEUE
    g3.TARGET_HOURS, g3.WORKER_CUTOFF_HOURS, g3.HARD_CAP_HOURS = c.TARGET_HOURS, c.WORKER_CUTOFF_HOURS, \
        c.HARD_CAP_HOURS
    g3.sealed_guard = c.sealed_guard
    g3.checkpoint = lambda stop_hours=c.WORKER_CUTOFF_HOURS: c.checkpoint(stop_hours)
    g3.lease_hours = lambda: c.lease_hours()
    cur = {}

    def leaves(panel):
        stage = c.PANEL_STAGE[panel]
        return {"primal@95": stage / c.arm_dir(c.GEO95), "primal@90": stage / c.arm_dir(c.GEO90)}

    def mapdirs(panel):
        root = c.REAL_MAPS / panel.replace("_ruler", "_")
        return {"primal@95": root / c.arm_dir(c.GEO95), "primal@90": root / c.arm_dir(c.GEO90)}
    first_panel = E2E_PANEL[(model, 32768)]
    es.LEAVES = {model: leaves(first_panel)}

    def real_maps(model_, batch, arms, layers):
        from experiments import gate1_16_e2e as e16
        dirs = mapdirs(cur["panel"])
        events = {a: e21.first_events(dirs[a], layers) for a in arms}
        maps, meta = e16.ragged_batch(events, batch, layers, order="primal@95")
        return maps, meta["m0"], dict(kind=f"real recorded unseen RULER Primal maps ({cur['panel']}, first 16 "
                                           "cohort items)", panel=cur["panel"], **meta)
    orig_serve = es.serve_config

    def serve_config(model_, eng, make_step, batch, length, source, rates, gate, args, rows, kernels_both=False):
        panel = E2E_PANEL[(model_, length)]
        cur["panel"] = panel
        rates = {a: es.req_stats(leaf, model_) for a, leaf in leaves(panel).items()}
        rates = {a: {k: (str(v) if isinstance(v, Path) else v) for k, v in r.items()} for a, r in rates.items()}
        n0 = len(rows)
        out = orig_serve(model_, eng, make_step, batch, length, source, rates, gate, args, rows,
                         kernels_both=kernels_both)
        for r in rows[n0:]:
            r["map_source"] = f"real unseen {panel}"
            r["panel"] = panel
        if isinstance(out, dict):
            out["panel"] = panel
            out["rates"] = rates
        return out
    es.real_maps = real_maps
    es.serve_config = serve_config
    es.CONFIGS = {model: E2E_CONFIGS[model]}
    return es


def cmd_e2e(args):
    c.sealed_guard(args.output)
    assert Path(args.output).resolve().is_relative_to(c.STUDY)
    assert c.read(c.PROTOCOL)["status"] == "frozen"
    es = e2e_repoint(args.model)
    if args.only:
        es.CONFIGS = {args.model: [x for x in es.CONFIGS[args.model] if f"{x[0]}x{x[1]}" in args.only]}
    ns = argparse.Namespace(model=args.model, output=args.output, rounds=args.rounds, repeats=args.repeats,
                            lock=args.lock, only=None, skip_parity=args.skip_parity, skip_hygiene=args.skip_hygiene,
                            skip_ragged=True)
    es.cmd_suite(ns)


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("generate")
    s.add_argument("--jobs", type=int, default=13)
    s = sub.add_parser("render")
    s.add_argument("--overwrite", action="store_true")
    sub.add_parser("disjoint")
    s = sub.add_parser("gputest")
    s.add_argument("model", choices=c.MODELS)
    s.add_argument("out")
    s = sub.add_parser("lbv2")
    s.add_argument("out")
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    s = sub.add_parser("run")
    s.add_argument("panel", choices=tuple(c.PANELS))
    s.add_argument("out")
    s.add_argument("--arms", nargs="*", default=None)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--record-items", type=int, default=16)
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    s.add_argument("--tier-guard", action="store_true")
    s.add_argument("--c123-init", type=float, default=0.)
    s.add_argument("--c4-init", type=float, default=0.)
    s = sub.add_parser("timing")
    s.add_argument("panel", choices=tuple(c.PANELS))
    s.add_argument("out")
    s.add_argument("--arms", nargs="+", default=list(c.INHOUSE))
    s.add_argument("--items", type=int, default=16)
    s.add_argument("--audit-dir", default="")
    s.add_argument("--lock-mhz", type=int, default=c.LOCK_MHZ)
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    s = sub.add_parser("e2e")
    s.add_argument("model", choices=c.MODELS)
    s.add_argument("output")
    s.add_argument("--rounds", type=int, default=21)
    s.add_argument("--repeats", type=int, default=10)
    s.add_argument("--lock", type=int, default=c.LOCK_MHZ)
    s.add_argument("--only", nargs="*", default=[])
    s.add_argument("--skip-parity", action="store_true")
    s.add_argument("--skip-hygiene", action="store_true")
    args = ap.parse_args(argv)
    {"generate": cmd_generate, "render": cmd_render, "disjoint": cmd_disjoint, "gputest": cmd_gputest,
     "lbv2": cmd_lbv2, "run": cmd_run, "timing": cmd_timing, "e2e": cmd_e2e}[args.cmd](args)


if __name__ == "__main__":
    main()
