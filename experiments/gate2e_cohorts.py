"""Gate 2E (D-083) Stage 0 (CPU): new exposed dev cohorts for the mixed-regime suite. Never prints prompts, gold,
token ids or generated text; every per-item artifact stays in mode-0700 ``private/``.

* ``ruler8k_dev`` / ``ruler16k_dev``: the official RULER generator (``reference/RULER`` @ ``c3f5e3b4``,
  ``prepare.py``, synthetic, ``base`` template, LLaDA2.2 HF tokenizer, validation subset; the Gate 2A-2 invocation)
  with the fresh dev seed law ``20261220 + 1000 * task_index`` (16K: ``+ 50000``), ``max_seq_length = context - 512``,
  2 items x 13 tasks. Rendered for SDAR and LLaDA exactly as Gate 2A-2 (official chat template + RULER answer prefix,
  official per-task caps, inference seed 42, round-robin task order). Disjoint by seed and length from every sealed /
  unseen render (seed 20261215 at 4K / 32K / 128K); within-cohort input uniqueness is asserted.
* ``lbv1_dev``: public ``THUDM/LongBench`` v1 (``data.zip`` from the HF hub, sha256 recorded), tasks GovReport /
  MultiNews (summarization, Rouge-L), LCC / RepoBench-P (code, edit similarity), HotpotQA / 2WikiMQA / MuSiQue
  (multi-hop QA, F1); official prompt templates (``reference/LongBench/LongBench/config/dataset2prompt.json``) and
  output caps (``dataset2maxlen.json``). Label-free selection: per task, the first ``N_PER`` items in file order whose
  LLaDA2.2 chat-rendered length is in [4096, 16384 - cap - 64]; the same items are rendered for SDAR / LLaDA (official
  chat template) and DiffusionGemma (chat template with ``enable_thinking=False`` + the empty thought block, the
  repository's DG non-thinking rule). Scored with the official ``reference/LongBench/LongBench/metrics.py``.

Usage: ``gate2e_cohorts.py generate | render | lbv1``.
"""
from __future__ import annotations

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
import zipfile

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2e_common as c  # noqa: E402

GENERATED = c.PRIVATE / "ruler_generated"
LBV1_ZIP = c.PRIVATE / "data/longbench_v1/data.zip"
LB = REPO / "reference/LongBench/LongBench"
RULER_SPECS = {"ruler8k_dev": (8192, 2, c.DEV_SEED), "ruler16k_dev": (16384, 2, c.DEV_SEED + 50000)}
LBV1_TASKS = ("gov_report", "multi_news", "lcc", "repobench-p", "hotpotqa", "2wikimqa", "musique")
LBV1_FAMILY = {"gov_report": "summ", "multi_news": "summ", "lcc": "code", "repobench-p": "code", "hotpotqa": "mhqa",
               "2wikimqa": "mhqa", "musique": "mhqa"}
N_PER = 6
LEN_LO, LEN_HI = 4096, 16384
DG_OPENER = "<|channel>thought\n<channel|>"


def hsh(text):
    return hashlib.sha256(text.encode()).hexdigest()


def g22():
    from experiments import gate2a2_common as g
    return g


# ================================================================================================ RULER
def per_task_seed(cohort, ti):
    return RULER_SPECS[cohort][2] + 1000 * ti


def gen_one(cohort, ti, task):
    g = g22()
    context, per_task, _ = RULER_SPECS[cohort]
    maxlen = context - 512
    leaf = GENERATED / cohort
    outf = leaf / task / "validation.jsonl"
    seed = per_task_seed(cohort, ti)
    c.sealed_guard(cohort, str(seed))
    if outf.exists() and len([x for x in outf.read_text().splitlines() if x.strip()]) == per_task:
        return dict(cohort=cohort, task=task, seed=seed, max_seq_length=maxlen, cached=True)
    (leaf / task).mkdir(parents=True, exist_ok=True)
    cmd = [g.PIN_PYTHON, str(g.RULER / "scripts/data/prepare.py"), "--save_dir", str(leaf), "--benchmark",
           "synthetic", "--task", task, "--tokenizer_path", str(g.LLADA_DIR), "--tokenizer_type", "hf",
           "--max_seq_length", str(maxlen), "--model_template_type", "base", "--num_samples", str(per_task),
           "--random_seed", str(seed), "--subset", "validation"]
    env = dict(os.environ, PATH=str(Path(g.PIN_PYTHON).parent) + os.pathsep + os.environ.get("PATH", ""),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_MODULES_CACHE=str(c.PRIVATE_CACHE / "hf_modules"),
               TOKENIZERS_PARALLELISM="false")
    env.pop("PYTHONPATH", None)
    with (leaf / f"{task}.log").open("w") as log:
        subprocess.run(cmd, cwd=g.RULER / "scripts/data", env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    n = len([x for x in outf.read_text().splitlines() if x.strip()])
    assert n == per_task, (cohort, task, n)
    return dict(cohort=cohort, task=task, seed=seed, max_seq_length=maxlen, cached=False)


def cmd_generate(args):
    os.umask(0o077)
    g = g22()
    for d in (c.PRIVATE, c.PRIVATE_CACHE, GENERATED):
        c.private_dir(d)
    rev = subprocess.check_output(["git", "-C", str(g.RULER), "rev-parse", "HEAD"], text=True).strip()
    assert rev == g.RULER_PIN, rev
    jobs = [(co, ti, t) for co in RULER_SPECS for ti, t in enumerate(g.TASKS)]
    with ThreadPoolExecutor(args.jobs) as pool:
        done = list(pool.map(lambda j: gen_one(*j), jobs))
    c.write_public(c.COHORTS / "ruler_generation.json", dict(
        gate="2E", stage="0_ruler_generation", utc=c.utc(), **c.git_identity(), ruler_revision=rev,
        scorer_sha256=c.sha(g.RULER_METRICS), tokenizer="llada22 (HF)", jobs=done,
        cohorts={k: dict(context_tokens=v[0], per_task=v[1], base_seed=v[2], max_seq_length=v[0] - 512)
                 for k, v in RULER_SPECS.items()},
        seed_rule="per-task generator seed = base + 1000 * task_index (8K base 20261220; 16K base 20261220 + 50000)",
        disjoint_from="sealed / unseen RULER renders use seed 20261215 at 4K / 32K / 128K (never opened here)"),
        exist_ok=True)
    print(json.dumps(Counter(d["cohort"] for d in done)), flush=True)


def load_generated(cohort):
    g = g22()
    out = []
    for ti, task in enumerate(g.TASKS):
        samples = [json.loads(x) for x in (GENERATED / cohort / task / "validation.jsonl").read_text().splitlines()
                   if x.strip()]
        assert len(samples) == RULER_SPECS[cohort][1]
        for i, s in enumerate(samples):
            out.append((ti, task, i, s))
    return out


def tokenizers():
    from transformers import AutoTokenizer
    g = g22()
    os.environ.setdefault("HF_MODULES_CACHE", str(c.PRIVATE_CACHE / "hf_modules"))
    from experiments import gate1_14_sdar_runtime as rt
    rt.install_compat()
    return rt, dict(llada=AutoTokenizer.from_pretrained(str(g.LLADA_DIR), trust_remote_code=True),
                    sdar=AutoTokenizer.from_pretrained(str(g.SDAR_DIR), trust_remote_code=True))


def cmd_render(args):
    os.umask(0o077)
    g = g22()
    from experiments.gate2a2_ruler_runner import cohort_order
    rt, toks = tokenizers()
    base, cap = g.task_base_map(), g.official_caps()
    c.private_dir(c.RENDERED)
    pub = dict(gate="2E", stage="0_ruler_render", utc=c.utc(), **c.git_identity(), per_task_caps=cap,
               inference_seed=g.INFERENCE_SEED, cohorts={},
               rendering="official chat template + RULER answer prefix (gate1_14_sdar_runtime.encode), as Gate 2A-2",
               order="round-robin over tasks by within-task index", labels="private gold file")
    for cohort, (context, per_task, _) in RULER_SPECS.items():
        gen = load_generated(cohort)
        inputs = [hsh(s["input"]) for _, _, _, s in gen]
        assert len(set(inputs)) == len(inputs), "duplicate RULER inputs"
        gold = {}
        for model in ("sdar", "llada"):
            rows = []
            for ti, task, i, s in gen:
                prefix = s.get("answer_prefix", "")
                ids = rt.encode(toks[model], s["input"], prefix)
                rid = f"{task}/{cohort[:-4]}{i:03d}"
                row = dict(id=rid, cohort=cohort, task=task, task_base=base[task], seed=g.INFERENCE_SEED,
                           generator_seed=per_task_seed(cohort, ti), budget=cap[task], ids=ids,
                           prompt_sha256=hsh(s["input"]))
                if model == "llada":
                    row.update(prompt=s["input"], answer_prefix=prefix)
                rows.append(row)
                gold[rid] = dict(task_base=base[task], outputs=s["outputs"])
            rows = cohort_order(rows)
            lens = [len(r["ids"]) for r in rows]
            totals = [len(r["ids"]) + r["budget"] for r in rows]
            assert max(totals) + 32 <= g.LIMITS[model], (cohort, model)
            path = c.RENDERED / f"{cohort}.{model}.json"
            data = json.dumps(rows).encode()
            path.write_bytes(data)
            path.chmod(0o600)
            pub["cohorts"][f"{cohort}.{model}"] = dict(
                requests=len(rows), context_tokens=context, per_task=per_task,
                prompt_tokens=dict(min=min(lens), median=statistics.median(lens), max=max(lens)),
                file_sha256=hashlib.sha256(data).hexdigest(), order_tasks=[r["task"] for r in rows],
                order_item_keys=[c.item_key(model, r["id"]) for r in rows])
            print(cohort, model, len(rows), min(lens), max(lens), flush=True)
        gpath = c.RENDERED / f"{cohort}.gold.json"
        gpath.write_bytes(json.dumps(gold).encode())
        gpath.chmod(0o600)
    c.write_public(c.COHORTS / "ruler_render.json", pub, exist_ok=True)


# ================================================================================================ LongBench v1
def lbv1_raw():
    z = zipfile.ZipFile(LBV1_ZIP)
    out = {}
    for t in LBV1_TASKS:
        out[t] = [json.loads(x) for x in z.read(f"data/{t}.jsonl").decode().splitlines() if x.strip()]
    return out


def lbv1_prompt(task, obj):
    tmpl = json.loads((LB / "config/dataset2prompt.json").read_text())[task]
    return tmpl.format(**obj)


def dg_ids(tok, text):
    from experiments.gate2s2_cohorts import chat_ids
    return list(chat_ids(tok, text, False)) + list(tok.encode(DG_OPENER, add_special_tokens=False))


def cmd_lbv1(args):
    os.umask(0o077)
    from transformers import AutoTokenizer
    from experiments import gate2s2_common as s2
    rt, toks = tokenizers()
    toks["dg"] = AutoTokenizer.from_pretrained(str(s2.MODEL), local_files_only=True)
    maxlen = json.loads((LB / "config/dataset2maxlen.json").read_text())
    raw = lbv1_raw()
    picked, gold, scanned = [], {}, {}
    for task in LBV1_TASKS:
        cap = int(maxlen[task])
        n = 0
        for pos, obj in enumerate(raw[task]):
            if n >= N_PER:
                break
            text = lbv1_prompt(task, obj)
            ids = rt.encode(toks["llada"], text, "")
            if not LEN_LO <= len(ids) <= LEN_HI - cap - 64:
                continue
            rid = f"{task}/{obj['_id']}"
            picked.append(dict(id=rid, task=task, family=LBV1_FAMILY[task], cap=cap, _pos=pos, _text=text))
            gold[rid] = dict(task=task, answers=list(obj["answers"]), all_classes=obj.get("all_classes"))
            n += 1
        scanned[task] = dict(selected=n, scanned=pos + 1, file_items=len(raw[task]))
        assert n == N_PER, (task, n)
    # interleave families so a cutoff leaves a balanced prefix: task order round-robin by within-task index
    by_task = {t: [r for r in picked if r["task"] == t] for t in LBV1_TASKS}
    order = [by_task[t][i] for i in range(N_PER) for t in LBV1_TASKS]
    pub = dict(gate="2E", stage="0_lbv1_render", utc=c.utc(), **c.git_identity(),
               source=dict(dataset="THUDM/LongBench v1 data.zip (HF hub, public)", sha256=c.sha(LBV1_ZIP)),
               templates_sha256=c.sha(LB / "config/dataset2prompt.json"),
               maxlen_sha256=c.sha(LB / "config/dataset2maxlen.json"), metrics_sha256=c.sha(LB / "metrics.py"),
               selection=f"per task the first {N_PER} items in file order with LLaDA2.2 chat-rendered length in "
                         f"[{LEN_LO}, {LEN_HI} - cap - 64] (label-free)", scanned=scanned,
               rendering=dict(sdar="official chat template (gate1_14_sdar_runtime.encode)",
                              llada="official chat template (gate1_14_sdar_runtime.encode)",
                              dg="chat template enable_thinking=False + empty thought block (DG non-thinking rule)"),
               note="LongBench pred.py skips the chat template for lcc / repobench-p on chat models; here every task "
                    "uses the chat template (instruction-tuned dLLMs; the official code_sim_score reads the first "
                    "non-comment line)", cohorts={})
    for model in ("sdar", "llada", "dg"):
        rows = []
        for i, r in enumerate(order):
            ids = dg_ids(toks["dg"], r["_text"]) if model == "dg" else rt.encode(toks[model], r["_text"], "")
            row = dict(id=r["id"], cohort="lbv1", task=r["task"], family=r["family"], budget=r["cap"],
                       seed=42, ids=ids, input_sha256=hsh(json.dumps(ids)))
            if model == "llada":
                row.update(prompt=r["_text"], answer_prefix="")
            rows.append(row)
        lens = [len(x["ids"]) for x in rows]
        path = c.RENDERED / f"lbv1_dev.{model}.json"
        data = json.dumps(rows).encode()
        path.write_bytes(data)
        path.chmod(0o600)
        pub["cohorts"][f"lbv1_dev.{model}"] = dict(
            requests=len(rows), prompt_tokens=dict(min=min(lens), median=statistics.median(lens), max=max(lens)),
            file_sha256=hashlib.sha256(data).hexdigest(), order_tasks=[x["task"] for x in rows],
            order_item_keys=[c.item_key(model, x["id"]) for x in rows])
        print("lbv1", model, len(rows), min(lens), statistics.median(lens), max(lens), flush=True)
    gpath = c.RENDERED / "lbv1_dev.gold.json"
    gpath.write_bytes(json.dumps(gold).encode())
    gpath.chmod(0o600)
    c.write_public(c.COHORTS / "lbv1_render.json", pub, exist_ok=True)


# ================================================================================================ loading / scoring
def load(cohort, model, gold=True):
    """Rows of a rendered Gate 2E cohort (``ruler8k_dev`` / ``ruler16k_dev`` / ``lbv1_dev``) for ``model``."""
    c.sealed_guard(cohort)
    rows = json.loads((c.RENDERED / f"{cohort}.{model}.json").read_text())
    g = json.loads((c.RENDERED / f"{cohort}.gold.json").read_text()) if gold else {}
    out = []
    for i, r in enumerate(rows):
        r = dict(r)
        r.setdefault("prompt", "")
        r.setdefault("answer_prefix", "")
        r.update(_idx=i, item_key=c.item_key(model, r["id"]), stratum=r["task"],
                 cohort="ruler" if cohort.startswith("ruler") else "lbv1", cohort_name=cohort)
        if gold:
            r["_gold"] = g[r["id"]]
        out.append(r)
    return out


_LB = {}


def lb_metrics():
    if not _LB:
        import runpy
        _LB.update(runpy.run_path(str(LB / "metrics.py")))
    return _LB


def lbv1_score(task, prediction, gold):
    """Official LongBench v1 per-item score (x100): max over references of the task metric."""
    m = lb_metrics()
    fn = {"gov_report": m["rouge_score"], "multi_news": m["rouge_score"], "lcc": m["code_sim_score"],
          "repobench-p": m["code_sim_score"], "hotpotqa": m["qa_f1_score"], "2wikimqa": m["qa_f1_score"],
          "musique": m["qa_f1_score"]}[task]
    best = 0.
    for gt in gold["answers"]:
        try:
            best = max(best, float(fn(prediction, gt, all_classes=gold.get("all_classes"))))
        except (ValueError, RecursionError):            # rouge raises on empty hypotheses (official eval: score 0)
            pass
    return 100. * best


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--jobs", type=int, default=8)
    sub.add_parser("render")
    sub.add_parser("lbv1")
    args = p.parse_args(argv)
    {"generate": cmd_generate, "render": cmd_render, "lbv1": cmd_lbv1}[args.cmd](args)


if __name__ == "__main__":
    main()
