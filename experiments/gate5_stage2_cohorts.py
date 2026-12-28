"""Gate 5 Stage 2 (D-112) Phase A, CPU only: the five official cohorts of Lease 1 as token ids in mode-0700 ``private/``.

``generate``  65 new RULER-128K problems (5 per task) with the pinned official generator and base seed 20261228.
``render``    every cohort for every model, the RULER-128K set also for DiffusionGemma (Lease 3 runs the same problems).
``manifest``  duplicate checks and the public manifest: counts, lengths, caps and file hashes, no text and no token ids.

Prompts are those of the earlier gates: RULER as in Gates 2A-2 and 2S-2, MATH-500 / LiveCodeBench / LongBench v1 as in Stage 0,
with the LongBench format that Stage 1B froze for each model. ``render`` rebuilds items that those gates rendered and stops if
any token differs.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
from pathlib import Path  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_common as c  # noqa: E402

c.cpu_env()
GATE2A2 = c.REPO / "results/gate2a2_ruler_long_20261214"
STAGE0 = c.REPO / "results/gate5_stage0_feasibility_20261224"
RULER_PIN = "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"
TOPUP, TOPUP_SEED, TOPUP_LEN, PER_TASK = "ruler128k_topup65", 20261228, 131072 - 512, 5
LB_FORMAT = {"sdar": "all_chat", "llada": "official_lb"}
RAW_TASKS = ("trec", "triviaqa", "samsum", "lcc", "repobench-p")
DG_OPENER = "<|channel>thought\n<channel|>"
DG_LOOKAHEAD = 512                                          # two canvases that DiffusionGemma's engine keeps free (Gate 2S-2)
MODELS_OF = {"ruler32k": ("sdar", "llada"), "ruler128k_official130": ("llada", "dg"), "longbench_v1": ("sdar", "llada"),
             "math500": ("sdar", "llada"), "lcb_v6": ("llada",)}


def ruler():
    from experiments import gate2a2_common as g
    return g


def data():
    """Stage 0's prompt builders. Its import re-points the shared module at Stage 0, so point it back at this study."""
    from experiments import gate5_stage0_data as d
    c.bind_study()
    c.cpu_env()
    return d


def tokenizer(model):
    from transformers import AutoTokenizer
    if model == "dg":
        from experiments import gate2s2_common as s2
        c.bind_study()
        return AutoTokenizer.from_pretrained(str(s2.MODEL), local_files_only=True)
    from experiments import gate2a1_common as a1
    return AutoTokenizer.from_pretrained(str(a1.SDAR_DIR if model == "sdar" else a1.LLADA_DIR), trust_remote_code=True)


def path_of(cohort, model):
    return c.RENDERED / f"{cohort}.{model}.json"


def save(cohort, model, rows):
    c.private_dir(c.RENDERED)
    c.write_atomic(path_of(cohort, model), json.dumps(rows), 0o600)


def row(idx, item_id, task, ids, budget, *, part="full", original=None, truncated=False, **more):
    return dict(idx=idx, id=item_id, key=c.hsh(f"gate5s2:{item_id}")[:16], task=task, split_part=part, ids=list(map(int, ids)), budget=int(budget),
                seed=c.SEED, original_tokens=len(ids) if original is None else original, truncated=bool(truncated), **more)


def load(cohort, model, check=True):
    """Rendered rows of one cohort; the file must be the one in the public manifest."""
    c.sealed_guard(cohort)
    p = path_of(cohort, model)
    if check:
        assert c.sha(p) == c.read(c.MANIFEST)["cohorts"][cohort]["models"][model]["file_sha256"], f"{p.name} differs from the manifest"
    return c.read(p)


def gold(cohort):
    c.sealed_guard(cohort)
    if cohort == "lcb_v6":                                  # the official file itself; its hidden tests are too large to copy
        return {r["question_id"]: {x: r[x] for x in ("public_test_cases", "private_test_cases", "metadata")} for r in lcb_rows()}
    return c.read(path_of(cohort, "gold"))


# ------------------------------------------------------------------------------------------------ RULER-128K top-up
def generate_one(job):
    """One task with the official ``prepare.py`` (the recipe of ``gate2a2_ruler_runner.gen_one``)."""
    ti, task = job
    g, leaf, seed = ruler(), c.GENERATED / TOPUP, TOPUP_SEED + 1000 * ti
    out = leaf / task / "validation.jsonl"
    if not (out.exists() and len(c.read_jsonl(out)) == PER_TASK):
        (leaf / task).mkdir(parents=True, exist_ok=True)
        cmd = [c.PIN_PYTHON, str(g.RULER / "scripts/data/prepare.py"), "--save_dir", str(leaf), "--benchmark", "synthetic", "--task", task,
               "--tokenizer_path", str(g.LLADA_DIR), "--tokenizer_type", "hf", "--max_seq_length", str(TOPUP_LEN), "--model_template_type", "base",
               "--num_samples", str(PER_TASK), "--random_seed", str(seed), "--subset", "validation"]
        env = dict(os.environ, PATH=str(Path(c.PIN_PYTHON).parent) + os.pathsep + os.environ.get("PATH", ""))
        env.pop("PYTHONPATH", None)
        with (leaf / f"{task}.log").open("w") as log:
            subprocess.run(cmd, cwd=g.RULER / "scripts/data", env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    n = len(c.read_jsonl(out))
    assert n == PER_TASK, (task, n)
    print("generated", task, flush=True)
    return dict(task=task, seed=seed, items=n)


def cmd_generate(a):
    os.umask(0o077)
    g = ruler()
    rev = subprocess.check_output(["git", "-C", str(g.RULER), "rev-parse", "HEAD"], text=True).strip()
    assert rev == RULER_PIN, rev
    for d in (c.PRIVATE, c.PRIVATE_CACHE, c.GENERATED, c.GENERATED / TOPUP):
        c.private_dir(d)
    with ThreadPoolExecutor(a.jobs) as pool:
        jobs = list(pool.map(generate_one, enumerate(g.TASKS)))
    c.write_private(c.PRIVATE / "ruler_topup_generation.json", dict(
        revision=rev, max_seq_length=TOPUP_LEN, seed_rule="20261228 + 1000 * task index", jobs=jobs,
        working_tree_status=subprocess.check_output(["git", "-C", str(g.RULER), "status", "--porcelain"], text=True).splitlines()))


def generated(root, per_task):
    out = []
    for ti, task in enumerate(ruler().TASKS):
        rows = c.read_jsonl(root / task / "validation.jsonl")
        assert len(rows) == per_task
        out += [(task, i, s) for i, s in enumerate(rows)]
    return out


def round_robin(rows):
    by = {}
    for r in rows:
        by.setdefault(r["task"], []).append(r)
    return [by[t][i] for i in range(max(map(len, by.values()))) for t in ruler().TASKS if i < len(by[t])]


# ------------------------------------------------------------------------------------------------ renders
def render_ruler32k():
    """The unseen 130 problems of Gate 2A-2, token for token."""
    src, g = GATE2A2 / "private/cohorts", ruler()
    caps = g.official_caps()
    for model in MODELS_OF["ruler32k"]:
        old = c.read(src / f"ruler32k_unseen.{model}.json")
        assert len(old) == 130 and Counter(r["task"] for r in old) == {t: 10 for t in g.TASKS}
        assert all(r["budget"] == caps[r["task"]] and r["seed"] == c.SEED for r in old)
        save("ruler32k", model, [row(i, r["id"], r["task"], r["ids"], r["budget"], part="unseen130", prompt_sha256=r["prompt_sha256"]) for i, r in enumerate(old)])
    c.write_private(path_of("ruler32k", "gold"), c.read(src / "ruler32k_unseen.gold.json"))
    return dict(ruler32k=dict(source="results/gate2a2_ruler_long_20261214 ruler32k_unseen", reused_token_for_token=True))


def dg_ids(tok, s):
    """DiffusionGemma's RULER prompt (Gate 2S-2): chat template without thinking, then the empty thought block and the answer prefix."""
    from experiments import gate2s2_cohorts as g2
    c.bind_study()
    return g2.chat_ids(tok, s["input"], False) + tok.encode(DG_OPENER + s.get("answer_prefix", ""), add_special_tokens=False)


def render_ruler128k():
    from experiments import gate1_14_sdar_runtime as rt
    c.bind_study()
    rt.install_compat()
    g, caps, base = ruler(), ruler().official_caps(), ruler().task_base_map()
    toks = {m: tokenizer(m) for m in ("llada", "dg")}
    encode = dict(llada=lambda s: rt.encode(toks["llada"], s["input"], s.get("answer_prefix", "")), dg=lambda s: dg_ids(toks["dg"], s))
    parts = [("orig65", "u128", generated(GATE2A2 / "private/ruler_generated/ruler128k_unseen", PER_TASK)),
             ("topup65", "t128", generated(c.GENERATED / TOPUP, PER_TASK))]
    old = {r["id"]: r for r in c.read(GATE2A2 / "private/cohorts/ruler128k_unseen.llada.json")}
    old_gold, new_gold = c.read(GATE2A2 / "private/cohorts/ruler128k_unseen.gold.json"), {}
    for model in ("llada", "dg"):
        rows = []
        for part, tag, samples in parts:
            mine = round_robin([dict(id=f"{t}/{tag}{i:03d}", task=t, ids=encode[model](s), prompt_sha256=c.hsh(s["input"]), sample=s) for t, i, s in samples])
            for r in mine:
                new_gold[r["id"]] = dict(task_base=base[r["task"]], outputs=r["sample"]["outputs"])
                rows.append(row(len(rows), r["id"], r["task"], r["ids"], caps[r["task"]], part=part, prompt_sha256=r["prompt_sha256"]))
        if model == "llada":                                # the first half must be Gate 2A-2's cohort: same order, tokens and answers
            assert [r["id"] for r in rows[:65]] == list(old) and all(r["ids"] == old[r["id"]]["ids"] and r["budget"] == old[r["id"]]["budget"] for r in rows[:65])
        assert Counter(r["task"] for r in rows) == {t: 10 for t in g.TASKS}
        save("ruler128k_official130", model, rows)
    assert all(new_gold[i] == old_gold[i] for i in old)
    c.write_private(path_of("ruler128k_official130", "gold"), new_gold)
    return dict(ruler128k_official130=dict(source="Gate 2A-2 ruler128k_unseen (65) + pinned generator, base seed 20261228 (65)",
                                           orig65_identical_to_gate2a2=True, generator_revision=RULER_PIN))


_T = {}


def lb_task(job):
    """All items of one LongBench task for one model (worker process)."""
    model, task, first = job
    d = data()
    if model not in _T:
        _T[model] = tokenizer(model)
    tok, (prompts, caps) = _T[model], d.lb_config()
    import zipfile
    with zipfile.ZipFile(d.LB_ZIP) as z:
        name = next(n for n in z.namelist() if Path(n).stem == task and n.endswith(".jsonl") and "/._" not in n)
        items = [json.loads(x) for x in z.read(name).decode().splitlines() if x.strip()]
    raw, cap = lb_raw(model, task), int(caps[task])
    render = (lambda t: d.flat(tok(t).input_ids)) if raw else (lambda t: d.chat(tok, model, d.user(t), True))
    rows, answers = [], {}
    for i, o in enumerate(items):
        ids, n0, cut = d.fit(tok, prompts[task].format(**o), render, c.WINDOW[model] - cap)
        item_id = f"{task}/{o['_id']}"
        rows.append(row(first + i, item_id, task, ids, cap, original=n0, truncated=cut))
        answers[item_id] = dict(answers=list(o["answers"]), all_classes=o.get("all_classes"), length=o["length"])
    return model, task, rows, answers


def lb_raw(model, task):
    """True if the task's prompt is sent as plain text: the official rule for LLaDA, never for SDAR (Stage 1B, Check 3A)."""
    return LB_FORMAT[model] == "official_lb" and task in RAW_TASKS


def render_longbench(jobs):
    d = data()
    first, at = {}, 0
    for t, n in d.TASKS.items():
        first[t], at = at, at + n
    todo = sorted(((m, t, first[t]) for m in MODELS_OF["longbench_v1"] for t in d.TASKS), key=lambda j: -d.TASKS[j[1]])
    out, answers = {m: {} for m in MODELS_OF["longbench_v1"]}, {}
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        for model, task, rows, gold_ in pool.map(lb_task, todo):
            out[model][task] = rows
            answers.update(gold_)
    for model, tasks in out.items():
        rows = [r for t in d.TASKS for r in tasks[t]]
        assert len(rows) == 3750 and [r["idx"] for r in rows] == list(range(3750)) and {t: len(x) for t, x in tasks.items()} == d.TASKS
        assert len({r["id"] for r in rows}) == 3750 and all(len(r["ids"]) + r["budget"] <= c.WINDOW[model] for r in rows)
        save("longbench_v1", model, rows)
    c.write_private(path_of("longbench_v1", "gold"), answers)
    return dict(longbench_v1=dict(source=dict(zip(("dataset", "revision", "file"), d.SOURCES["longbench_v1"])), prompt_format=LB_FORMAT, raw_tasks=RAW_TASKS,
                                  same_tokens_as_stage0_probe=probe_check("longbench_v1", out)))


def lcb_rows():
    rows = c.read_jsonl(STAGE0 / "private/data/lcb_test6.jsonl")
    assert len(rows) == 175 and len({r["question_id"] for r in rows}) == 175
    dates = [str(r["contest_date"])[:10] for r in rows]
    assert (min(dates), max(dates)) == ("2025-01-04", "2025-04-06"), (min(dates), max(dates))
    return rows


def render_short():
    d = data()
    math, code, out = d.math500(), lcb_rows(), {}
    assert len(math) == 500 and len({r["unique_id"] for r in math}) == 500
    for model in ("sdar", "llada"):
        tok = tokenizer(model)
        rows = [row(i, r["unique_id"], f"level{r['level']}", d.chat(tok, model, d.user(r["problem"] + "\n" + d.BOXED), True), c.MATH_CAP[model]) for i, r in enumerate(math)]
        save("math500", model, rows)
        out.setdefault("math500", {})[model] = rows
        if model == "llada":
            rows = [row(i, r["question_id"], r["difficulty"], d.chat(tok, model, d.lcb_messages(r), True), c.LCB_CAP[model]) for i, r in enumerate(code)]
            save("lcb_v6", model, rows)
            out["lcb_v6"] = {model: rows}
    c.write_private(path_of("math500", "gold"), {r["unique_id"]: dict(answer=r["answer"], level=int(r["level"])) for r in math})
    return dict(math500=dict(source=dict(zip(("dataset", "revision", "file"), d.SOURCES["math500"])), same_tokens_as_stage0_probe=probe_check("math500", out["math500"])),
                lcb_v6=dict(source=dict(dataset=d.SOURCES["livecodebench"][0], file="test6.jsonl", contest_dates=["2025-01-04", "2025-04-06"]),
                            same_tokens_as_stage0_probe=probe_check("lcb_v6", out["lcb_v6"])))


def probe_check(cohort, rendered):
    """Compare with the items that Stage 0 rendered from the same data. Truncated LongBench items may differ: Stage 0 kept 64 more tokens free."""
    out = {}
    for model, rows in rendered.items():
        rows = {r["id"]: r for r in ([x for t in rows.values() for x in t] if isinstance(rows, dict) else rows)}
        same = compared = 0
        for name in {"longbench_v1": ("lbv1", "lbv1_raw"), "math500": ("math",), "lcb_v6": ("lcb",)}[cohort]:
            for r in c.read(STAGE0 / f"private/cohorts/{name}.{model}.json"):
                mine = rows.get(r["id"])
                if mine is None or r["truncated"] or mine["truncated"] or (cohort == "longbench_v1" and lb_raw(model, r["task"]) != (name == "lbv1_raw")):
                    continue
                compared += 1
                same += mine["ids"] == r["ids"]
        assert compared and same == compared, (cohort, model, same, compared)
        out[model] = dict(compared=compared, identical=same)
    return out


def cmd_render(a):
    os.umask(0o077)
    c.tripwire()
    steps = dict(ruler32k=render_ruler32k, ruler128k=render_ruler128k, longbench=lambda: render_longbench(a.jobs), short=render_short)
    for name in a.only or steps:
        for cohort, rec in steps[name]().items():
            c.write_private(c.PRIVATE / f"render_{cohort}.json", rec)
            print("rendered", cohort, flush=True)


# ------------------------------------------------------------------------------------------------ duplicate check and manifest
def duplicates():
    """SHA-256 of the 65 new problems (text and token ids) against each other, the first 65, and every earlier RULER set on disk."""
    from experiments import gate2a2_ruler_runner as r22
    c.bind_study()
    rows = {m: c.read(path_of("ruler128k_official130", m)) for m in ("llada", "dg")}
    new = [r for r in rows["llada"] if r["split_part"] == "topup65"]
    prompts = {r["prompt_sha256"] for r in new}
    ids = {c.hsh(json.dumps(r["ids"])) for m in rows for r in rows[m] if r["split_part"] == "topup65"}
    orig = {r["prompt_sha256"] for r in rows["llada"] if r["split_part"] == "orig65"}
    assert len(new) == 65 and len(prompts) == 65 and len(orig) == 65 and len(ids) == 130
    base = r22.prior_sources

    def sources():
        src = [s for s in base() if c.STUDY not in Path(s[1]).parents]
        return src + [(f"gate2a2_generated:{p.parent.parent.name}/{p.parent.name}", p, "jsonl", "input") for p in sorted((GATE2A2 / "private/ruler_generated").glob("*/*/validation.jsonl"))]
    r22.prior_sources = sources
    try:
        prior = r22.prior_hashes()
    finally:
        r22.prior_sources = base
    missing = sorted(n for n, p in prior.items() if not p["available"])
    hits = {n: len(prompts & p["prompt"]) + len(ids & p["ids"]) for n, p in prior.items() if p["available"]}
    sealed = r22.inventory_hex(c.read(ruler().SEALED_INVENTORY))
    r32 = {r["prompt_sha256"] for m in ("sdar", "llada") for r in c.read(path_of("ruler32k", m))}
    rec = dict(new_items=65, distinct_prompts=len(prompts), overlap_with_orig65=len(prompts & orig), overlap_with_ruler32k=len(prompts & r32),
               earlier_sets_checked=len(hits), earlier_items_checked=sum(p["n"] for p in prior.values() if p["available"]), overlap_with_earlier_sets=sum(hits.values()),
               earlier_sets_not_on_this_host=missing, overlap_with_hashes_in_the_sealed_inventory=len((prompts | ids) & sealed),
               hash="SHA-256 of the prompt text, and of the token ids under both tokenizers")
    assert not any(rec[x] for x in ("overlap_with_orig65", "overlap_with_ruler32k", "overlap_with_earlier_sets", "overlap_with_hashes_in_the_sealed_inventory"))
    assert all(p in hits and prior[p]["n"] for p in hits)
    return rec


def dist(v):
    v = sorted(v)
    q = lambda p: v[min(len(v) - 1, int(p * (len(v) - 1) + .5))]
    return dict(min=v[0], p50=q(.5), p90=q(.9), max=v[-1], mean=round(sum(v) / len(v), 1))


def cmd_manifest(a):
    os.umask(0o022)
    c.tripwire(allow_exposed_4k=True)
    pub = {}
    for cohort, models in MODELS_OF.items():
        info = dict(c.read(c.PRIVATE / f"render_{cohort}.json"), models={})
        for model in models:
            rows = c.read(path_of(cohort, model))
            tasks = list(dict.fromkeys(r["task"] for r in rows))
            rec = dict(items=len(rows), file_sha256=c.sha(path_of(cohort, model)), item_order_sha256=c.hsh("\n".join(r["id"] for r in rows)),
                       prompt_tokens=dist([len(r["ids"]) for r in rows]), middle_truncated=sum(r["truncated"] for r in rows),
                       tasks={t: dict(items=sum(r["task"] == t for r in rows), max_new_tokens=sorted({r["budget"] for r in rows if r["task"] == t}),
                                      prompt_tokens=dist([len(r["ids"]) for r in rows if r["task"] == t]), middle_truncated=sum(r["truncated"] for r in rows if r["task"] == t)) for t in tasks},
                       parts=dict(Counter(r["split_part"] for r in rows)), longest_prompt_plus_output=max(len(r["ids"]) + r["budget"] for r in rows), window=c.WINDOW[model])
            rec["items_over_the_window"] = sum(len(r["ids"]) + r["budget"] > c.WINDOW[model] for r in rows)
            if model == "dg":
                over = lambda extra: {p: sum(len(r["ids"]) + r["budget"] + extra > c.WINDOW["dg"] for r in rows if r["split_part"] == p) for p in ("orig65", "topup65")}
                rec.update(items_over_the_window_by_part=over(0), items_over_the_window_with_512_reserve_by_part=over(DG_LOOKAHEAD),
                           note="for Lease 3; not truncated. The problems were sized with LLaDA's tokenizer, and DiffusionGemma's needs more tokens for the same text")
            info["models"][model] = rec
        orders = {m["item_order_sha256"] for m in info["models"].values()}
        info["same_items_and_order_for_all_models"] = len(orders) == 1
        assert len(orders) == 1
        pub[cohort] = info
    pub["ruler128k_official130"]["duplicate_check"] = duplicates()
    caps = data().lb_config()[1]
    lb = pub["longbench_v1"]["models"]
    assert all(v["max_new_tokens"] == [int(caps[t])] for m in lb for t, v in lb[m]["tasks"].items())
    for cohort, n in (("ruler32k", 130), ("ruler128k_official130", 130), ("longbench_v1", 3750), ("math500", 500), ("lcb_v6", 175)):
        assert all(m["items"] == n for m in pub[cohort]["models"].values()), cohort
    c.write_public(c.MANIFEST, c.scrub_paths(dict(
        gate=c.GATE, decision=c.DECISION, utc=c.utc(), **c.git_identity(), cohorts=pub, request_seed=c.SEED, subsampling="none: every official item is used",
        privacy="counts, lengths and hashes only; prompts, answers and token ids stay in private/", files_opened=c.tripwire_record())), exist_ok=True)
    print(json.dumps({x: {m: (v["items"], v["prompt_tokens"]["p50"], v["prompt_tokens"]["max"], v["middle_truncated"], v["items_over_the_window"]) for m, v in r["models"].items()} for x, r in pub.items()}))
    print(json.dumps(pub["ruler128k_official130"]["duplicate_check"], indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("generate", "render", "manifest"))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--only", nargs="*", choices=("ruler32k", "ruler128k", "longbench", "short"))
    a = p.parse_args()
    dict(generate=cmd_generate, render=cmd_render, manifest=cmd_manifest)[a.cmd](a)
