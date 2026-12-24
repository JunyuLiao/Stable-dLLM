"""Gate 5 Stage 0 (D-104) Phase A, CPU only: official dataset audit, prompt lengths, chat templates and the probe cohorts.

``audit``   exact official item counts, LiveCodeBench windows, and LongBench v1 prompt lengths of all 3,750 items under the
            three tokenizers (official templates; middle truncation to each model's window).
``render``  the fixed probe items (label-free selection) as token ids in mode-0700 ``private/``; the public manifest has
            counts, lengths, hashes only.

Prompts. MATH-500 / AIME: problem + the usual "reason step by step ... \\boxed{}" line. LiveCodeBench: ``lcb_runner``'s generic system
message and question template. LongBench v1: ``dataset2prompt.json`` and ``dataset2maxlen.json``; ``lbv1`` puts all 16 tasks in the
chat template, ``lbv1_raw`` repeats the six tasks that the official ``pred.py`` sends without a chat template.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
from collections import Counter  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import zipfile  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage0_common as c  # noqa: E402

LB = REPO / "reference/LongBench/LongBench"
LB_ZIP = next(iter(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--THUDM--LongBench/snapshots/*/data.zip"))), "")
LCB_PARQUET = os.path.expanduser("~/.cache/huggingface/hub/datasets--livecodebench--code_generation_lite/snapshots/"
                                 "c52cd175916e995019dcd848d1054b419d2e70b5/release_v6/*.parquet")
TASKS = {"narrativeqa": 200, "qasper": 200, "multifieldqa_en": 150, "hotpotqa": 200, "2wikimqa": 200, "musique": 200,
         "gov_report": 200, "qmsum": 200, "multi_news": 200, "trec": 200, "triviaqa": 200, "samsum": 200,
         "passage_count": 200, "passage_retrieval_en": 200, "lcc": 500, "repobench-p": 500}
RAW_TASKS = ("trec", "triviaqa", "samsum", "lcc", "repobench-p")   # official pred.py: no chat prompt (its sixth, lsht, is Chinese)
SOURCES = {
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test.jsonl"),
    "aime24": ("HuggingFaceH4/aime_2024", "2fe88a2f1091d5048c0f36abc874fb997b3dd99a", "train parquet"),
    "aime24_check": ("math-ai/aime24", "83a7f387baaa524a8bda0022eac0541582297103", "test parquet"),
    "aime25": ("MathArena/aime_2025", "c94da77eb22bbd6439e62a323bec18493a421302", "train parquet"),
    "aime25_check": ("math-ai/aime25", "563bb8404243c5f09de6ec262f2db674fe5bce9b", "test.jsonl"),
    "livecodebench": ("livecodebench/code_generation_lite", "c52cd175916e995019dcd848d1054b419d2e70b5", "release_v6"),
    "longbench_v1": ("THUDM/LongBench", "5e628be450b7e67fb7ae6e201bd6d8f7056f7672", "data.zip")}
BOXED = "Please reason step by step, and put your final answer within \\boxed{}."


# ================================================================================================ sources
def jl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def pq(path, columns=None):
    import pyarrow.parquet as p
    return p.read_table(path, columns=columns).to_pylist()


def math500():
    return jl(c.DATA / "math500.jsonl")


def aime(year):
    """30 official problems of one year in source file order: id, problem, integer answer."""
    c.sealed_guard(f"aime{year}")
    assert year in (24, 25)
    if year == 24:
        return [dict(id=f"aime24/{i:02d}", problem=r["problem"], answer=str(int(r["answer"])), number=r["url"].rstrip("/").split("_")[-1],
                     paper="II" if "AIME_II" in r["url"] else "I") for i, r in enumerate(pq(c.DATA / "aime24_h4.parquet"))]
    return [dict(id=f"aime25/{i:02d}", problem=r["problem"], answer=str(int(r["answer"])), number=str((int(r["problem_idx"]) - 1) % 15 + 1),
                 paper="I" if int(r["problem_idx"]) <= 15 else "II") for i, r in enumerate(pq(c.DATA / "aime25_matharena.parquet"))]


def lcb(columns=("question_id", "contest_date", "platform", "difficulty", "starter_code")):
    rows = [r for f in sorted(glob.glob(LCB_PARQUET)) for r in pq(f, list(columns))]
    for r in rows:
        r["contest_date"] = str(r["contest_date"])[:10]
    return rows


def longbench():
    with zipfile.ZipFile(LB_ZIP) as z:
        names = {Path(n).stem: n for n in z.namelist() if n.endswith(".jsonl") and "/._" not in n}
        return {t: [json.loads(x) for x in z.read(names[t]).decode().splitlines() if x.strip()] for t in TASKS}


def lb_config():
    return json.loads((LB / "config/dataset2prompt.json").read_text()), json.loads((LB / "config/dataset2maxlen.json").read_text())


# ================================================================================================ prompts and templates
def tokenizers():
    from transformers import AutoTokenizer
    from experiments import gate2a1_common as a1
    from experiments import gate2s2_common as s2
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_MODULES_CACHE=str(c.PRIVATE_CACHE / "hf_modules"))
    return dict(sdar=AutoTokenizer.from_pretrained(str(a1.SDAR_DIR), trust_remote_code=True),
                llada=AutoTokenizer.from_pretrained(str(a1.LLADA_DIR), trust_remote_code=True),
                dg=AutoTokenizer.from_pretrained(str(s2.MODEL), local_files_only=True))


def flat(ids):
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    return list(ids[0] if ids and isinstance(ids[0], list) else ids)


DG_EMPTY_THOUGHT = "<|channel>thought\n<channel|>"


def chat(tok, model, messages, thinking):
    """Official chat template. SDAR / DiffusionGemma take ``enable_thinking``; LLaDA2.2 has a no-think template only. The
    non-thinking DiffusionGemma prompt ends with an empty thought block (the rule of Gates 2E / 2J)."""
    kw = {} if model == "llada" else dict(enable_thinking=thinking)
    ids = flat(tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, **kw))
    if model == "dg" and not thinking:
        ids += list(tok.encode(DG_EMPTY_THOUGHT, add_special_tokens=False))
    return ids


def fit(tok, text, render, limit):
    """Official middle truncation: when the prompt does not fit, keep the first and last halves of its raw tokens."""
    ids = render(text)
    if len(ids) <= limit:
        return ids, len(ids), False
    raw, n0 = tok.encode(text, add_special_tokens=False), len(ids)
    budget = limit - (n0 - len(raw)) - 8
    for _ in range(32):
        half = budget // 2
        ids = render(tok.decode(raw[:half], skip_special_tokens=True) + tok.decode(raw[-half:], skip_special_tokens=True))
        if len(ids) <= limit:
            return ids, n0, True
        budget -= max(8, len(ids) - limit + 8)
    raise ValueError("middle truncation did not fit")


def user(text):
    return [{"role": "user", "content": text}]


def lcb_prompt_module():
    """The official prompt module opens its few-shot files relative to the LiveCodeBench root, so import it from there."""
    root, cwd = str(REPO / "reference/LiveCodeBench"), os.getcwd()
    if root not in sys.path:
        sys.path.append(root)
    os.chdir(root)
    try:
        from lcb_runner.prompts import code_generation as g
    finally:
        os.chdir(cwd)
    return g.PromptConstants, g.get_generic_question_template_answer


def lcb_messages(r):
    from types import SimpleNamespace
    PromptConstants, get_generic_question_template_answer = lcb_prompt_module()
    q = SimpleNamespace(question_content=r["question_content"], starter_code=r["starter_code"] or "")
    return [{"role": "system", "content": PromptConstants.SYSTEM_MESSAGE_GENERIC}] + user(get_generic_question_template_answer(q))


# ================================================================================================ audit
def dist(v):
    v = sorted(v)
    q = lambda p: v[min(len(v) - 1, int(p * (len(v) - 1) + .5))]
    return dict(min=v[0], p25=q(.25), p50=q(.5), p75=q(.75), p90=q(.9), max=v[-1], mean=round(sum(v) / len(v), 1))


_T = {}


def _lens(task):
    """(task, model -> raw prompt chat lengths, in file order) of one task; worker process."""
    if not _T:
        _T.update(tokenizers())
    prompts, _ = lb_config()
    with zipfile.ZipFile(LB_ZIP) as z:
        name = next(n for n in z.namelist() if Path(n).stem == task and n.endswith(".jsonl") and "/._" not in n)
        texts = [prompts[task].format(**json.loads(x)) for x in z.read(name).decode().splitlines() if x.strip()]
    return task, {m: [len(chat(_T[m], m, user(t), False)) if m == "dg" else len(chat(_T[m], m, user(t), True)) for t in texts]
                  for m in c.MODELS}


def lcb_windows():
    rows, ids = lcb(), {}
    for v in (5, 6):
        with open(c.DATA / f"lcb_test{v}.jsonl") as f:
            ids[v] = {json.loads(x)["question_id"] for x in f if x.strip()}

    def desc(sel):
        d = [r["contest_date"] for r in sel]
        return dict(problems=len(sel), **{x: sum(r["difficulty"] == x for r in sel) for x in ("easy", "medium", "hard")},
                    first_contest=min(d), last_contest=max(d), platforms=dict(Counter(r["platform"] for r in sel)))
    since = [r for r in rows if r["contest_date"] >= "2024-08-01"]
    v6 = [r for r in rows if r["question_id"] in ids[6]]
    v5 = [r for r in rows if r["question_id"] not in ids[6]]
    return dict(
        release_v6_total=desc(rows), release_v5_total=desc(v5),
        release_v6_increment=dict(desc(v6), file="test6.jsonl"), release_v5_increment=dict(desc([r for r in rows if r["question_id"] in ids[5]]), file="test5.jsonl"),
        release_v5_since_2024_08=desc([r for r in v5 if r["contest_date"] >= "2024-08-01"]),
        release_v6_since_2024_08=desc(since),
        dates_2024_08_01_to_2025_01_31=desc([r for r in since if r["contest_date"] < "2025-02-01"]),
        dates_2024_08_01_to_2025_02_28=desc([r for r in since if r["contest_date"] < "2025-03-01"]),
        note="release files are cumulative increments; the increment of a release is not a date window")


def cmd_audit(args):
    from concurrent.futures import ProcessPoolExecutor
    os.umask(0o077)
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    m = math500()
    a24, a25 = aime(24), aime(25)
    chk24 = pq(c.DATA / "aime24_mathai.parquet")
    chk25 = jl(c.DATA / "aime25_mathai.jsonl")
    sol = lambda s: str(int(re.findall(r"\d+", s)[-1]))
    a24b, a25b = {norm(r["problem"])[:60]: sol(r["solution"]) for r in chk24}, [str(int(r["answer"])) for r in chk25]
    agree24 = sum(a24b.get(norm(r["problem"])[:60]) == r["answer"] for r in a24)
    texts = {norm(r["problem"]) for r in a24 + a25}
    lb = longbench()
    with ProcessPoolExecutor(args.workers) as pool:
        lens = dict(pool.map(_lens, TASKS))
    c.write_private(c.PRIVATE / "lbv1_lengths.json", lens)
    _, maxlen = lb_config()
    hist = {}
    for model in c.MODELS:
        allv = [x for t in TASKS for x in lens[t][model]]
        cut = sum(x > c.WINDOW[model] - int(maxlen[t]) - c.RESERVE[model] for t in TASKS for x in lens[t][model])
        hist[model] = dict(all=dict(dist(allv), n=len(allv), over_32k_pct=round(100 * sum(x > 32768 for x in allv) / len(allv), 2),
                                    middle_truncated=cut, middle_truncated_pct=round(100 * cut / len(allv), 2)),
                           per_task={t: dict(dist(lens[t][model]), over_32k_pct=round(100 * sum(x > 32768 for x in lens[t][model]) / len(lens[t][model]), 2))
                                     for t in TASKS})
    counts = {t: len(lb[t]) for t in TASKS}
    rec = dict(
        gate=c.GATE, decision=c.DECISION, utc=c.utc(), **c.git_identity(), sources={a: dict(dataset=b[0], revision=b[1], file=b[2]) for a, b in SOURCES.items()},
        math500=dict(items=len(m), unique_ids=len({r["unique_id"] for r in m}), levels={str(a): b for a, b in sorted(Counter(r["level"] for r in m).items())},
                     official=len(m) == 500),
        aime=dict(aime_2024=len(a24), aime_2025=len(a25), total=len(a24) + len(a25), distinct_problem_texts=len(texts),
                  answers_agree_with_second_source=dict(aime_2024=agree24, aime_2025=sum(r["answer"] in a25b for r in a25), aime_2025_same_multiset=sorted(a25b) == sorted(r["answer"] for r in a25)),
                  aime26="not opened; separate by contest year, so no text comparison was made"),
        livecodebench=lcb_windows(),
        longbench_v1=dict(tasks=counts, total=sum(counts.values()), matches_expected=counts == TASKS, output_caps={t: int(maxlen[t]) for t in TASKS},
                          windows=c.WINDOW, prompt_tokens=hist, official_no_chat_template_tasks=list(RAW_TASKS),
                          zip_sha256=hashlib.sha256(Path(LB_ZIP).read_bytes()).hexdigest()))
    c.write_public(c.FINAL / "dataset_audit.json", rec, exist_ok=True)
    print(json.dumps({a: rec[a] for a in ("math500", "aime", "livecodebench")}, indent=1))
    print(json.dumps({m: hist[m]["all"] for m in hist}, indent=1), rec["longbench_v1"]["total"])


# ================================================================================================ probe cohorts
def pick(rows, key, n, tag):
    return sorted(rows, key=lambda r: c.hsh(f"{c.SEED}|{tag}|{r[key]}"))[:n]


def interleave(groups):
    return [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]


def cmd_render(args):
    os.umask(0o077)
    for d in (c.PRIVATE, c.PRIVATE_CACHE, c.RENDERED):
        c.private_dir(d)
    toks = tokenizers()
    prompts, maxlen = lb_config()
    lens, lb = c.read(c.PRIVATE / "lbv1_lengths.json"), longbench()
    m = math500()
    sel = interleave([pick([r for r in m if int(r["level"]) == lv], "unique_id", 5, f"math{lv}") for lv in range(1, 6)])
    items = {"math": [dict(id=r["unique_id"], stratum=f"level{r['level']}", msgs=user(r["problem"] + "\n" + BOXED), gold=dict(answer=r["answer"])) for r in sel]}
    a = interleave([aime(24)[:5], aime(25)[:5]])                     # the handoff's rule: the first five of each year
    items["aime"] = [dict(id=r["id"], stratum=r["id"][:6], problem_number=int(r["number"]), msgs=user(r["problem"] + "\n" + BOXED), gold=dict(answer=r["answer"])) for r in a]
    full = lcb(("question_id", "contest_date", "platform", "difficulty", "starter_code", "question_content", "public_test_cases",
                "private_test_cases", "metadata"))
    win = [r for r in full if r["contest_date"] >= "2024-08-01"]
    with open(c.DATA / "lcb_test6.jsonl") as f:
        inc6 = {json.loads(x)["question_id"] for x in f if x.strip()}
    sel = interleave([pick([r for r in win if r["difficulty"] == d], "question_id", 5, f"lcb{d}") for d in ("easy", "medium", "hard")])
    items["lcb"] = [dict(id=r["question_id"], stratum=r["difficulty"], in_v6_increment=r["question_id"] in inc6, msgs=lcb_messages(r),
                         gold={x: r[x] for x in ("public_test_cases", "private_test_cases", "metadata")}) for r in sel]
    del full, win
    rows = []
    for t in TASKS:                                                  # label-free: the median-length item of each task
        order = sorted(range(len(lb[t])), key=lambda i: (lens[t]["sdar"][i], i))
        o = lb[t][order[(len(order) - 1) // 2]]
        rows.append(dict(id=f"{t}/{o['_id']}", stratum=t, text=prompts[t].format(**o), cap=int(maxlen[t]),
                         gold=dict(answers=list(o["answers"]), all_classes=o.get("all_classes"), length=o["length"])))
    items["lbv1"], items["lbv1_raw"] = rows, [r for r in rows if r["stratum"] in RAW_TASKS]
    pub = dict(gate=c.GATE, utc=c.utc(), **c.git_identity(), selection=dict(
        math="5 per level by SHA-256 rank of the item id (seed 42)", aime="first five of each year in source file order (handoff rule)",
        lcb="5 per difficulty by SHA-256 rank among release_v6 problems with contest date from 2024-08-01", lbv1="the median-length item of each task (SDAR tokenizer)",
        lbv1_raw="the same items of the five English/code tasks that official pred.py sends without a chat template"), panels={})
    for panel in c.PANELS:
        pub["panels"][panel] = {}
        for model in c.MODELS:
            out = []
            for i, r in enumerate(items[panel]):
                cap = r["cap"] if "cap" in r else c.CAPS[panel][model]
                if panel == "aime" and model == "llada" and i >= 5:
                    break
                tok, limit = toks[model], c.WINDOW[model] - cap - c.RESERVE[model]
                if panel == "lbv1_raw":
                    ids, n0, cut = fit(tok, r["text"], lambda t: flat(tok(t).input_ids), limit)
                elif panel == "lbv1":
                    ids, n0, cut = fit(tok, r["text"], lambda t: chat(tok, model, user(t), model != "dg"), limit)
                else:
                    ids, cut = chat(tok, model, r["msgs"], True), False
                    n0 = len(ids)
                    assert n0 <= limit
                out.append(dict(id=r["id"], _idx=i, item_key=c.item_key(panel, r["id"]), panel=panel, task=r["stratum"], stratum=r["stratum"], budget=cap,
                                max_tokens=cap, seed=c.SEED, ids=ids, prompt=f"{panel}:{i}", answer_prefix="", original_tokens=n0, truncated=cut,
                                input_sha256=c.hsh(json.dumps(ids)), **{x: r[x] for x in ("problem_number", "in_v6_increment") if x in r}))
            data = json.dumps(out).encode()
            path = c.RENDERED / f"{panel}.{model}.json"
            path.write_bytes(data)
            path.chmod(0o600)
            pub["panels"][panel][model] = dict(n=len(out), file_sha256=hashlib.sha256(data).hexdigest(), strata=dict(Counter(r["stratum"] for r in out)),
                                               prompt_tokens=dist([len(r["ids"]) for r in out]), truncated=sum(r["truncated"] for r in out),
                                               cap=sorted({r["budget"] for r in out}), item_keys=[r["item_key"] for r in out])
        c.write_private(c.RENDERED / f"{panel}.gold.json", {r["id"]: r["gold"] for r in items[panel]})
    pub["lcb_in_v6_increment"] = sum(r["in_v6_increment"] for r in items["lcb"])
    pub["aime_problem_numbers"] = {y: [r["problem_number"] for r in items["aime"] if r["stratum"] == y] for y in ("aime24", "aime25")}
    pub["templates"] = templates(toks)
    c.write_public(c.STUDY / "cohorts/probe_manifest.json", pub, exist_ok=True)
    print(json.dumps({p: {m: (v["n"], v["prompt_tokens"]["min"], v["prompt_tokens"]["p50"], v["prompt_tokens"]["max"], v["truncated"]) for m, v in x.items()} for p, x in pub["panels"].items()}))
    print(json.dumps(pub["templates"], indent=1), pub["aime_problem_numbers"], pub["lcb_in_v6_increment"])


def templates(toks):
    """What each chat template does with the thinking switch, on a neutral one-line prompt."""
    msg, out = user("What is 2 + 2?"), {}
    text = lambda m, th: toks[m].decode(chat(toks[m], m, msg, th), skip_special_tokens=False)
    s_on, s_off = text("sdar", True), text("sdar", False)
    default = toks["sdar"].decode(flat(toks["sdar"].apply_chat_template(msg, add_generation_prompt=True, tokenize=True)))
    out["sdar"] = dict(thinking_on_equals_default=s_on == default, opens_think_tag=s_on.rstrip().endswith("<think>"), thinking_off_adds_empty_block="</think>" in s_off,
                       think_tag_is_one_token=len(toks["sdar"].encode("<think>", add_special_tokens=False)) == 1, sampling="greedy, threshold 0.9 (locked since Gate 1.14)",
                       model_card="documents no thinking mode for the Chat checkpoint; its AIME numbers are for SDAR-Sci")
    d_on, d_off = text("dg", True), text("dg", False)
    out["dg"] = dict(thinking_on_flag="<|think|>" in d_on, thinking_off_flag="<|think|>" in d_off, thinking_off_ends_with_empty_thought=d_off.endswith(DG_EMPTY_THOUGHT),
                     sampling="native sampler, temperature 1.0")
    l_ = text("llada", True)
    out["llada"] = dict(think_tag_in_prompt="<think>" in l_, template="official no-think template", sampling="greedy, threshold 0.5, editing threshold 0 (model card)",
                        model_card_output_length=32768, probe_cap=8192)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("audit", "render"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    dict(audit=cmd_audit, render=cmd_render)[a.cmd](a)
