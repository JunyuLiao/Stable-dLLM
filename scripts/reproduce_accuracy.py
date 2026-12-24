"""Accuracy of Stable-dLLM and dense attention under each model's own sampler, with the official metrics.

    python scripts/reproduce_accuracy.py --model sdar --checkpoint PATH --benchmark ruler --data data/ruler/32768
    python scripts/reproduce_accuracy.py --model diffusiongemma --benchmark longbench-v2 --method dense

Benchmarks: ``ruler``, ``longbench`` (v1), ``longbench-v2``, ``graphwalks`` and ``humaneval``. ``scripts/run_all.sh`` downloads
and prepares the data. Generated text stays in memory; the output file holds scores and step counts only.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_dllm import StableDLLMConfig                                                                   # noqa: E402

THINKING = {"longbench-v2", "graphwalks", "humaneval"}
"""Benchmarks on which DiffusionGemma thinks before it answers."""
RULER_TOKENS = {"niah": 128, "vt": 30, "cwe": 120, "fwe": 50, "qa": 32}


@dataclass
class Sample:
    id: str
    task: str
    prompt: str
    max_new: int
    score: Callable[[str], float]
    """Maps the final answer text to a score in ``[0, 100]``."""
    answer_prefix: str = ""


# ---------------------------------------------------------------------------------------------------------- benchmarks
def ruler(args) -> list[Sample]:
    """Files written by RULER's ``prepare.py``: ``<data>/<task>/validation.jsonl``."""
    samples = []
    for path in sorted(Path(args.data).glob("*/validation.jsonl")):
        task = path.parent.name
        for i, line in enumerate(path.read_text().splitlines()):
            row = json.loads(line)
            refs, any_match = [str(r) for r in row["outputs"]], task.startswith("qa")

            def score(text, refs=refs, any_match=any_match):
                hits = [r.lower() in text.lower() for r in refs]
                return 100. * (max(hits) if any_match else sum(hits) / len(hits))
            samples.append(Sample(f"{task}/{i}", task, row["input"], RULER_TOKENS[task.split("_")[0]], score,
                                  row.get("answer_prefix", "")))
    return samples


def longbench(args) -> list[Sample]:
    """LongBench v1 with the prompts, output limits and metrics of a checkout of the official repository."""
    root, rows = Path(args.longbench_repo) / "LongBench", defaultdict(list)
    spec = importlib.util.spec_from_file_location("longbench_metrics", root / "metrics.py")
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    tree = ast.parse((root / "eval.py").read_text())
    table = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "dataset2metric")
    metric = {k.value: getattr(metrics, v.id) for k, v in zip(table.value.keys, table.value.values)}
    prompts, limits = (json.loads((root / "config" / f"dataset2{x}.json").read_text()) for x in ("prompt", "maxlen"))
    for task in args.tasks or sorted(metric):
        for line in (Path(args.data) / f"{task}.jsonl").read_text().splitlines():
            rows[task].append(json.loads(line))

    def scorer(task, row):
        def score(text):
            if task in ("trec", "triviaqa", "samsum", "lsht"):
                text = text.lstrip("\n").split("\n")[0]
            return 100. * max(metric[task](text, a, all_classes=row["all_classes"]) for a in row["answers"])
        return score
    return [Sample(f"{t}/{r['_id']}", t, prompts[t].format(**r), limits[t], scorer(t, r)) for t in rows for r in rows[t]]


def longbench_v2(args) -> list[Sample]:
    """LongBench-v2 with the official zero-shot prompt and answer parser."""
    from datasets import load_dataset
    template = (Path(args.longbench_repo) / "prompts" / "0shot.txt").read_text()

    def scorer(gold):
        def score(text):
            text = text.replace("*", "")
            found = re.search(r"The correct answer is \(([A-D])\)", text) or re.search(r"The correct answer is ([A-D])", text)
            return 100. * bool(found and found.group(1) == gold)
        return score
    samples = []
    for row in load_dataset(args.data or "THUDM/LongBench-v2", split="train"):
        fields = dict(DOC=row["context"], Q=row["question"], C_A=row["choice_A"], C_B=row["choice_B"],
                      C_C=row["choice_C"], C_D=row["choice_D"])
        prompt = re.sub(r"\$(DOC|Q|C_[ABCD])\$", lambda m: fields[m[1]].strip(), template)
        samples.append(Sample(row["_id"], row["domain"], prompt, 8192 if args.model == "diffusiongemma" else 128,
                              scorer(row["answer"])))
    return samples


def graphwalks(args) -> list[Sample]:
    """OpenAI GraphWalks, scored by the F1 of the node list on the last line."""
    from datasets import load_dataset

    def scorer(nodes):
        def score(text):
            line = text.rsplit("\n", 1)[-1]
            found = re.search(r"\[.*\]", line) if "Final Answer:" in line else None
            if found is None:
                return 0.
            predicted = {n.strip() for n in found[0].strip("[]").split(",") if n.strip()}
            total = len(predicted) + len(nodes)
            return 100. * (2 * len(predicted & nodes) / total if total else 1.)
        return score
    rows = load_dataset(args.data or "openai/graphwalks", split="train")
    return [Sample(str(i), r["problem_type"], r["prompt"], 8192, scorer(set(r["answer_nodes"])))
            for i, r in enumerate(rows)]


def humaneval(args) -> list[Sample]:
    """HumanEval; programs run in the official ``human-eval`` sandbox. Read its safety notes before you enable it."""
    from human_eval.data import read_problems
    from human_eval.execution import check_correctness
    instruction = ("Complete the following Python function. Return only valid Python code containing the complete function, "
                   "without Markdown fences.\n\n")

    def scorer(problem):
        def score(text):
            fences = re.findall(r"```(?:py\w*)?[ \t]*\n(.*?)```", text, re.S | re.I)
            for body in fences or [text]:
                try:
                    names = {n.name for n in ast.parse(body.strip()).body if isinstance(n, ast.FunctionDef)}
                except (SyntaxError, ValueError):
                    continue
                if problem["entry_point"] in names:
                    return 100. * check_correctness(problem, "\n" + body.strip() + "\n", 3.0)["passed"]
            return 0.
        return score
    limit = 8192 if args.model == "diffusiongemma" else 1024                          # DiffusionGemma thinks first
    problems = read_problems(args.data) if args.data else read_problems()
    return [Sample(k, "humaneval", instruction + p["prompt"], limit, scorer(p)) for k, p in problems.items()]


BENCHMARKS = {"ruler": ruler, "longbench": longbench, "longbench-v2": longbench_v2, "graphwalks": graphwalks,
              "humaneval": humaneval}


# -------------------------------------------------------------------------------------------------------------- models
def chat(tokenizer, text: str, **kwargs) -> list[int]:
    """Token ids of a single user turn with the model's official chat template."""
    ids = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True,
                                        **kwargs)
    ids = getattr(ids, "input_ids", ids)
    return list(ids[0] if ids and isinstance(ids[0], list) else ids)


def fit(tokenizer, text: str, limit: int, **kwargs) -> list[int]:
    """Encode a prompt; if it is too long, drop tokens from the middle as LongBench does."""
    ids = chat(tokenizer, text, **kwargs)
    if len(ids) <= limit:
        return ids
    raw = tokenizer.encode(text, add_special_tokens=False)
    room = limit - (len(ids) - len(raw))
    while len(ids) > limit:
        half, room = room // 2, room - 16
        ids = chat(tokenizer, tokenizer.decode(raw[:half] + raw[-half:], skip_special_tokens=True), **kwargs)
    return ids


@dataclass
class Runner:
    """``run(sample) -> (final text, denoising steps, seconds)``; ``None`` if the prompt does not fit."""

    run: Callable[[Sample], Any]
    settings: dict = field(default_factory=dict)


def block32_runner(args) -> Runner:
    from stable_dllm.models import Block32Engine, load_llada2, load_sdar
    if not args.checkpoint:
        raise SystemExit("--checkpoint is required for sdar and llada2")
    model, tokenizer = (load_sdar if args.model == "sdar" else load_llada2)(args.checkpoint)
    config = method_config(args)
    engine = Block32Engine(model, config, batch=1, capacity=args.max_tokens)

    def run(sample):
        ids = fit(tokenizer, sample.prompt, args.max_tokens - sample.max_new)
        if sample.answer_prefix:
            ids += tokenizer.encode(sample.answer_prefix, add_special_tokens=False)
        if len(ids) + sample.max_new > args.max_tokens:
            return None
        torch.manual_seed(args.seed)
        start = time.perf_counter()
        out = engine.generate([ids], sample.max_new)
        text = tokenizer.decode(out.tokens[0], skip_special_tokens=True)
        return text, sum(out.steps_per_block), time.perf_counter() - start
    return Runner(run, dict(vars(config)))


def diffusiongemma_runner(args) -> Runner:
    from vllm import SamplingParams
    from stable_dllm.models import build_llm
    config = None if args.method == "dense" else method_config(args)
    llm, router = build_llm(config, **({"model": args.checkpoint} if args.checkpoint else {}))
    tokenizer, thinking = llm.get_tokenizer(), args.benchmark in THINKING

    def run(sample):
        ids = fit(tokenizer, sample.prompt, 131072 - sample.max_new - 512, enable_thinking=thinking)
        if not thinking:                                                              # an empty thought, then the answer
            ids += tokenizer.encode("<|channel>thought\n<channel|>", add_special_tokens=False)
        if sample.answer_prefix:
            ids += tokenizer.encode(sample.answer_prefix, add_special_tokens=False)
        params = SamplingParams(max_tokens=sample.max_new, skip_special_tokens=False)
        torch.manual_seed(args.seed)                                      # vLLM has no per-request seed for diffusion models
        start = time.perf_counter()
        out = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
        text = out[0].outputs[0].text
        if "<channel|>" in text:
            text = text.rsplit("<channel|>", 1)[1]
        return re.sub(r"<\|?[a-z_]+\|?>\s*$", "", text), None, time.perf_counter() - start
    return Runner(run, dict(vars(config)) if config else {})


def method_config(args) -> StableDLLMConfig:
    if args.method == "dense":
        return StableDLLMConfig(skip_rate=0.0, transition_mode="none")
    return StableDLLMConfig.for_model(args.model).replace(skip_rate=args.skip_rate)


# ------------------------------------------------------------------------------------------------------------- driver
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["sdar", "llada2", "diffusiongemma"])
    parser.add_argument("--checkpoint", help="local checkpoint or hub id")
    parser.add_argument("--benchmark", required=True, choices=list(BENCHMARKS))
    parser.add_argument("--data", help="prepared data (ruler, longbench), or a dataset id / path for the others")
    parser.add_argument("--longbench-repo", default="data/LongBench", help="checkout of github.com/THUDM/LongBench")
    parser.add_argument("--tasks", nargs="*", help="subset of tasks")
    parser.add_argument("--method", default="stable", choices=["stable", "dense"])
    parser.add_argument("--skip-rate", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=33792, help="prompt plus output limit for the block-32 engine")
    parser.add_argument("--limit", type=int, help="evaluate a random subset of this size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.benchmark in ("ruler", "longbench") and not args.data:
        parser.error("--data is required for this benchmark; see scripts/run_all.sh")

    samples = BENCHMARKS[args.benchmark](args)
    if args.tasks:
        samples = [s for s in samples if s.task in args.tasks]
    if args.limit and args.limit < len(samples):
        samples = random.Random(args.seed).sample(samples, args.limit)
    if not samples:
        parser.error("no samples found")
    runner = (diffusiongemma_runner if args.model == "diffusiongemma" else block32_runner)(args)
    records, skipped = [], 0
    for i, sample in enumerate(samples, 1):
        result = runner.run(sample)
        if result is None:
            skipped += 1
            continue
        text, steps, seconds = result
        records.append(dict(id=sample.id, task=sample.task, score=sample.score(text), steps=steps,
                            seconds=round(seconds, 3)))
        print(f"[{i}/{len(samples)}] {sample.id}: {records[-1]['score']:.1f}   running mean "
              f"{sum(r['score'] for r in records) / len(records):.2f}", flush=True)
    by_task = defaultdict(list)
    for r in records:
        by_task[r["task"]].append(r["score"])
    summary = dict(model=args.model, benchmark=args.benchmark, method=args.method, settings=runner.settings,
                   samples=len(records), skipped_too_long=skipped,
                   score=sum(r["score"] for r in records) / max(1, len(records)),
                   tasks={t: sum(v) / len(v) for t, v in sorted(by_task.items())})
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(summary=summary, records=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
