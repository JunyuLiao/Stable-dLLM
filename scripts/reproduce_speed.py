"""Decode speed of Stable-dLLM against the strongest dense attention, on one H100.

    python scripts/reproduce_speed.py --model sdar --checkpoint PATH --prompt-tokens 32768 --batch 8
    python scripts/reproduce_speed.py --model diffusiongemma --prompt-tokens 90000

Two measurements for the block-32 models:

* ``steps``: GPU time of every pass, timed on its own. Short bursts are separated by idle gaps, so the GPU has power headroom
  and holds the locked clock; a burst during which the clock dropped is repeated. Every pass runs on diverse token ids: a
  block of identical mask tokens would send all rows of a mixture-of-experts model to the same experts.
* ``live``: complete decoding with the model's own sampler, wall clock, dense and sparse on the same prompts in alternation.

Lock the clock first: ``sudo nvidia-smi -lgc 1755,1755``.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_dllm import Action, StableDLLMConfig                                                           # noqa: E402


# ------------------------------------------------------------------------------------------------- clock-checked timing
class ClockedTimer:
    """Times CUDA graphs in bursts of at most 50 ms with idle gaps, and rejects bursts below the locked clock."""

    def __init__(self, lock_mhz: int = 1755, gap: float = 0.15, burst_ms: float = 50.0, attempts: int = 8):
        import pynvml
        self.nvml, self.lock_mhz, self.gap, self.burst_ms, self.attempts = pynvml, lock_mhz, gap, burst_ms, attempts
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + str(torch.cuda.get_device_properties(0).uuid))
        self.samples: list[tuple[float, int]] = []
        self.below_lock = 0
        self._stop = threading.Event()

    def __enter__(self):
        def poll():
            while not self._stop.is_set():
                clock = self.nvml.nvmlDeviceGetClockInfo(self.handle, self.nvml.NVML_CLOCK_SM)
                self.samples.append((time.monotonic(), clock))
                time.sleep(0.004)
        self._thread = threading.Thread(target=poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        return False

    def _burst(self, graph, n):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(n):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / n

    def _held_lock(self, t0, t1):
        time.sleep(0.012)
        clocks = [mhz for t, mhz in self.samples[-4096:] if t0 - 0.004 <= t <= t1 + 0.008]
        return bool(clocks) and min(clocks) >= self.lock_mhz

    def time(self, graphs: dict, rounds: int, seed: int = 0) -> dict:
        """Median milliseconds per graph, in random order within every round."""
        rng, times, count = random.Random(seed), defaultdict(list), {}
        for label, graph in graphs.items():
            self._burst(graph, 2)
            count[label] = max(1, min(64, int(self.burst_ms / max(self._burst(graph, 1), 1e-3))))
        for _ in range(rounds):
            for label in rng.sample(list(graphs), len(graphs)):
                gap = self.gap
                for attempt in range(self.attempts):
                    time.sleep(gap)
                    t0 = time.monotonic()
                    ms = self._burst(graphs[label], count[label])
                    if self._held_lock(t0, time.monotonic()):
                        break
                    gap = min(1.0, 2 * gap)
                else:
                    self.below_lock += 1
                times[label].append(ms)
        return {label: statistics.median(v) for label, v in times.items()}


# ----------------------------------------------------------------------------------------------------- synthetic prompts
def needle_prompts(tokenizer, tokens: int, batch: int, seed: int) -> list[list[int]]:
    """Equal-length retrieval prompts with varied words and numbers. Every request has its own needles and filler."""
    from scripts.reproduce_accuracy import chat
    words = ("river stone candle harbor meadow copper violin lantern orchard thunder pepper glacier compass velvet "
             "falcon marble saddle ribbon canyon walnut ember tunnel magnet parcel").split()
    prompts = []
    for r in range(batch):
        rng, lines, needles, size = random.Random(1000 * seed + r), [], [], 0
        while size < tokens:
            chunk = []
            for _ in range(32):
                key = f"{rng.choice(words)}-{rng.choice(words)}-{rng.randrange(1000)}"
                if rng.random() < 0.02:
                    needles.append(key)
                    chunk.append(f"One of the special magic numbers for {key} is: {rng.randrange(10 ** 6, 10 ** 7)}.")
                else:
                    chunk.append(f"The {rng.choice(words)} near the {rng.choice(words)} holds {rng.randrange(9999)} {key} "
                                 f"boxes, and the {rng.choice(words)} keeps the {rng.choice(words)} warm.")
            lines += chunk
            size += len(tokenizer.encode("\n".join(chunk), add_special_tokens=False))
        ids = chat(tokenizer, "Some special magic numbers are hidden within the following text. Memorize them.\n"
                   + "\n".join(lines) + f"\nList the special magic numbers for {', '.join(needles[-4:])}. Then describe "
                   "the text in a few sentences.")
        half = tokens // 2
        ids = ids[:half] + ids[len(ids) - (tokens - half):]                          # exact length: cut the middle
        prompts.append(ids)
    return prompts


# ------------------------------------------------------------------------------------------------------ block-32 models
def step_costs(engine, dense, prompts, first, timer, rounds, seed) -> dict:
    """Per-pass times of the second generated block, where all kinds of passes occur."""
    block = engine.model.block
    start = first + block
    rng = random.Random(seed)
    pool = [sorted(set(p)) for p in prompts]
    diverse = [rng.sample(p, 2 * block) if len(p) >= 2 * block else rng.choices(p, k=2 * block) for p in pool]
    graphs = {}
    for name, e in (("dense", dense), ("stable", engine)):
        for (action, at), (graph, _) in e.graphs.items():
            if at == start:
                graphs[f"{name}/{getattr(action, 'value', action)}"] = graph
    for n in (block, 2 * block):                                         # all passes read these ids until the next upload
        engine.upload([d[:n] for d in diverse])
    torch.cuda.synchronize()
    return timer.time(graphs, rounds)


def block32(args) -> dict:
    from stable_dllm.models import Block32Engine, load_llada2, load_sdar
    model, tokenizer = (load_sdar if args.model == "sdar" else load_llada2)(args.checkpoint)
    config = StableDLLMConfig.for_model(args.model, args.batch).replace(skip_rate=args.skip_rate)
    blocks = -(-args.new_tokens // model.block) + 1
    capacity = args.prompt_tokens + (blocks + 1) * model.block
    engine = Block32Engine(model, config, batch=args.batch, capacity=capacity)
    dense = engine.dense_baseline()
    if not config.uses_sparse(args.prompt_tokens):
        raise SystemExit("this prompt is below the dense/sparse crossover; Stable-dLLM would run dense attention")
    result = dict(model=args.model, batch=args.batch, prompt_tokens=args.prompt_tokens, skip_rate=args.skip_rate,
                  transition=engine.schedule.transition)
    live = defaultdict(list)
    for trial in range(args.trials):
        prompts = needle_prompts(tokenizer, args.prompt_tokens, args.batch, args.seed + trial)
        first = engine.prefill(prompts)
        if trial == 0:
            engine.compile(args.prompt_tokens, blocks)                        # capture and timing leave the prompt's cache
            dense.compile(args.prompt_tokens, blocks)                         # untouched: they only write after it
            if args.mode in ("steps", "all"):
                with ClockedTimer(args.lock_mhz) as timer:
                    cost = step_costs(engine, dense, prompts, first, timer, args.rounds, args.seed)
                    result["pass_ms"] = {k: round(v, 3) for k, v in cost.items()}
                    result["bursts_below_lock"] = timer.below_lock
        if args.mode not in ("live", "all"):
            break
        arms = [("dense", dense), ("stable", engine)]
        for name, arm in arms if trial % 2 == 0 else arms[::-1]:
            torch.manual_seed(args.seed)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = arm.generate(prompts, args.new_tokens, prefilled=True, ignore_eos=True)
            live[name].append(dict(seconds=time.perf_counter() - t0, steps=sum(out.steps_per_block),
                                   steps_per_block=out.steps_per_block))
    if live:
        ratio = [d["seconds"] / s["seconds"] for d, s in zip(live["dense"], live["stable"])]
        result["live"] = dict(live, speedup=statistics.geometric_mean(ratio))
    if "pass_ms" in result:
        steps = statistics.median(live["dense"][0]["steps_per_block"][1:-1] or [16]) if live else 16
        result["equal_step_speedup"] = compose(result["pass_ms"], config, engine.schedule.transition, int(steps))
    return result


def compose(cost: dict, config, transition: str, steps: int) -> dict:
    """Time of one block (commit included) when both methods take ``steps`` denoising steps."""
    from stable_dllm import RefreshSchedule
    schedule, commit = RefreshSchedule(config, transition), "commit"
    dense = steps * cost["dense/dense"] + cost["dense/commit"]
    stable = sum(cost[f"stable/{schedule.action(2, s, 10 ** 9).value}"] for s in range(steps))
    if schedule.commits_separately(2):
        stable += cost[f"stable/{commit}"]
    return dict(steps=steps, dense_ms=round(dense, 2), stable_ms=round(stable, 2), speedup=round(dense / stable, 3))


# ------------------------------------------------------------------------------------------------------- DiffusionGemma
def diffusiongemma_arm(args) -> dict:
    from vllm import SamplingParams
    from stable_dllm.models import build_llm
    config = None if args.arm == "dense" else StableDLLMConfig.for_model("diffusiongemma").replace(skip_rate=args.skip_rate)
    llm, _ = build_llm(config, **({"model": args.checkpoint} if args.checkpoint else {}))
    tokenizer, seconds = llm.get_tokenizer(), []
    for trial in range(-1, args.trials):                                                     # trial -1 warms up
        ids = needle_prompts(tokenizer, args.prompt_tokens, 1, args.seed + max(0, trial))[0]
        params = SamplingParams(max_tokens=args.new_tokens, ignore_eos=True)
        torch.manual_seed(args.seed)                                      # vLLM has no per-request seed for diffusion models
        start = time.perf_counter()
        llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
        if trial >= 0:
            seconds.append(time.perf_counter() - start)
    return dict(seconds=seconds)


def diffusiongemma(args) -> dict:
    """Each method runs in its own process, because the dense baseline uses vLLM's full CUDA graphs."""
    arms = {}
    for arm in ("dense", "stable"):
        out = Path(args.output or "outputs/speed.json").with_suffix(f".{arm}.json")
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--arm", arm, "--output", str(out)], check=True)
        arms[arm] = json.loads(out.read_text())
    ratio = [d / s for d, s in zip(arms["dense"]["seconds"], arms["stable"]["seconds"])]
    return dict(model=args.model, prompt_tokens=args.prompt_tokens, skip_rate=args.skip_rate, live=arms,
                request_speedup=statistics.geometric_mean(ratio))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["sdar", "llada2", "diffusiongemma"])
    parser.add_argument("--checkpoint", help="local checkpoint or hub id")
    parser.add_argument("--mode", default="all", choices=["steps", "live", "all"], help="block-32 models only")
    parser.add_argument("--prompt-tokens", type=int, default=32768)
    parser.add_argument("--new-tokens", type=int, default=128)
    parser.add_argument("--batch", type=int, default=8, help="block-32 models only")
    parser.add_argument("--skip-rate", type=float, default=0.95)
    parser.add_argument("--trials", type=int, default=8, help="prompts (batches) for the live measurement")
    parser.add_argument("--rounds", type=int, default=9, help="bursts per pass for the step costs")
    parser.add_argument("--lock-mhz", type=int, default=1755)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arm", choices=["dense", "stable"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.model != "diffusiongemma" and not args.checkpoint:
        parser.error("--checkpoint is required for sdar and llada2")
    if not torch.cuda.is_available():
        parser.error("speed measurements need an NVIDIA Hopper GPU")
    if args.model != "diffusiongemma":
        result = block32(args)
    else:
        result = diffusiongemma_arm(args) if args.arm else diffusiongemma(args)
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
