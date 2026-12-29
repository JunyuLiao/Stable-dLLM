"""Gate 5 Stage 2, Lease 3 (D-117) Phases B and C: DiffusionGemma's official accuracy panels. One vLLM build per process.

    --mode FULL       native_dense, allkept_fa4 and Stable-dLLM (``a2:carry:r4``) on all three panels
    --mode PIECEWISE  first a check that this build's dense outputs equal the FULL build's, token for token, on 20 items;
                      then the published methods on all three panels

Every arm runs on vLLM's own layers (``layers="vllm"``), with the exact-mask fix, the FlashAttention-4 local-window fix and fixed
block sizes in the sampling step. One request at a time, whole panels, native sampler and stopping rule. The published methods
gather the paged keys and values of the five GLOBAL layers and run the read sets frozen in Gates 2S-2 and 2S-3; that shows what they
read and how accurate they are, not how fast they could be, so this file reports no speed.

A finished request is appended to ``private/dg/<panel>/partial/<arm>.jsonl`` at once; a restarted process skips finished items.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_lease3_common as c  # noqa: E402

RANKS = 640                                                 # most optional tiles of one head at 128K and 85% skip is 606
PARITY_ITEMS = 10                                           # per panel, in the check between the two builds


class Stop(RuntimeError):
    """A guard fired or the lease ran out; finished requests stay."""


def partial(panel, arm):
    return c.PRIVATE / "dg" / panel / "partial" / f"{c.slug(arm)}.jsonl"


def cut_tail(path):
    """Remove a half-written last line, so that the next record starts on a line of its own."""
    if path.exists():
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            with path.open("r+b") as f:
                f.truncate(data.rfind(b"\n") + 1)


# ------------------------------------------------------------------------------------------------ engine
def runtime_class(base):
    """The phase clock of the earlier DiffusionGemma runners, plus the published methods' attention (Gate 2S-2) when ``route`` is set."""
    import torch
    from experiments.diffusiongemma_longbench_20261117 import kernels

    class Lease3Runtime(base):
        sota_route = policy = budget_rule = epsilon = None
        route = None

        def reset(self, prompt_length):
            self.denoise_begin, self.tiles, self.steps_short = None, 0, 0
            self.fresh, self.seen, self.bad = True, None, None
            super().reset(prompt_length)

        def before(self, phase, length, query_start, nquery):
            if phase == "denoise":
                if self.denoise_begin is None:
                    self.denoise_begin = time.perf_counter()
                self.tiles += len(c.GLOBAL) * c.UNITS * -(-length // c.TILE)
                self.steps_short += nquery != c.CANVAS
            super().before(phase, length, query_start, nquery)

        def attention(self, impl, layer, query, key, value, cache, md, output, *args, **kwargs):
            if self.route is None or self.phase != "denoise":
                return None
            index = int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1))
            if index not in c.GLOBAL:
                return None
            n, length = md.num_actual_tokens, self.length
            q = query[:n].transpose(0, 1)
            assert q.shape[0] == 16 and q.shape[-1] == 512 and impl.scale == 1. and impl.logits_soft_cap in (None, 0.)
            if not hasattr(self, "kv"):
                self.kv = [torch.empty((c.WINDOW, 2, 512), device=query.device, dtype=query.dtype) for _ in range(2)]
            k, v = kernels.gather(cache, md.block_table[0], length, 512, buffers=self.kv)
            if self.fresh:
                self.route.new_request(prompt_len=self.prompt_length)
                self.fresh = False
            canvas = self.current_start, self.current_end
            if canvas != self.seen:
                self.seen = canvas
                self.route.new_canvas(*canvas)
            self.route.begin_call(self.call)
            out = self.route(index, q, k.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous())
            output[:n].copy_(out.transpose(0, 1))
            return output
    return Lease3Runtime


def build(mode, ranks=RANKS):
    """vLLM engine with the sparse GLOBAL path installed: ``(worker, sparse, flags)``."""
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    import torch
    flags = bind_runtime(c.PRIVATE_CACHE / "fa4_local_fix")
    assert flags["FIX_51994"] == "1" and flags["FA4_LOCAL_FIX"] == "1"
    torch.set_grad_enabled(False)
    from experiments import gate5_stage1a_dg as dg
    from experiments.diffusiongemma_graphwalks_20261121 import runner
    from experiments.diffusiongemma_longbench_20261117 import runtime
    c.bind_study()
    runtime.Runtime = runtime_class(runtime.Runtime)
    sparse = dg.SparseGlobal(ranks=ranks).install()
    worker = runner.Worker(c.current_lease(), "dense_full_fix51994" if mode == c.FULL else "dense_piecewise", 0., 128)
    sparse.bind(worker.rt, eager=mode != c.FULL)
    return worker, sparse, {k: flags[k] for k in ("FIX_51994", "FA4_LOCAL_FIX")}


_ROUTES = {}


def route_of(arm, long):
    """Read-set route of a published arm: the frozen settings of Gate 2S-2 (RULER) or Gate 2S-3 (short prompts)."""
    key = arm, long
    if key not in _ROUTES:
        if long:
            from experiments import gate2s2_common as g
            _ROUTES[key] = g.make_sota_route(g.Arm(arm, blasst=c.BLASST))
        else:
            from experiments import gate2s3_common as g
            _ROUTES[key] = g.make_sota_route(g.DGArm(arm, blasst=c.BLASST))
        c.bind_study()
    return _ROUTES[key]


# ------------------------------------------------------------------------------------------------ one request
def run_item(worker, sparse, arm, row, track):
    """One native request; tokens, steps of every canvas, and what the denoising steps read."""
    import torch
    from experiments import gate5_stage1a_dg as dg
    kind, rt, more = c.kind_of(arm), worker.rt, {}
    rt.route = route_of(arm, track == 1) if kind == "sota" else None
    try:
        rec, ids = dg.request(worker, sparse, list(row["ids"]), arm=None if kind == "sota" else c.engine_arm(arm), seed=int(row["seed"]), max_tokens=int(row["budget"]),
                              skip=c.skip_of(arm) if kind == "stable" else None, k_min=c.K_MIN[track] if kind == "stable" else 0, audit=arm != "native_dense" and kind != "sota")
        if kind == "sota":
            from experiments.gate2s1_common import sota_accounting
            a = sota_accounting(rt.route)
            assert a["eligible_tiles"] == rt.tiles and a["denoise_layer_calls"] == len(c.GLOBAL) * rec["N"] and not a["nonfinite_layer_calls"], "the read counts miss a step"
            reads = dict(tiles=int(rt.tiles), kept=int(a["kept_tiles"]), rows=a["eligible_rows"], k_rows=a["read_k_rows"], v_rows=a["read_v_rows"], dense_layer_calls=a["dense_layer_calls"])
            more = dict(accounting=a)                                                       # the timing suite rebuilds the method's schedule from it
        elif arm == "native_dense":
            reads = dict(tiles=int(rt.tiles), kept=int(rt.tiles))
        else:
            assert rec["global_eligible_tiles"] == rt.tiles and sum(rec["steps"].values()) == rec["N"], "a denoising step did not take the sparse path"
            reads = dict(tiles=int(rt.tiles), kept=int(rec["global_kept_tiles"]), refresh_tiles=sum(len(c.GLOBAL) * c.UNITS * e["m0"] for e in sparse.log if e["kind"] == "refresh"),
                         refresh_steps=rec["steps"]["refresh"], held_steps=rec["steps"]["held"])
    finally:
        rt.route = None
    calls = list(map(int, rt.canvas_calls + ([rt.call] if rt.call else [])))
    assert sum(calls) == rec["N"] and len(calls) == rec["C"] and all(1 <= n <= c.MAX_CALLS for n in calls) and not rt.steps_short, "invalid native trajectory"
    assert rec["finish_reason"] in ("stop", "length") and len(ids) <= row["budget"]
    sparse.log = []
    if kind == "sota":
        gc.collect()
        torch.cuda.empty_cache()
    return dict(idx=row["idx"], tokens=list(map(int, ids)), calls=calls, finished=rec["finish_reason"] == "stop", reads=reads, wall=round(rec["W_seconds"], 5),
                decode=round(rec["S_seconds"], 5), output_sha256=rec["output_sha256"], captures=rec["captures_inside"], compiles=rec["compiles_inside"], retries=rec["allocation_retries"], **more)


# ------------------------------------------------------------------------------------------------ panels
def score(panel, arms, wait):
    """Score finished arms in a CPU process of its own."""
    log = c.private_dir(c.PRIVATE / "logs") / f"score_{panel}_{'several' if len(arms) > 1 else c.slug(arms[0])}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO / "src"))
    for x in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY", "LD_PRELOAD"):
        env.pop(x, None)
    p = subprocess.Popen(["nice", "-n", "5", c.PIN_PYTHON, "-m", "experiments.gate5_stage2_lease3_score", "score", "--panel", panel, "--arms", *arms], cwd=c.REPO, env=env,
                         stdout=log.open("w"), stderr=subprocess.STDOUT)
    if wait and p.wait():
        raise Stop(f"scoring {panel} failed or a check fired, see {log.name}")
    return p


def run_arm(worker, sparse, tok, panel, arm, rows, until):
    """All missing items of one arm. Returns False if the lease had reached ``until`` hours before the arm began."""
    spec, path = c.PANELS[panel], partial(panel, arm)
    c.private_dir(path.parent)
    cut_tail(path)
    have = {r["idx"] for r in c.read_jsonl(path)}
    todo = [r for r in rows if r["idx"] not in have]
    if not todo:
        return True
    if c.lease_hours() >= until:
        return False
    t, n = time.time(), len(have)
    with path.open("a") as f:
        path.chmod(0o600)
        for i, row in enumerate(todo):
            c.checkpoint()
            rec = run_item(worker, sparse, arm, row, spec["track"])
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
            if (i + 1) % 25 == 0:
                print(f"  {panel} {arm} {n}/{len(rows)} {time.time() - t:.0f} s lease {c.lease_hours():.2f} h", flush=True)
        os.fsync(f.fileno())
    print(f"[{panel}] {arm}: {len(todo)} items in {time.time() - t:.0f} s, lease {c.lease_hours():.2f} h", flush=True)
    return True


def dense_empty_check(tok, panel):
    """The guard of the work order: fewer than 5% of all ``native_dense`` answers of a panel may be empty. An answer that was still thinking at the token limit has no final text
    and counts as empty, as in every score of this study; the receipt lists those separately. Returns whether the guard holds."""
    spec, rows = c.PANELS[panel], c.read_jsonl(partial(panel, "native_dense"))
    assert len(rows) == spec["n"]
    empty = [r for r in rows if not final(tok, r["tokens"], spec).strip()]
    rate = len(empty) / len(rows)
    passed = rate < c.GUARDS["dense_empty_fraction"]
    c.write_public(c.RECEIPTS / f"dense_empty_check_{panel}.json", dict(c.stamp(), panel=panel, arm="native_dense", items=len(rows), empty=len(empty), empty_rate=round(rate, 5), limit=c.GUARDS["dense_empty_fraction"],
                   passed=passed, empty_at_token_limit=sum(not r["finished"] for r in empty), empty_but_finished=sum(r["finished"] for r in empty), at_token_limit=sum(not r["finished"] for r in rows)), exist_ok=True)
    print(f"[{panel}] empty native_dense answers: {len(empty)} of {len(rows)}, {sum(not r['finished'] for r in empty)} of them at the token limit; guard {'holds' if passed else 'fired'}", flush=True)
    return passed


def final(tok, tokens, spec):
    from experiments.gate5_stage1b_methods import final_text
    return final_text("dg", tok.decode(tokens, skip_special_tokens=False), thinking=spec["thinking"])


def parity_items(panel, rows):
    """Ten items spread over the panel, each of another RULER task (the panel goes through its 13 tasks in turn); LiveCodeBench: easy, medium and hard in turn."""
    if c.PANELS[panel]["kind"] != "lcb":
        return rows[::len(rows) // PARITY_ITEMS - 1][:PARITY_ITEMS]
    by = {d: [r for r in rows if r["difficulty"] == d] for d in ("easy", "medium", "hard")}
    return [by[d][i] for i in range(4) for d in by][:PARITY_ITEMS]


def build_parity(worker, sparse, cohorts):
    """Dense decoding of the PIECEWISE build against the outputs that the FULL build left, token for token."""
    out = {}
    for panel in ("dg_ruler32k", "dg_lcb_v6"):
        full = {r["idx"]: r for r in c.read_jsonl(partial(panel, "native_dense"))}
        items = []
        for row in parity_items(panel, cohorts[panel]):
            c.checkpoint()
            a, b = full[row["idx"]], run_item(worker, sparse, "native_dense", row, c.PANELS[panel]["track"])
            items.append(dict(idx=row["idx"], prompt_len=len(row["ids"]), same_tokens=a["tokens"] == b["tokens"], same_steps=a["calls"] == b["calls"], T=[len(a["tokens"]), len(b["tokens"])],
                              N=[sum(a["calls"]), sum(b["calls"])], output_sha256=[a["output_sha256"], b["output_sha256"]]))
        out[panel] = dict(items=len(items), identical=sum(x["same_tokens"] and x["same_steps"] for x in items), per_item=items)
        print(f"[build parity] {panel}: {out[panel]['identical']} of {len(items)} identical", flush=True)
    passed = all(x["identical"] == x["items"] == PARITY_ITEMS for x in out.values())
    c.write_public(c.RECEIPTS / "full_vs_piecewise_parity.json", dict(c.stamp(), passed=passed, layers="vllm", arm="native_dense", order="items list FULL first, PIECEWISE second", panels=out), exist_ok=True)
    return passed


def literal_limit_probe(worker, sparse):
    """What the prompt limit ``131072 - max_gen`` without room for whole canvases does to native decoding: a diagnostic on four prompts, never scored."""
    from experiments import gate5_stage1a_dg as dg
    out = []
    for row in c.read(c.RENDERED / "literal_limit_probe.tokens.json"):
        rec, _ = dg.request(worker, sparse, row["ids"], arm=None, seed=row["seed"], max_tokens=row["budget"])
        whole = next((r for r in c.read_jsonl(partial("dg_ruler128k", "native_dense")) if r["idx"] == row["idx"]), None)
        out.append(dict(idx=row["idx"], prompt_len=len(row["ids"]), max_gen=row["budget"], calls_without_reserve=list(map(int, worker.rt.canvas_calls + ([worker.rt.call] if worker.rt.call else []))),
                        steps_on_a_shortened_canvas=int(worker.rt.steps_short), T=rec["T"], calls_with_reserve=whole and whole["calls"]))
        print("[literal limit]", out[-1], flush=True)
    c.write_public(c.RECEIPTS / "ruler128k_literal_limit_probe.json", dict(c.stamp(), diagnostic=True, scored=False, arm="native_dense", items=out,
                   meaning="calls per canvas if prompts are cut to 131072 - max_gen, against the panel's limit of 131072 - max_gen - 512"), exist_ok=True)


def warm_up(worker, sparse, rows, arms):
    from experiments import gate5_stage1a_dg as dg
    from experiments import gate5_stage1a_dg_bench as dgb
    c.bind_study()
    prompt = dgb.fit(list(rows[0]["ids"]), 16384)
    for arm in arms:
        dg.request(worker, sparse, prompt, arm=arm, seed=1, max_tokens=512, skip=.95 if arm == c.STABLE else None)
    assert set(sparse.softmax) == set(dg.SOFTMAX), "a softmax kernel of the sampling step was not found"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=(c.FULL, c.PIECEWISE), required=True)
    p.add_argument("--panels", nargs="+", choices=list(c.PANELS), default=list(c.PANELS))
    p.add_argument("--until", type=float, help="lease hour after which no arm starts (default: 11.5 h, for the published methods less the time of the timing suite)")
    a = p.parse_args(argv)
    until = min(a.until or c.SOFT_CUTOFF_HOURS - (c.TIMING_RESERVE_HOURS if a.mode == c.PIECEWISE else 0), c.SOFT_CUTOFF_HOURS)
    os.umask(0o077)
    c.overlay_paths()
    c.tripwire(f"dg_{a.mode.lower()}")
    frozen = c.frozen_protocol()
    for name in c.PANELS:
        assert tuple(frozen["panels"][name]["arms"][a.mode]) == c.PANELS[name]["arms"][a.mode], "the arm list differs from the protocol"
    c.lease_env()
    from experiments import gate5_stage2_lease3_cohorts as co                       # hides the GPU on import; make it visible again
    c.lease_env()
    cohorts = {name: co.load(name) for name in c.PANELS}
    import torch
    t0, children, code = time.time(), [], 0
    try:
        with torch.inference_mode():
            worker, sparse, flags = build(a.mode)
            tok = worker.model.get_tokenizer()
            warm_up(worker, sparse, cohorts["dg_ruler32k"], (None, c.STABLE))
            print(f"{a.mode} engine ready in {time.time() - t0:.0f} s, {flags}, torch {torch.__version__}, lease {c.lease_hours():.2f} h", flush=True)
            if a.mode == c.PIECEWISE and not build_parity(worker, sparse, cohorts):
                raise Stop("dense outputs of the two builds differ")
            for name in a.panels:
                for arm in c.PANELS[name]["arms"][a.mode]:
                    if not run_arm(worker, sparse, tok, name, arm, cohorts[name], until):
                        raise Stop(f"the lease passed {until:.1f} h before {name} {arm}")
                    if c.PANELS[name]["kind"] == "lcb":
                        children.append(score(name, [arm], False))
                    if arm == "native_dense" and not dense_empty_check(tok, name):
                        raise Stop(f"{name}: too many empty native_dense answers; the other arms of this panel wait for a decision")
                if c.PANELS[name]["kind"] == "ruler":
                    score(name, list(c.PANELS[name]["arms"][a.mode]), True)
                    if a.mode == c.FULL and name == "dg_ruler128k":
                        literal_limit_probe(worker, sparse)
                print(f"[{name}] {a.mode} arms complete, lease {c.lease_hours():.2f} h", flush=True)
    except (Stop, TimeoutError) as stop:
        print(f"STOP: {stop}", flush=True)
        code = 4
    c.append_public(c.RECEIPTS / "runner.jsonl", dict(process=f"dg_{a.mode.lower()}", panels=a.panels, exit=code, seconds=round(time.time() - t0), layers="vllm", ranks=RANKS, **c.stamp()))
    bad = [q.returncode for q in children if q.wait()]
    if bad and not code:
        print(f"STOP: {len(bad)} scoring processes failed", flush=True)
        code = 5
    c.save_tripwire()
    sys.stdout.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
