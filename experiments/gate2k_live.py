"""Gate 2K (D-099) live multi-block decode at 16K and 32K for SDAR-8B-Chat-b32 and LLaDA2.2-mini.

The decode loop, samplers and step graphs are those of ``gate2j_live`` (imported, not edited). Four things change:

1. **Step costs on real mid-decode tokens.** Gate 2J timed the composed step costs on whatever was left in the token buffer,
   which after a finished decode is a block of end-of-text tokens. Identical tokens pick identical experts, so the LLaDA MoE
   pass looked cheaper than it is. Here each decode records its token blocks; every pass is timed on up to
   ``SNAPSHOTS`` recorded blocks without end-of-text tokens, and the old buffer is timed once more for comparison.
2. **No pacing unless the clock needs it.** The idle gap is the smallest of ``GAPS`` at which the heaviest arm holds the
   1755 MHz lock (0 where nothing throttles). A run that leaves the lock is repeated; the rule reads only the clock.
3. **Reusable pinned staging buffers** instead of a new ``pin_memory()`` allocation at every step.
4. **``allkept_fa4``** (every tile kept, sparse kernel) as a control, and more prompt batches at batch 8.

Prompts at 32K: whole LongBench v1 government reports joined under the official summary template until they exceed 32,768
tokens, then middle-truncated by the official rule. They exist only to time a real decode and are never scored.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2k_common as c  # noqa: E402

c.bind()
from experiments import gate2j_live as lj  # noqa: E402

BLOCK = lj.BLOCK
ARMS = ("dense_std", "dense_fused", "allkept_fa4", "fix@95", "locked")
GAPS = (0., .01, .02, .04, .06)
SNAPSHOTS, CHUNK, RETRIES = 6, 512, 4
KERNELS = c.REPO / "results/gate2j_fusion_opt_confirm_20261222/stage1_kernels/attempt001"
N_PROMPTS = 48


# ================================================================================================ schedule (CPU)
def pass_of(arm, block, call):
    """(graph name, commits the previous block too) of the ``call``-th denoising call (1-based) of 0-based ``block``."""
    fused, sparse = arm in ("dense_fused", "locked"), arm in ("fix@95", "locked")
    if fused and block and call == 1:
        return "fused"
    if arm == "allkept_fa4":
        return "allkept"
    if not sparse:
        return "dense_std" if arm == "dense_std" else "dense"
    first = 2 if fused and block else 1
    return "full" if (call - first) % 4 == 0 else "held"


def commit_of(arm):
    """Graph of the separate commit pass, or None when the next block's first pass commits."""
    return {"dense_std": "commit_std", "fix@95": "commit_fp8", "allkept_fa4": "commit"}.get(arm)


def usable(rows, stop, limit=.1):
    """A recorded token block counts as mid-decode when at most ``limit`` of its tokens are end-of-text tokens."""
    flat = [t for r in rows for t in r]
    return sum(t in stop for t in flat) <= limit * len(flat)


def pick_snapshots(recorded, stop, count, seed=0):
    """Uniform sample of ``count`` usable token blocks of one pass kind (all calls equally likely, so the mix of early,
    mostly masked blocks and late, mostly filled blocks is the real one)."""
    pool = [r for r in recorded if usable(r, stop)]
    return random.Random(seed).sample(pool, min(count, len(pool)))


class Staging:
    """Two pinned host tensors per token-block width, filled in place and used in turn. Every denoising call ends with a
    synchronize and at most one commit runs between two calls, so a buffer is never overwritten while it is being read."""

    def __init__(self, batch):
        import torch
        pin = torch.cuda.is_available()
        self.buf = {w: [torch.zeros((batch, w), dtype=torch.long, pin_memory=pin) for _ in range(2)] for w in (32, 64)}
        self.turn = 0

    def put(self, rows, dst):
        self.turn ^= 1
        buf = self.buf[dst.shape[1]][self.turn]
        buf.numpy()[...] = rows
        dst.copy_(buf, non_blocking=True)


# ================================================================================================ prompts (CPU)
def cmd_prepare(args):
    """Join whole reports (no report used twice) and render them for both models; public file holds lengths only."""
    import zipfile
    from experiments import gate2e_cohorts as co
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_MODULES_CACHE=str(c.PRIVATE / "hf_modules"))
    c.sealed_guard("lbv1_gov_report_timing")
    rt, toks = co.tokenizers()
    with zipfile.ZipFile(co.LBV1_ZIP) as z:
        name = next(n for n in z.namelist() if Path(n).stem == "gov_report" and n.endswith(".jsonl") and "/._" not in n)
        docs = [json.loads(x)["context"] for x in z.read(name).decode().splitlines() if x.strip()]
    size = {m: [len(toks[m].encode(d, add_special_tokens=False)) for d in docs] for m in toks if m in ("sdar", "llada")}
    order, groups, cur, have = list(range(len(docs))), [], [], [0, 0]
    random.Random(c.BOOT_SEED).shuffle(order)
    for i in order:
        cur.append(i)
        have = [have[0] + size["sdar"][i], have[1] + size["llada"][i]]
        if min(have) >= 32768 + 512:
            groups.append(cur)
            cur, have = [], [0, 0]
        if len(groups) == N_PROMPTS:
            break
    public = dict(prompts=len(groups), documents_available=len(docs), documents_used=sum(map(len, groups)), reused=0,
                  documents_per_prompt=dict(Counter(map(len, groups))), length=32768, template="LongBench v1 gov_report",
                  truncation="official middle truncation", purpose="timing only, never scored", models={})
    for m in ("sdar", "llada"):
        rows = []
        for g in groups:
            text = co.lbv1_prompt("gov_report", dict(context="\n\n".join(docs[i] for i in g), input=""))
            ids = rt.encode(toks[m], text, "")
            assert len(ids) >= 32768, len(ids)
            rows.append(lj.middle_truncate(ids, 32768))
        c.write_private(c.RENDERED / f"live32k.{m}.json", rows)
        public["models"][m] = dict(n=len(rows), distinct=len({json.dumps(r) for r in rows}))
    c.write_public(c.S1 / "live_32k_prompts_manifest.json", dict(public, utc=c.utc(), **c.git_identity()))
    print(json.dumps(public))


def load_prompts(model, length, n):
    if length == 32768:
        rows = c.read(c.RENDERED / f"live32k.{model}.json")
        return rows[:n]
    from experiments import gate2j_cohorts as co
    rows = [r for r in co.load_lbv1(model) if r["task"] in ("gov_report", "multi_news", "qmsum") and len(r["ids"]) >= length]
    return [lj.middle_truncate(r["ids"], length) for r in rows[:n]]


def chunk_layout(batch, kv_heads, alloc, lo, rows):
    """FA4 variable-length layout of ``rows / 32`` consecutive blocks per request, starting at token ``lo``: query offsets,
    key offsets and visible key counts. Block ``j`` of a request reads that request's keys ``[0, lo + 32 (j + 1))``."""
    m = rows // BLOCK
    starts = [r * kv_heads * alloc for r in range(batch) for _ in range(m)]
    return [BLOCK * i for i in range(m * batch + 1)], starts + [starts[-1] + alloc], [lo + BLOCK * (j + 1) for j in range(m)] * batch


# ================================================================================================ GPU side
class ChunkAttn:
    """Block-causal attention of ``rows / 32`` consecutive blocks in one FA4 launch (prefill only)."""

    def __init__(self, live, lo, rows):
        import torch
        from experiments import gate2j_kernels as kj
        self.fwd, self.pool, self.scale = kj._fwd(), live.pool, live.scale
        self.B, self.NH, self.NKV = live.B, live.NH, live.NKV
        self.rows, self.total, self.alloc = rows, lo + rows, live.K[0].shape[1]
        self.cuq, self.cuk, self.used = (torch.tensor(x, device="cuda", dtype=torch.int32)
                                         for x in chunk_layout(live.B, live.NKV, self.alloc, lo, rows))

    def __call__(self, l, q, k, v):
        size, strides = ((self.B - 1) * self.NKV * self.alloc + self.alloc, self.NKV, 128), (128, self.alloc * 128, 1)
        ks, vs = (x.as_strided(size, strides, x.storage_offset()) for x in (k, v))
        with self.pool:
            y = self.fwd(q.reshape(-1, self.NH, 128), ks, vs, cu_seqlens_q=self.cuq, cu_seqlens_k=self.cuk, seqused_k=self.used,
                         max_seqlen_q=BLOCK, max_seqlen_k=self.total, softmax_scale=self.scale, causal=False, num_splits=1)
        y = y[0] if isinstance(y, tuple) else y
        return y.view(self.B, self.rows, self.NH, 128)


class Live(lj.Live):
    def __init__(self, eng, model, batch, prompt_len, blocks, chosen):
        import math
        import torch
        from experiments import gate1_8_kernels as k8
        from experiments.gate2j_e2e import STEP_OPS, switches
        super().__init__(eng, model, batch, prompt_len, blocks, chosen)
        U = batch * self.NH
        for b in range(blocks):                                      # every tile kept, through the sparse kernel
            n = prompt_len + BLOCK * (b + 1)
            T = math.ceil(n / 64)
            keep = k8.FoldedSparse(U, T, chosen["allkept"], self.scale, "cuda", bos=False)
            keep.pack(torch.ones((U, T), dtype=torch.bool, device="cuda"))
            kind, _, flags = STEP_OPS[chosen["steps"]["allkept"]]
            self.ops[f"allkept|{b}"] = self.step(n, lambda l, q, k, v, f=keep, n=n: f(q, k[:, :n], v[:, :n]), kind=kind,
                                                 native=False, **switches(flags, self.f8))
        self.stage, self.trace, self.sampler_ms, self.rows_fetched = Staging(batch), None, 0., 0

    def prefill(self, prompts):
        """Exact block-causal prefill, ``CHUNK`` rows per model pass (each block still sees only itself and the past)."""
        import torch
        ids = torch.tensor(prompts, device="cuda")
        assert ids.shape == (self.B, self.P) and self.P % CHUNK == 0
        build = self.sj._sdar if self.model == "sdar" else self.sj._llada
        for lo in range(0, self.P, CHUNK):
            att = ChunkAttn(self, lo, CHUNK)
            write = lambda l, k, v, lo=lo: self.kj.kv_store(k, v, self.K[l], self.V[l], lo, None, 0)
            build(self.eng, self.B, CHUNK, lo, self.L, att, None, "commit", True, write, self.K, self.V, ids[:, lo:lo + CHUNK], None)()
        for l in range(self.L):
            self.f8[l].filled = 0
            self.f8[l].extend(self.K[l], self.P)
        torch.cuda.synchronize()

    def decode(self, arm, seed=0, gap=0.):
        """As ``gate2j_live.Live.decode`` with preallocated staging. ``gap`` idles after each call (GPU already synchronized)
        and is left out of the returned time. When ``self.trace`` is a dict, token blocks are recorded into it."""
        import torch
        torch.manual_seed(seed)
        mask, Block, G, trace = lj.MASK[self.model], lj.SAMPLER_OF[self.model], self.graphs, self.trace
        fused, commit = arm in ("dense_fused", "locked"), commit_of(arm)
        n, calls, out, ended = Counter(), [], [[] for _ in range(self.B)], [False] * self.B
        self.sampler_ms, self.rows_fetched = 0., 0

        def fetch(r, i):                                             # one full-vocabulary logit row, asked for by the sampler
            self.rows_fetched += 1
            return logits[r, i].float().cpu()
        torch.cuda.synchronize()
        slept, t0 = 0., time.perf_counter()
        for b in range(self.C):
            blocks = [Block(mask) for _ in range(self.B)]
            t = 0
            while True:
                t += 1
                name = pass_of(arm, b, t)
                if name == "fused":                                  # commits block b - 1 and runs Step 0 of block b
                    rows, dst = [p + [mask] * BLOCK for p in prev], self.ids64
                else:
                    rows, dst = [x.cur for x in blocks], self.ids32
                self.stage.put(rows, dst)
                if trace is not None:
                    trace[name].append([list(r) for r in rows])
                g, logits = G[f"{name}|{b}"]
                g.replay()
                n[name] += 1
                self.host.copy_(self.head, non_blocking=True)
                torch.cuda.synchronize()
                h0 = time.perf_counter()
                x0, p0 = self.host[0].long().tolist(), self.host[1].tolist()
                for r, blk in enumerate(blocks):
                    if not blk.done:
                        blk.update(x0[r], p0[r], lambda i, r=r: fetch(r, i))
                self.sampler_ms += (time.perf_counter() - h0) * 1e3
                if gap:
                    s0 = time.perf_counter()
                    time.sleep(gap)
                    slept += time.perf_counter() - s0
                if all(x.done for x in blocks):
                    break
            prev = [x.cur for x in blocks]
            calls.append(t)
            for r in range(self.B):
                out[r] += prev[r]
                ended[r] = ended[r] or any(s in prev[r] for s in lj.STOP[self.model])
            if all(ended) or b + 1 == self.C:
                break
            if not fused:
                self.stage.put(prev, self.ids32)
                if trace is not None:
                    trace[commit].append([list(r) for r in prev])
                G[f"{commit}|{b}"][0].replay()
                n[commit] += 1
        torch.cuda.synchronize()
        return time.perf_counter() - t0 - slept, calls, n, out, all(ended)


def kernel_config(eng, model, B, length, gate, pt):
    """Kernel choices of the matching Gate 2J ablation, or the same ablation run now for a geometry it did not cover."""
    from experiments import gate2i_e2e as e
    from experiments import gate2j_analyze as an
    from experiments import gate2j_e2e as j
    name = f"{model}_{B}x{length}"
    rec = c.read(KERNELS / f"ablate_{model}_final.json")["results"].get(name)
    path = c.S1 / f"live_kernels_{name}.json"
    if rec is None and path.exists():
        rec = c.read(path)
    if rec is None:
        g = j.Geom(eng, model, B, length, gate, pt)
        graphs = e.capture(j.ablation_ops(g))
        pt.scope = f"{name}|ablate"
        pt.time_jobs(graphs, {k: (k, None) for k in graphs}, 5, 4, gate, seed=length + B)
        rec = dict(stats=pt.stats(), chosen={k: str(v) for k, v in g.chosen.items()}, tuning=g.tuning)
        c.write_public(path, rec)
        del g, graphs
        e.free()
    cfg = {k: ast.literal_eval(v) if isinstance(v, str) else v for k, v in rec["chosen"].items()}
    cfg["steps"] = an.step_costs(rec["stats"], model)[2]
    return cfg


def timed_decode(live, pt, arm, seed, gap):
    """One decode at the locked clock: a run whose clock left the lock is repeated after a pause (clock rule only)."""
    low = 0
    for attempt in range(RETRIES):
        time.sleep(.5 * (attempt + 1))
        w0 = time.monotonic()
        W, calls, n, out, ended = live.decode(arm, seed=seed, gap=gap)
        w = pt.clock_window(w0, time.monotonic())
        if int(w[:, 1].min()) >= c.LOCK_MHZ:
            break
        low += 1
    return dict(arm=arm, W_ms=W * 1e3, sampler_ms=live.sampler_ms, logit_rows_fetched=live.rows_fetched, block_calls=calls, passes=dict(n), ended=ended, gap_ms=gap * 1e3, runs_below_lock_discarded=low,
                mean_mhz=float(w[:, 1].mean()), min_mhz=int(w[:, 1].min()), max_power_w=float(w[:, 3].max() / 1e3),
                output_sha256=hashlib.sha256(json.dumps(out).encode()).hexdigest()), out


def step_costs(live, pt, gate, B, recorded):
    """Median cost of every pass of the middle block, averaged over recorded mid-decode token blocks. ``eot_buffer``: the
    same pass on a block of end-of-text tokens, which is what Gate 2J timed."""
    import torch
    mid, stop = live.C // 2, lj.STOP[live.model]
    dst = lambda name: live.ids64 if name == "fused" else live.ids32
    jobs, made = {}, {}
    pt.scope = f"live|{live.model}|{B}|{live.P}"
    for name in sorted({k.split("|")[0] for k in live.graphs if k.endswith(f"|{mid}")}):
        snaps = pick_snapshots(recorded[name], stop, SNAPSHOTS, seed=B)
        made[name] = len(snaps)
        for i, rows in enumerate(snaps):
            t = torch.tensor(rows, device="cuda")
            jobs[f"{name}#{i}"] = (f"{name}|{mid}", lambda t=t, d=dst(name): d.copy_(t))
        eot = torch.full_like(dst(name), stop[0])
        jobs[f"{name}#eot"] = (f"{name}|{mid}", lambda t=eot, d=dst(name): d.copy_(t))
    pt.time_jobs(live.graphs, jobs, 5, 4, gate, seed=B)
    st, out = pt.stats(), {}
    for name, k in made.items():
        rows = [st[f"{name}#{i}"] for i in range(k)]
        eot = st[f"{name}#eot"]
        out[name] = dict(ms=sum(r["ms"] for r in rows) / k if k else None, snapshots=k, ms_min=min((r["ms"] for r in rows), default=None),
                         ms_max=max((r["ms"] for r in rows), default=None), eot_buffer_ms=eot["ms"],
                         min_mhz=min(r["min_mhz"] for r in rows + [eot]), max_power_w=max(r["max_power_w"] for r in rows + [eot]))
    return out


def cmd_run(args):
    os.umask(0o077)
    c.frozen_protocol()
    c.checkpoint(args.stop_hours)
    c.lease_env()
    import torch
    from experiments import gate2i_e2e as e
    from experiments import gate2j_kernels, gate2j_cohorts, gate2j_analyze, gate2j_e2e  # noqa: F401
    from experiments.gate2j_timing import PowerTimer
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    torch.set_grad_enabled(False)
    e.setup(c.S1)
    eng, _ = e.load_engine(args.model)
    if args.model == "llada":
        eng.route_mode = "native"                                    # the model's own expert routing
    path, res, private = c.S1 / f"live_{args.model}_{args.tag}.json", {}, {}

    def save(status):
        c.write_public(path, c.scrub_paths(dict(
            gate="2K", stage=args.stage, model=args.model, length=args.length, status=status, results=res, clock=clk, audit=False,
            utc=c.utc(), lease_hours=round(c.lease_hours(), 4), **c.git_identity())))
    with torch.inference_mode(), Gate() as gate, locked_clocks(c.LOCK_MHZ) as clk, PowerTimer(args.tag) as pt:
        for B in args.batches:
            groups_n, repeats = (args.prompts1, args.repeats1) if B == 1 else (args.groups8, args.repeats8)
            prompts = load_prompts(args.model, args.length, groups_n * B)
            groups = [prompts[i:i + B] for i in range(0, len(prompts) // B * B, B)][:groups_n]
            cfg, t0 = kernel_config(eng, args.model, B, args.length, gate, pt), time.time()
            live = Live(eng, args.model, B, args.length, args.blocks, cfg)
            live.prefill(groups[0])
            live.capture()
            print(f"B={B}: {len(live.graphs)} graphs, {len(groups)} groups, {time.time() - t0:.0f}s, "
                  f"{torch.cuda.memory_allocated() / 2 ** 30:.1f} GB lease={c.lease_hours():.3f}h", flush=True)
            recorded, runs, gap, tried = defaultdict(list), [], None, []
            for gi, grp in enumerate(groups):
                c.checkpoint(args.stop_hours)
                tp = time.time()
                live.prefill(grp)
                live.trace = recorded
                for a in args.arms:                                  # untimed warm-up; also records token blocks
                    live.decode(a, seed=gi)
                live.trace = None
                if gap is None:                                      # smallest pause at which the heaviest arms hold the lock
                    for gap in GAPS:
                        low = []
                        for a in ("dense_std", "dense_fused"):
                            time.sleep(.5)
                            w0 = time.monotonic()
                            live.decode(a, seed=gi, gap=gap)
                            low.append(int(pt.clock_window(w0, time.monotonic())[:, 1].min()))
                        tried.append(dict(gap_ms=gap * 1e3, min_mhz=min(low)))
                        if min(low) >= c.LOCK_MHZ:
                            break
                before, rng = gate.snapshot(), random.Random(100 * B + gi)
                for rep in range(repeats):
                    for a in rng.sample(args.arms, len(args.arms)):
                        rec, out = timed_decode(live, pt, a, gi, gap)
                        runs.append(dict(rec, group=gi, repeat=rep))
                        private[f"{args.length}|{B}|{gi}|{a}"] = out
                assert gate.snapshot() == before, "graph capture or compile inside a timed decode"
                line = {a: round(min(r["W_ms"] for r in runs if r["group"] == gi and r["arm"] == a), 1) for a in args.arms}
                print(f"B={B} group {gi}: W ms {line} gap={gap * 1e3:.0f}ms {time.time() - tp:.0f}s lease={c.lease_hours():.3f}h", flush=True)
            steps = step_costs(live, pt, gate, B, recorded)
            for r in runs:
                r["composed_ms"] = sum(v * steps[k]["ms"] for k, v in r["passes"].items())
                r["composed_eot_ms"] = sum(v * steps[k]["eot_buffer_ms"] for k, v in r["passes"].items())
            res[f"{args.model}_{B}x{args.length}"] = dict(groups=len(groups), batch=B, blocks=args.blocks, gap_ms=gap * 1e3, gap_search=tried,
                                                          steps_chosen=cfg["steps"], runs=runs, step_costs=steps)
            save("partial")
            del live
            e.free()
        save("complete")
    c.write_private(c.PRIVATE / f"live/live_{args.model}_{args.tag}.json", private)
    print("done", args.tag, flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("prepare", "run"))
    ap.add_argument("--model", choices=("sdar", "llada"))
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--length", type=int, default=32768)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--prompts1", type=int, default=8, help="prompts at batch 1")
    ap.add_argument("--repeats1", type=int, default=3)
    ap.add_argument("--groups8", type=int, default=6, help="prompt batches at batch 8")
    ap.add_argument("--repeats8", type=int, default=2)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--tag", default="")
    ap.add_argument("--stage", default="C6a_live", help="C6a_split marks a diagnostic rerun that the verdict does not read")
    ap.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    a = ap.parse_args()
    cmd_prepare(a) if a.cmd == "prepare" else cmd_run(a)
