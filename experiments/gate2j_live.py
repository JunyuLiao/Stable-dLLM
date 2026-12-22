"""Gate 2J (D-094) Stage 3 live multi-block decode for SDAR-8B-Chat-b32 and LLaDA2.2-mini: a real batched decode loop on
real LongBench v1 summarization prompts, timed end to end after prefill with every audit counter off.

All arms share one loop, one sampler and one prefilled cache. They differ only in the captured CUDA graph that serves
each pass:

* ``dense_std``     separate Commit and dense steps with the kernels of Gate 2I (unmodified dense);
* ``dense_std_opt`` the same schedule with the general Gate 2J speedups (native layout, final-layer pruning);
* ``dense_fused``   ``[Commit(c) || Step 0(c+1)]`` in one 64-row pass, dense steps otherwise;
* ``fix@95``        separate Commit, tile selection at Step 0, every 4 steps;
* ``locked``        fused transition from block 2 on, first selection at Step 1, every 4 steps.

The batch decodes in lockstep: a block ends when every request has finished it. The samplers are the models' own rules
(temperature 0) evaluated on the CPU from one (token, confidence) transfer per step; ``tests/test_gate2j.py`` checks the
LLaDA rule against the publisher's code. Prompts are middle-truncated to one common length (official LongBench rule).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
from collections import Counter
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
from experiments import gate2j_common as c  # noqa: E402

BLOCK = 32
ARMS = ("dense_std", "dense_std_opt", "dense_fused", "fix@95", "locked")
MASK = {"sdar": 151669, "llada": 156895}
STOP = {"sdar": (151645, 151643), "llada": (156892,)}
DELETE, SPLIT = 156930, 156931


# ================================================================================================ samplers (CPU)
class SdarBlock:
    """SDAR low-confidence-dynamic rule: accept every masked position above 0.9, at least one per step."""

    def __init__(self, mask):
        self.cur, self.mask, self.done, self.step = [mask] * BLOCK, mask, False, 0

    def update(self, x0, p0, row_logits):
        masked = [i for i, t in enumerate(self.cur) if t == self.mask]
        high = [i for i in masked if p0[i] > 0.9]
        if not high:                                                  # transfer schedule: 32 steps -> 1 per step
            high = [max(masked, key=lambda i: p0[i])]
        for i in high:
            self.cur[i] = x0[i]
        self.step += 1
        self.done = self.mask not in self.cur


class LladaBlock:
    """``LLaDA2MoeModelLM._joint_decode_block`` for an all-[MASK] block at temperature 0 (threshold 0.5, editing
    threshold 0, 16 post steps, 32 scheduled steps)."""
    STEPS, THRESHOLD, EDIT, POST, CAP = 32, .5, 0., 16, 1000

    def __init__(self, mask):
        self.cur, self.mask, self.orig, self.seen = [mask] * BLOCK, mask, [True] * BLOCK, set()
        self.post = self.step = 0
        self.done = False
        self._enter()

    def _enter(self):
        """Loop head: masks left, post-step count and the exit guards."""
        self.midx = [t == self.mask for t in self.cur]
        self.new = sum(self.midx) - sum(o and m for o, m in zip(self.orig, self.midx))
        self.post = self.post + 1 if sum(self.midx) == self.new else 0
        if (not any(self.midx) and self.post > self.POST) or self.step >= self.CAP:
            self.done = True

    def update(self, x0, p0, row_logits):
        import torch
        x0, old, mask, m = list(x0), list(self.cur), self.midx, set()
        if any(mask):
            idx = [i for i in range(BLOCK) if mask[i]]
            if self.step < self.STEPS:
                need = 1 + self.new                                   # 32 masks over 32 steps = 1 per step
                high = [i for i in idx if p0[i] > self.THRESHOLD]
                m = set(high) if len(high) >= need else set(sorted(idx, key=lambda i: -p0[i])[:need])
            else:
                m = set(idx)
        t2t = {i for i in range(BLOCK) if not mask[i] and p0[i] > self.EDIT and old[i] != x0[i]}
        final = self.post >= self.POST
        if final:
            m = {i for i in range(BLOCK) if mask[i]}
            for i in m | t2t:
                if x0[i] in (SPLIT, DELETE):
                    r = row_logits(i).clone()
                    r[SPLIT] = r[DELETE] = -float("inf")
                    x0[i] = int(r.argmax())
        blk = list(old)
        for i in m | t2t:
            blk[i] = x0[i]
        if (m or t2t) and not final and tuple(blk) in self.seen:
            for _ in range(5):                                        # publisher anti-loop resampling
                changed = [i for i in range(BLOCK) if blk[i] != old[i]]
                if not changed:
                    break
                i = changed[int(torch.randint(len(changed), (1,)))]
                r = row_logits(i).clone()
                r[blk[i]] = -float("inf")
                blk[i] = int(r.argmax())
                if tuple(blk) not in self.seen:
                    break
        self.seen.add(tuple(blk))
        tok, orig = [], []
        for t, o_tok, o in zip(blk, old, self.orig):                  # consume DELETE / SPLIT at fixed block length
            if t == DELETE:
                continue
            if t == SPLIT:
                tok += [self.mask, o_tok]
                orig += [False, o]
            else:
                tok.append(t)
                orig.append(o)
        pad = max(0, BLOCK - len(tok))
        self.cur, self.orig = (tok + [self.mask] * pad)[:BLOCK], (orig + [False] * pad)[:BLOCK]
        self.step += 1
        if self.cur == old and self.mask not in self.cur:
            self.done = True
        else:
            self._enter()


SAMPLER_OF = {"sdar": SdarBlock, "llada": LladaBlock}


def middle_truncate(ids, n):
    """Official LongBench rule: keep the first and last halves."""
    return list(ids) if len(ids) <= n else list(ids[:n // 2]) + list(ids[-(n - n // 2):])


# ================================================================================================ GPU side
class Live:
    def __init__(self, eng, model, batch, prompt_len, blocks, chosen):
        import torch
        from experiments import gate1_10_kernels as k10
        from experiments import gate1_8_kernels as k8
        from experiments import gate2h_kernels as kh
        from experiments import gate2j_kernels as kj
        from experiments import gate2j_steps as sj
        from experiments.gate1_18_screen import primal_plan
        from experiments.gate1_bvsa_selectors import prefix_budget
        from experiments.gate3_dg_consumer import PartialPool
        from experiments import gate3_kernels as k3
        from experiments.gate2j_e2e import STEP_OPS, switches
        assert prompt_len % 64 == 0
        s = sj.SHAPE[model]
        self.eng, self.model, self.B, self.P, self.C = eng, model, batch, prompt_len, blocks
        self.L, NH, NKV = s["L"], s["NH"], s["NKV"]
        U, KV, B, scale, cap = batch * NH, batch * NKV, batch, 128 ** -.5, prompt_len + BLOCK * (blocks + 1) + 64
        self.KV, self.k10, self.sj, self.kj = KV, k10, sj, kj
        bf, dev = torch.bfloat16, "cuda"
        self.K = [torch.zeros((KV, cap, 128), device=dev, dtype=bf) for _ in range(self.L)]
        self.V = [torch.zeros((KV, cap, 128), device=dev, dtype=bf) for _ in range(self.L)]
        self.f8 = [k10.FP8Keys(KV, cap, 128, dev) for _ in range(self.L)]
        for f in self.f8:                                            # scales are fixed per request at prefill
            f.chan.fill_(1.)
        self.ids32 = torch.zeros((B, 32), dtype=torch.long, device=dev)
        self.ids64 = torch.zeros((B, 64), dtype=torch.long, device=dev)
        self.head = torch.zeros((2, B, 32), device=dev)              # (token id, confidence) of the last pass
        self.host = torch.zeros((2, B, 32), pin_memory=True)
        self.pool, self.scale, self.chosen, self.NH, self.NKV = PartialPool(), scale, chosen, NH, NKV
        K, V, step = self.K, self.V, self.step
        cut = lambda x, n: x[:, :n]
        ds, fs = chosen["dense_varlen"], chosen["fused_gate2h"]
        (nds, ndt), (nfs, nft) = chosen["dense_native"], chosen["fused_native"]
        ops = {}
        for b in range(blocks):
            n = prompt_len + BLOCK * (b + 1)                         # rows visible to block b (0-based), itself included
            T, m0 = -(-n // 64), (n - BLOCK) // 64
            d0 = k8.SplitDenseFused(U, KV, n, ds, scale, dev)
            d1 = kj.NativeDense(B, NH, NKV, n, nds, scale, dev, pool=self.pool, tile_mn=ndt and (128, ndt))
            A0 = lambda l, q, k, v, d0=d0, n=n: d0(q, cut(k, n), cut(v, n))
            A1 = lambda l, q, k, v, d1=d1: d1(q, k, v)
            must, budget = range(m0, T), prefix_budget(T, T - m0, .95)
            parm, quota, kcap, floor = primal_plan(budget, m0, NH)
            cons = [k8.FoldedSparse(U, T, chosen["sparse"], scale, dev, bos=True) for _ in range(self.L)]
            hold = [torch.zeros((U, T), dtype=torch.bool, device=dev) for _ in range(self.L)]
            for h, x in zip(hold, cons):
                h[:, 0], h[:, m0:] = True, True
                x.pack(h)
            lm, work = torch.empty((U, T, 32), device=dev), k10.FloorWorkspace(U, T, 32, kcap, T, dev)

            def refresh(l, q, k, v, n=n, T=T, m0=m0, must=must, parm=parm, quota=quota, kcap=kcap, floor=floor, cons=cons,
                        hold=hold, lm=lm, work=work):
                k, v = cut(k, n), cut(v, n)
                x = k3.fast_lse(q, k, self.f8[l].buf, self.f8[l].chan, scale, m0, n, out=lm)
                keep = k3.select_principled_fast(x, must, kcap, U * quota, workspace=work, q=q, k=k, form=parm.rank, tiles=T,
                                                 mandatory_tiles=must, batch=B, bos=parm.bos, scale=scale,
                                                 units_per_kv=NH // NKV, floor=floor)
                hold[l].copy_(keep)
                cons[l].pack(hold[l])
                return cons[l](q, k, v)
            held = lambda l, q, k, v, n=n, cons=cons: cons[l](q, cut(k, n), cut(v, n))
            L1 = kj.NativeDense(B, NH, NKV, n + BLOCK, nds, scale, dev, pool=self.pool)
            L0 = k8.SplitDenseFused(U, KV, n + BLOCK, ds, scale, dev)
            m = n + BLOCK
            attn = dict(dense0=(A0, False), dense1=(A1, True), held=(held, False), ref=(refresh, False))
            if b + 1 < blocks:
                f0 = kh.FusedCommitStep0Attn(U, KV, m, fs, scale, dev)
                fg = kj.GqaMergeFused(U, KV, m, scale, dev)
                f1 = kj.NativeFused(B, NH, NKV, m, nfs, scale, dev, pool=self.pool, tile_mn=nft and (128, nft))
                attn.update(fused0=(lambda l, q, k, v, f=f0, m=m: f(q, cut(k, m), cut(v, m)), False),
                            fused_gqa=(lambda l, q, k, v, f=fg, m=m: f(q, cut(k, m), cut(v, m)), False),
                            fused1=(lambda l, q, k, v, f=f1: f(q, k, v), True))
            last = {True: lambda l, q, k, v, f=L1: f(q, k, v), False: lambda l, q, k, v, f=L0, m=m: f(q, cut(k, m), cut(v, m))}

            def add(key, name, attn=attn, last=last, n=n):
                kind, a, flags = STEP_OPS[name]
                fn, native = attn[a]
                ops[key] = step(n + BLOCK if kind == "fused" else n, fn, kind=kind, native=native, attn_last=last[native],
                                **switches(flags, self.f8))
            d = chosen["steps"]
            add(f"dense_std|{b}", "dense_0_before")
            for key in ("dense", "held", "full"):
                add(f"{key}|{b}", d[key])
            if b + 1 < blocks:
                add(f"commit_std|{b}", "commit_0_before")
                add(f"commit|{b}", d["commit"])
                add(f"commit_fp8|{b}", d["commit_fp8"])
                add(f"fused|{b + 1}", d["fused"])
        self.ops, self.graphs = ops, {}

    def step(self, n, attn, *, kind="dense", **kw):
        """One pass; passes with an LM head end with the shared (token, confidence) read-out."""
        import torch
        body = self.sj.make_step(self.model, self.eng, self.B, n, self.K, self.V, attn, kind=kind,
                                 ids=self.ids64 if kind == "fused" else self.ids32, **kw)[0]
        if kind == "commit":
            return body

        def run():
            lo = body().reshape(self.B, 32, -1)
            p, t = torch.softmax(lo.float(), -1).max(-1)
            self.head[0].copy_(t)
            self.head[1].copy_(p)
            return lo
        return run

    def prefill(self, prompts):
        """Exact block-causal prefill: one eager Commit pass per prompt block of the whole batch."""
        import torch
        ids = torch.tensor(prompts, device="cuda")
        assert ids.shape == (self.B, self.P)
        for lo in range(0, self.P, BLOCK):
            n = lo + BLOCK
            att = self.kj.NativeDense(self.B, self.NH, self.NKV, n, 1, self.scale, "cuda", pool=self.pool)
            self.sj.make_step(self.model, self.eng, self.B, n, self.K, self.V, lambda l, q, k, v: att(q, k, v), kind="commit",
                              prune=True, store=True, ids=ids[:, lo:n])[0]()
        for l in range(self.L):
            self.f8[l].filled = 0
            self.f8[l].extend(self.K[l], self.P)
        torch.cuda.synchronize()

    def capture(self):
        """Capture every pass once, in one shared memory pool (each graph's outputs are read before the next replay)."""
        import torch
        handle = torch.cuda.graph_pool_handle()
        for key, op in self.ops.items():
            op()
            op()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=handle):
                res = op()
            self.graphs[key] = (g, res)
        torch.cuda.synchronize()

    # -------------------------------------------------------------------------------------------- decode loop
    def decode(self, arm, seed=0, gap=0.):
        """One lockstep decode after prefill. Returns (seconds, block call counts, pass counter, tokens, ended by EOS).

        ``gap``: idle seconds after every denoising call, left out of the returned time. Continuous dense decoding at batch 8
        draws the board's 700 W limit and loses clock, which would flatter the sparse arms; the gaps keep every arm at the
        locked clock. The GPU is synchronized before a gap starts, so no GPU work can hide inside it."""
        import torch
        torch.manual_seed(seed)
        mask, Block, G = MASK[self.model], SAMPLER_OF[self.model], self.graphs
        fused, sparse = arm in ("dense_fused", "locked"), arm in ("fix@95", "locked")
        dense_key = "dense_std" if arm == "dense_std" else "dense"
        commit_key = {"dense_std": "commit_std", "fix@95": "commit_fp8"}.get(arm, "commit")
        n, calls, out, ended = Counter(), [], [[] for _ in range(self.B)], [False] * self.B
        torch.cuda.synchronize()
        slept, t0 = 0., time.perf_counter()
        for b in range(self.C):
            blocks = [Block(mask) for _ in range(self.B)]
            t = 0
            while True:
                t += 1
                if fused and b and t == 1:
                    key = f"fused|{b}"                               # commits block b - 1 and runs Step 0 of block b
                    self.ids64.copy_(torch.tensor([p + [mask] * 32 for p in prev]).pin_memory(), non_blocking=True)
                else:
                    first = 2 if fused and b else 1
                    key = f"{dense_key}|{b}" if not sparse else f"full|{b}" if (t - first) % 4 == 0 else f"held|{b}"
                    self.ids32.copy_(torch.tensor([x.cur for x in blocks]).pin_memory(), non_blocking=True)
                g, logits = G[key]
                g.replay()
                n[key.split("|")[0]] += 1
                self.host.copy_(self.head, non_blocking=True)
                torch.cuda.synchronize()
                x0, p0 = self.host[0].long().tolist(), self.host[1].tolist()
                for r, blk in enumerate(blocks):
                    if not blk.done:
                        blk.update(x0[r], p0[r], lambda i, r=r: logits[r, i].float().cpu())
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
                ended[r] = ended[r] or any(s in prev[r] for s in STOP[self.model])
            if all(ended) or b + 1 == self.C:
                break
            if not fused:
                self.ids32.copy_(torch.tensor(prev).pin_memory(), non_blocking=True)
                G[f"{commit_key}|{b}"][0].replay()
                n[commit_key] += 1
        torch.cuda.synchronize()
        return time.perf_counter() - t0 - slept, calls, n, out, all(ended)


def choose(model, tag):
    """Kernel configuration of the matching 32K-class Stage 1 / Stage 3 record (same batch), read back from JSON."""
    rec = c.read(c.STAGE1 / f"ablate_{model}_{tag}.json")["results"]
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=("sdar", "llada"), required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--config-tag", required=True, help="ablation record that supplies the kernel choices")
    ap.add_argument("--length", type=int, default=16384)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--pace-ms", type=float, default=60., help="idle gap after each call in the extra paced runs (batch > 1)")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args(argv)
    os.umask(0o077)
    assert c.read(c.PROTOCOL).get("status") == "frozen"
    c.unseen_guard(f"{args.model}_lbv1_unseen")
    c.bind_gate2i("dev")
    c.checkpoint()
    c.lease_env()
    import torch
    from experiments import gate2i_e2e as e
    from experiments import gate2j_analyze as an
    from experiments import gate2j_cohorts as co
    from experiments.gate2j_timing import PowerTimer
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    torch.set_grad_enabled(False)
    rows = [r for r in co.load_lbv1(args.model) if r["task"] in ("gov_report", "multi_news", "qmsum") and
            len(r["ids"]) >= args.length][:args.prompts]
    prompts = [middle_truncate(r["ids"], args.length) for r in rows]
    e.setup(c.STAGE3)
    eng, _ = e.load_engine(args.model)
    if args.model == "llada":
        eng.route_mode = "native"                                    # live decode: the model's own expert routing
    res, private = {}, {}
    with torch.inference_mode(), Gate() as gate, locked_clocks(c.LOCK_MHZ) as clk, PowerTimer(args.tag) as pt:
        for B in args.batches:
            use = 8 if B == 1 else len(prompts) // B * B
            chosen = choose(args.model, args.config_tag)
            name = min((k for k in chosen if k.startswith(f"{args.model}_{B}x")), key=lambda k: abs(int(k.split("x")[1]) - args.length))
            rec = chosen[name]
            cfg = {k: ast.literal_eval(v) if isinstance(v, str) else v for k, v in rec["chosen"].items()}
            cfg["steps"] = an.step_costs(rec["stats"], args.model)[2]
            t0 = time.time()
            live = Live(eng, args.model, B, args.length, args.blocks, cfg)
            groups = [prompts[i:i + B] for i in range(0, use, B)]
            live.prefill(groups[0])
            live.capture()
            print(f"B={B}: {len(live.graphs)} graphs in {time.time() - t0:.0f}s, "
                  f"{torch.cuda.memory_allocated() / 2 ** 30:.1f} GB", flush=True)
            runs, rng = [], random.Random(7)
            for gi, grp in enumerate(groups):
                live.prefill(grp)
                for a in args.arms:                                  # untimed warm-up
                    live.decode(a, seed=gi)
                before = gate.snapshot()
                modes = [("continuous", 0.)] + ([("paced", args.pace_ms / 1e3)] if B > 1 and args.pace_ms else [])
                for rep in range(args.repeats):
                    for (mode, gap), a in rng.sample([(m, a) for m in modes for a in args.arms], len(modes) * len(args.arms)):
                        time.sleep(.5)
                        w0 = time.monotonic()
                        W, calls, n, out, ended = live.decode(a, seed=gi, gap=gap)
                        w = pt.clock_window(w0, time.monotonic())
                        runs.append(dict(group=gi, repeat=rep, arm=a, mode=mode, W_ms=W * 1e3, block_calls=calls, passes=dict(n), ended=ended,
                                         mean_mhz=float(w[:, 1].mean()), min_mhz=int(w[:, 1].min()),
                                         max_power_w=float(w[:, 3].max() / 1e3), output_sha256=hashlib.sha256(json.dumps(out).encode()).hexdigest()))
                        private[f"{B}|{gi}|{a}"] = out
                assert gate.snapshot() == before, "graph capture or compile inside a timed decode"
                line = {f"{a}|{m}": round(min(r["W_ms"] for r in runs if (r["group"], r["arm"], r["mode"]) == (gi, a, m)), 1)
                        for m, _ in modes for a in args.arms}
                print(f"B={B} group {gi}: W ms {line}", flush=True)
            mid = args.blocks // 2                                   # step costs of the middle block, same graphs
            pt.scope = f"live|{B}"
            jobs = {k: (k, None) for k in live.graphs if k.endswith(f"|{mid}")}
            pt.time_jobs(live.graphs, jobs, 7, 4, gate, seed=B)
            steps = {k.split("|")[0]: v for k, v in pt.stats().items()}
            for r in runs:
                r["composed_ms"] = sum(v * steps[k]["ms"] for k, v in r["passes"].items())
            res[f"{args.model}_{B}x{args.length}"] = dict(prompt_count=use, blocks=args.blocks, config=name, runs=runs,
                                                          step_costs=steps)
            del live
            e.free()
    c.write_private(c.PRIVATE / f"live/live_{args.model}_{args.tag}.json", private)
    c.write_public(c.STAGE3 / f"live_{args.model}_{args.tag}.json", c.scrub_paths(dict(
        gate="2J", stage="stage3_live", model=args.model, length=args.length, results=res, clock=clk, audit=False,
        utc=c.utc(), lease_hours=round(c.lease_hours(), 4), **c.git_identity())))
    print("wrote", args.tag, flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
