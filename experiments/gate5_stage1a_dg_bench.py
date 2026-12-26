"""Gate 5 Stage 1A (D-106): DiffusionGemma-26B-A4B runs of the sparse GLOBAL path, one vLLM build per process.

    parity   exposed GraphWalks 45K prompts, first canvases: output digests of every path that has to agree. FULL build: native
             dense, all-kept, ``a2:carry:r4``, ``fix@95``; PIECEWISE build: the same plus the frozen Gate 2I / 2S-2 paths
    steps    device time of the native, all-kept, held and refresh graphs on the inputs that a request of each length left in
             place (FULL build only), so a per-step crossover does not depend on how many steps a request takes
    live     whole requests: decode time per denoising call, S / N, for each arm and prompt length
    A FULL build runs the first three twice: with vLLM's own layers (``vllm``) and with the native feed-forward half of every layer
    (``native``, the same for dense and sparse arms); outputs are only compared within one of the two.

    parts    the kernels of the five GLOBAL layers on the synthetic paged cache of ``gate2i_e2e.GeomDG``, before and after this
             gate (no engine is built)

Prompts come from one exposed item, cut or repeated to the wanted length; outputs are compared by digest and never scored.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from experiments import gate5_stage1a_bench as b
from experiments import gate5_stage1a_common as c

LENGTHS = c.CELLS["dg"]
CONTEXT, RESERVE = 131072, 1024
STABLE, FIX, ALLKEPT = "a2:carry:r4", "fix@95", "allkept_fa4"


def fit(tokens, n):
    """``n`` prompt tokens from one exposed prompt: its beginning and its end stay, the middle is cut or repeated."""
    n = min(n, CONTEXT - RESERVE)
    head, body, tail = tokens[:256], tokens[256:-1024], tokens[-1024:]
    m = n - len(head) - len(tail)
    return head + (body * (m // len(body) + 1))[:m] + tail


def setup(mode, ranks):
    """The Gate 5 Stage 0 engine setup with the new sparse path installed before the engine is built."""
    from experiments import gate2i_common as g2i
    from experiments import gate2i_dg_runner as d2i
    from experiments import gate2j_policy
    gate2j_policy.install()
    g2i.rebind_gate2e(c.sealed_guard)
    from experiments import gate2d_dg as d2
    from experiments import gate2e_dg as e2dg
    from experiments import gate5_stage1a_dg as dg
    _, r = e2dg.bind()
    d2.STATE["observer"] = False
    binding = r.setup()
    assert binding["FIX_51994"] == "1" and binding["FA4_LOCAL_FIX"] == "1"
    import torch
    worker, sparse = dg.build(mode, ranks=ranks)
    if mode == "PIECEWISE":                                              # the frozen sparse path stays available as reference
        from experiments.diffusiongemma_fresh_20261113 import sampler
        from vllm.model_executor.models import diffusion_gemma as model
        worker.g2i_mask = d2i.install_hooks(worker, torch)
        native = model._compiled_sample_step
        sampler.install(worker.rt.after_sampler)
        worker.samplers = dict(native=native, observed=model._compiled_sample_step)
        use_sampler(worker, "native")
    return worker, sparse, r, d2i, {k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX")}


def use_sampler(worker, kind):
    """The frozen sparse path needs a sampling step that also returns what it accepted, which ``torch.compile`` builds separately. Everything else
    runs with vLLM's own; ``parity`` runs both and compares them."""
    from vllm.model_executor.models import diffusion_gemma as model
    if samplers := getattr(worker, "samplers", None):
        model._compiled_sample_step = samplers[kind]
    else:
        assert kind == "native"


def exposed(n):
    from experiments import gate3_dg_e2e as e3
    _, prepared, rows = e3.gw45k_items()
    ids = [e3.GW45K_WARM] + [i for i in e3.GW45K_IDS if i != e3.GW45K_WARM]
    c.sealed_guard(*ids[:n])
    return [e3.load_tokens(prepared, rows[i]) for i in ids[:n]]


def frozen_request(worker, r, d2i, tokens, arm, seed, max_tokens):
    """A request through the unchanged Gate 2I runner."""
    rec, _, _ = d2i.request(worker, r, tokens, kind=d2i.set_arm(worker, r, arm), seed=seed, max_tokens=max_tokens, clean=False)
    return dict(rec, S_over_N_ms=1e3 * rec["S_seconds"] / rec["N"])


def cmd_parity(args, worker, sparse, r, d2i, gate, layers):
    from experiments import gate5_stage1a_dg as dg
    out = []
    for i, tokens in enumerate(exposed(args.items)):
        for n in args.lengths if i == 0 else (45056,):
            prompt, first = fit(tokens, n), len(out)
            for name, sparse.backbone in layers.items():
                for kind in ("native", "observed") if args.mode == "PIECEWISE" else ("native",):
                    use_sampler(worker, kind)
                    for arm in (None, ALLKEPT, STABLE, FIX):
                        c.checkpoint()
                        rec, _ = dg.request(worker, sparse, prompt, arm=arm, seed=42 + i, max_tokens=args.max_tokens, audit=arm is not None)
                        out.append(dict(item=i, length=len(prompt), path="new", layers=name, sampler=kind, **slim(rec)))
            if args.mode == "PIECEWISE":
                for arm in ("dense_piecewise", ALLKEPT, STABLE, FIX):
                    c.checkpoint()
                    rec = frozen_request(worker, r, d2i, prompt, arm, 42 + i, args.max_tokens)
                    out.append(dict(item=i, length=len(prompt), path="frozen", layers="vllm", sampler="observed", **slim(dict(rec, arm="dense" if arm.startswith("dense") else arm))))
            for x in out[first:]:
                print(x["length"], x["path"], x["layers"], x["sampler"], x["arm"], x["output_sha256"][:12], x["N"], x["C"], round(x["S_over_N_ms"], 2), x.get("global_skip"), flush=True)
    return out


def slim(rec):
    keep = ("arm", "T", "N", "C", "S_over_N_ms", "S_seconds", "W_seconds", "output_sha256", "captures_inside", "compiles_inside", "global_skip", "steps", "skip")
    return {k: rec[k] for k in keep if k in rec}


def cmd_live(args, worker, sparse, r, d2i, gate, layers):
    """Whole requests. ``min_mhz``, ``max_power_w``: over the whole request, prompt included."""
    from experiments import gate5_stage1a_dg as dg
    from experiments.gate2j_timing import PowerTimer
    tokens, out = exposed(1)[0], []
    with PowerTimer(f"dg_live_{args.mode}_{args.tag}") as pt:
        for n in args.lengths:
            live_length(args, worker, sparse, r, d2i, layers, fit(tokens, n), n, out, pt, dg)
    return out


def live_length(args, worker, sparse, r, d2i, layers, prompt, n, out, pt, dg):
    arms = [("new", name, arm) for name in layers for arm in (None, ALLKEPT, STABLE)] + ([("frozen", "vllm", STABLE)] if args.mode == "PIECEWISE" else [])
    for rep in range(args.repeats + 1):
        for path, name, arm in arms if rep % 2 else arms[::-1]:
            c.checkpoint()
            sparse.backbone = layers[name]
            use_sampler(worker, "native" if path == "new" else "observed")
            t0 = time.monotonic()
            if path == "new":
                rec, _ = dg.request(worker, sparse, prompt, arm=arm, seed=42, max_tokens=args.max_tokens)
            else:
                rec = dict(frozen_request(worker, r, d2i, prompt, arm, 42, args.max_tokens), arm=arm)
            if rep:
                clock = pt.clock_window(t0, time.monotonic())
                out.append(dict(length=len(prompt), path=path, layers=name, repeat=rep, min_mhz=int(clock[:, 1].min()), max_power_w=float(clock[:, 3].max() / 1e3), **slim(rec)))
    by = {}
    for x in out:
        if x["length"] == len(prompt):
            by.setdefault((x["path"], x["layers"], x["arm"]), []).append(x)
    print(n, {":".join(map(str, k)): (round(min(x["S_over_N_ms"] for x in v), 2), v[0]["N"], v[0]["C"], max(x["captures_inside"] for x in v), min(x["min_mhz"] for x in v)) for k, v in by.items()}, flush=True)


def cmd_steps(args, worker, sparse, r, d2i, gate, layers):
    """Replays of the captured graphs. The request before each length loads the KV cache and the engine's input buffers, which
    then hold the last canvas of that request."""
    from experiments import gate5_stage1a_dg as dg
    from experiments.gate2j_timing import PowerTimer
    tokens, out = exposed(1)[0], {}
    mgr = sparse.manager
    (desc,) = sparse.descs
    own = {name: x.graphs if x else {**sparse.graphs, (desc, "dense"): mgr.graphs[desc]} for name, x in layers.items()}
    graphs = {(name, kind): (own[name][desc, kind], None) for name in layers for kind in ("dense", "held", "refresh")}
    sparse.backbone = None
    with PowerTimer(f"dg_steps_{args.tag}") as pt:
        for n in args.lengths:
            c.checkpoint()
            prompt = fit(tokens, n)
            dg.request(worker, sparse, prompt, arm=STABLE, seed=42, max_tokens=256)
            _, length, start, rows = sparse.last
            assert rows == dg.CANVAS == length - start
            m0 = start // 64
            refresh = dg.step_row(length, start, filled=max(0, 64 * m0 - dg.CANVAS))         # one canvas of new FP8 keys
            held = dg.step_row(length, start, base=m0, filled=64 * m0)
            kept = dg.step_row(length, start, base=0)

            def load(name, row, again=False):
                def fn():
                    if again:                                            # the lists of a refresh at this length
                        sparse.write_row(refresh)
                        graphs[name, "refresh"][0].replay()
                    elif row is kept:
                        for x in sparse.count:
                            x.zero_()
                    sparse.write_row(row)
                return fn
            jobs = {}
            for x in layers:
                jobs.update({f"{x}:dense": ((x, "dense"), None), f"{x}:allkept": ((x, "held"), load(x, kept)), f"{x}:held": ((x, "held"), load(x, held, True)),
                             f"{x}:refresh": ((x, "refresh"), load(x, refresh))})
            sparse.causal.zero_()                                            # the request ended with a commit pass; time denoising steps
            pt.scope = f"dg|{n}"
            pt.time_jobs(graphs, jobs, args.rounds, 1, gate, seed=n)
            out[str(n)] = dict(prompt_tokens=start, stats=pt.stats(), counters=b.counters(graphs, jobs), same_state={x: same_state(mgr, graphs, jobs, x) for x in layers})
            print(n, {k: (round(v["ms"], 3), v["min_mhz"]) for k, v in out[str(n)]["stats"].items()}, out[str(n)]["counters"], out[str(n)]["same_state"], flush=True)
    return out


def same_state(mgr, graphs, jobs, layers):
    """Hidden states of the canvas after each graph on the same inputs and cache. The all-kept graph must reproduce the native
    one, and a held step the refresh step whose tile lists it reads."""
    import torch
    from experiments import gate5_stage1a_dg as dg

    def hidden(name):
        graph, load = jobs[f"{layers}:{name}"]
        if load:
            load()
        graphs[graph][0].replay()
        torch.cuda.synchronize()
        return mgr.hidden_states[:dg.CANVAS].clone()
    out = {}
    for name, a, b in (("allkept_vs_dense", "allkept", "dense"), ("dense_vs_dense", "dense", "dense"), ("held_vs_refresh", "held", "refresh")):
        x, y = hidden(a), hidden(b)
        d = (x.float() - y.float()).abs()
        out[name] = dict(same_bits=bool((x == y).all()), max_abs=float(d.max()), values_differ=float((x != y).float().mean()),
                         cos=float(torch.nn.functional.cosine_similarity(x.double().flatten(), y.double().flatten(), 0)))
    return out


def cmd_parts(args):
    """Same cache, queries and kept tiles on both sides. ``bos``: the PyTorch operations for token 0, which are part of
    ``select`` and ``disc`` (the FP8 scan alone); ``select_store`` also copies one canvas of new keys to FP8."""
    import torch
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_13_kernels as k13
    from experiments import gate2i_e2e as e
    from experiments import gate2i_policy as gp
    from experiments import gate5_stage1a_dg as dg
    out = {}
    with b.session("dg_parts") as (gate, clk, pt):
        e.setup(c.STUDY / "before")
        for n in args.lengths:
            c.checkpoint()
            length = min(n + dg.CANVAS, CONTEXT)
            g = e.GeomDG(length, gate)
            st, res, L, U = g.st, g.res, range(len(dg.GLOBAL)), dg.UNITS
            each = lambda fn: (lambda: [fn(l) for l in L] and None)
            maps = [m.clone() for m in g.keep]
            sg = dg.SparseGlobal(ranks=args.ranks)
            sg.cache, sg.table = [st.cache] * len(L), st.table
            row = dg.step_row(length, length - dg.CANVAS)
            sg.write_row(row)
            for l in L:                                                                     # scales and FP8 copy of all keys
                sg.scales(l)
                sg.select(l, st.query, st.cache, st.table)
            copied = lambda new: sg.write_row(row[:10] + [64 * row[4] - new, 0])            # ``new``: keys committed since the last selection
            copied(0)
            chain = sg.call

            def torch_only(l):
                sg.call = lambda *a: None
                try:
                    sg.select(l, st.query, st.cache, st.table)
                finally:
                    sg.call = chain
            ops = dict(before_dense=g.ops["attn_dense"], before_allkept=g.ops["attn_allkept"], before_held=g.ops["attn_held"], before_refresh=g.ops["attn_ref"],
                       before_fp8_store=g.ops["commit_fp8"], before_discovery=each(lambda l: k13.dg_fp8_fast_lse_discovery(
                           st.q3, st.cache, st.table, st.f8.buf, st.f8.chan, g.m0, length, out=g.lm[l], qh=st.q3.stride(0), qr=st.q3.stride(1))),
                       before_anchor=each(lambda l: gp.dg_anchor(st.q3, st.cache, st.table, st.f8, g.m0, length, g.plan, g.lm[l], g.keep[l], g.work)),
                       before_pages=each(lambda l: res.refresh(l, maps[l], st.cache, st.table, length, st.n, st.splits)),
                       select=each(lambda l: sg.select(l, st.query, st.cache, st.table)), select_store=each(lambda l: sg.select(l, st.query, st.cache, st.table)),
                       disc=each(lambda l: sg.select(l, st.query, st.cache, st.table, 1)), bos=each(torch_only),
                       held=each(lambda l: sg.attention("held", l, st.query, st.cache, st.table, st.output)))
            graphs = e.capture(ops)
            for l in L:                                                                     # both consumers read the same tiles
                res.refresh(l, maps[l], st.cache, st.table, length, st.n, st.splits)
                mine = sg.fa4.layer(dg.GLOBAL[l], 32)
                mine.pages[:, :res.layers[l].pages.shape[1]] = res.layers[l].pages
                sg.count[l][:, 0] = maps[l][:, :g.m0].sum(1)
            pt.scope = f"dg_parts|{n}"
            keep = [(m.clone(), x.clone()) for m, x in ((sg.fa4.layer(dg.GLOBAL[l], 32).pages, sg.count[l]) for l in L)]

            def reload():
                for l, (pages, count) in zip(L, keep):
                    sg.fa4.layer(dg.GLOBAL[l], 32).pages.copy_(pages)
                    sg.count[l].copy_(count)
            before = {"held": reload, "select": lambda: copied(0), "disc": lambda: copied(0), "select_store": lambda: copied(dg.CANVAS)}
            pt.time_jobs(graphs, {k: (k, before.get(k)) for k in graphs}, args.rounds, 10, gate, seed=n)
            sg.check()
            stats = pt.stats()
            union = torch.stack([m.view(dg.KV, -1, m.shape[1]).any(1).sum() for m in maps]).float().mean()
            out[str(n)] = dict(visible_tokens=length, stats=stats, tiles_read=float(union), tiles_kept=float(torch.stack([m.sum() for m in maps]).float().mean()))
            print(n, {k: round(1e3 * v["ms"] / 5, 1) for k, v in stats.items()}, "us/layer", flush=True)
            del g, st, res, sg, graphs, ops, maps, keep, chain
            b.free()
            c.write_timed(c.STUDY / "bench" / f"dg_parts_{args.tag}.json", clk, model="dg", results=out, ranks=args.ranks)
    c.finish_timed()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmds", nargs="+", choices=("parity", "steps", "live", "parts"))
    ap.add_argument("--mode", choices=("FULL", "PIECEWISE"), default="FULL")
    ap.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    ap.add_argument("--items", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--ranks", type=int, default=256)
    ap.add_argument("--tag", default="r0")
    args = ap.parse_args(argv)
    os.umask(0o077)
    if args.cmds == ["parts"]:
        cmd_parts(args)
        print("done dg parts", f"lease {c.lease_hours():.3f} h", flush=True)
        sys.stdout.flush()
        os._exit(0)
    c.frozen_protocol()
    c.bind()
    c.checkpoint()
    import torch
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    t0, results = time.time(), {}
    with torch.inference_mode(), Gate() as gate:
        worker, sparse, r, d2i, binding = setup(args.mode, args.ranks)
        print(f"built {args.mode} in {time.time() - t0:.0f}s lease={c.lease_hours():.3f}h", flush=True)
        from experiments import gate5_stage1a_dg as dg
        for kind in getattr(worker, "samplers", ("native",)):            # discarded warm-up
            use_sampler(worker, kind)
            for arm in (None, STABLE):
                dg.request(worker, sparse, fit(exposed(1)[0], 16384), arm=arm, seed=1, max_tokens=512)
        assert set(sparse.softmax) == set(dg.SOFTMAX), "a softmax kernel of the sampling step was not found"
        layers = {"vllm": None}
        if args.mode == "FULL":
            layers["native"] = sparse.capture_backbone()
            for sparse.backbone in layers.values():
                for arm in (None, STABLE):
                    dg.request(worker, sparse, fit(exposed(1)[0], 16384), arm=arm, seed=1, max_tokens=512)
        with locked_clocks(c.LOCK_MHZ) as clk:
            for cmd in args.cmds:
                results[cmd] = dict(parity=cmd_parity, steps=cmd_steps, live=cmd_live)[cmd](args, worker, sparse, r, d2i, gate, layers)
                c.write_timed(c.STUDY / "bench" / f"dg_{args.mode.lower()}_{args.tag}.json", clk, model="dg", mode=args.mode, flags=binding,
                              results=results, ranks=args.ranks, max_tokens=args.max_tokens, softmax_blocks={k: [v[0], v[1], sparse.softmax.count(k)] for k, v in dg.SOFTMAX.items()})
    c.finish_timed()
    print("done dg", args.mode, args.cmds, f"lease {c.lease_hours():.3f} h", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
