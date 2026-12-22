"""Gate 2J (D-094) DiffusionGemma-26B-A4B attention bench (5 GLOBAL layers, batch 1): Stage 1 page-list ablation of the
carried Step 0 and Stage 3 step costs, power-headroom timing at the locked 1755 MHz SM clock.

A carried Step 0 keeps the previous block's optional tiles and only adds the four tiles that the finished block
occupies. ``pages_full`` rebuilds the whole page list of the layer; ``pages_append`` writes only the new entries after
the kept prefix entries (exact: same entries, lengths and BOS bits; the entries past the list are never read).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2j_common as c  # noqa: E402

GEOMS = (32768, 98304, 131072)


def append_kernel():
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["WIDTH", "L", "OLD", "TILES"])
    def _dg_pages_append(COUNT, TABLE, PAGES, LENS, WIDTH, L, OLD, TILES, QB: tl.constexpr, G: tl.constexpr,
                         HK: tl.constexpr, PS: tl.constexpr, SUBPS: tl.constexpr, COMBINED: tl.constexpr,
                         SINGLE: tl.constexpr, BT: tl.constexpr):
        """Unit u: tiles ``[OLD, TILES)`` (all mandatory) appended after its ``COUNT[u]`` optional entries."""
        u = tl.program_id(0)
        S: tl.constexpr = 64 // SUBPS
        kvhead = (u // QB) // G
        n = tl.load(COUNT + u)
        x = tl.arange(0, BT)
        m = x < (TILES - OLD) * S
        pos = (OLD + x // S) * 64 + (x % S) * SUBPS
        physical = tl.load(TABLE + pos // PS, m & (pos < L), 0)
        if COMBINED:
            mapped = (physical * HK + kvhead) * (PS // SUBPS) + (pos % PS) // SUBPS
        else:
            mapped = physical * (PS // SUBPS) + (pos % PS) // SUBPS
            if SINGLE:
                mapped = mapped * (SUBPS * HK) + kvhead
        tl.store(PAGES + u * WIDTH + n * S + x, mapped, m)
        tl.store(LENS + u, (n + TILES - OLD) * 64 - tl.where(L % 64 != 0, 64 - L % 64, 0))
    return _dg_pages_append


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--geoms", type=int, nargs="+", default=list(GEOMS))
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args(argv)
    os.umask(0o077)
    assert c.read(c.PROTOCOL).get("status") == "frozen"
    c.bind_gate2i("dev")
    c.checkpoint()
    c.lease_env()
    import torch
    from experiments import gate2i_e2e as e
    from experiments.gate2j_timing import PowerTimer
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    torch.set_grad_enabled(False)
    e.setup(c.STAGE1)
    append, out = append_kernel(), {}
    with torch.inference_mode(), Gate() as gate, locked_clocks(c.LOCK_MHZ) as clk, PowerTimer(args.tag) as pt:
        for length in args.geoms:
            g = e.GeomDG(length, gate)
            st, res, T = g.st, g.res, g.T
            keep = [m.clone() for m in g.keep]
            for m in keep:                                            # the carried map: optional tiles + the 4 new tiles
                m[:, g.m0:] = True
            counts = [m[:, :g.m0].sum(1).int() for m in keep]
            b = res.bind(st.cache)
            qb = -(-st.n // 128)
            units = keep[0].shape[0]
            Sx = 64 // b["subps"]

            def full(l):
                return res.refresh(l, keep[l], st.cache, st.table, length, st.n, st.splits)

            def app(l):
                L = res.layers[l]
                append[(units,)](counts[l], st.table, L.pages, L.lengths, L.pages.shape[1], length, g.m0, T, qb,
                                 16 // st.cache.shape[1], st.cache.shape[1], b["ps"], b["subps"], b["combined"], b["single"],
                                 max(16, 4 * Sx), num_warps=1)
                return L
            wrong = 0
            for l in range(5):                                        # exactness: identical live entries and lengths
                L = full(l)
                pages, lens, bosk = L.pages.clone(), L.lengths.clone(), L.bosk.clone()
                live = torch.arange(L.pages.shape[1], device="cuda")[None] < ((counts[l] + 4) * Sx)[:, None]
                for u in range(units):
                    L.pages[u, int(counts[l][u]) * Sx:] = -7
                L.lengths.fill_(-1)
                app(l)
                wrong += int(((L.pages != pages) & live).sum()) + int((L.lengths != lens).sum()) + int((L.bosk != bosk).sum())
                full(l)
            each = lambda f: (lambda: [f(l) for l in range(5)][-1])
            held = lambda l: res.held(l, st.query, st.cache, st.table, st.output, st.n)
            ops = dict(g.ops, pages_full=each(full), pages_append=each(app),
                       attn_carry_full=each(lambda l: (full(l), held(l))[1]),
                       attn_carry_append=each(lambda l: (app(l), held(l))[1]))
            for k in ("attn_anchor", "attn_drift", "drift_check", "commit_kstd"):   # retired drift trigger
                ops.pop(k)
            graphs = e.capture(ops)
            pt.scope = f"dg|{length}"
            pt.time_jobs(graphs, {k: (k, None) for k in graphs}, args.rounds, args.repeats, gate, seed=length)
            out[f"dg_1x{length}"] = dict(stats=pt.stats(), append_mismatches=wrong, tiles=T)
            print(length, "append mismatches", wrong, {k: (v["ms"], v["min_mhz"]) for k, v in pt.stats().items()}, flush=True)
            del g, graphs, ops, res, st, b
            e.free()
    c.write_public(c.STAGE1 / f"dg_{args.tag}.json", c.scrub_paths(dict(
        gate="2J", stage="stage1_dg", model="dg", results=out, clock=clk, gap_ms=c.GAP_MS, utc=c.utc(),
        lease_hours=round(c.lease_hours(), 4), **c.git_identity())))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
