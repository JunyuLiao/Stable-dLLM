"""Gate 5 Stage 2, Lease 3 (D-117) Phase D: the final timing suite on one host, at the 1755 MHz lock.

    live --model M     SDAR / LLaDA on Stage 1A's compiled engine: whole batched decodes of dense decoding, Stable-dLLM and (in the Pareto
                       cells) the published methods, and the sum of the measured pass costs of the same decodes
    kernels --model M  one layer of sparse attention: ours, MAGE's official Triton kernels, SparseD's official FlexAttention path
    dg                 DiffusionGemma, FULL build: replays of the step graphs and whole requests at 4K to 128K, with native and vLLM layers
    dg_attention       DiffusionGemma: attention of one GLOBAL layer at the read shares that the published methods had in the accuracy panels

How a live decode is timed. A decode of eight 32K requests without a break draws 700 W and the clock falls below the lock. So every decode
runs in two ways: *paced*, with a rest after every 15 ms of passes, which keeps the clock and gives the device time; and *continuous*, which
gives the host's share. ``W`` = device time of the paced decode + host time of the continuous one. Both paced decodes of an arm take exactly
the same passes, so of each pass the faster of its two times counts; a pass that the machine delayed once does not end up in ``W``.

How it is checked (ERR-001, ERR-003). ``composed`` = sum over the kinds of passes of (number of passes) x (replay cost of that kind). A replay
restores a recorded state from the middle of the same decode: the tokens of every request, the pass tables and the tile lists. The states are
spread evenly over the decode, because LLaDA's expert layers make the cost of a pass depend on its tokens. ``live_over_replay`` compares the
replays with the live times of the very same passes. States in which more than 10% of the live tokens are end-of-text tokens are not used. The skip rate is counted from the tables of the same decode.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import random
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_lease3_common as c  # noqa: E402

TOKENS, K_MIN = 256, c.K_MIN[1]                             # new tokens per request of a live decode; Option A floor
BURST, GAP, ATTEMPTS = 15., .05, 4                          # paced decodes: ms of passes, seconds of rest, tries at the lock
STATES, JOBS = 10, 40                                       # recorded states per kind of pass; replays per arm and geometry
SMOKE_CELL, SMOKE_DG = (2, 8192), (4096, 16384)
MIN_BLOCKS = 3                                                 # a live cell whose requests write fewer blocks than this on average is not timed
DG_TOKENS = 768                                                # new tokens of a live DiffusionGemma request
DG_LONGEST = 131072 - DG_TOKENS - 512                          # near the end of its window vLLM shortens the canvas, and such a canvas does not stop natively
GROUPS = {(1, 16384): 3, (1, 32768): 3, (4, 32768): 2, (8, 8192): 2, (8, 16384): 2}


def cell_name(model, batch, length):
    return f"{model}_{batch}x{length}"


def bind():
    """Paths of this lease in every older module. A suite that began before the soft limit may finish, so only the hard limit stops the older code."""
    c.bind_study()
    c.k.SOFT_CUTOFF_HOURS = c.WATCHDOG_HOURS


@contextmanager
def session():
    """GPU session inside the lease at the locked clock: ``(capture and compile counter, clock record)``."""
    c.frozen_protocol()
    c.checkpoint()
    c.s1a.bind()
    c.lease_env()
    bind()
    import torch
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    torch.set_grad_enabled(False)
    with torch.inference_mode(), Gate() as gate, locked_clocks(c.LOCK_MHZ) as clk:
        yield gate, clk


def window(pt, t0, t1):
    """``(lowest clock in MHz, highest power in W)`` between two ``time.monotonic`` stamps; reads only the end of the sampler's file."""
    time.sleep(.012)
    with open(pt.dir / "clock.txt", "rb") as f:
        f.seek(max(0, f.seek(0, 2) - 48 * (int((time.monotonic() - t0) / .003) + 50)))
        rows = [r.split() for r in f.read().decode().splitlines()[1:]]
    rows = [r for r in rows if len(r) == 4 and t0 <= float(r[0]) <= t1]
    return (min(int(r[1]) for r in rows), round(max(float(r[3]) for r in rows) / 1e3, 1)) if rows else (0, 0.)


RUN = dict(smoke=False)                                     # a smoke run takes small cells and writes to ``timing/smoke/``; no table reads it


def result_path(name):
    return c.TIMING / ("smoke" if RUN["smoke"] else "") / f"{name}.json"


def live_cells(model):
    return (SMOKE_CELL,) if RUN["smoke"] else c.LIVE[model]


def pareto_cells(model):
    return (SMOKE_CELL,) if RUN["smoke"] else c.PARETO_CELLS[model]


def dg_lengths():
    return SMOKE_DG if RUN["smoke"] else c.DG_LENGTHS


def finished(name):
    """Results of an earlier process of this suite (they are kept, and their cells are not run again)."""
    p = result_path(name)
    return c.read(p)["results"] if p.exists() else {}


def store(name, clk, results, **more):
    c.write_public(result_path(name), c.scrub_paths(dict(c.stamp(), lock_mhz=c.LOCK_MHZ, clock=clk, **more, results=results)), exist_ok=True)


# ------------------------------------------------------------------------------------------------ SDAR and LLaDA: arms
def live_classes():
    """Arms of the live decodes. Made on first use, because the engine imports torch."""
    from experiments.gate5_stage1a_backbone import head_cap, optional_tiles, rank_slots, tile_budget
    from experiments.gate5_stage1a_engine import BLOCK, Dense, Engine, Stable

    class Unfused(Dense):
        """Dense decoding as the models' own code does it: a finished block is committed in a pass of its own before the next block starts."""
        name = "native_dense"

        def waits(self, r):
            return True

    class Fused(Dense):
        """Dense decoding with the commit in the same pass as the first step of the next block (the engine's own dense arm)."""
        name = "dense_fused"

    class Fitted(Stable):
        """``a4b:c2:r4`` with ``k_min``. The selection ranks as many tiles per head as this arm's own budget can need, not as many as the all-kept arm needs."""
        own_graphs = True

        def __init__(self, name, skip, k_min):
            super().__init__("a4b:c2:r4", skip, k_min)
            self.name = name

        def bind(self, engine):
            super().bind(engine)
            most = max(head_cap(tile_budget(s + BLOCK, optional_tiles(s), self.skip, self.k_min), optional_tiles(s)) for s in range(64, engine.cap, 32))
            engine.stack.stride = rank_slots(most)

    class Timed(Engine):
        """The engine with device time stamps around every pass, rests between passes, and a hook that sees the state before a pass."""
        gpu = busy = rested = 0.
        kinds, log, paced, gap, burst, spy, events = None, None, False, GAP, BURST, None, None

        def start(self, paced, gap=GAP, burst=BURST):
            self.gpu, self.busy, self.rested, self.kinds, self.log, self.paced, self.gap, self.burst = 0., 0., 0., {}, [], paced, gap, burst

        def execute(self, variant, n):
            import torch
            if self.spy:
                self.spy(variant, n)
            if self.paced and self.busy > self.burst:                            # the previous pass is over: every pass ends with a synchronization
                t0 = time.perf_counter()
                time.sleep(self.gap)
                self.rested, self.busy = self.rested + time.perf_counter() - t0, 0.
            graph, (a, b) = self.cache.get(self.graph_key(variant, n)), self.events
            a.record()
            graph.replay() if graph else self.launch(*variant, n)                # (RISA plans its pages without a graph)
            b.record()
            torch.cuda.synchronize()
            ms = a.elapsed_time(b)
            self.gpu, self.busy = self.gpu + ms, self.busy + ms
            k = self.kinds.setdefault((*variant, n), [0, 0.])
            k[0], k[1] = k[0] + 1, k[1] + ms
            self.log.append(((*variant, n), ms, len(self.ran), self.used))       # requests that took a step, finished blocks that were written to the cache
    return Unfused, Fused, Fitted, Timed


def build_arm(name, model):
    Unfused, Fused, Fitted, _ = live_classes_once()
    if name.startswith("sota:"):
        from experiments.gate5_stage1a_sota import build
        return build(name, model)
    if name in ("native_dense", "dense_fused"):
        return Unfused() if name == "native_dense" else Fused()
    return Fitted(name, 0., 0) if name == "allkept_fa4" else Fitted(name, int(name.rsplit("@", 1)[1]) / 100, K_MIN)


_CLASSES = []


def live_classes_once():
    if not _CLASSES:
        _CLASSES.extend(live_classes())
    return _CLASSES


# ------------------------------------------------------------------------------------------------ one live decode
def decode(e, arm, reqs, pt, gate, paced):
    """One decode of all requests; a paced one is repeated with longer rests while the clock leaves the lock."""
    import torch
    gap, burst = GAP, BURST
    for attempt in range(ATTEMPTS):
        for q in reqs:
            q.reset()
        e.use(arm)
        e.start(paced, gap, burst)
        if paced:
            time.sleep(1.)                                                        # the clock recovers from the work before
        torch.cuda.synchronize()
        before, t0 = gate.snapshot(), time.monotonic()
        r = e.run(reqs, arm)
        mhz, watts = window(pt, t0, time.monotonic())
        new = {k: v - before[k] for k, v in gate.snapshot().items() if v != before[k]}
        if not paced or mhz >= c.LOCK_MHZ:
            break
        gap, burst = min(.6, 2 * gap), 0.
    assert not new or arm.name.startswith("sota:risa"), f"graph capture or compilation inside a timed decode of {arm.name}: {new}"
    return dict(arm=arm.name, paced=paced, wall_ms=1e3 * (r["seconds"] - e.rested), gpu_ms=e.gpu, passes=r["passes"], steps=sum(sum(q.calls) for q in reqs),
                blocks=sum(len(q.calls) for q in reqs), new_tokens=sum(len(q.tokens) for q in reqs), kinds={kind(k): [n, round(ms, 4)] for k, (n, ms) in e.kinds.items()},
                min_mhz=mhz, max_power_w=watts, attempts=attempt + 1, captures_and_compiles=sum(new.values()), log=[(kind(k), ms) for k, ms, *_ in e.log] if paced else None,
                calls=[list(q.calls) for q in reqs], load=[[ran, used, k[-1]] for k, _, ran, used in e.log])


def merge_paced(runs):
    """One paced record per arm and group: of every pass the faster of its two times. ``pass_ms`` (one time per pass) is for ``compose`` and is not stored."""
    out = [{k: v for k, v in r.items() if k != "log"} for r in runs if not r["paced"]]
    for key in dict.fromkeys((r["group"], r["arm"]) for r in runs if r["paced"]):
        twice = [r for r in runs if r["paced"] and (r["group"], r["arm"]) == key]
        assert len({tuple(k for k, _ in r["log"]) for r in twice}) == 1, f"{key}: the paced decodes took different passes"
        kinds, delayed, best = {}, 0, []
        for both in zip(*(r["log"] for r in twice)):
            ms = [x for _, x in both]
            delayed += max(ms) > 1.1 * min(ms)
            best.append(min(ms))
            n, t = kinds.get(both[0][0], (0, 0.))
            kinds[both[0][0]] = [n + 1, t + min(ms)]
        out.append(dict({k: v for k, v in twice[0].items() if k != "log"}, pass_ms=best, gpu_ms=sum(t for _, t in kinds.values()), kinds={k: [n, round(t, 4)] for k, (n, t) in kinds.items()},
                        gpu_ms_each=[round(r["gpu_ms"], 3) for r in twice], delayed_passes=delayed, min_mhz=min(r["min_mhz"] for r in twice), max_power_w=max(r["max_power_w"] for r in twice),
                        attempts=max(r["attempts"] for r in twice), captures_and_compiles=sum(r["captures_and_compiles"] for r in twice)))
    return out


def schedule_of(runs):
    """What an equal-step comparison needs, from merged runs: the steps of every block of every request for each arm, and the device time of each dense pass with its load
    ``[requests that took a step, blocks written to the cache, cache rows of the graph]``. Both dense arms use the same kernels; they differ in when a block is written."""
    calls, dense = {}, {}
    for r in runs:
        old = calls.setdefault(r["arm"], {}).setdefault(str(r["group"]), r["calls"])
        assert old == r["calls"], f"{r['arm']}: two decodes of the same requests took different steps"
        if r["paced"] and r["arm"] in ("native_dense", "dense_fused"):
            assert len(r["load"]) == len(r["pass_ms"])
            dense.setdefault(r["arm"], []).extend([r["group"], *x, round(ms, 4)] for x, ms in zip(r["load"], r["pass_ms"]))
    return dict(calls=calls, dense_passes=dense, columns=["group", "requests", "written", "cache_rows", "ms"])


def kind(key):
    """``(mode, select, mixed, clean rows)`` as a name."""
    mode, select, mixed, n = key
    return f"{('dense', 'sparse', 'masks')[mode]}{'+select' if select else ''}{'' if mixed else '+unmixed'}+{n}clean"


def summarize(runs):
    """Per arm: ``W`` at the lock (device time of the paced decode + host time of the continuous decodes of the same requests), and speedups over the better dense arm."""
    out = {}
    for arm in dict.fromkeys(r["arm"] for r in runs):
        mine = [r for r in runs if r["arm"] == arm]
        assert all(len({r[x] for r in mine if r["group"] == g}) == 1 for g in {r["group"] for r in mine} for x in ("steps", "blocks", "passes")), f"{arm}: two decodes of the same requests differ"
        wall = gpu = steps = blocks = tokens = 0
        for g in {r["group"] for r in mine}:
            paced, free = ([r for r in mine if r["group"] == g and r["paced"] is p] for p in (True, False))
            device = sum(r["gpu_ms"] for r in paced) / len(paced)
            wall += device + sum(r["wall_ms"] - r["gpu_ms"] for r in free) / len(free)
            gpu, steps, blocks, tokens = gpu + device, steps + paced[0]["steps"], blocks + paced[0]["blocks"], tokens + paced[0]["new_tokens"]
        out[arm] = dict(W_ms=wall, gpu_ms=gpu, steps=steps, blocks=blocks, new_tokens=tokens, N_over_C=steps / blocks, ms_per_request_step=wall / steps,
                        min_mhz=min(r["min_mhz"] for r in mine if r["paced"]), continuous_min_mhz=min(r["min_mhz"] for r in mine if not r["paced"]),
                        continuous_ms_per_request_step=sum(r["wall_ms"] for r in mine if not r["paced"]) / sum(r["steps"] for r in mine if not r["paced"]),
                        captures_and_compiles=sum(r["captures_and_compiles"] for r in mine))
    dense = [out[a] for a in ("native_dense", "dense_fused") if a in out]
    step, wall = min(d["ms_per_request_step"] for d in dense), min(d["W_ms"] for d in dense)
    for v in out.values():
        v.update(equal_step_speedup=step / v["ms_per_request_step"], own_step_speedup=wall / v["W_ms"])
    return out


# ------------------------------------------------------------------------------------------------ composed times
def stop_share(tokens, stop):
    """Share of end-of-text tokens in a list of token blocks."""
    flat = [t for block in tokens for t in block]
    return sum(t in stop for t in flat) / max(1, len(flat))


def allot(ms, jobs=JOBS, most=STATES):
    """Recorded states per kind of pass: at least one each, more for the kinds that take most of the time, at most ``most``. ``ms``: kind -> device time."""
    n = {k: 1 for k in ms}
    while sum(n.values()) < jobs and any(v < most for v in n.values()):
        k = max((k for k in n if n[k] < most), key=lambda k: ms[k] / n[k])
        n[k] += 1
    return n


def spread(n, want, rng):
    """``want`` of ``n`` positions, evenly spaced with a random offset."""
    step = n / want
    first = rng.random() * step
    return sorted({min(n - 1, int(first + i * step)) for i in range(want)})


def replay_record(cmd, state, live):
    """Request records with which a replay starts from the state before the pass. ``cmd``: what the host sent with this pass, ``state``: what the device held.
    Load command 1 copies the whole record, so every replay of the graph begins with the same tokens, step count and random draws."""
    out = cmd.copy()
    out[:, 9] = 0
    for i in live:
        if not cmd[i, 9]:
            out[i] = state[i]
        out[i, 9] = 1
    return out


def record_states(e, arm, reqs, ms, seed):
    """Decode once more, not timed. At evenly spread passes keep what a replay needs, and count the tiles that every pass reads."""
    from experiments.gate5_stage1a_backbone import DENSE, optional_tiles, tiles_of
    from experiments.gate5_stage1a_engine import BLOCK, CUR, SAMPLER
    st, rng, stop = e.stack, random.Random(seed), set(SAMPLER[e.model]["stop"])
    runs, want = {k: n for k, (n, _) in ms.items()}, allot({k: t for k, (_, t) in ms.items()})
    due = {k: spread(n, want[k], rng) for k, n in runs.items()}
    at, got, skipped, tiles, index = {k: 0 for k in runs}, {k: [] for k in runs}, 0, dict(all=0, kept=0, sparse_all=0, sparse_kept=0), 0

    def spy(variant, n):
        nonlocal skipped, index
        k = kind((*variant, n))
        for i in e.ran:
            row, t = e.table[i], tiles_of(e.live[i].start + BLOCK)
            kept = t * st.NH if row[3] & DENSE else (t - optional_tiles(e.live[i].start)) * st.NH + int(row[5])
            tiles["all"], tiles["kept"] = tiles["all"] + t * st.NH, tiles["kept"] + kept
            if not row[3] & DENSE:
                tiles["sparse_all"], tiles["sparse_kept"] = tiles["sparse_all"] + t * st.NH, tiles["sparse_kept"] + kept
        if due[k] and at[k] >= due[k][0]:                                         # a refused state is replaced by the next pass of its kind
            rec = replay_record(e.cmd, e.state.cpu().numpy(), e.ran)
            if stop_share([rec[i, CUR].tolist() for i in e.ran], stop) <= .1:
                lists = [x.cpu() for x in (*st.lists, *st.count, *(t for pair in st.table_of for t in pair))] if variant[0] == 1 else None
                got[k].append((rec, e.clean.copy(), e.table.copy(), lists, index))
                due[k].pop(0)
            else:
                skipped += 1
        at[k], index = at[k] + 1, index + 1
    for q in reqs:
        q.reset()
    e.spy = spy
    try:
        e.start(False)
        e.run(reqs, arm)
    finally:
        e.spy = None
    assert at == runs, "the recorded decode took other passes than the timed one"
    return got, tiles, skipped


def pass_costs(e, got, pt, gate, scope, seed):
    """Median device time of every recorded state, replayed from its own pass's graph."""
    import torch
    st, jobs, graphs = e.stack, {}, {}
    device = [*st.lists, *st.count, *(t for pair in st.table_of for t in pair)]
    names = {kind(k): k for k in e.kinds}
    for k, states in got.items():
        *variant, n = names[k]
        graphs[k] = (e.cache[e.graph_key(tuple(variant), n)], None)
        for i, (rec, clean, table, lists, _) in enumerate(states):
            def load(rec=rec, clean=clean, table=table, lists=lists):
                torch.cuda.synchronize()                                          # the pinned arrays may still be in use
                e.cmd[:], e.clean[:], e.table[:] = rec, clean, table
                for dst, src in zip(device, lists or ()):
                    dst.copy_(src)
            jobs[f"{k}#{i}"] = (k, load)
    pt.scope = scope
    pt.time_jobs(graphs, jobs, 2, 3, gate, seed=seed, warmup=1)
    e.cmd[:, 9] = 0
    stats, out = pt.stats(), {}
    for k, states in got.items():
        rows = [stats[f"{k}#{i}"] for i in range(len(states))]
        if rows:
            out[k] = dict(ms=sum(r["ms"] for r in rows) / len(rows), states=len(rows), ms_min=min(r["ms"] for r in rows), ms_max=max(r["ms"] for r in rows),
                          min_mhz=min(r["min_mhz"] for r in rows), bursts_below_lock=sum(r["bursts_below_lock"] for r in rows), each=[r["ms"] for r in rows])
    return out


def compose(e, arm, reqs, pt, gate, run, scope, seed):
    """``composed_ms`` of one group of requests next to its paced decode ``run``."""
    got, tiles, skipped = record_states(e, arm, reqs, run["kinds"], seed)
    e.stack.check()
    cost = pass_costs(e, got, pt, gate, scope, seed)
    pairs = [(run["pass_ms"][state[-1]], ms) for k in cost for state, ms in zip(got[k], cost[k].pop("each"))]      # the same pass, live and replayed
    missing = [k for k in run["kinds"] if k not in cost]                          # kinds whose states all held end-of-text tokens: their live time is taken
    total = sum(n * cost[k]["ms"] if k in cost else t for k, (n, t) in run["kinds"].items())
    return dict(composed_ms=total, gpu_ms=run["gpu_ms"], gpu_over_composed=run["gpu_ms"] / total, live_over_replay=sum(x for x, _ in pairs) / sum(y for _, y in pairs), kinds=len(run["kinds"]), states=sum(v["states"] for v in cost.values()),
                share_of_time_without_a_state=sum(run["kinds"][k][1] for k in missing) / run["gpu_ms"], states_refused_for_end_of_text=skipped, min_mhz=min(v["min_mhz"] for v in cost.values()),
                bursts_below_lock=sum(v["bursts_below_lock"] for v in cost.values()), realized_skip=1 - tiles["kept"] / tiles["all"],
                realized_skip_sparse_steps=1 - tiles["sparse_kept"] / tiles["sparse_all"] if tiles["sparse_all"] else 0., costs=cost)


# ------------------------------------------------------------------------------------------------ live suite
def prompt_tokens(model, length):
    """Prompt tokens of a live cell. The engine's selection kernel holds 8,192 tiles over a request's KV heads (8 heads for SDAR, 4 for LLaDA) and the engine adds 128 positions of
    its own, so in the longest cell of each model the prompt gives up room for the new tokens and that block."""
    most = 8192 // {"sdar": 8, "llada": 4}[model] * 64
    return min(length, most - 128 - TOKENS)


def long_prompts(base, length, n, edge=1024):
    """``n`` chat prompts of ``length`` tokens, each made of one 32K prompt of ``base`` whose report goes on with the text of other reports. Its beginning and its last ``edge`` tokens,
    which hold the request, stay. (Whole prompts joined end to end hold finished conversations; LLaDA then ends most answers after one block.)"""
    more = length - len(base[0])
    others = -(-more // (len(base[0]) - 2 * edge))
    assert more > 0 and n * (1 + others) <= len(base)
    out = []
    for i in range(n):
        body = sum((base[n + others * i + j][edge:-edge] for j in range(others)), [])
        out.append(base[i][:-edge] + body[:more] + base[i][-edge:])
    return out


def timing_prompts(model, batch, length):
    """Token ids of ``batch x groups`` prompts of ``prompt_tokens`` tokens (LongBench v1 reports; never scored)."""
    from experiments import gate5_stage2_lease3_cohorts as co
    n = batch * GROUPS.get((batch, length), 1)
    if length <= 32768:
        rows = c.read(co.LIVE32K / f"live32k.{model}.json")[:n]
    elif model == "llada":
        rows = long_prompts(c.read(co.LIVE32K / f"live32k.{model}.json"), prompt_tokens(model, length), n)
    else:
        rows = c.read(co.path_of(f"timing_{model}"))[str(length)][:n]
    want = prompt_tokens(model, length)
    assert len(rows) == n and all(len(r) >= want for r in rows)
    return [r[-want:] for r in rows]


def release(e, arms):
    """Arms and engine refer to each other; the next cell needs their memory."""
    for x in arms.values():
        x.__dict__.clear()
    e.arms, e.cache, e.arm = {}, {}, None


def cmd_live(a):
    prompts = {(b, n): timing_prompts(a.model, b, n) for b, n in live_cells(a.model)}                  # (imports the cohort module, which hides the GPU; ``session`` shows it again)
    out = finished(f"live_{a.model}")
    def missing(x):
        return "schedule" not in out.get(cell_name(a.model, *x), {})
    todo = [x for x in live_cells(a.model) if missing(x) and (not a.cells or f"{x[0]}x{x[1]}" in a.cells)]
    with session() as (gate, clk):
        import torch
        from experiments.gate2j_timing import PowerTimer
        from experiments import gate5_stage1a_bench as b
        from experiments import gate5_stage1a_engine as en
        w = b.weights(a.model, b.engine(a.model))
        bind()
        b.free()
        Timed = live_classes_once()[3]
        print(f"{a.model} loaded, {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB, lease {c.lease_hours():.2f} h", flush=True)
        for batch, length in todo:
            c.checkpoint()
            t0, name = time.time(), cell_name(a.model, batch, length)
            old = out.get(name)                                                   # measured before the schedules were kept: only those are added, the times stay
            sota = c.LIVE_SOTA if (batch, length) in pareto_cells(a.model) else ()
            e = Timed(w, batch, prompt_tokens(a.model, length) + TOKENS, masks=bool(sota), keep=1.0)
            e.events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            arms = {x: build_arm(x, a.model) for x in (*c.LIVE_CORE, *sota)}
            for x in arms.values():
                e.use(x)
            ready, runs, checks, short = time.time() - t0, [], {}, False
            with PowerTimer(f"live_{name}", gap_ms=80.) as pt:
                groups = [prompts[batch, length][i:i + batch] for i in range(0, len(prompts[batch, length]), batch)]
                for g, group in enumerate(groups):
                    reqs = [en.Request(f"{g}:{i}", p, TOKENS) for i, p in enumerate(group)]
                    for x in ("dense_fused", c.LIVE_CORE[-1]):                    # writes the prompts and their FP8 keys, not timed
                        first = decode(e, arms[x], reqs, pt, gate, False)
                        short = short or first["blocks"] < MIN_BLOCKS * len(reqs)
                    if short:
                        break
                    if old:
                        for x, paced in [(x, False) for x in arms] + [(x, True) for x in ("native_dense", "dense_fused")] * 2:
                            runs.append(dict(decode(e, arms[x], reqs, pt, gate, paced), group=g))
                        continue
                    order = list(arms)
                    for paced in (False, True, False, True):
                        random.Random(f"{name}{g}{paced}{len(runs)}").shuffle(order)
                        for x in order:
                            runs.append(dict(decode(e, arms[x], reqs, pt, gate, paced), group=g))
                    if g == 0:
                        first = merge_paced(runs)
                        for i, x in enumerate(c.LIVE_CORE):
                            c.checkpoint()
                            run = next(r for r in first if r["arm"] == x and r["paced"])
                            checks[x] = compose(e, arms[x], reqs, pt, gate, run, f"{name}|{x}", seed=100 * batch + i)
            e.stack.check()
            if short:                                                             # a handful of passes says nothing about speed
                print(f"STOP: {name}: the answers are shorter than {MIN_BLOCKS} blocks per request, not timed", flush=True)
                release(e, arms)
                del e, arms, x
                b.free()
                continue
            merged = merge_paced(runs)
            schedule = schedule_of(merged)
            if old:
                for r in old["runs"]:
                    assert sum(map(sum, schedule["calls"][r["arm"]][str(r["group"])])) == r["steps"], f"{name} {r['arm']}: the decode for the schedule took other steps than the timed one"
                schedule["seconds"] = round(time.time() - t0, 1)
                old["schedule"] = schedule
                store(f"live_{a.model}", clk, out, model=a.model)
                print(f"{name} schedule done in {time.time() - t0:.0f} s, lease {c.lease_hours():.2f} h", flush=True)
                release(e, arms)
                del e, arms, x
                b.free()
                continue
            runs = [{k: v for k, v in x.items() if k not in ("pass_ms", "calls", "load")} for x in merged]
            out[name] = dict(schedule=schedule, summary=summarize(runs), composed=checks, runs=runs, groups=len(groups), prompt_tokens=prompt_tokens(a.model, length), tokens_per_request=TOKENS, k_min_tokens=K_MIN, setup_seconds=round(ready, 1),
                             seconds=round(time.time() - t0, 1), captures_inside_timed_decodes=sum(r["captures_and_compiles"] for r in runs if not r["arm"].startswith("sota:risa")))
            store(f"live_{a.model}", clk, out, model=a.model)
            for x, s in out[name]["summary"].items():
                k = checks.get(x)
                print(f"  {name} {x:26s} {s['ms_per_request_step']:.4f} ms/step  equal-step {s['equal_step_speedup']:.3f}  own-step {s['own_step_speedup']:.3f}  min {s['min_mhz']} MHz" +
                      (f"  live/composed {k['gpu_over_composed']:.4f}  same passes {k['live_over_replay']:.4f}  skip {k['realized_skip_sparse_steps']:.4f}" if k else ""), flush=True)
            print(f"{name} done in {time.time() - t0:.0f} s, lease {c.lease_hours():.2f} h", flush=True)
            release(e, arms)
            del e, arms, x
            b.free()
    store(f"live_{a.model}", clk, out, model=a.model)


# ------------------------------------------------------------------------------------------------ official kernels
def cmd_kernels(a):
    """The Stage 1A comparison (``gate5_stage1a_official``) on the cells of the Pareto table. The union of four heads' maps is what our kernel has to read."""
    from types import SimpleNamespace
    c.frozen_protocol()
    c.lease_env()
    bind()
    from experiments import gate5_stage1a_official as of
    out = finished(f"kernels_{a.model}")
    for batch, length in pareto_cells(a.model):
        name = cell_name(a.model, batch, length)
        if name in out:
            continue
        out[name] = of.cmd_kernels(SimpleNamespace(models=[a.model], batches=[batch], lengths=[length], skips=[.70, .90, .95], overlap=.5, rounds=5, tag=f"lease3_{'smoke_' if RUN['smoke'] else ''}{name}"))
        bind()
        store(f"kernels_{a.model}", dict(lock_mhz=c.LOCK_MHZ), out, model=a.model, sources=dict(MAGE=of.head("MAGE"), SparseD=of.head("SparseD")))
    c.s1a.finish_timed()


# ------------------------------------------------------------------------------------------------ DiffusionGemma, FULL build
DG_TASK = ("Write a detailed summary of the report above for a reader who has not seen it. Use full paragraphs and about 700 words. Cover the background, the findings, "
           "the numbers that support them, and the recommendations.")


def dg_prompts():
    """Three prompts whose answers are several canvases long: a public report of LongBench v1 with a request for a long summary, never scored. A RULER answer is 6 to 10 tokens,
    so a live request with it would measure fixed costs. ``fit`` cuts or repeats the middle of the report and keeps the beginning and the request at the end."""
    from experiments import gate5_stage2_lease3_cohorts as co
    from experiments.gate5_stage2_cohorts import tokenizer
    path = c.RENDERED / "timing_dg.tokens.json"
    if not path.exists():
        old, new = tokenizer("sdar"), tokenizer("dg")
        c.bind_study()
        out = []
        for ids in c.read(co.LIVE32K / "live32k.sdar.json")[:3]:
            text = old.decode(ids[1024:-1024], skip_special_tokens=True)
            shown = new.apply_chat_template([dict(role="user", content=f"{text}\n\n{DG_TASK}")], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            out.append(list(map(int, new.encode(shown, add_special_tokens=False))))
        c.write_private(path, out)
    return c.read(path)


def cmd_dg(a):
    tokens = dg_prompts()
    from experiments import gate5_stage2_lease3_dg as run
    c.frozen_protocol()
    c.lease_env()
    import torch
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate
    out = finished("dg_full")
    with torch.inference_mode(), Gate() as gate:
        worker, sparse, flags = run.build(c.FULL)
        bind()
        from experiments import gate5_stage1a_dg as dg
        from experiments import gate5_stage1a_dg_bench as dgb
        warm = dgb.fit(tokens[0], 16384)
        for arm in (None, c.STABLE):
            dg.request(worker, sparse, warm, arm=arm, seed=1, max_tokens=512, skip=.95 if arm else None)
        assert set(sparse.softmax) == set(dg.SOFTMAX), "a softmax kernel of the sampling step was not found"
        layers = {"vllm": None, "native": sparse.capture_backbone()}
        for sparse.backbone in layers.values():
            for arm in (None, c.STABLE):
                dg.request(worker, sparse, warm, arm=arm, seed=1, max_tokens=512, skip=.95 if arm else None)
        rest = rest_before_decoding(worker.rt)
        print(f"DiffusionGemma FULL ready, {flags}, lease {c.lease_hours():.2f} h", flush=True)
        from experiments.gate2j_timing import PowerTimer
        with locked_clocks(c.LOCK_MHZ) as clk:
            for n in dg_lengths():
                if str(n) in out:
                    continue
                c.checkpoint()
                t0, prompts = time.time(), [dgb.fit(x, min(n, DG_LONGEST)) for x in (tokens if n <= 32768 else tokens[:1])]
                with PowerTimer(f"dg_{n}") as pt:
                    steps = dg_steps(sparse, worker, layers, prompts[0], n, pt, gate)
                    live = dg_live(sparse, worker, layers, prompts, pt, rest)
                out[str(n)] = dict(prompt_tokens=len(prompts[0]), live_prompts=len(prompts), steps=steps, live=live, seconds=round(time.time() - t0, 1))
                store("dg_full", clk, out, model="dg", mode=c.FULL, flags=flags, ranks=run.RANKS, k_min_tokens=K_MIN, decode_rest_seconds=rest["seconds"])
                print(n, {k: (round(v["ms"], 2), v["min_mhz"]) for k, v in steps["stats"].items()}, flush=True)
                print(n, {f"{x['layers']}:{x['arm']}": (round(x["S_over_N_ms"], 2), x["N"], x["min_mhz"]) for x in live if x["repeat"] == 1 and x["item"] == 0}, f"{time.time() - t0:.0f} s, lease {c.lease_hours():.2f} h", flush=True)
        store("dg_full", clk, out, model="dg", mode=c.FULL, flags=flags, ranks=run.RANKS, k_min_tokens=K_MIN, decode_rest_seconds=rest["seconds"])


def rest_before_decoding(rt):
    """A pause between a request's prompt and its first denoising step, so that the clock has recovered from the prompt when the decode clock starts."""
    import torch
    rest, inner = dict(seconds=.4), rt.before

    def before(phase, *a):
        if phase == "denoise" and rt.denoise_begin is None and rest["seconds"]:
            torch.cuda.synchronize()
            time.sleep(rest["seconds"])
        inner(phase, *a)
    rt.before = before
    return rest


def dg_steps(sparse, worker, layers, prompt, seed, pt, gate):
    """Replays of the captured step graphs on the last canvas of a real request of this length. A held step reads the lists of a refresh at the same length."""
    from experiments import gate5_stage1a_dg as dg
    from experiments.gate5_stage1a_dg_bench import same_state
    mgr, (desc,) = sparse.manager, sparse.descs
    own = {name: x.graphs if x else {**sparse.graphs, (desc, "dense"): mgr.graphs[desc]} for name, x in layers.items()}
    graphs = {(name, k): (own[name][desc, k], None) for name in layers for k in ("dense", "held", "refresh")}
    sparse.backbone = None
    dg.request(worker, sparse, prompt, arm=c.STABLE, seed=42, max_tokens=256, skip=.95, k_min=K_MIN)
    _, length, start, rows = sparse.last
    assert rows == c.CANVAS == length - start
    m0 = start // 64
    refresh = {s: dg.step_row(length, start, skip=s, k_min=K_MIN, filled=max(0, 64 * m0 - c.CANVAS)) for s in c.DG_SKIPS}       # one canvas of new FP8 keys
    held = {s: dg.step_row(length, start, skip=s, k_min=K_MIN, base=m0, filled=64 * m0) for s in c.DG_SKIPS}
    kept = dg.step_row(length, start, base=0)

    def load(name, row, first=None):
        def fn():
            if first is not None:
                sparse.write_row(first)
                graphs[name, "refresh"][0].replay()
            elif row is kept:
                for x in sparse.count:
                    x.zero_()
            sparse.write_row(row)
        return fn
    jobs = {}
    for x in layers:
        jobs.update({f"{x}:dense": ((x, "dense"), None), f"{x}:allkept": ((x, "held"), load(x, kept))})
        for s in c.DG_SKIPS:
            jobs[f"{x}:held@{round(100 * s)}"] = (x, "held"), load(x, held[s], refresh[s])
            jobs[f"{x}:refresh@{round(100 * s)}"] = (x, "refresh"), load(x, refresh[s])
    sparse.causal.zero_()                                                         # the request ended with a commit pass; time denoising steps
    pt.scope = f"dg|{seed}"
    pt.time_jobs(graphs, jobs, 5, 2, gate, seed=seed)
    alias = dict(jobs, **{f"{x}:{k}": jobs[f"{x}:{k}@95"] for x in layers for k in ("held", "refresh")})
    sparse.check()
    tiles = -(-length // 64)
    return dict(visible_tokens=length, start=start, stats=pt.stats(), same_state={x: same_state(mgr, graphs, alias, x) for x in layers},
                kept_share={str(round(100 * s)): (refresh[s][5] / c.UNITS + tiles - m0) / tiles for s in c.DG_SKIPS})


def dg_live(sparse, worker, layers, prompts, pt, rest):
    """Whole requests. ``S`` starts after the rest, ``W`` does not include it. The first round is audited (tiles kept) and not used as a time."""
    from experiments import gate5_stage1a_dg as dg
    arms, out = [(name, None, None) for name in layers] + [(name, dg.ALLKEPT, None) for name in layers] + [(name, c.STABLE, s) for name in layers for s in c.DG_SKIPS], []
    for repeat, (item, prompt) in ((i, x) for i in range(3) for x in enumerate(prompts)):
        for name, arm, s in arms if repeat % 2 else arms[::-1]:
            c.checkpoint()
            sparse.backbone = layers[name]
            rec, _ = dg.request(worker, sparse, prompt, arm=arm, seed=42, max_tokens=DG_TOKENS, skip=s, k_min=K_MIN if s else 0, audit=repeat == 0 and arm is not None)
            begin = worker.rt.denoise_begin                                       # perf_counter and monotonic are the same clock on Linux
            mhz, watts = window(pt, begin, begin + rec["S_seconds"])
            out.append(dict(item=item, layers=name, arm="native_dense" if arm is None else arm if s is None else f"{arm}@{round(100 * s)}", repeat=repeat, N=rec["N"], C=rec["C"], T=rec["T"],
                            S_seconds=rec["S_seconds"], S_over_N_ms=rec["S_over_N_ms"], W_seconds=rec["W_seconds"] - rest["seconds"], global_skip=rec.get("global_skip"),
                            output_sha256=rec["output_sha256"], captures_inside=rec["captures_inside"], compiles_inside=rec["compiles_inside"], min_mhz=mhz, max_power_w=watts))
            sparse.log = []
    sparse.backbone = None
    return out


# ------------------------------------------------------------------------------------------------ DiffusionGemma, published methods
def schedules(cell):
    """Per published arm: how often it runs dense and what share of the optional tiles its other steps read, from the accuracy panel's own records."""
    from experiments import gate2s2_common as g
    from experiments.gate5_stage2_lease3_score import historical, merged
    panel = {"32K": "dg_ruler32k", "128K": "dg_ruler128k"}[cell]
    out = {}
    for arm in c.PANELS[panel]["arms"][c.PIECEWISE]:
        rows, source = list(merged(panel, arm).values()), "lease3"
        if len(rows) == c.PANELS[panel]["n"]:
            N, C = sum(sum(r["calls"]) for r in rows), sum(len(r["calls"]) for r in rows)
        else:                                                                     # an arm that this lease did not finish: how Gate 2S-2 saw it (labelled)
            rows, source = list(historical(panel, arm).values()), "gate2s2"
            N, C = sum(r["N"] for r in rows), sum(r["C"] for r in rows)
        if rows:
            out[arm] = dict(g.schedule_of(arm, [r["accounting"] for r in rows], N, C), N=N, C=C, items=len(rows), source=source)
    c.bind_study()
    return out


def cmd_dg_attention(a):
    plans = {cell: schedules(cell) for cell in c.DG_ATTENTION_CELLS}
    if RUN["smoke"]:
        plans = {"32K": plans["32K"]}
    lengths = {cell: 32768 if RUN["smoke"] else c.read(result_path("dg_full"))["results"][str(c.DG_ATTENTION_CELLS[cell])]["steps"]["visible_tokens"] for cell in plans}
    out = {}
    with session() as (gate, clk):
        import torch
        from experiments import gate2i_e2e as e
        from experiments import gate2s2_common as g
        from experiments import gate3_dg_e2e as d3
        from experiments.gate0_diffusiongemma_runner import bind_runtime
        from experiments.gate2j_timing import PowerTimer
        from experiments.gate2s2_dg_e2e import balanced_map
        from experiments.gate3_dg_consumer import ResidentPagedFA4
        bind()
        e.setup(c.STUDY / "before")
        d3._paths()
        flags = bind_runtime(c.PRIVATE_CACHE / "fa4_local_fix")
        for cell, length in lengths.items():
            c.checkpoint()
            T = -(-length // 64)
            st, res = d3.State(length, T - 4), ResidentPagedFA4()
            U, m0, gen, maps = st.units, st.m0, torch.Generator().manual_seed(length), {}
            tiles = {arm: g.kept_tiles(p["p_sparse_opt"], m0) for arm, p in plans[cell].items()}
            ops = {f"dense|{s}": (lambda s=s: st.G.dense(0, s)) for s in sorted({1, 2, 4, 8, 16, st.splits})}
            for k in sorted({*tiles.values(), m0}):
                maps[k] = balanced_map(U, T, m0, k, gen).cuda()
                res.refresh(("k", k), maps[k], st.cache, st.table, length, st.n, st.splits, fold=False)
                ops[f"tiles|{k}"] = lambda k=k: res.held(("k", k), st.query, st.cache, st.table, st.output)
            ops["scan"] = lambda: st.G.discover()
            graphs = e.capture(ops)
            with PowerTimer(f"dg_attention_{cell}") as pt:
                pt.scope = cell
                pt.time_jobs(graphs, {k: (k, None) for k in graphs}, 9, 10, gate, seed=length)
                stats = pt.stats()
            out[cell] = dict(visible_tokens=length, tiles=T, optional_tiles=m0, stats=stats, schedules=plans[cell], kept_optional_tiles=tiles)
            store("dg_attention", clk, out, model="dg", flags={k: flags[k] for k in ("FIX_51994", "FA4_LOCAL_FIX")},
                  meaning="milliseconds of one GLOBAL layer; tiles|k: k optional tiles per head and 128-row block plus the canvas; scan: exact BF16 pass over all keys")
            print(cell, {k: (round(1e3 * v["ms"], 1), v["min_mhz"]) for k, v in stats.items()}, "us", flush=True)
            del st, res, maps, ops, graphs
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    store("dg_attention", clk, out, model="dg", flags={k: flags[k] for k in ("FIX_51994", "FA4_LOCAL_FIX")})


COMMANDS = dict(live=cmd_live, kernels=cmd_kernels, dg=cmd_dg, dg_attention=cmd_dg_attention)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=tuple(COMMANDS))
    p.add_argument("--model", choices=("sdar", "llada"))
    p.add_argument("--smoke", action="store_true", help="small cells, to find faults early; results go to timing/smoke/ and are never reported")
    p.add_argument("--cells", nargs="*", help="BATCHxLENGTH: only these live geometries")
    a = p.parse_args(argv)
    assert (a.model is not None) == (a.cmd in ("live", "kernels"))
    os.umask(0o077)
    RUN["smoke"] = a.smoke
    name, t0, code = "_".join(filter(None, ("timing", "smoke" * a.smoke, a.cmd, a.model))), time.time(), 0
    c.overlay_paths()
    c.tripwire(name)
    if c.lease_hours() >= c.SOFT_CUTOFF_HOURS:
        print("STOP: soft time limit of the lease", flush=True)
        code = 4
    else:
        COMMANDS[a.cmd](a)
    c.append_public(c.RECEIPTS / "runner.jsonl", dict(process=name, exit=code, seconds=round(time.time() - t0), **c.stamp()))
    c.save_tripwire()
    print("done" if not code else "stopped", name, f"lease {c.lease_hours():.2f} h", flush=True)
    sys.stdout.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
