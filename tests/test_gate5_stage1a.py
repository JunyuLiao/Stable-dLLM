"""Gate 5 Stage 1A (D-106) tests. CPU: guards, work tables, budgets, schedules, the samplers' rules, the engine's
bookkeeping (against a toy model) and the arms of the study. GPU (marker ``cuda``): parity of every native kernel."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage1a_backbone as bb
from experiments import gate5_stage1a_common as c
from experiments import gate5_stage1a_engine as en


# ------------------------------------------------------------------------------------------------ guards
@pytest.mark.parametrize("bad", ["aime26", "AIME26_II", "ruler4k_unseen", "ruler4k_20261215", "gw45k_parents", "graphwalks/parents"])
def test_sealed_material_is_refused(bad):
    with pytest.raises(SystemExit):
        c.sealed_guard(bad)


def test_read_only_paths_are_unchanged():
    state = c.read_only_clean()
    assert state["unchanged"], state["changed"]


def test_protocol_is_frozen_and_public():
    if not c.PROTOCOL.exists():
        pytest.skip("protocol not frozen yet")
    p = c.read(c.PROTOCOL)
    assert p["status"] == "frozen" and p["method_tuning"] == "none"


# ------------------------------------------------------------------------------------------------ budgets and tables
def test_budget_is_the_frozen_rule_without_a_floor():
    from experiments import gate1_13_policy as p13
    from experiments.gate2d_spectrum import prefix_budget
    arm = p13.parse_arm113("geo:2:disc=fast")
    for length in range(160, 132000, 352):
        length = length // 32 * 32
        m0, t = bb.optional_tiles(length - 32), bb.tiles_of(length)
        if m0 < 1:
            continue
        for skip in (.5, .7, .9, .95):
            b = bb.tile_budget(length, m0, skip)
            assert b == min(m0, prefix_budget(t, t - m0, skip))
            quota, cap, floor = p13.plan(arm, b, m0)
            assert (b, bb.head_cap(b, m0), 0) == (quota, cap, floor)
            assert bb.row_block(0, length - 32, budget=b, heads=32) == bb.row_block(0, length - 32, budget=bb.tile_budget(length, m0, skip, 0), heads=32)


def test_only_the_tile_of_the_block_itself_is_always_kept():
    """The audited runners keep ``range(block_start // 64, tiles)``: one tile, whether the block opens it or fills it up."""
    for start in range(0, 131072 - 32, 32):
        assert bb.optional_tiles(start) == start // 64 == bb.tiles_of(start + 32) - 1


def test_k_min_keeps_at_least_that_many_tokens():
    for length in (2048, 8192, 32768, 131072):
        m0 = bb.optional_tiles(length - 32)
        for k in (1024, 2048, 4096):
            kept = 64 * (bb.tiles_of(length) - m0 + bb.tile_budget(length, m0, .95, k))
            assert kept >= min(k, length) and bb.tile_budget(length, m0, .95, k) >= bb.tile_budget(length, m0, .95)
    assert bb.tile_budget(131072, 2047, .95, 4096) == bb.tile_budget(131072, 2047, .95)          # the floor is below 5%


def covered(segs, span, nkv, slots):
    """Tiles per query group from a work table; checks the numbering of the partial results."""
    seen, parts = {}, []
    for block in segs:
        for s in block:
            if s[0] < 0:
                break
            seen.setdefault(int(s[0]), []).append((int(s[2]), int(s[3]), int(s[4])))
    for g, pieces in seen.items():
        pieces.sort()
        first, n, fresh = map(int, span[g])
        assert fresh == n
        want = [bb.place(first, k, n) for k in range(max(n, 1))]
        assert [p[2] for p in pieces] == want, (g, pieces, first, n)
        parts += [p[2] & 4095 for p in pieces if p[2] >= 0]
    assert len(set(parts)) == len(parts) and max(parts, default=0) < slots
    return seen


@pytest.mark.parametrize("nkv", [4, 8])
def test_dense_tables_cover_every_tile_once(nkv):
    for n in (1, 2, 4, 8):
        for length in (64, 96, 320, 4096, 32768, 131072):
            lanes = [[(i, i, length - 32 * (i % 2)) for i in range(n)], [(n + i, i, max(32, length - 32)) for i in range(n)]]
            segs, span = bb.dense_segments(lanes, nkv, 2 * n * nkv)
            seen = covered(segs, span, nkv, bb.SMS + 2 * n * nkv)
            for row, _, visible in lanes[0] + lanes[1]:
                for h in range(nkv):
                    p = seen[row * nkv + h]
                    assert p[0][0] == 0 and p[-1][1] == bb.tiles_of(visible) and all(a[1] == b[0] for a, b in zip(p, p[1:]))


def check_shares(s):
    """The words ``c0, shift`` and ``nc, gap`` of the row blocks of a pass: every attention block works for exactly one row and has
    a place of its own for partial results. Returns the blocks of every row."""
    got = [(a & 0xffff, a >> 16, n & 0xffff, n >> 16) for a, n in s]
    blocks = [[c0 + j * (1 + gap) for j in range(nc)] for c0, _, nc, gap in got]
    assert all(blocks) and sorted(b for x in blocks for b in x) == list(range(bb.SMS))
    assert sorted(c0 + shift + j for c0, shift, nc, _ in got for j in range(nc)) == list(range(bb.SMS))
    return blocks


def test_block_shares():
    """Twins (rows that read the same keys) get equally many blocks, side by side."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        assert all(np.ptp(b) == len(b) - 1 for b in check_shares(en.share(rng.uniform(0, 1, rng.integers(1, 17)) ** 6 * 1000)))
    assert en.share([5.] * 8) == en.share([7.] * 8)
    for _ in range(300):
        n, live = int(rng.integers(2, 17)), int(rng.integers(1, 9))
        n = max(n, live + 1)
        twins = {i: live + j for j, i in enumerate(rng.permutation(live)[:n - live].tolist())}
        got = check_shares(en.share(rng.uniform(.01, 1, n) * 100, twins))
        for a, b in twins.items():
            assert got[a][0] % 2 == 0 and got[b] == [x + 1 for x in got[a]] and set(np.diff(got[a])) <= {2}


def test_c_declarations_are_readable():
    from experiments import gate5_stage1a_kernels as kernels
    sig = kernels.signatures()
    assert {"g5_gemm", "g5_attn", "g5_select", "g5_sample", "g5_dg_select"} <= set(sig)
    assert all(a[-1] is kernels.c_void_p for a in sig.values())                                 # the stream comes last


# ------------------------------------------------------------------------------------------------ schedules
def test_dg_schedule_rows_follow_the_frozen_policy():
    from experiments import gate2i_policy as pol
    from experiments import gate5_stage1a_dg as dg
    for arm, want in (("a2:carry:r4", "frrr" "hfhhhfhh"), ("fix@95", None)):
        s, spec = dg.Schedule(arm), pol.parse(arm)
        base = None
        for canvas in (1, 2, 3):
            start = 1000 + 256 * canvas
            for call in range(1, 11):
                kind, row = s.step(canvas, call, start + 256, start)
                act = pol.action(spec, canvas, call)
                assert (kind == "refresh") == (act == "full")
                base = start // 64 if act == "full" else base
                assert row[9] == base and row[4] == start // 64 and row[1:3] == [start, start + 256]
    assert dg.Schedule("allkept_fa4").step(1, 1, 1256, 1000) == ("held", dg.step_row(1256, 1000, base=0))


def test_dg_softmax_kernels_get_fixed_block_sizes():
    from experiments import gate5_stage1a_dg as dg

    class Config:
        def __init__(self, kwargs, num_warps, num_stages):
            self.kwargs, self.num_warps, self.num_stages = kwargs, num_warps, num_stages

    class Tuner:
        """What ``CachingAutotuner`` does as far as it matters here: one launcher per configuration that is left."""
        def __init__(self, name, *configs):
            self.inductor_meta, self.compile_results, self.launchers, self._cached_launcher, self.built = dict(kernel_name=name), list(configs), [], "old", 0

        def precompile(self, warm_cache_only=False, reload_kernel=None):
            if not warm_cache_only:
                self._make_launchers()

        def _make_launchers(self):
            self.launchers = [types.SimpleNamespace(config=x) for x in self.compile_results]

        def _ensure_kernel_loaded(self):
            pass

        def _precompile_config(self, config):
            self.built += 1
            return config
    done = dg.fix_softmax_blocks(Tuner)
    name = "triton_per_fused__log_softmax"
    kwargs, warps = dg.SOFTMAX[name]
    wrong, two, right = (Tuner(name + "_8", *(Config(dict(XBLOCK=x), warps, 1) for x in v)) for v in ((32,), (1, 32), (kwargs["XBLOCK"],)))
    other, worker = Tuner("triton_poi_fused__log_softmax__to_copy_exp_14", Config(dict(XBLOCK=512), 8, 1)), Tuner(name + "_8", Config(dict(XBLOCK=32), 2, 1))
    for x in (wrong, two, right, other):
        x.precompile(reload_kernel=None)
    worker.precompile(warm_cache_only=True)
    for x in (wrong, two, right):
        assert [(v.config.kwargs, v.config.num_warps, v.config.num_stages) for v in x.launchers] == [(kwargs, warps, 1)]
    assert (wrong.built, two.built, right.built, other.built, worker.built) == (1, 1, 0, 0, 0) and wrong._cached_launcher is None
    assert other.launchers[0].config.kwargs == dict(XBLOCK=512) and worker.compile_results[0].kwargs == dict(XBLOCK=32) and done == [name] * 3


# ------------------------------------------------------------------------------------------------ samplers
class Rule:
    """Plain Python version of ``sample_kernel`` (engine.cu). ``draw(n)`` returns a random index below ``n``."""

    def __init__(self, model, tail=(), draw=None, ids=None):
        self.s = dict(en.SAMPLER[model], **(ids or {}))
        self.cur = list(tail) + [self.s["mask"]] * (32 - len(tail))
        self.prompt = [i < len(tail) for i in range(32)]
        self.orig, self.masks = [not p for p in self.prompt], 32 - len(tail)
        self.seen, self.step, self.post, self.done, self.draw = set(), 0, 0, False, draw

    def update(self, top, conf):
        mask, step = self.s["mask"], self.step
        self.step += 1
        old = self.cur
        if self.s["rule"] == 1:
            m = [i for i in range(32) if old[i] == mask]
            take = [i for i in m if conf[i] > np.float32(.9)] or [max(m, key=lambda i: (conf[i], -i))]
            self.cur = [int(top[i][0]) if i in take else old[i] for i in range(32)]
            self.done = mask not in self.cur
            return
        edits = self.s["delete"], self.s["split"]
        m = [i for i in range(32) if old[i] == mask and not self.prompt[i]]
        fresh = len(m) - sum(self.orig[i] and old[i] == mask for i in range(32))
        fill = []
        if m and step < 32:
            need = self.masks // 32 + (step < self.masks % 32) + fresh
            fill = [i for i in m if conf[i] > .5]
            if len(fill) < need:
                fill = sorted(m, key=lambda i: (-conf[i], i))[:min(need, len(m))]
        elif m:
            fill = m
        x = [int(t[0]) for t in top]
        edit = [i for i in range(32) if i not in m and not self.prompt[i] and conf[i] > 0 and old[i] != x[i]]
        final = self.post >= 16
        if final:
            fill = m
            x = [next(int(t) for t in top[i] if t not in edits) if x[i] in edits else x[i] for i in range(32)]
        new = [x[i] if i in fill or i in edit else old[i] for i in range(32)]
        if (fill or edit) and not final and tuple(new) in self.seen:
            for _ in range(5):
                changed = [i for i in range(32) if new[i] != old[i]]
                if not changed:
                    break
                i = changed[self.draw(len(changed))]
                new[i] = next(int(t) for t in top[i] if t != new[i])
                if tuple(new) not in self.seen:
                    break
        self.seen.add(tuple(new))
        cur, orig = [], []
        for i, t in enumerate(new):
            if t == edits[1]:
                cur, orig = cur + [mask, old[i]], orig + [False, self.orig[i]]
            elif t != edits[0]:
                cur, orig = cur + [t], orig + [self.orig[i]]
        cur, orig = (cur + [mask] * 32)[:32], (orig + [False] * 32)[:32]
        self.cur, self.orig = cur, orig
        if cur == old and mask not in cur:
            self.done = True
            return
        self.post = 0 if any(o and t == mask for o, t in zip(orig, cur)) else self.post + 1
        self.done = (mask not in cur and self.post > 16) or self.step >= 1000


def llada_publisher():
    pytest.importorskip("transformers")
    d = REPO / "results/multi_model_value_20261030/attempt001/private/models/llada22"
    if not (d / "modeling_llada2_moe.py").exists():
        pytest.skip("publisher code not available")
    import importlib
    if "llada22_pub" not in sys.modules:
        m = types.ModuleType("llada22_pub")
        m.__path__ = [str(d)]
        sys.modules["llada22_pub"] = m
    return importlib.import_module("llada22_pub.modeling_llada2_moe").LLaDA2MoeModelLM


TOY = dict(mask=36, split=37, delete=38)


def toy_logits(seed, block, step, vocab=40, device="cpu"):
    """Deterministic toy model that often edits and splits; every fourth seed swaps a few tokens back and forth, which
    makes the rule draw random numbers to leave the loop."""
    g = torch.Generator().manual_seed(hash((seed, tuple(block), step // (1 + seed % 7))) % (2 ** 31))
    x = torch.randn(32, vocab, generator=g) * (1 + seed % 5)
    x[:, TOY["mask"]] = -20.
    if seed % 3:
        x[:, [TOY["split"], TOY["delete"]]] -= 3.
    if seed % 4 == 3:
        for i, t in enumerate(block):
            if t < TOY["mask"]:
                x[i, t] += 20.
                x[i, t ^ 1] += 40. * (i % 32 in [(seed + 7 * j) % 32 for j in range(1 + seed % 5)])
    return x.to(device)


def publisher_block(seed, tail, device="cpu"):
    """The publisher's own ``_joint_decode_block`` on the toy model: final block and number of steps."""
    pub, calls = llada_publisher(), [0]

    class Fake:
        _get_num_transfer_tokens = staticmethod(pub._get_num_transfer_tokens)
        _apply_edit_operations_with_tracking = staticmethod(pub._apply_edit_operations_with_tracking)
        _diffusion_sample = pub._diffusion_sample
        _resample_to_escape_loop = pub._resample_to_escape_loop

        def forward(self, x, **kw):
            calls[0] += 1
            return types.SimpleNamespace(logits=toy_logits(seed, x[0].tolist(), calls[0] - 1, device=device)[None])
    x = torch.full((1, 32), TOY["mask"], device=device)
    x[0, :len(tail)] = torch.tensor(tail, dtype=torch.long)
    torch.manual_seed(seed)
    pub._joint_decode_block(Fake(), x, 0, 32, None, None, 0., None, None, 32, .5, 0., 16, TOY["mask"], TOY["delete"], TOY["split"], 1000)
    return x[0].tolist(), calls[0]


def best(logits):
    p = torch.softmax(logits.float(), -1)
    return torch.sort(logits, dim=-1, descending=True, stable=True).indices[:, :3].cpu().numpy(), p.max(-1).values.cpu().numpy()


def test_llada_rule_equals_the_publisher():
    draws = []

    def draw(n):
        draws.append(n)
        return int(torch.randint(n, (1,)))
    for seed in range(160):
        tail = [int(t) for t in torch.randint(0, 30, (seed % 4 * 5,), generator=torch.Generator().manual_seed(seed))]
        want, steps = publisher_block(seed, tail)
        torch.manual_seed(seed)
        rule = Rule("llada", tail, draw, TOY)
        while not rule.done:
            rule.update(*best(toy_logits(seed, rule.cur, rule.step)))
        assert (rule.cur, rule.step) == (want, steps), seed
    assert len(draws) > 50 and max(draws) > 2, "the test must reach the random choice between several tokens"


def test_sdar_rule_equals_the_native_rule():
    from experiments.gate1_14_sdar_runtime import transfer_counts
    counts = transfer_counts()
    for seed in range(100):
        g, cur, n = torch.Generator().manual_seed(seed), torch.full((32,), 99), 0
        rule = Rule("sdar", ids=dict(mask=99))
        while bool((cur == 99).any()):
            lo = torch.randn(32, 90, generator=g) * (2 + seed % 6)
            x0, masked = lo.argmax(-1), cur == 99
            rule.update(*best(lo))
            conf = torch.where(masked, torch.softmax(lo, -1).gather(-1, x0[:, None])[:, 0], torch.tensor(-math.inf))
            high = conf > .9
            if int(high.sum()) < counts[min(n, 31)]:
                high = torch.zeros_like(high)
                high[torch.topk(conf, counts[min(n, 31)]).indices] = True
            cur[high] = x0[high]
            n += 1
        assert rule.done and rule.cur == cur.tolist() and rule.step == n


def philox(seed, n):
    """First output word of Philox4x32-10 with key ``seed`` and counter ``n``: draw ``n`` of ``torch.randint`` on CUDA."""
    c0, k0, k1 = [n, 0, 0, 0], seed & 0xffffffff, seed >> 32
    for _ in range(10):
        p0, p1 = 0xD2511F53 * c0[0], 0xCD9E8D57 * c0[2]
        c0 = [p1 >> 32 ^ c0[1] ^ k0, p1 & 0xffffffff, p0 >> 32 ^ c0[3] ^ k1, p0 & 0xffffffff]
        k0, k1 = (k0 + 0x9E3779B9) & 0xffffffff, (k1 + 0xBB67AE85) & 0xffffffff
    return c0[0]


# ------------------------------------------------------------------------------------------------ engine bookkeeping
class ToyEngine(en.Engine):
    """The engine with its device side replaced by Python: a token cache, a toy model of the visible tokens and ``Rule``.
    It also tracks which attention blocks hold which row's work table."""
    VOCAB = 300

    def __init__(self, model, slots, cap):
        self.model, self.slots, self.cap, self.s = model, slots, -(-cap // 128) * 128, dict(en.SAMPLER[model], stop=(7,))
        self.commits = [x for x in self.COMMITS if x <= slots]
        self.nb, self.idle = slots + max(self.commits), self.cap + 96
        self.stack = types.SimpleNamespace(NH=32, NKV=8, stride=10 ** 6, st=None, check=lambda: None)
        self.pinned = [torch.zeros(s, dtype=torch.int32) for s in ((slots, 112), (max(self.commits), 32), (self.nb, 12), (slots, 64))]
        self.cmd, self.clean, self.table, self.rec = [t.numpy() for t in self.pinned]
        self.live, self.holding, self.fp8 = [None] * slots, [None] * slots, [False] * slots
        self.arm, self.arms, self.cache, self.ran, self.filler = None, {}, {}, [], None
        self.trace, self.fills = [], []
        self.tokens, self.rules = np.full((slots, self.cap + 128), -1), [None] * slots
        self.owner, self.lists, self.copied, self.twins = [None] * bb.SMS, [None] * slots, 0, []

    def use(self, arm):
        self.arm = arm
        arm.bind(self)
        return self

    def key_copy(self, i, r):
        if not self.fp8[i]:
            scale = 64 * bb.optional_tiles(r.start)
            assert scale > 0 and (self.tokens[i, :scale] >= 0).all()          # the scales come from committed keys
            self.fp8[i], self.copied = True, self.copied + 1

    def execute(self, variant, c):
        (mode, select, mixed), S, t = variant, self.slots, self.table
        blocks = check_shares(t[:S + c, 7:9].tolist())
        for i in range(S):
            if self.cmd[i, 9]:
                x = self.cmd[i]
                assert self.rules[i] is None or self.rules[i].done
                tail = [int(v) for v, p in zip(x[en.CUR], x[en.PROMPT]) if p]
                assert x[8] == 32 - len(tail) and x[en.ORIG].sum() == x[8]
                if x[9] == 1:
                    self.draws = getattr(self, "draws", [0] * S)
                    self.draws[i] = 0
                self.rules[i] = Rule(self.model, tail, lambda n, i=i, seed=int(x[6]): self.draw(i, seed, n))
        real = []
        for j in range(c):
            slot, start, length, flags = map(int, t[S + j, :4])
            assert flags & bb.COMMIT and not mode or mixed
            if start != self.idle:
                self.tokens[slot, start:start + 32] = self.clean[j]
                assert bool(flags & bb.STORE8) == self.arm.fp8 and length == start + 32
                real.append((slot, start))
            if start != self.idle and t[slot, 3] & bb.DENSE and t[slot, 1] == start + 32:
                assert [b + 1 for b in blocks[slot]] == blocks[S + j]         # both go through the same tiles side by side
                self.twins.append(start + 32)
        for i in range(S):
            slot, start, length, flags = map(int, t[i, :4])
            assert slot == i
            if i not in self.ran:
                assert start == self.idle and flags == bb.DENSE and (mode == 0 or mixed)
            if mode == 0:
                assert flags & bb.DENSE
            elif flags & bb.SELECT:
                assert select and slot not in [s for s, _ in real]           # its FP8 keys come from earlier passes
                self.lists[i] = (self.live[i].req.key, start)
            elif not flags & bb.DENSE:                                       # held: the lists belong to this very block
                assert self.lists[i] == (self.live[i].req.key, start)
                assert flags & bb.LIST or all(self.owner[b] == (i, start) for b in blocks[i])
            for b in blocks[i]:
                if mode:
                    self.owner[b] = (i, start)
            if i not in self.ran:
                continue
            seen = self.tokens[i, :start]
            assert (seen >= 0).all() and length == start + 32
            r = self.rules[i]
            r.update(*self.toy(seen, r.cur))
            self.rec[i, :32], self.rec[i, 32], self.rec[i, 33] = r.cur, r.done, r.step
        if mode:
            for j in range(c):
                for b in blocks[S + j]:
                    self.owner[b] = ("clean", j)

    def draw(self, i, seed, n):
        self.draws[i] += 1
        return philox(seed, self.draws[i] - 1) % n

    def toy(self, seen, cur):
        """Best three tokens and confidence, a fixed function of everything visible."""
        rng = np.random.default_rng([len(seen), int((seen * np.arange(1, len(seen) + 1)).sum() % 10 ** 9), hash(tuple(cur)) % 2 ** 32])
        top = np.stack([rng.choice(self.VOCAB, 3, replace=False) for _ in range(32)])
        if rng.random() < .1:
            top[rng.integers(32), 0] = rng.choice([156930, 156931]) if self.model == "llada" else 5
        return top, rng.uniform(.3, 1, 32).astype(np.float32)

    def alone(self, q):
        """One request block by block, as the publishers' loops do it."""
        toks, out, calls, draws = list(q.prompt), [], [], [0]

        def draw(n):
            draws[0] += 1
            return philox(q.seed, draws[0] - 1) % n
        p = len(q.prompt)
        for b in range(p // 32, (p + q.cap + 31) // 32):
            seen = np.array(toks[:b * 32])
            rule = Rule(self.model, toks[b * 32:], draw)
            while not rule.done:
                rule.update(*self.toy(seen, rule.cur))
            toks = toks[:b * 32] + rule.cur
            calls.append(rule.step)
            if any(t in self.s["stop"] for t in toks[p:]):
                break
        out = toks[p:p + q.cap]
        hit = [i for i, t in enumerate(out) if t in self.s["stop"]]
        return out[:hit[0] + 1] if hit else out, bool(hit), calls


@pytest.mark.parametrize("model", ["sdar", "llada"])
@pytest.mark.parametrize("arm", ["dense", "a4b:c2:r4", "fix@95"])
def test_engine_equals_one_request_at_a_time(model, arm):
    rng = np.random.default_rng(3)
    for slots in (1, 3, 8):
        e = ToyEngine(model, slots, 1024)
        make = lambda: en.Dense() if arm == "dense" else en.Stable(arm, .5)
        todo = [en.Request(f"q{i}", rng.integers(10, 300, rng.integers(1, 420)).tolist(), int(rng.integers(20, 200)), seed=int(rng.integers(1 << 30)))
                for i in range(9)]
        e.run(todo, make())
        for q in todo:
            assert (q.tokens, q.finished, q.calls) == e.alone(q), (slots, q.key)
        assert bool(e.twins) == (arm != "fix@95")                             # fix@95 selects at the first step, so it commits in a pass before
        before = [list(q.tokens) for q in todo[:slots]]
        e2 = ToyEngine(model, slots, 1024)
        for _ in range(2):                                                    # a second arm run reuses the prompts in the cache
            e2.run(todo[:slots], make())
            assert [q.tokens for q in todo[:slots]] == before
        assert e2.copied <= slots


# ------------------------------------------------------------------------------------------------ arms of other methods
def test_sota_arms_use_the_frozen_settings():
    from experiments import gate5_stage1a_sota as sota
    for model in ("sdar", "llada"):
        assert sota.build("sota:mage@paper_k1024_d2", model).k == 1024 and sota.build("sota:mage@paper_k512_d2", model).k == 512
        assert vars(sota.build("sota:sparse_d@paper_r30", model))["block"] == 128 and sota.build("sota:sparse_d@paper_short", model).rho == .5
        assert sota.build("sota:step_dllm@paper_d4", model).delta == 4 and sota.build("sota:flashblock@tau2", model).tau == 2
        assert sota.build("sota:risa@paper_def", model).rho == (1. if model == "sdar" else .5)


def test_flashblock_tables():
    from experiments import gate5_stage1a_sota as sota
    for n, N in ((1, 8), (4, 4), (8, 8)):
        a = sota.FlashBlock()
        a.st = types.SimpleNamespace(NKV=N, seg_stride=16, groups=2 * n * N, nb=2 * n)
        a.S, a.own = n, bb.SMS + 2 * n * N
        for start in (0, 32, 96, 4096, 30016):
            live = [(i, start, i % 2 == 0) for i in range(n)]
            segs, span = a.tables(live, [(n + i, i, start) for i in range(n) if start])
            places = {}
            for full in (True, False):
                s2, p2 = a.tables([(i, start, full) for i in range(n)], [])
                assert (p2[:, :2] == a.tables([(i, start, True) for i in range(n)], [])[1][:, :2]).all()        # places do not move
                for block in s2:
                    for x in block:
                        if x[0] < 0:
                            break
                        places.setdefault((full, int(x[0])), []).append(tuple(map(int, x[2:8])))
            for i in range(n):
                for h in range(N):
                    g = i * N + h
                    pieces, own = sorted(places[True, g]), places[False, g]
                    assert len(own) == 1 and own[0] in pieces and own[0][5] == start and own[0][3] == start + 32
                    prefix = sorted(set(pieces) - set(own))
                    assert (not prefix and start == 0) or (prefix[0][0] == 0 and prefix[-1][1] == bb.tiles_of(start) and
                                                           all(a[1] == b[0] for a, b in zip(prefix, prefix[1:])) and all(p[3] == start for p in prefix))
                    first, k, fresh = p2[g]                                      # the last table reuses the prefix
                    assert fresh == 1
                    assert sorted(p[2] for p in pieces) == [bb.place(first, i, k) for i in range(k)] and k == len(pieces)
            slots = [x[4] & 4095 for b in segs for x in b[:max(0, int(np.argmax(b[:, 0] < 0)))] if x[4] >= 0]
            assert len(slots) == len(set(slots)) and max(slots) < a.own + bb.SMS + n * N


def test_flashblock_variant_uses_the_planned_rows():
    """The step's tables hold the live rows and only the real clean rows, not the scratch rows that fill up the graph."""
    from experiments import gate5_stage1a_sota as sota
    a, n, N = sota.FlashBlock(), 4, 8
    a.st, a.S, a.own = types.SimpleNamespace(NKV=N, seg_stride=16, groups=2 * n * N, nb=2 * n), n, bb.SMS + 2 * n * N
    a.host = [[torch.zeros(bb.SMS, 16, bb.SEG_WORDS, dtype=torch.int32), torch.zeros(2 * n * N, bb.SPAN_WORDS, dtype=torch.int32)] for _ in range(2)]
    table = np.zeros((2 * n, 12), np.int32)
    table[:n, 0], table[:n, 1] = range(n), [320, 64, 0, 4096]
    table[n:, 0], table[n:, 1], table[n:, 2], table[n:, 3] = [1, 3, 0, 0], [32, 4064, 9000, 9000], [64, 4096, 32, 32], bb.COMMIT
    a.e = types.SimpleNamespace(table=table, used=2)
    rows = [(bb.DENSE, 0, (1,)), (bb.DENSE, 0, (0,)), None, (bb.DENSE, 0, (0,))]
    assert a.variant(rows, True) == (2, False, True)
    live = [(0, 320, True), (1, 64, False), (3, 4096, False)]
    for host, clean in zip(a.host, ([(n, 1, 64), (n + 1, 3, 4096)], [])):
        for got, want in zip(host, a.tables(live, clean)):
            assert (got.numpy() == want).all()


def test_graph_capture_leaves_the_caches_alone(monkeypatch):
    """Launches made while graphs are captured only touch the scratch rows, whatever the previous pass left in the tables, and
    never run an attention block without a valid work table."""
    import contextlib
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: object())
    monkeypatch.setattr(torch.cuda, "graph", lambda g, pool=None: contextlib.nullcontext())
    e = ToyEngine("sdar", 4, 256)
    e.pool, seen, cleared = None, [], []
    e.stack.clear_tables = lambda: cleared.append(len(seen))

    def launch(mode, select, mixed, c):
        t = e.table[:e.slots + c]
        assert len(seen) % 2 or cleared[-1] == len(seen)                      # tables are cleared before the launch that runs
        assert sorted(b for x in t for b in range(x[7], x[7] + x[8])) == list(range(bb.SMS))
        assert (t[:, 1] == e.idle).all() and not e.cmd[:, 9].any()
        assert (t[e.slots:, 3] == bb.COMMIT).all() and (t[:e.slots, 3] == bb.DENSE).all()
        seen.append((mode, select, mixed, c))
    e.launch = launch
    for arm in (en.Dense(), en.Stable()):
        e.table[:], e.cmd[:] = 5, 1
        en.Engine.use(e, arm)
    assert len(seen) == 2 * len(e.cache) and not [k for k in seen if k[3] and not k[2]]


def test_token_masks_pack_into_words():
    from experiments import gate5_stage1a_sota as sota
    g = torch.Generator().manual_seed(0)
    for n in (1, 2, 4, 64):
        keep = torch.rand(3, 5, n, generator=g) < .5
        words = sota.block_words(keep)
        bits = (words[..., None] >> torch.arange(64)) & 1
        assert torch.equal(bits.bool(), keep.repeat_interleave(64 // n, -1))
    s = torch.tensor([[3., 1., 3., 2.], [0., 0., 0., 0.]])
    assert sota.top_mask(s, torch.tensor([2, 1])).tolist() == [[True, False, True, False], [True, False, False, False]]


# ------------------------------------------------------------------------------------------------ GPU parity
def needs_gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs the reserved GPU")


def cases(suite):
    from experiments import gate5_stage1a_parity as parity
    return [pytest.param(fn, kw, id=name) for name, fn, kw in getattr(parity, suite)]


@pytest.fixture(scope="module")
def frozen_selection():
    """The reference must be the selection chain with the settings of all published runs."""
    needs_gpu()
    from experiments.gate5_stage1a_parity import install_frozen_settings
    install_frozen_settings()


@pytest.mark.cuda
@pytest.mark.parametrize("fn,kw", cases("SUITE"))
def test_native_kernel_parity(frozen_selection, fn, kw):
    needs_gpu()
    with torch.inference_mode():
        r = fn(**kw)
    assert r["ok"], r


@pytest.mark.cuda
@pytest.mark.parametrize("fn,kw", cases("DG_SUITE"))
def test_diffusiongemma_kernel_parity(frozen_selection, fn, kw):
    needs_gpu()
    pytest.importorskip("vllm")
    with torch.inference_mode():
        r = fn(**kw)
    assert r["ok"], r
