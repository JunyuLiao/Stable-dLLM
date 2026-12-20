"""Gate 2F (D-085) SDAR-8B-Chat-b32 Workstream 1 / 2 runner (exposed Gate 2E dev cohorts only).

One process, item-major on a shared prefill (Gate 2E harness, re-bound to this study; no file modified). The native
sampler is driven by ``generate`` below, a line-for-line copy of ``gate1_14_sdar_runtime.Engine.generate`` with hooks;
its trajectories are checked bit for bit against Gate 2E (``output_sha256`` of ``allkept_fa4`` and of the main
``fix@95`` trajectory of ``fix@95+sh``). Every denoising forward writes the canvas K/V of each layer before that layer
reads them, so an extra (shadow) forward on the same canvas never changes the main trajectory.

Per item:

1. **C1T1 audit** (WS2): Canvas 1 Call 1 is the same state for every arm (shared dense prefill, all-mask canvas), so
   one forward per route gives an exact single-step counterfactual: ``allkept_fa4`` (reference), ``native_dense``
   (dense through torch SDPA: the floating-point noise floor), ``fix@97/95/90/85``. Per masked row: argmax, top-1
   probability, top-2 logit margin, native transfer decision, KL(all-kept || route). Sparse routes are instrumented
   per layer (relative attention-output error vs dense attention on the same q/k/v, exact attention mass of the
   optional tiles left out, and the FP8-estimated one).
2. **Trajectory arms**:
   * ``allkept_fa4`` -- reference trajectory (per-step arrays);
   * ``fix@95+sh`` (WS1 / WS2) -- main ``fix@95`` trajectory, instrumented at every (layer, call), with shadow
     forwards of ``allkept_fa4`` and ``fix@85`` on every state (exact per-step decision-flip labels: sparse@95 vs
     dense and sparse@95 vs sparse@85). At the first step whose dense decision differs from the sparse one
     (= the exact divergence of the two trajectories) a single-layer autopsy: per layer ``l``, the decision with dense
     attention at ``l`` only (rescue) and with sparse attention at ``l`` only (cause), both with the call's maps;
   * ``native_dense`` and ``pert@<e>:s<k>`` (WS1 bifurcation test) -- dense SDPA, and all-kept FA4 plus seeded
     isotropic Gaussian noise of relative RMS ``e`` on every head-row of every denoising attention output;
   * ``splice@<c>`` / ``head@<c>`` (WS1, listed items) -- all-kept for canvases ``< c`` then ``fix@95`` / ``fix@95``
     for canvases ``< c`` then all-kept.

Public: ``<out>/sdar_<cohort>/<arm_dir>/records.jsonl`` and ``c1t1.jsonl`` (scores, counts, numeric aggregates; no
prompts / gold / ids / text). Private (0700): ``private/shards/<run key>/...`` (tokens, text, per-step arrays).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import zlib

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from experiments import gate1_10_kernels as k10  # noqa: E402,F401
from experiments import gate1_10_policy as p10  # noqa: E402,F401
from experiments import gate1_12_kernels as k12  # noqa: E402,F401
from experiments import gate1_13_kernels as k13  # noqa: E402,F401
from experiments import gate1_13_policy as p13  # noqa: E402,F401
from experiments import gate3_kernels as k3  # noqa: E402,F401
from experiments import gate2f_common as c  # noqa: E402

STATE = {}
C1T1_ROUTES = ("allkept_fa4", "native_dense", "fix@97", "fix@95", "fix@90", "fix@85")
LAYERS = 36


def arm_dir(name):
    from experiments.gate2d_runner import arm_dir as ad
    return ad(name).replace("+", "_")


# ================================================================================================ binding
def bind():
    c.rebind_gate2e()
    from experiments import gate2e_runner as r2e
    nsa, r21, r22 = r2e.bind()
    STATE.update(r2e=r2e, r21=r21, r22=r22)
    return r2e, r21, r22


def fixed_route(h, tier, *, capture=False):
    from experiments import gate2f_control as fc
    from experiments import gate2f_policy as fp
    r22, r21 = STATE["r22"], STATE["r21"]
    ctrl = fc.build(f"fix@{int(round(tier * 100))}", "sdar", tuple(range(LAYERS)))
    pol = fp.make_policy(h.Policy3, ctrl, tuple(range(LAYERS)))
    spec = r22.Arm(f"geo:2:disc=fast@{int(round(tier * 100))}", "sdar")
    route = r22.make_route(h, r21, spec, audit=True, policy_cls=pol)
    assert type(route.policy).__name__ == pol.__name__
    if capture:
        route.policy.capture = {}
    return route


def control_route(h, name):
    r22, r21 = STATE["r22"], STATE["r21"]
    return r22.make_route(h, r21, r22.Arm(name, "sdar"), audit=True)


# ================================================================================================ route wrappers
class Wrap:
    """Delegating SDAR route wrapper (``new_request`` / ``new_canvas`` / ``begin_call`` / ``__call__``)."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def new_request(self):
        self.inner.new_request()

    def new_canvas(self, s, e):
        self.start, self.end = s, e
        self.inner.new_canvas(s, e)

    def begin_call(self, call):
        self.call = call
        self.inner.begin_call(call)

    def __call__(self, layer, q, k, v):
        return self.inner(layer, q, k, v)


class Pert(Wrap):
    """All-kept FA4 + seeded isotropic Gaussian noise, relative RMS ``eps`` per (row, head) of the attention output."""

    def __init__(self, inner, eps, seed):
        super().__init__(inner)
        self.eps, self.seed = float(eps), int(seed)

    def __call__(self, layer, q, k, v):
        out = self.inner(layer, q, k, v)                                       # [R, H, D]
        g = torch.Generator(device=out.device)
        g.manual_seed(zlib.crc32(f"{self.seed}:{self.start}:{self.call}:{layer}".encode()))
        z = torch.randn(out.shape, generator=g, device=out.device, dtype=torch.float32)
        of = out.float()
        rms = of.pow(2).mean(-1, keepdim=True).sqrt()
        return (of + self.eps * rms * z).to(out.dtype)


class Splice(Wrap):
    """``splice``: dense for canvases < c then sparse; ``head``: sparse for canvases < c then dense."""

    def __init__(self, dense, sparse, c_switch, mode):
        super().__init__(dense)
        self.dense, self.sparse, self.c_switch, self.mode, self.canvas = dense, sparse, int(c_switch), mode, 0

    def new_request(self):
        self.canvas = 0
        self.dense.new_request()
        self.sparse.new_request()

    def new_canvas(self, s, e):
        self.canvas += 1
        self.start, self.end = s, e
        self.dense.new_canvas(s, e)
        self.sparse.new_canvas(s, e)

    def begin_call(self, call):
        self.call = call
        self.dense.begin_call(call)
        self.sparse.begin_call(call)

    def active(self):
        early = self.canvas < self.c_switch
        return (self.dense if early else self.sparse) if self.mode == "splice" else (self.sparse if early else self.dense)

    def __call__(self, layer, q, k, v):
        return self.active()(layer, q, k, v)


class Hybrid:
    """Frozen per-layer mix of two routes' current consumers (no policy event, no accounting): layers in ``dense_set``
    read the all-kept consumer, the others the sparse route's current map."""

    def __init__(self, dense_route, sparse_route, dense_set):
        self.d, self.s, self.dense_set = dense_route, sparse_route, set(dense_set)

    def __call__(self, layer, q, k, v):
        r = self.d if layer in self.dense_set else self.s
        return r.consumers[layer](q, k, v)


class Instrument(Wrap):
    """Per (layer, call) exact instrumentation of a sparse route: relative error of the attention output vs dense
    attention on the same q/k/v (per head), exact attention mass of the optional tiles the current map leaves out
    (per head-row), and the policy's FP8 estimate of it (at the map's refresh)."""

    def __init__(self, inner, on=True):
        super().__init__(inner)
        self.on, self.rows = on, {}

    def begin_call(self, call):
        super().begin_call(call)
        self.rows = {}

    def __call__(self, layer, q, k, v):
        out = self.inner(layer, q, k, v)                                       # [R, H, D]
        if not self.on:
            return out
        cap = self.inner.policy.capture.get(layer)
        if cap is None:
            return out
        from experiments.gate1_14_sdar_runtime import SCALE
        H, R, D = q.shape
        g = H // k.shape[0]
        dense = F.scaled_dot_product_attention(q[None], k[None], v[None], scale=SCALE, enable_gqa=True)[0]  # [H,R,D]
        o = out.transpose(0, 1).float()
        df = dense.float()
        err = (o - df).flatten(1).norm(dim=1) / df.flatten(1).norm(dim=1).clamp_min(1e-12)             # [H]
        L = k.shape[1]
        m0, keep = cap["m0"], cap["keep"]
        s = torch.einsum("kgrd,kld->kgrl", q.float().view(k.shape[0], g, R, D), k.float()).reshape(H, R, L) * SCALE
        p = torch.softmax(s, -1)
        T = (L + 63) // 64
        p = F.pad(p, (0, T * 64 - L)).view(H, R, T, 64).sum(-1)                                         # [H, R, T]
        miss = (p[:, :, :m0] * (~keep[:, :m0])[:, None, :]).sum(-1)                                     # [H, R]
        self.rows[layer] = torch.stack([err.amax(), err.mean(), miss.amax(), miss.mean(), cap["est_max"].float(),
                                        cap["est_mean"].float(), err.argmax().float(), miss.amax(1).argmax().float()])
        del s, p
        return out

    def take(self):
        if not self.rows:
            return None
        mat = torch.stack([self.rows.get(l, torch.full((8,), float("nan"), device="cuda")) for l in range(LAYERS)])
        self.rows = {}
        return mat.cpu().tolist()


# ================================================================================================ native sampler
def transfer_of(logits, masked, step):
    """Native ``low_confidence_dynamic`` decision of one call (``Engine.generate``)."""
    from experiments.gate1_14_sdar_runtime import STEPS, THRESHOLD, transfer_counts
    counts = transfer_counts()
    x0 = logits.argmax(-1)
    conf = torch.softmax(logits, -1).gather(-1, x0[:, None])[:, 0]
    conf = torch.where(masked, conf, torch.full_like(conf, -math.inf))
    high = conf > THRESHOLD
    if int(high.sum()) >= counts[min(step, STEPS - 1)]:
        tr = high
    else:
        tr = torch.zeros_like(high)
        tr[torch.topk(conf, counts[min(step, STEPS - 1)]).indices] = True
    return tr, x0


def row_stats(logits, masked, step):
    """Per-row FP32 stats of one forward (device tensors)."""
    lf = logits.float()
    logp = lf.log_softmax(-1)
    top = lf.topk(2, dim=-1)
    tr, x0 = transfer_of(logits, masked, step)
    return dict(logp=logp, conf=logp.gather(-1, x0[:, None])[:, 0].exp(), p2=(top.values[:, 1] - lf.logsumexp(-1)).exp(),
                lmargin=top.values[:, 0] - top.values[:, 1], x0=x0, tr=tr)


def same_decision(a, b):
    return bool(torch.equal(a["tr"], b["tr"])) and bool(torch.equal(a["x0"][a["tr"]], b["x0"][b["tr"]]))


def generate(h, prompt, cap, route, *, shadows=(), on_step=None):
    """``Engine.generate`` (publisher ``block_diffusion_generate``) with shadow forwards and a per-step hook.
    ``on_step(ctx)`` receives the canvas / call, the input state and the device logits of main and shadows."""
    from experiments.gate1_14_sdar_runtime import BLOCK, MASK_ID, STEPS, STOP_IDS, transfer_counts, THRESHOLD
    eng = h.engine
    p = prompt.shape[0]
    blocks = (p + cap + BLOCK - 1) // BLOCK
    total = blocks * BLOCK
    if total > eng.capacity:
        raise ValueError("request exceeds the K/V capacity")
    x = torch.full((total,), MASK_ID, dtype=torch.long, device=prompt.device)
    x[:p] = prompt
    first = p // BLOCK
    counts = transfer_counts()
    calls = []
    stop = torch.tensor(STOP_IDS, device=prompt.device)
    route.new_request()
    for r in shadows:
        r.new_request()
    canvas = 0
    for b in range(first, blocks):
        s, e = b * BLOCK, (b + 1) * BLOCK
        cur = x[s:e].clone()
        canvas += 1
        route.new_canvas(s, e)
        for r in shadows:
            r.new_canvas(s, e)
        n_calls = 0
        for step in range(STEPS + 1):
            masked = cur == MASK_ID
            if not bool(masked.any()):
                eng.forward(cur, s, "commit", logits=False)
                break
            n_calls += 1
            route.begin_call(n_calls)
            logits = eng.forward(cur, s, "denoise", route)
            sh = []
            for r in shadows:
                r.begin_call(n_calls)
                sh.append(eng.forward(cur, s, "denoise", r))
            if on_step is not None:
                on_step(dict(canvas=canvas, call=n_calls, step=step, s=s, cur=cur, masked=masked, logits=logits,
                             shadows=sh))
            x0 = logits.argmax(-1)
            conf = torch.softmax(logits, -1).gather(-1, x0[:, None])[:, 0]
            conf = torch.where(masked, conf, torch.full_like(conf, -math.inf))
            high = conf > THRESHOLD
            if int(high.sum()) >= counts[min(step, STEPS - 1)]:
                transfer = high
            else:
                transfer = torch.zeros_like(high)
                transfer[torch.topk(conf, counts[min(step, STEPS - 1)]).indices] = True
            cur[transfer] = x0[transfer]
        x[s:e] = cur
        calls.append(n_calls)
        if bool(torch.isin(x[p:], stop).any()):
            break
    out = x[p:p + cap].tolist()
    hit = [i for i, t in enumerate(out) if t in STOP_IDS]
    tokens = out[:hit[0] + 1] if hit else out
    return dict(tokens=tokens, finished=bool(hit), block_calls=calls, N=sum(calls), C=len(calls))


# ================================================================================================ per-step records
def _r(v, n=5):
    return [round(float(x), n) for x in v]


class Recorder:
    """Per-step private arrays of a trajectory (main + shadows) and the first-divergence autopsy."""

    def __init__(self, h, inst=None, dense_shadow=None, autopsy=False, kl_shadows=True):
        self.h, self.inst, self.dense_shadow, self.autopsy, self.kl = h, inst, dense_shadow, autopsy, kl_shadows
        self.steps, self.div, self.aut = [], None, None

    def __call__(self, ctx):
        masked = ctx["masked"]
        m = row_stats(ctx["logits"], masked, ctx["step"])
        rec = dict(c=ctx["canvas"], t=ctx["call"], masked=[bool(v) for v in masked.tolist()],
                   conf=_r(m["conf"].tolist()), p2=_r(m["p2"].tolist()), lmargin=_r(m["lmargin"].tolist(), 4),
                   x0=m["x0"].tolist(), tr=[bool(v) for v in m["tr"].tolist()])
        sh = []
        for lg in ctx["shadows"]:
            sst = row_stats(lg, masked, ctx["step"])
            ent = dict(conf=_r(sst["conf"].tolist()), x0=sst["x0"].tolist(), tr=[bool(v) for v in sst["tr"].tolist()],
                       same=same_decision(m, sst))
            if self.kl:
                pr = sst["logp"].exp()
                ent["kl"] = _r((pr * (sst["logp"] - m["logp"])).sum(-1).tolist(), 6)        # KL(shadow || main)
            sh.append(ent)
            del sst
        if sh:
            rec["sh"] = sh
        if self.inst is not None:
            rec["layers"] = self.inst.take()
        if self.dense_shadow is not None and self.div is None and sh and not sh[0]["same"]:
            self.div = (ctx["canvas"], ctx["call"], len(self.steps))
            if self.autopsy:
                self.aut = self.layer_autopsy(ctx, m)
        self.steps.append(rec)

    def layer_autopsy(self, ctx, m):
        """Single-layer rescue / cause at the divergence state (frozen maps of this call)."""
        eng = self.h.engine
        dense_r, sparse_r = self.dense_shadow, self.inst.inner if self.inst is not None else None
        d = row_stats(ctx["shadows"][0], ctx["masked"], ctx["step"])
        rescue, cause = [], []
        for l in range(LAYERS):
            for dense_set, out in ((({l}), rescue), (set(range(LAYERS)) - {l}, cause)):
                lg = eng.forward(ctx["cur"], ctx["s"], "denoise", Hybrid(dense_r, sparse_r, dense_set))
                st = row_stats(lg, ctx["masked"], ctx["step"])
                out.append(1 if same_decision(st, d) else (0 if same_decision(st, m) else 2))
                del lg, st
        return dict(rescue=rescue, cause=cause)


# ================================================================================================ C1T1 audit
def c1t1_audit(h, row):
    """One forward per route on the identical Canvas 1 Call 1 state."""
    from experiments.gate1_14_sdar_runtime import BLOCK, MASK_ID
    p = len(row["ids"])
    s = (p // BLOCK) * BLOCK
    if s < p:                                                   # SDAR prompts end mid-block: canvas 1 starts at P0
        pass
    cur = torch.full((BLOCK,), MASK_ID, dtype=torch.long, device="cuda")
    ids = torch.tensor(row["ids"], device="cuda")
    cur[:p - s] = ids[s:p]
    masked = cur == MASK_ID
    out, ref = {}, None
    for name in C1T1_ROUTES:
        if name.startswith("fix@"):
            r = Instrument(fixed_route(h, int(name[4:]) / 100, capture=True))
        else:
            r = control_route(h, name)
        r.new_request()
        r.new_canvas(s, s + BLOCK)
        r.begin_call(1)
        lg = h.engine.forward(cur, s, "denoise", r)
        st = row_stats(lg, masked, 0)
        ent = dict(conf=_r(st["conf"].tolist()), p2=_r(st["p2"].tolist()), lmargin=_r(st["lmargin"].tolist(), 4),
                   x0=st["x0"].tolist(), tr=[bool(v) for v in st["tr"].tolist()])
        if ref is None:
            ref = st
        else:
            pr = ref["logp"].exp()
            ent["kl"] = _r((pr * (ref["logp"] - st["logp"])).sum(-1).tolist(), 6)            # KL(all-kept || route)
            ent["same"] = same_decision(st, ref)
        if isinstance(r, Instrument):
            ent["layers"] = r.take()
        out[name] = ent
        del lg, r
    return dict(masked=[bool(v) for v in masked.tolist()], s=s, routes=out)


def c1t1_public(row, aud):
    """Aggregate numbers of the C1T1 audit (no ids)."""
    m = aud["masked"]
    idx = [i for i, v in enumerate(m) if v]
    R = aud["routes"]
    ref = R["allkept_fa4"]
    pub = dict(item_key=row["item_key"], idx=row["_idx"], cohort=row["_cname"], task=row.get("task"),
               n_masked=len(idx))

    def pair(a, b):
        A, B = R[a], R[b]
        ta = {i for i in idx if A["tr"][i]}
        tb = {i for i in idx if B["tr"][i]}
        acc_a = {i for i in idx if A["conf"][i] > 0.9}
        acc_b = {i for i in idx if B["conf"][i] > 0.9}
        uni = acc_a | acc_b
        flips = sum(A["x0"][i] != B["x0"][i] for i in idx)
        return dict(accept_jacc_dist=(len(acc_a ^ acc_b) / len(uni)) if uni else 0.0, accept_sym=len(acc_a ^ acc_b),
                    transfer_same=int(ta == tb and all(A["x0"][i] == B["x0"][i] for i in ta)),
                    argmax_flip=flips / max(len(idx), 1),
                    dconf_max=max((abs(A["conf"][i] - B["conf"][i]) for i in idx), default=0.0),
                    dconf_mean=sum(abs(A["conf"][i] - B["conf"][i]) for i in idx) / max(len(idx), 1))
    for a, b in (("fix@97", "fix@90"), ("fix@95", "fix@85"), ("fix@95", "allkept_fa4"), ("fix@97", "allkept_fa4"),
                 ("fix@90", "allkept_fa4"), ("fix@85", "allkept_fa4"), ("native_dense", "allkept_fa4")):
        for k, v in pair(a, b).items():
            pub[f"{a}|{b}|{k}"] = v
    for name, e in R.items():
        if "kl" in e:
            kl = [e["kl"][i] for i in idx]
            pub[f"{name}|kl_mean"] = sum(kl) / max(len(kl), 1)
            pub[f"{name}|kl_max"] = max(kl, default=0.0)
        if e.get("layers"):
            lay = e["layers"]
            pub[f"{name}|err_max"] = max(r[0] for r in lay)
            pub[f"{name}|err_med"] = sorted(r[1] for r in lay)[len(lay) // 2]
            pub[f"{name}|miss_max"] = max(r[2] for r in lay)
            pub[f"{name}|miss_mean"] = sum(r[3] for r in lay) / len(lay)
            pub[f"{name}|est_max"] = max(r[4] for r in lay)
    pub["ref_conf_band05"] = sum(1 for i in idx if abs(ref["conf"][i] - 0.9) < 0.05)
    pub["ref_margin_min"] = min((abs(ref["conf"][i] - 0.9) for i in idx), default=None)
    return pub


# ================================================================================================ trajectory arms
def build_arm(h, name):
    """(main route, shadows, recorder kwargs) of one trajectory arm."""
    if name == "allkept_fa4":
        return control_route(h, "allkept_fa4"), (), dict()
    if name == "native_dense":
        return control_route(h, "native_dense"), (), dict()
    if name.startswith("pert@"):
        eps, seed = name[5:].split(":s")
        return Pert(control_route(h, "allkept_fa4"), float(eps), int(seed)), (), dict()
    if name.startswith("fix@") and "+" not in name:
        return fixed_route(h, int(name[4:]) / 100), (), dict()
    if name == "fix@95+sh":
        inst = Instrument(fixed_route(h, 0.95, capture=True))
        dense = control_route(h, "allkept_fa4")
        return inst, (dense, fixed_route(h, 0.85)), dict(inst=inst, dense_shadow=dense, autopsy=True)
    if name.startswith(("splice@", "head@")):
        mode, cc = name.split("@")
        return Splice(control_route(h, "allkept_fa4"), fixed_route(h, 0.95), int(cc), mode), (), dict()
    raise KeyError(name)


def run_arm(h, row, name, prefill_s):
    r2e = STATE["r2e"]
    route, shadows, kw = build_arm(h, name)
    rec_ = Recorder(h, **kw)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = generate(h, h.ids, row["budget"], route, shadows=shadows, on_step=rec_)
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    text = h.tok.decode(res["tokens"], skip_special_tokens=True)
    score, parsed = r2e.judge(row, text)
    pub = dict(item_key=row["item_key"], idx=row["_idx"], arm=name, gate="2F", model="sdar",
               cohort=row["_cname"], task=row.get("task"), stratum=row.get("stratum"),
               prompt_tokens=len(row["ids"]), T=len(res["tokens"]), N=res["N"], C=res["C"],
               N_over_C=res["N"] / max(res["C"], 1), eos=res["finished"], score=score, parsed=parsed,
               output_sha256=c.sha_text(json.dumps(res["tokens"])), seconds=sec, prefill_seconds=prefill_s,
               steps=len(rec_.steps))
    if rec_.div is not None:
        pub.update(div_canvas=rec_.div[0], div_call=rec_.div[1], div_step=rec_.div[2])
    elif kw.get("dense_shadow") is not None:
        pub.update(div_canvas=None, div_call=None, div_step=None)
    if rec_.aut is not None:
        # rescue[l]: dense attention at layer l only -> 1 dense decision, 0 sparse decision, 2 other;
        # cause[l]: sparse attention at layer l only -> 1 dense decision (no flip), 0 the sparse decision, 2 other
        pub.update(autopsy_rescue_layers=sum(v == 1 for v in rec_.aut["rescue"]),
                   autopsy_sufficient_layers=sum(v != 1 for v in rec_.aut["cause"]),
                   autopsy_exact_cause_layers=sum(v == 0 for v in rec_.aut["cause"]))
    shard = dict(item=row["id"], idx=row["_idx"], tokens=res["tokens"], text=text, public=pub, steps=rec_.steps,
                 div=rec_.div, autopsy=rec_.aut)
    del route, shadows, rec_
    return pub, shard


# ================================================================================================ run
def cmd_run(args):
    os.umask(0o077)
    c.sealed_guard(args.out, *args.cohorts)
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY), out
    assert c.read(c.PROTOCOL).get("status") == "frozen", "Gate 2F runs require the frozen protocol"
    if not args.no_lease:
        c.checkpoint()
        c.lease_env()
    torch.set_grad_enabled(False)
    r2e, r21, r22 = bind()
    r21.STATE["model"] = "sdar"
    from scripts.llada_value_compile_gate import Gate
    cohorts = {name: r2e.load_cohort(name, "sdar", 16) for name in args.cohorts}
    all_rows = [r for rows, _ in cohorts.values() for r in rows]
    logf = c.private_dir(c.PRIVATE / "logs") / f"{out.parent.name}_{out.name}_sdar_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    lease_h = (lambda: round(c.lease_hours(), 4)) if not args.no_lease else (lambda: None)
    t0 = time.perf_counter()
    h = r22.make_harness(r21, "sdar", all_rows, c.STUDY)
    log(f"harness sdar built in {time.perf_counter() - t0:.1f}s lease {lease_h()}")
    special = {}
    for spec in args.special or []:                              # "<cohort>:<idx>,<idx>=<arm>,<arm>"
        lhs, arms = spec.split("=")
        coh, idxs = lhs.split(":")
        for i in idxs.split(","):
            special.setdefault((coh, int(i)), []).extend(arms.split(","))
    binding = dict(gate="2F", ws="1/2", model="sdar", out=c.rel(out), utc=c.utc(), lease_hours=lease_h(),
                   **c.git_identity(), gate3=h.gate3, rmsnorm_pin=h.pin_receipt(),
                   cohorts={k: dict(n=len(v[0]), render_sha256=v[1]) for k, v in cohorts.items()},
                   arms=list(args.arms), c1t1=bool(args.c1t1), special={f"{k[0]}:{k[1]}": v for k, v in special.items()},
                   read_only=c.read_only_clean(), harness_build_seconds=time.perf_counter() - t0,
                   sampler="gate2f_sdar.generate (line copy of Engine.generate; bit-exactness checked vs Gate 2E)")
    c.write_public(c.RECEIPTS / f"binding_{out.parent.name}_{out.name}_sdar_{int(time.time())}.json",
                   c.scrub_paths(binding))
    status = "complete"
    try:
        with Gate() as gate:
            for cname, (rows, _) in cohorts.items():
                sub = f"sdar_{cname}"
                rows = [r for r in rows if r["_idx"] in set(args.items)] if args.items else rows
                rows = rows[:args.limit] if args.limit else rows
                shard_root = c.private_dir(c.PRIVATE / "shards" / c.run_key(out) / sub)
                for row in rows:
                    idx = row["_idx"]
                    row["_cname"] = cname
                    arms = list(args.arms) + special.get((cname, idx), [])
                    pending = [a for a in arms if not (shard_root / arm_dir(a) / f"item_{idx:03d}.json").exists()]
                    need_c1 = args.c1t1 and not (shard_root / "c1t1" / f"item_{idx:03d}.json").exists()
                    if not pending and not need_c1:
                        continue
                    if not args.no_lease:
                        c.checkpoint(args.stop_hours)
                    prefill_s = h.prefill(row)
                    t_item = time.perf_counter()
                    line = {}
                    if need_c1:
                        aud = c1t1_audit(h, row)
                        c.write_private(shard_root / "c1t1" / f"item_{idx:03d}.json", aud)
                        pub = c1t1_public(row, aud)
                        c.append_public(out / sub / "c1t1.jsonl", pub)
                        line["c1t1_err95"] = round(pub.get("fix@95|err_med", 0), 4)
                        del aud
                        gc.collect()
                        torch.cuda.empty_cache()
                    for a in pending:
                        pub, shard = run_arm(h, row, a, prefill_s)
                        pub["lease_hours"] = lease_h()
                        c.write_private(shard_root / arm_dir(a) / f"item_{idx:03d}.json", shard)
                        c.append_public(out / sub / arm_dir(a) / "records.jsonl", pub)
                        line[a] = (round(pub["score"], 1), pub["N"], pub["C"], pub.get("div_canvas"), pub.get("div_call"))
                        gc.collect()
                        torch.cuda.empty_cache()
                    log(f"{sub} #{idx} {row.get('stratum')} P={len(row['ids'])} prefill={prefill_s:.1f}s "
                        f"arms={time.perf_counter() - t_item:.1f}s lease={lease_h()} " + json.dumps(line))
            binding["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
        log("soft cutoff reached")
    fin = dict(gate="2F", model="sdar", out=c.rel(out), status=status, utc=c.utc(), lease_hours=lease_h(),
               rmsnorm_pin_end=h.pin_receipt(), gate_cumulative=binding.get("gate_cumulative"), **c.git_identity())
    c.write_public(out / f"run_sdar_{status}_{int(time.time())}.json", c.scrub_paths(fin))
    log(f"run sdar {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cohorts", nargs="+", default=["ruler8k"], choices=("ruler8k", "ruler16k", "lbv1", "ruler32k"))
    r.add_argument("--arms", nargs="*", default=[])
    r.add_argument("--c1t1", action="store_true")
    r.add_argument("--special", nargs="*", default=None, help='per-item extra arms "<cohort>:<i>,<j>=<arm>,<arm>"')
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--items", type=int, nargs="*", default=None)
    r.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    r.add_argument("--no-lease", action="store_true")
    args = p.parse_args(argv)
    {"run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
