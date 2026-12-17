"""Gate 2M (D-072) SDAR / LLaDA runner on the EXPOSED RULER-32K dev26 renders (Gate 1.14 SDAR / Gate 1.8 LLaDA).

One process per model runs the requested stages in the pre-registered order M1 -> M2 -> M3 -> M4 (model-major
execution; the stage order is preserved inside every model process; it avoids redundant model loads):

* **M1** (5 items, exact ``native_dense`` trajectory): per denoising call ``t = 0..15`` of every canvas and every layer,
  the exact FP32 attention of every query row is computed online (BOS-0 separated, KV64 tiles) and compared with the
  Call-0 and the latest ``r = 4`` anchor (top-5% / top-10% mass recall, top-5% Jaccard per head) + query cosine
  drift by row class. Per-item per-(state, layer, head) arrays -> ``private/m1_<key>.npz``; the report aggregates.
* **M2A** (13 items = 1 per task): the exact dense trajectory is teacher-forced; at each of the first 8 denoising
  calls every sparse arm (its own route state carried along the dense canvases) runs ONE extra full forward on the
  identical canvas input; native acceptance (SDAR ``p > 0.9``, LLaDA ``p > 0.5`` on still-masked rows) is compared
  with dense, and the exact omitted mass ``R_i`` of every (layer, head, row) is computed from the arm's realized read
  set. Dense K / V of the canvas are rewritten by every forward (prefix immutable), so the dense trajectory is
  unchanged by the extra forwards.
* **M2B** (same 13 items): closed-loop free-running native decoding of ``native_dense`` + the 6 sparse arms.
* **M3** (5 items; states (canvas, t) in {1, 4} x {0, 1, 3}; sampled layers): exact output RMS error vs omitted mass
  (6 skips), cross-head / BOS-0 profiles, row heterogeneity and the cross-head starvation simulation; arrays ->
  ``private/m3_<key>.npz``.
* **M4** (26/26): the 10 Gate 2M ablation arms + the frozen ``geo:2:disc=fast@95`` parity reference, item-major on a
  shared prefill; exact omitted-mass audit on the M3 sampled layers (``mean_rmax``).

Frozen kernels / policies / ``gate1_15_sota`` / prior Gate 2 code are imported read-only; the inherited Gate 2A-1
harness and Gate 2S-1 route helpers are re-pointed at this study through a namespace copy (no file is modified).
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import types

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2m_common as c  # noqa: E402

STAGES = ("m1", "m2", "m3", "m4")
DENSE = "native_dense"
M2_ARMS = ("geo:2:disc=fast@95", "em:1@95", "sota:mage@nom95", "sota:sparse_d@nom95",
           "sota:flashblock_sparsed@nom95", "sota:step_dllm@nom95")
M2_CONTROLS = ("allkept_fa4", "sota:allkept_exact")   # addendum 001: dense-kernel numerics floor (all-kept)
M2_ALL = M2_ARMS + M2_CONTROLS
M2A_STEPS = 8
M1_MAX_T = 15
M3_LAYERS = {"sdar": (0, 7, 14, 21, 28, 35), "llada": (0, 5, 10, 15, 19)}
M3_STATES = ((1, 0), (1, 1), (1, 3), (4, 0), (4, 1), (4, 3))
M3_SKIPS = (0.50, 0.75, 0.85, 0.90, 0.95, 0.97)
SCALE = 128 ** -0.5
STATE = {}


def stage_dir(stage, model, smoke=False):
    if smoke:
        return c.STUDY / "smoke" / model / stage
    return {"m1": c.S1, "m2": c.S2, "m3": c.S3, "m4": c.S4}[stage] / model


# ================================================================================================ binding
def bound_g2s1():
    """A copy of ``gate2s1_common`` with this study's paths / lease clock / guards (arm resolution, SOTA routes and
    D-062 EffKV unchanged). Assigned to ``gate2a1_longbench_runner.c`` and ``gate2s1_runner.c`` at run time."""
    from experiments import gate2s1_common as g
    ns = types.ModuleType("gate2m_bound_gate2s1_common")
    ns.__dict__.update({k: v for k, v in vars(g).items() if not k.startswith("__")})
    ns.__dict__.update(
        STUDY=c.STUDY, LEASE=c.LEASE, PRIVATE=c.PRIVATE, PRIVATE_CACHE=c.PRIVATE_CACHE, PROTOCOL=c.PROTOCOL,
        S0=c.S0, WORKER_CUTOFF_HOURS=c.SOFT_CUTOFF_HOURS, HARD_CAP_HOURS=c.HARD_CAP_HOURS,
        sealed_guard=c.sealed_guard, lease_hours=c.lease_hours,
        checkpoint=lambda stop_hours=c.SOFT_CUTOFF_HOURS, lease=None: c.checkpoint(stop_hours),
        lease_env=c.lease_env, bind_caches=c.bind_caches, read_only_clean=c.read_only_clean,
        write_public=c.write_public, append_public=c.append_public, gate2m=True)
    return ns


def bind():
    ns = bound_g2s1()
    from experiments import gate2a1_longbench_runner as r21
    from experiments import gate2s1_runner as g2r
    # pre-import every lazily used module: the LLaDA harness swaps the ``experiments`` package
    from experiments import gate2a2_ruler_runner, gate1_15_sota, gate1_bvsa_selectors  # noqa: F401
    from experiments import gate2a1_common, gate2a2_common, gate1_14_policy, gate1_8_kernels  # noqa: F401
    from experiments import gate2m_ablation, gate2m_diag, gate1_13_kernels, gate1_12_kernels  # noqa: F401
    if not ns._COUNTED:
        ns._COUNTED.append(ns._counted_cls())
    r21.c = ns
    g2r.c = ns
    STATE.update(ns=ns, r21=r21, g2r=g2r)
    return ns, r21, g2r


def dev26(model):
    """(label-free rows, private gold by id, render sha) of the exposed RULER-32K dev26 render."""
    c.sealed_guard(f"{model}_ruler32k_dev26")
    if model == "sdar":
        from experiments import gate1_14_sdar_runner as r14
        STATE["r21"].repoint()
        raw, sha_ = r14.load_rows("ruler32k")
    else:
        from scripts.ruler import llada4k  # noqa: F401  (puts the inherited ``llada`` package on sys.path)
        from experiments import gate1_8_llada_runner as r8
        raw, _, _, sha_, _ = r8.ruler_rows("ruler32k")
    gold = {r["id"]: dict(task_base=r["task_base"], outputs=list(r["outputs"])) for r in raw}
    rows = []
    for i, r in enumerate(raw):
        row = {k: v for k, v in r.items() if k in ("id", "prompt", "ids", "budget", "seed", "answer_prefix", "task")}
        row.setdefault("prompt", "")
        row["_idx"] = i
        rows.append(row)
    assert len(rows) == 26 and [r["task"] for r in rows].count("cwe") == 2
    return rows, gold, sha_


def judge(text, g):
    from experiments import gate2a2_common as g22
    return float(g22.judge(text, g)["score"])


# ================================================================================================ probes
class SdarProbe:
    """Delegating SDAR route (``gate1_14`` contract) with a per-layer-call hook and canvas / call tracking."""

    def __init__(self, inner, hook=None, prompt_len=None):
        self.__dict__.update(inner=inner, hook=hook, prompt_len=prompt_len, canvas=0, call=0, start=None, end=None,
                             cur_ids=None, collect=True, omitted=[], nonfinite=0)

    def __getattr__(self, name):
        return getattr(self.__dict__["inner"], name)

    def new_request(self, **kw):
        self.canvas = 0
        from experiments.gate2a1_longbench_runner import SdarSota
        if isinstance(self.inner, SdarSota):
            return self.inner.new_request(prompt_len=self.prompt_len)
        return self.inner.new_request()

    def new_canvas(self, s, e):
        self.canvas += 1
        self.start, self.end = s, e
        return self.inner.new_canvas(s, e)

    def begin_call(self, call):
        self.call = call
        return self.inner.begin_call(call)

    def __call__(self, layer, q, k, v):
        out = self.inner(layer, q, k, v)
        if self.hook is not None:
            self.hook(self, layer, q, k, v, out)
        return out


def install_sdar_ids(h):
    """Expose the denoising canvas ids to a ``SdarProbe`` (instance-level wrap of ``Engine.forward``)."""
    eng = h.engine
    if getattr(eng, "g2m_wrapped", False):
        return
    orig = eng.forward

    def forward(ids, start, phase, route=None, logits=True):
        if phase == "denoise" and isinstance(route, SdarProbe):
            route.cur_ids = ids
        return orig(ids, start, phase, route, logits)
    eng.forward = forward
    eng.g2m_wrapped = True


def capture_reads(sota_route):
    """Record each layer's SOTA ``read_v`` (``gate1_15_sota.Method.call`` wrapped on the instance)."""
    m = sota_route.method
    if getattr(m, "g2m_capture", False):
        return
    orig = m.call
    sota_route.g2m_reads = {}

    def call(ctx):
        res = orig(ctx)
        sota_route.g2m_reads[ctx.layer] = res[4]
        return res
    m.call = call
    m.g2m_capture = True


class ArmView:
    """Uniform view of a route's realized read set at one layer (in-house keep map + fold rule, or SOTA reads)."""

    def __init__(self, kind, route, fold=True):
        self.kind, self.route, self.fold = kind, route, fold

    def omitted(self, layer, q, k, scale, *, keep=None):
        from experiments import gate2m_diag as d
        if self.kind == "dense" or self.kind == "allkept":
            return d.omitted_layer(q, k, scale)
        if self.kind == "sota":
            sr = self.route
            read = sr.g2m_reads.get(layer)
            qb = getattr(sr.method, "qblock", 128)
            if read is None:
                return d.omitted_layer(q, k, scale)
            return d.omitted_layer(q, k, scale, read=read, qblock=qb if read.shape[1] > 1 else q.shape[1])
        if keep is None:
            keep = self.route.policy.cycle[layer]["keep"]
        return d.omitted_layer(q, k, scale, keep=keep, fold_bos=self.fold)


# ================================================================================================ harness + routes
def make_harness(model, rows):
    ns, r21, g2r = STATE["ns"], STATE["r21"], STATE["g2r"]
    h = g2r.make_harness(r21, model, rows, c.STUDY)
    if model == "sdar":
        install_sdar_ids(h)
    return h


def route_for(h, name, *, audit=True):
    """(route, ArmView) of a Gate 2S-1-grammar arm (``native_dense``, ``allkept_fa4``, ``em:1@95``,
    ``geo:2:disc=fast@95``, ``sota:*@nom95``) or a Gate 2M ablation arm."""
    ns, r21, g2r = STATE["ns"], STATE["r21"], STATE["g2r"]
    from experiments import gate2a2_ruler_runner as r22
    from experiments import gate2m_ablation as ab
    if name in ab.SPEC:
        arm = ab.make_arm(name)
        pol = STATE.setdefault("abl_policy", ab.make_policy_class(h.Policy3))
        if h.model == "sdar":
            r = r22.count_sdar(ab.sdar_route(arm, pol, audit=audit))
            return r, ArmView("inhouse", r, arm.fold), arm
        cls = STATE.setdefault("llada_abl_route", ab.llada_route_class(h.r8))
        r = r22.count_llada(cls(h.h, h.a.rt, arm, ab.SKIP, h.a.base.v27_fa4, pol))
        return r, ArmView("inhouse", r, arm.fold), arm
    if name == ab.PARITY_ARM:
        name = "geo:2:disc=fast@95"
    arm = ns.Arm(name, h.model)
    r = g2r.make_route(h, r21, arm, audit=audit)
    if arm.sota:
        sr = r.r if h.model == "sdar" else r.sota
        capture_reads(sr)
        return r, ArmView("sota", sr), arm
    if arm.base == DENSE:
        return r, ArmView("dense", None), arm
    if arm.base == "allkept_fa4":
        return r, ArmView("allkept", r), arm
    return r, ArmView("inhouse", r, True), arm


def effkv_of(name, acc):
    """D-062 EffKV per call: Gate 2M ablation arms use the geo discovery weight (all share the frozen fast-lse
    discovery); every other arm uses the Gate 2S-1 rule for its own name."""
    ns = STATE["ns"]
    from experiments import gate2m_ablation as ab
    if name in ab.SPEC or name == ab.PARITY_ARM:
        return ns.effkv_per_call("geo:2:disc=fast@95", acc)
    return ns.effkv_per_call(name, acc)


def release_gpu():
    """Collect reference cycles (route <-> probe closures hold policy buffers / FP8 key caches) and return the freed
    blocks: Python's generational GC otherwise rarely reaches them (Gate 2M SDAR M4 OOM at item 22 before this)."""
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def run_closed(h, row, name, gold, *, rmax_layers=None):
    """One closed-loop native generation of an arm on the prefilled item; returns the public record."""
    import torch
    ns, g2r = STATE["ns"], STATE["g2r"]
    route, view, arm = route_for(h, name)
    rm = dict(sum=0., n=0, vals=[])
    nonfinite = [0]

    def hook_sdar(p, layer, q, k, v, out):
        if rmax_layers is not None and layer in rmax_layers:
            om = view.omitted(layer, q, k, SCALE)
            rm["vals"].append(om.amax(1).float().cpu())
        if not bool(torch.isfinite(out).all()):
            nonfinite[0] += 1
    if h.model == "sdar":
        if view.kind != "sota":                 # SdarSota keeps its own accounting / nonfinite counters
            route = SdarProbe(route, hook_sdar, prompt_len=len(row["ids"]))
    elif route is not None:
        orig = route.route

        def counted(q, k, v, layer, scale, instrument):
            out, kind, keep = orig(q, k, v, layer, scale, instrument)
            if rmax_layers is not None and layer in rmax_layers:
                om = view.omitted(layer, q[0], k[0], scale, keep=keep if view.kind == "inhouse" else None)
                rm["vals"].append(om.amax(1).float().cpu())
            if not bool(torch.isfinite(out).all()):
                nonfinite[0] += 1
            return out, kind, keep
        route.route = counted
    res = h.generate(row, route)
    inner = route.inner if isinstance(route, SdarProbe) else route
    from experiments import gate2m_ablation as ab
    if name in ab.SPEC:
        acc = dict(res["accounting"])
        acc.update(optional_tiles=float(inner.g22_opt), refresh_opt_tiles=float(inner.g22_refresh_opt))
    else:
        acc = g2r.accounting(h, arm, inner, res)
    acc["effkv_per_call"] = effkv_of(name, acc)
    score = judge(res["text"], gold)
    T, N, C = len(res["tokens"]), res["N"], res["C"]
    elig = acc.get("eligible_tiles") or 0.
    dl = acc.get("denoise_layer_calls") or 0
    vals = torch.cat(rm["vals"]) if rm["vals"] else None
    rec = dict(item_key=c.item_key(h.model, row["id"]), idx=row["_idx"], task=row["task"], model=h.model, arm=name,
               score=score, T=T, N=N, C=C, N_over_C=N / max(C, 1), eos=bool(res["finished"]),
               at_cap=bool(T >= row["budget"] and not res["finished"]),
               output_sha256=c.sha_text(json.dumps(res["tokens"])),
               effkv_per_call=acc["effkv_per_call"],
               effkv_per_canvas=None if acc["effkv_per_call"] is None else acc["effkv_per_call"] * N / max(C, 1),
               global_skip=1 - acc.get("kept_tiles", 0.) / elig if elig else None,
               f_refresh=(acc.get("refresh_layer_calls", 0) / dl) if dl else None,
               kept_tiles=acc.get("kept_tiles"), eligible_tiles=elig,
               refresh_opt_tiles=acc.get("refresh_opt_tiles"), optional_tiles=acc.get("optional_tiles"),
               read_k_rows=acc.get("read_k_rows"), read_v_rows=acc.get("read_v_rows"),
               eligible_rows=acc.get("eligible_rows"),
               nonfinite_layer_calls=int(acc.get("nonfinite_layer_calls", 0) or 0) + nonfinite[0],
               mean_rmax=None if vals is None else float(vals.mean()),
               rmax_p95=None if vals is None else float(torch.quantile(vals.double(), 0.95)),
               rmax_layers=None if rmax_layers is None else list(rmax_layers),
               S_audit_seconds=res["seconds"], events=res.get("events", {}))
    return rec, res


# ================================================================================================ M1 / M3 observers
class Observer:
    """Online exact-tensor observer of the dense trajectory: called once per (canvas, call, layer) with the layer's
    q [H, R, D], k / v [KV, L, D], canvas start and the canvas masked rows."""

    def __init__(self, model, item_key, mode, layers):
        self.model, self.key, self.mode, self.layers = model, item_key, mode, set(layers)
        self.anchor0, self.anchor4, self.q0 = {}, {}, {}
        self.mask0 = None
        self.cur = None                   # (canvas, call) of the current call
        self.m1 = {}                      # metric -> list of [layers, H] arrays (one per state) + meta
        self.m1_meta = []
        self.m3 = dict(rms=[], prof=[], rows=[], starve=[])
        self.layer_vals = {}

    # -------------------------------------------------- shared
    def begin_call(self, canvas, call, masked):
        import torch
        if call == 1:
            self.anchor0, self.anchor4, self.q0 = {}, {}, {}
            self.mask0 = masked.clone()
        self.cur = (canvas, call)
        self.masked = masked
        gen = self.mask0
        n_gen = int(gen.sum())
        self.unmasked_frac = float((gen & ~masked).sum()) / n_gen if n_gen else 0.
        self.rows_unmasked = gen & ~masked
        self.rows_masked = masked.clone()
        self.layer_vals = {}
        self.t = call - 1
        self.wanted = (self.mode == "m1" and self.t <= M1_MAX_T) or \
            (self.mode == "m3" and (canvas, self.t) in M3_STATES)
        return torch

    def layer(self, layer, q, k, v, start, scale):
        if not self.wanted or layer not in self.layers:
            return
        if self.mode == "m1":
            self._m1(layer, q, k, start, scale)
        else:
            self._m3(layer, q, k, v, start, scale)

    def end_call(self):
        if not self.wanted or self.mode != "m1" or not self.layer_vals:
            return
        import torch
        layers = sorted(self.layer_vals)
        for name in next(iter(self.layer_vals.values())):
            arr = torch.stack([self.layer_vals[l][name] for l in layers]).numpy()
            self.m1.setdefault(name, []).append(arr)
        self.m1_meta.append(dict(canvas=self.cur[0], t=self.t, unmasked_frac=self.unmasked_frac, layers=layers,
                                 m0=self.m0))

    # -------------------------------------------------- M1
    def _m1(self, layer, q, k, start, scale):
        from experiments import gate2m_diag as d
        import torch
        pt, _, _ = d.layer_tile_masses(q, k, scale, start, max_heads=self.max_heads)
        prof = pt.mean(1)                                                     # [H, m0]
        self.m0 = int(prof.shape[1])
        if self.t == 0:
            self.anchor0[layer], self.q0[layer] = prof, q.float().clone()
        if self.t % 4 == 0:
            self.anchor4[layer] = prof
        out = {}
        for frac, tag in ((0.05, "5"), (0.10, "10")):
            r0, j0, r4, j4 = d.m1_head_metrics(prof, self.anchor0[layer], self.anchor4[layer], frac)
            out[f"call0_recall_{tag}"], out[f"call0_jaccard_{tag}"] = r0, j0
            out[f"r4_recall_{tag}"], out[f"r4_jaccard_{tag}"] = r4, j4
        qf, q0 = q.float(), self.q0[layer]
        cos = torch.nn.functional.cosine_similarity(qf, q0, dim=-1)           # [H, R]
        dist = (1 - cos)

        def rowmean(sel):
            if sel is None:
                return dist.mean(1).cpu()
            sel = sel.to(dist.device)
            if not bool(sel.any()):
                return torch.full((dist.shape[0],), float("nan"))
            return dist[:, sel].mean(1).cpu()
        out["qcos_all"] = rowmean(None)
        out["qcos_unmasked"] = rowmean(self.rows_unmasked)
        out["qcos_masked"] = rowmean(self.rows_masked)
        self.layer_vals[layer] = out

    # -------------------------------------------------- M3
    def _m3(self, layer, q, k, v, start, scale):
        from experiments import gate1_13_kernels as k13
        from experiments import gate2m_diag as d
        from experiments.gate1_bvsa_selectors import prefix_budget
        import torch
        H, R = q.shape[:2]
        KV, L = k.shape[:2]
        canvas, t = self.cur[0], self.t
        m0 = start // 64
        # (1) RMS error samples (max-row key per head, BOS-0 kept, all skips)
        rs = d.rms_error_samples(q, k, v, scale, start, M3_SKIPS, key_mode="max")
        self.m3["rms"].append(dict(layer=layer, canvas=canvas, t=t, **{kk: vv.numpy() for kk, vv in rs.items()}))
        # (2) head / BOS profile
        pt, pb, pm = d.layer_tile_masses(q, k, scale, start, max_heads=self.max_heads)
        prof = d.head_profile(pt, pb, pm)
        self.m3["prof"].append(dict(layer=layer, canvas=canvas, t=t, **{kk: vv.numpy() for kk, vv in prof.items()}))
        # (3) row heterogeneity (t >= 1: committed and masked rows coexist)
        if t >= 1:
            het = d.row_heterogeneity(pt, self.rows_unmasked.to(pt.device), frac=0.05)
            self.m3["rows"].append(dict(layer=layer, canvas=canvas, t=t, n_unmasked=int(self.rows_unmasked.sum()),
                                        n_masked=int(self.rows_masked.sum()),
                                        **{kk: vv.numpy() for kk, vv in het.items()}))
        # (4) cross-head allocation starvation: exact log masses, frozen FP64 Primal reference at 95% skip,
        #     beta = 0 (``r1``) vs beta = 0.5 (``r1_geo_row``), bos_subtract on
        units_rows = self.units_rows
        if m0 >= 2:
            PU = -(-R // units_rows)
            qu = q.reshape(H * PU, units_rows, q.shape[-1]) if PU > 1 else q
            lm = d.log_mass_exact(qu, k, scale, L)                             # [U, tiles, rows]
            tiles = lm.shape[1]
            mand = range(m0, tiles)
            budget = prefix_budget(tiles, 1, 0.95)
            quota = min(m0, math.ceil(budget - 1e-9))
            cap = min(m0, max(3, math.ceil(2 * budget)))
            upk = qu.shape[0] // KV
            r0u = pt.sum(-1).view(H, PU, -1).amax(-1).reshape(-1) if PU > 1 else pt.sum(-1).amax(1)
            res = {}
            for form in ("r1", "r1_geo_row", "r1_pow_row_075"):
                keep = k13.principled_reference(lm, mand, cap, qu.shape[0] * quota, form=form,
                                                tiles=tiles, mandatory_tiles=mand, bos=True, q=qu, k=k, scale=scale,
                                                units_per_kv=upk)
                rate, n_sharp = d.starvation(keep, m0, r0u.to(keep.device), 0.05)
                res[form] = dict(rate=rate, n_sharp=n_sharp, units=int(qu.shape[0]))
            self.m3["starve"].append(dict(layer=layer, canvas=canvas, t=t, m0=m0, budget=budget, quota=quota, **{
                f"{f}_rate": v["rate"] for f, v in res.items()}, n_sharp=res["r1"]["n_sharp"], units=res["r1"]["units"]))

    def save(self, out_dir):
        import numpy as np
        d = c.private_dir(Path(out_dir) / "private")
        if self.mode == "m1":
            arrays = {name: np.stack(v) for name, v in self.m1.items()} if self.m1 else {}
            np.savez_compressed(d / f"m1_{self.key}.npz", **arrays,
                                meta=np.array(json.dumps(self.m1_meta)))
            return dict(states=len(self.m1_meta))
        with open(d / f"m3_{self.key}.json", "w") as f:
            json.dump(dict(prof=[{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in x.items()}
                                 for x in self.m3["prof"]],
                           rows=[{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in x.items()}
                                 for x in self.m3["rows"]],
                           starve=self.m3["starve"]), f)
        rms = self.m3["rms"]
        if rms:
            np.savez_compressed(d / f"m3rms_{self.key}.npz",
                                **{kk: np.concatenate([x[kk] for x in rms]) for kk in ("skip", "e", "R", "R0", "head")},
                                layer=np.concatenate([np.full(x["e"].shape, x["layer"]) for x in rms]),
                                t=np.concatenate([np.full(x["e"].shape, x["t"]) for x in rms]),
                                canvas=np.concatenate([np.full(x["e"].shape, x["canvas"]) for x in rms]))
        return dict(rms_states=len(rms), prof=len(self.m3["prof"]), rows=len(self.m3["rows"]),
                    starve=len(self.m3["starve"]))


def observe_item(h, row, mode):
    """Run the exact native_dense trajectory of one prefilled item with the M1 / M3 observer; returns
    (observer, generation result)."""
    import torch
    model = h.model
    layers = range(c.LAYERS[model]) if mode == "m1" else M3_LAYERS[model]
    obs = Observer(model, c.item_key(model, row["id"]), mode, layers)
    obs.max_heads, obs.units_rows = 32, 32
    if model == "sdar":
        from experiments import gate1_14_policy as p14
        last = {}

        def hook(p, layer, q, k, v, out):
            if layer == 0:
                masked = (p.cur_ids == c.MASK_ID["sdar"]).cpu()
                obs.begin_call(p.canvas, p.call, masked)
                last["open"] = True
            obs.layer(layer, q, k, v, p.start, SCALE)
            if layer == c.LAYERS["sdar"] - 1:
                obs.end_call()
        route = SdarProbe(p14.DenseSDPA(audit=True), hook)
        res = h.generate(row, route)
    else:
        rt = h.a.rt
        hh = h.h
        state = dict(canvas=0, block=None)

        class DenseObserver:
            """Native dense LLaDA attention (the adapter's own ``scaled_dot_product_attention(enable_gqa=True)``
            DENSE branch) behind the Gate 1.8 route contract, with the observer hook."""

            def __init__(self):
                self.packed = {}
                self.arm = types.SimpleNamespace(name="native_dense_observer")
                self.policy = types.SimpleNamespace(reset_request=lambda: None, new_canvas=lambda: None,
                                                    stats=types.SimpleNamespace(events={}))

            def route(self, q, k, v, layer, scale, instrument):
                out = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale,
                                                                       enable_gqa=True).transpose(1, 2)
                if layer == 0:
                    blk = (rt.block_start, rt.block_end)
                    if blk != state["block"]:
                        state["block"] = blk
                        state["canvas"] += 1
                    ids = hh.current_x[0, rt.block_start:rt.block_end]
                    obs.begin_call(state["canvas"], rt.call_in_block, (ids == c.MASK_ID["llada"]).cpu())
                obs.layer(layer, q[0], k[0], v[0], rt.block_start, scale)
                if layer == c.LAYERS["llada"] - 1:
                    obs.end_call()
                tiles = (k.shape[2] + 63) // 64
                keep = torch.ones((16, tiles), dtype=torch.bool, device=q.device)
                return out, "full", keep
        res = h.generate(row, DenseObserver())
    return obs, res


# ================================================================================================ M2A
def m2a_sdar(h, row, names, thr):
    """Teacher-forced dense trajectory (first ``M2A_STEPS`` denoising calls) with one extra forward per sparse arm per
    call. Returns per-(call, arm) step records."""
    import torch
    from experiments import gate1_14_policy as p14
    from experiments import gate2m_diag as d
    rt, eng = h.rt, h.engine
    prompt = h.ids
    p = prompt.shape[0]
    cap = row["budget"]
    blocks = (p + cap + rt.BLOCK - 1) // rt.BLOCK
    x = torch.full((blocks * rt.BLOCK,), rt.MASK_ID, dtype=torch.long, device=prompt.device)
    x[:p] = prompt
    first = p // rt.BLOCK
    counts = rt.transfer_counts()
    dense = p14.DenseSDPA(audit=False)
    dense.new_request()
    arms = {}
    for n in names:
        route, view, _ = route_for(h, n, audit=True)
        holder = {}

        def hook(pr, layer, q, k, v, out, view=view, holder=holder):
            if pr.collect:
                holder.setdefault("om", []).append(view.omitted(layer, q, k, SCALE))
        probe = SdarProbe(route, hook, prompt_len=p)
        probe.new_request()
        arms[n] = (probe, holder)
    recs, step_no = [], 0
    for b in range(first, blocks):
        s, e = b * rt.BLOCK, (b + 1) * rt.BLOCK
        cur = x[s:e].clone()
        dense.new_canvas(s, e)
        for probe, _ in arms.values():
            probe.new_canvas(s, e)
        n_calls = 0
        for step in range(rt.STEPS + 1):
            masked = cur == rt.MASK_ID
            if not bool(masked.any()):
                eng.forward(cur, s, "commit", logits=False)
                break
            n_calls += 1
            dense.begin_call(n_calls)
            logits = eng.forward(cur, s, "denoise", dense)
            acc_d, x0, conf_d, _ = d.native_accept(logits, masked, thr)
            for n, (probe, holder) in arms.items():
                holder["om"] = []
                probe.begin_call(n_calls)
                ls = eng.forward(cur, s, "denoise", probe)
                acc_s, xs, conf_s, probs_s = d.native_accept(ls, masked, thr)
                ps_argd = probs_s.gather(-1, x0[:, None])[:, 0]
                m = d.step_metrics(conf_d, x0, conf_d, conf_s, xs, ps_argd, masked, acc_d, acc_s)
                m.update(d.rmax_summary(holder["om"]))
                recs.append(dict(arm=n, step=step_no, canvas=b - first + 1, call=n_calls, **m))
                del ls, probs_s
            # native dense transition (identical to ``Engine.generate``)
            conf = torch.softmax(logits, -1).gather(-1, x0[:, None])[:, 0]
            conf = torch.where(masked, conf, torch.full_like(conf, -math.inf))
            high = conf > rt.THRESHOLD
            if int(high.sum()) >= counts[min(step, rt.STEPS - 1)]:
                transfer = high
            else:
                transfer = torch.zeros_like(high)
                transfer[torch.topk(conf, counts[min(step, rt.STEPS - 1)]).indices] = True
            cur[transfer] = x0[transfer]
            step_no += 1
            if step_no >= M2A_STEPS:
                return recs
        x[s:e] = cur
        if bool(torch.isin(x[p:], torch.tensor(rt.STOP_IDS, device=x.device)).any()):
            break
    return recs


def m2a_llada(h, row, names, thr):
    """Native dense LLaDA trajectory; at each of the first ``M2A_STEPS`` joint-decode forwards every sparse arm runs
    one extra full forward on the identical canvas input (no ``begin_forward``; dense counters untouched)."""
    import torch
    from experiments import gate2m_diag as d
    a, hh = h.a, h.h
    rt = a.rt
    arms = {}
    for n in names:
        route, view, _ = route_for(h, n, audit=True)
        arms[n] = dict(route=route, view=view, block=None, fresh=True)
    recs = []
    state = dict(step=0, block=None, canvas=0)
    base_forward = hh._llada_forward

    def forward(input_ids=None, attention_mask=None, position_ids=None, **kw):
        result = base_forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, **kw)
        if not hh.in_joint or state["step"] >= M2A_STEPS:
            return result
        if input_ids is None:
            input_ids = kw.get("inputs")
        start, end = rt.block_start, rt.block_end
        if (start, end) != state["block"]:
            state["block"] = (start, end)
            state["canvas"] += 1
        ids = input_ids[:, start:end]
        masked = ids[0] == c.MASK_ID["llada"]
        logits_d = result.logits.tensor[0]
        acc_d, x0, conf_d, _ = d.native_accept(logits_d, masked, thr)
        positions = torch.arange(start, end, device=ids.device)[None]
        saved = a.route
        for n, st in arms.items():
            route, view = st["route"], st["view"]
            if st["fresh"]:
                route.policy.reset_request()
                if hasattr(route, "packed"):
                    route.packed.clear()
                st["fresh"] = False
            if view.kind != "sota" and st["block"] != (start, end):
                route.policy.new_canvas()
                route.packed.clear()
            st["block"] = (start, end)
            om = []

            def dispatch(q, k, v, layer, scale, *, offset=0, block_size=0, route=route, view=view, om=om):
                if rt.phase != "denoise":
                    return saved(q, k, v, layer, scale, offset=offset, block_size=block_size)
                out, kind, keep = route.route(q, k, v, layer, scale, False)
                om.append(view.omitted(layer, q[0], k[0], scale, keep=keep if view.kind == "inhouse" else None))
                return out
            a.route = dispatch
            try:
                hh.query_offset = start
                hh.store_cache = False
                r = hh.model.model(input_ids=ids, position_ids=positions, attention_mask=None, use_cache=False,
                                   return_dict=True, output_router_logits=False)
                ls = hh.model.lm_head(r.last_hidden_state).float()[0]
            finally:
                a.route = saved
            acc_s, xs, conf_s, probs_s = d.native_accept(ls, masked, thr)
            ps_argd = probs_s.gather(-1, x0[:, None])[:, 0]
            m = d.step_metrics(conf_d, x0, conf_d, conf_s, xs, ps_argd, masked, acc_d, acc_s)
            m.update(d.rmax_summary(om))
            recs.append(dict(arm=n, step=state["step"], canvas=state["canvas"], call=rt.call_in_block, **m))
            del ls, probs_s
        state["step"] += 1
        return result
    hh._llada_forward = forward
    try:
        res = h.generate(row, None)
    finally:
        hh._llada_forward = base_forward
    return recs, res


# ================================================================================================ stages
def stage_m1_m3(h, rows, gold, stage, out, log, idx):
    meta = []
    for i in idx:
        row = rows[i]
        key = c.item_key(h.model, row["id"])
        if (out / "private" / (f"m1_{key}.npz" if stage == "m1" else f"m3_{key}.json")).exists():
            continue
        c.checkpoint()
        pre = h.prefill(row)
        t0 = time.perf_counter()
        obs, res = observe_item(h, row, stage)
        release_gpu()
        info = obs.save(out)
        rec = dict(item_key=key, idx=row["_idx"], task=row["task"], model=h.model, stage=stage, N=res["N"],
                   C=res["C"], T=len(res["tokens"]), output_sha256=c.sha_text(json.dumps(res["tokens"])),
                   score=judge(res["text"], gold[row["id"]]), prefill_seconds=pre,
                   observe_seconds=time.perf_counter() - t0, lease_hours=round(c.lease_hours(), 4), **info)
        c.append_public(out / "records.jsonl", rec)
        meta.append(rec)
        log(f"{stage} {h.model} #{row['_idx']} N {res['N']} C {res['C']} T {rec['T']} "
            f"obs {rec['observe_seconds']:.1f}s lease {c.lease_hours():.3f}h")
    return meta


def stage_m2(h, rows, gold, out, log, idx):
    import torch
    thr = c.THRESHOLD[h.model]
    done_a = {(r["item_key"]) for r in c.load_jsonl(out / "m2a_items.jsonl")}
    done_b = {(r["item_key"], r["arm"]) for r in c.load_jsonl(out / "m2b_records.jsonl")}
    for i in idx:
        row = rows[i]
        key = c.item_key(h.model, row["id"])
        todo_b = [n for n in (DENSE,) + M2_ALL if (key, n) not in done_b]
        if key in done_a and not todo_b:
            continue
        c.checkpoint()
        pre = h.prefill(row)
        t0 = time.perf_counter()
        if key not in done_a:
            if h.model == "sdar":
                recs = m2a_sdar(h, row, M2_ALL, thr)
                release_gpu()
                dense_sha = None
            else:
                recs, res = m2a_llada(h, row, M2_ALL, thr)
                release_gpu()
                dense_sha = c.sha_text(json.dumps(res["tokens"]))
            for r in recs:
                c.append_public(out / "m2a_steps.jsonl", dict(item_key=key, idx=row["_idx"], task=row["task"],
                                                              model=h.model, **r))
            c.append_public(out / "m2a_items.jsonl", dict(item_key=key, idx=row["_idx"], model=h.model,
                                                          steps=len({r["step"] for r in recs}), records=len(recs),
                                                          dense_trajectory_sha256=dense_sha,
                                                          seconds=time.perf_counter() - t0))
        for n in todo_b:
            c.checkpoint()
            rec, _ = run_closed(h, row, n, gold[row["id"]])
            release_gpu()
            rec.update(prefill_seconds=pre, lease_hours=round(c.lease_hours(), 4))
            c.append_public(out / "m2b_records.jsonl", rec)
        log(f"m2 {h.model} #{row['_idx']} {row['task']} {time.perf_counter() - t0:.1f}s lease {c.lease_hours():.3f}h")


def stage_m4(h, rows, gold, out, log, arms, idx):
    import torch
    done = {(r["item_key"], r["arm"]) for r in c.load_jsonl(out / "records.jsonl")}
    for row in [rows[i] for i in idx]:
        key = c.item_key(h.model, row["id"])
        todo = [a for a in arms if (key, a) not in done]
        if not todo:
            continue
        c.checkpoint()
        torch.cuda.reset_peak_memory_stats()
        pre = h.prefill(row)
        t0 = time.perf_counter()
        line = {}
        for a in todo:
            rec, _ = run_closed(h, row, a, gold[row["id"]], rmax_layers=M3_LAYERS[h.model])
            release_gpu()
            rec.update(prefill_seconds=pre, lease_hours=round(c.lease_hours(), 4),
                       peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                       allocated_gb_after=torch.cuda.memory_allocated() / 2 ** 30)
            c.append_public(out / "records.jsonl", rec)
            line[a] = (round(rec["score"], 1), rec["N"], round(rec["effkv_per_call"] or 0, 3))
        log(f"m4 {h.model} #{row['_idx']} {row['task']} {time.perf_counter() - t0:.1f}s lease {c.lease_hours():.3f}h "
            + json.dumps(line))


# ================================================================================================ main
def cmd_run(args):
    os.umask(0o077)
    model = args.model
    c.sealed_guard(model, *args.stages)
    proto = c.read(c.PROTOCOL)
    assert proto.get("status") == "frozen", "Gate 2M runs require the frozen protocol"
    stages = [s for s in STAGES if s in args.stages]
    c.checkpoint()
    c.lease_env()
    import torch
    torch.set_grad_enabled(False)
    ns, r21, g2r = bind()
    r21.STATE["model"] = model
    rows, gold, render_sha = dev26(model)
    global M2A_STEPS
    if args.smoke:
        sm = c.m1_indices(rows)[:max(1, args.limit)]
        index = dict(m1=sm, m2=sm, m3=sm, m4=sm)
        M2A_STEPS = args.m2a_steps or 2
    else:
        index = dict(m1=c.m1_indices(rows), m2=c.m2_indices(rows), m3=c.m1_indices(rows), m4=list(range(len(rows))))
        if args.limit:
            index = {k: v[:args.limit] for k, v in index.items()}
    from scripts.llada_value_compile_gate import Gate
    logf = c.private_dir(c.PRIVATE / "logs") / f"{model}_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    t_build = time.perf_counter()
    h = make_harness(model, rows)
    log(f"harness {model} built in {time.perf_counter() - t_build:.1f}s lease {c.lease_hours():.3f}h")
    binding = dict(gate="2M", model=model, stages=stages, smoke=bool(args.smoke), utc=c.utc(),
                   lease_hours=round(c.lease_hours(), 4), **c.git_identity(), gate3=h.gate3,
                   rmsnorm_pin=h.pin_receipt() if model == "sdar" else None, render_sha256=render_sha,
                   cohort="ruler32k_dev26 (exposed; Gate 1.14 SDAR / Gate 1.8 LLaDA render)",
                   read_only=c.read_only_clean()["unchanged"], harness_build_seconds=time.perf_counter() - t_build)
    rdir = c.RECEIPTS / ("smoke" if args.smoke else "runs")
    c.write_public(rdir / f"binding_{model}_{int(time.time())}.json", c.scrub_paths(binding))
    status = "complete"
    try:
        with Gate() as gate:
            for st in stages:
                out = stage_dir(st, model, args.smoke)
                out.mkdir(parents=True, exist_ok=True)
                c.private_dir(out / "private")
                t0 = time.perf_counter()
                if st in ("m1", "m3"):
                    stage_m1_m3(h, rows, gold, st, out, log, index[st])
                elif st == "m2":
                    stage_m2(h, rows, gold, out, log, index[st])
                else:
                    from experiments import gate2m_ablation as ab
                    arms = args.arms or (ab.M4_ARMS + (ab.PARITY_ARM,))
                    stage_m4(h, rows, gold, out, log, arms, index[st])
                fin = dict(gate="2M", stage=st, model=model, utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
                           stage_seconds=time.perf_counter() - t0, **c.git_identity(),
                           rmsnorm_pin=h.pin_receipt() if model == "sdar" else None)
                c.write_public(out / "stage_complete.json", fin)
                log(f"stage {st} {model} complete in {fin['stage_seconds']:.0f}s lease {c.lease_hours():.3f}h")
            binding["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
        log("soft cutoff reached")
    binding.update(status=status, finished_utc=c.utc(), lease_hours_end=round(c.lease_hours(), 4),
                   rmsnorm_pin_end=h.pin_receipt() if model == "sdar" else None)
    c.write_public(rdir / f"binding_{model}_{int(time.time())}_end.json", c.scrub_paths(binding))
    log(f"run {model} {status}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", choices=("sdar", "llada"), required=True)
    r.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    r.add_argument("--arms", nargs="*", default=None)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--m2a-steps", type=int, default=0)
    args = p.parse_args(argv)
    if args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
