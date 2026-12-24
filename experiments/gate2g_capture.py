"""Gate 2G (D-087) Stage 1 capture: one matched-timing observation per exposed dev item on SDAR, LLaDA and DG.

Matched observation time (advisor finding 2): every model is observed at its **first refresh = Canvas 1, Call 1**,
on the frozen ``fix@95`` path (frozen FP8 ``fast_lse`` discovery -> frozen ``select_principled_fast``), the state every
@95 request actually visits. Nothing here changes a trajectory: SDAR runs one Call-1 forward on the shared prefill
(Gate 2F ``c1t1`` construction), LLaDA aborts its native sampler after Call 1 (Gate 2F ``c1@`` construction), DG runs
one canvas (``max_tokens = min(budget, 256)``) and is observed at the first refresh of each GLOBAL layer.

Per (item, layer), from the layer's own discovery log-mass (deployable, every row) and from the real Q / K / V
(exact, SDAR / LLaDA every row, DG every 8th canvas row):

* D2: union demand ``D_u`` per unit, its within-row-permuted null (16 seeds), row-max envelope support and the
  row-averaged perplexity / k80 (reference);
* D3: for a fixed skip ladder (``gate2g_math.LADDER`` + all-kept) the frozen selector's keep map at each budget, the
  predicted L2 error (FP8 masses), the exact attention-output error per head-row, the exact dropped mass, the
  exact-mass prediction, the above-uniform excess left out and the error after the layer's output projection
  ``W_o``; worst-row / mean predicted error for the alignment audit;
* Excess-Signal Top-p counts per unit;
* ``lam_at`` audit: priorities ``S``; original, corrected and realized capped minimax at the Gate 2E / 2F probe
  budget ladder; SDAR / LLaDA also the prefill probe (the input of the H-MMX solve).

Private (0700): ``private/capture/<run>/<model>_<cohort>/item_NNN.pt``. Public: ``<out>/<model>_<cohort>/records.jsonl``
(item key, index, lengths, a few aggregates; no prompt / gold / ids / text).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import types

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import torch  # noqa: E402
from experiments import gate1_10_kernels as k10  # noqa: E402,F401
from experiments import gate1_10_policy as p10  # noqa: E402,F401
from experiments import gate1_12_kernels as k12  # noqa: E402,F401
from experiments import gate1_13_kernels as k13  # noqa: E402,F401
from experiments import gate1_13_policy as p13  # noqa: E402,F401
from experiments import gate3_kernels as k3  # noqa: E402,F401
from experiments import gate2g_common as c  # noqa: E402
from experiments import gate2g_math as gm  # noqa: E402
from experiments import gate2f_control as fc  # noqa: E402,F401  (pre-import: the LLaDA harness swaps packages)
from experiments import gate2f_policy as fp  # noqa: E402,F401
from experiments import gate2f_fused as fz  # noqa: E402,F401
from experiments import gate2e_policy as gp  # noqa: E402,F401
from experiments import gate2d_runner as r2d_  # noqa: E402,F401

STATE = {}
NL = {"sdar": 36, "llada": 20}
DG_ROW_STRIDE = 8


class StopCapture(Exception):
    pass


# ================================================================================================ helpers
def find_wo(root, pattern, layers, depth=6, limit=50000):
    """Breadth-first search from ``root`` for an ``nn.Module`` holding ``pattern.format(l)`` parameters (the per-layer
    attention output projection). Returns ``{layer: weight}`` or ``{}``."""
    import torch.nn as nn
    seen, frontier = set(), [root]
    for _ in range(depth):
        nxt = []
        for obj in frontier:
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            if isinstance(obj, nn.Module):
                names = dict(obj.named_parameters())
                hit = {}
                for l in layers:
                    keys = [k for k in names if k.endswith(pattern.format(l))]
                    if keys:
                        hit[l] = names[keys[0]]
                if len(hit) == len(layers):
                    return hit
                continue
            if isinstance(obj, dict):
                vals = list(obj.values())
            elif isinstance(obj, (list, tuple)):
                vals = list(obj)
            else:
                try:
                    vals = list(vars(obj).values())
                except TypeError:
                    vals = []
            for v in vals:
                if isinstance(v, (str, bytes, int, float, bool, type(None), torch.Tensor, types.ModuleType,
                                  types.FunctionType, types.BuiltinFunctionType, type)):
                    continue
                nxt.append(v)
        frontier = nxt[:limit]
    return {}


def find_wo_gc(pattern, layers):
    """Fallback for the in-process vLLM engine: scan live ``nn.Module`` objects for one holding every
    ``pattern.format(l)`` parameter (floating dtype only; a quantized weight would need its scales)."""
    import gc as _gc
    import torch.nn as nn
    best = None
    for obj in _gc.get_objects():
        try:
            if not isinstance(obj, nn.Module):
                continue
        except ReferenceError:
            continue
        names = None
        hit = {}
        for l in layers:
            suffix = pattern.format(l)
            if names is None:
                names = dict(obj.named_parameters())
            keys = [k for k in names if k.endswith(suffix)]
            if not keys:
                break
            hit[l] = names[keys[0]]
        if len(hit) == len(layers) and all(w.dtype in (torch.bfloat16, torch.float16, torch.float32)
                                           for w in hit.values()):
            if best is None or len(names) > best[0]:
                best = (len(names), hit)
    return best[1] if best else {}


def ladder(tiles, m0):
    """(skip tag, per-unit budget) of the fixed skip ladder + all-kept. Deduplicated by budget: the first (sparsest) tag
    of a repeated budget is kept, so the analysis looks budgets up by value (``gate2g_analysis.ladder_idx``)."""
    out, seen = [], set()
    for s in gm.LADDER:
        b = fz.sp.prefix_budget(tiles, tiles - m0, s)
        if b not in seen and b < m0:
            seen.add(b)
            out.append((s, b))
    out.append((0.0, m0))
    return out


def select(arm, lm, mand_cols, mandatory, b, m0, tiles, units, rows, *, q=None, k=None, scale=None, dg=False):
    quota, cap, floor = p13.plan(arm, b, m0)
    if quota >= m0:
        return torch.ones((units, tiles), dtype=torch.bool, device=lm.device)
    work = k10.FloorWorkspace(units, lm.shape[1], rows, cap, tiles, lm.device)
    if dg:
        return k3.select_principled_fast(lm.clone(), mand_cols, cap, units * quota, form=arm.rank, tiles=tiles,
                                         mandatory_tiles=mandatory, workspace=work, floor=floor).clone()
    return k3.select_principled_fast(lm.clone(), mandatory, cap, units * quota, workspace=work, form=arm.rank,
                                     tiles=tiles, mandatory_tiles=mandatory, bos=arm.bos, q=q, k=k, scale=scale,
                                     units_per_kv=units // k.shape[0], floor=floor).clone()


def h32(x):
    return x.detach().float().cpu()


def est_block(p, pbos, live, keeps_w, m0, tiles, units, row_mean):
    """Deployable (FP8-mass) quantities of one layer: predicted error per budget (worst row over heads / mean), D2,
    Excess-Signal Top-p counts and the cap-term curves."""
    nb = len(keeps_w)
    pred_worst, pred_mean, r_mean, r_max, preds, rs = [], [], [], [], [], []
    livef = live.float()
    for kw in keeps_w:
        pr, R = gm.l2_pred(p, pbos, kw)
        pr = pr * livef
        preds.append(pr)
        rs.append(R * livef)
        per_row = row_mean(pr)                                                  # per canvas row: mean over heads
        pred_worst.append(float(per_row.max()))
        pred_mean.append(float(pr.sum() / livef.sum().clamp_min(1)))
        r_mean.append(float((R * livef).sum() / livef.sum().clamp_min(1)))
        r_max.append(float((R * livef).max()))
    popt = p[:, :m0]
    D = gm.union_demand(popt, live)
    Dp = gm.permuted_demand(popt, live)
    env = gm.envelope_support(popt, live)
    cnt, tot = gm.excess_counts(popt, live)
    nlive = livef.sum(1).clamp_min(1)
    xs = {f"xs_kmax@{pp}": h32(v.amax(1)) for pp, v in cnt.items()}
    xs.update({f"xs_kmean@{pp}": h32((v.float() * livef).sum(1) / nlive) for pp, v in cnt.items()})
    s = gm.priorities(p, pbos, live, m0)
    pb = fz.probe_budgets(tiles, m0)
    lam = dict(probe_b=pb, lam_orig=gm.lam_original(s, pb, m0), lam_corr=gm.lam_corrected(s, pb, m0),
               lam_uncap=gm.lam_uncapped(s, pb, m0), lam_real=[gm.realized(s, b, m0) for b in pb])
    out = dict(pred_worst=pred_worst, pred_mean=pred_mean, Rest_mean=r_mean, Rest_max=r_max,
               D_est=h32(D), Dperm_est=h32(Dp), xs_total=h32((tot * livef).sum(1) / nlive),
               **{k: h32(v) for k, v in env.items()}, **xs, **lam)
    return out, preds, rs


def exact_block(q, k, v, scale, keeps, m0, wo, preds, rs, *, chunk, unit_of=None, sub_rows=None):
    """Exact Q / K / V quantities of one layer (per budget x head: row means / maxima) and the projected error."""
    ex = gm.exact_errors(q, k, v, scale, keeps, m0, bos=True, chunk=chunk, unit_of=unit_of)
    H, R = ex["onorm"].shape
    on = ex["onorm"].clamp_min(1e-30)
    rel = ex["err"] / on[None]
    out = dict(err_rel_mean=h32(rel.mean(-1)), err_rel_max=h32(rel.amax(-1)), err_abs_mean=h32(ex["err"].mean(-1)),
               onorm_mean=h32(ex["onorm"].mean(-1)), R_mean=h32(ex["R"].mean(-1)), R_max=h32(ex["R"].amax(-1)),
               predx_mean=h32(ex["pred"].mean(-1)), xdrop_mean=h32(ex["xdrop"].mean(-1)))
    # deployable estimates at the same (head, row) points
    pe, re_ = [], []
    for pr, R_ in zip(preds, rs):
        if unit_of is None:
            pe.append(pr[:H].mean(-1))
            re_.append(R_[:H].mean(-1))
        else:
            idx = [[unit_of(h, r) for r in range(R)] for h in range(H)]
            ui = torch.tensor(idx, device=pr.device)
            ri = torch.tensor([[sub_rows[r] % pr.shape[1] for r in range(R)] for _ in range(H)], device=pr.device)
            pe.append(pr[ui, ri].mean(-1))
            re_.append(R_[ui, ri].mean(-1))
    out["prede_mean"] = h32(torch.stack(pe))
    out["Rest_head_mean"] = h32(torch.stack(re_))
    # exact D2 / envelope from exact tile masses (all rows of the unit; SDAR / LLaDA only: unit = head)
    if unit_of is None:
        Pt = ex["Pt"]                                                           # [H, R, T]
        popt = Pt[..., :m0].transpose(1, 2).contiguous()                       # [H, m0, R]
        live = torch.ones((H, R), dtype=torch.bool, device=Pt.device)
        out["D_exact"] = h32(gm.union_demand(popt, live))
        out["Dperm_exact"] = h32(gm.permuted_demand(popt, live))
    if wo is not None and wo.dim() == 2 and wo.shape[1] == ex["errvec"].shape[2] * ex["errvec"].shape[3]:
        nb = ex["errvec"].shape[0]
        W = wo.float()
        e = ex["errvec"].reshape(nb, R, -1) @ W.t()                             # [nb, R, hidden]
        o = ex["ovec"].reshape(R, -1) @ W.t()
        on_p = (o * o).sum(-1).clamp_min(1e-30)                                  # [R]
        ep = (e * e).sum(-1)                                                     # [nb, R]
        out["proj_rel_mean"] = h32((ep / on_p[None]).mean(-1))
        out["proj_rel_max"] = h32((ep / on_p[None]).amax(-1))
        out["head_rel_sum_mean"] = h32((ex["err"].sum(1) / ex["onorm"].sum(0).clamp_min(1e-30)[None]).mean(-1))
        del e, o
    del ex
    return out


# ================================================================================================ SDAR / LLaDA
def bind_harness():
    c.rebind_gate2e()
    from experiments import gate2e_runner as r2e
    nsa, r21, r22 = r2e.bind()
    STATE.update(r2e=r2e, r21=r21, r22=r22)
    return r2e, r21, r22


def cap_policy(base):
    class Cap(base):
        def principled_discovery(self, layer, q, k, length, m0, scale):
            lm = super().principled_discovery(layer, q, k, length, m0, scale)
            if getattr(self, "g2g_lm", None) is not None:
                self.g2g_lm[layer] = lm.clone()
            return lm
    Cap.__name__ = Cap.__qualname__ = f"G2GCap_{base.__name__}"
    return Cap


def route95(h, model):
    r22, r21 = STATE["r22"], STATE["r21"]
    layers = tuple(range(NL[model]))
    ctrl = fc.build("fix@95", model, layers)
    pol = cap_policy(fp.make_policy(h.Policy3, ctrl, layers))
    route = r22.make_route(h, r21, r22.Arm("geo:2:disc=fast@95", model), audit=True, policy_cls=pol)
    assert type(route.policy).__name__ == pol.__name__
    route.policy.capture = {}
    route.policy.g2g_lm = {}
    return route


def measure_layer(model, layer, q, k, v, scale, policy, wo):
    cap = policy.capture.get(layer)
    lm = policy.g2g_lm.get(layer)
    if cap is None or lm is None:
        return dict(layer=layer, skipped=True)
    m0, tiles = int(cap["m0"]), int(cap["tiles"])
    units, rows = q.shape[0], q.shape[1]
    rec = dict(layer=layer, m0=m0, tiles=tiles, units=units, rows=rows)
    if m0 <= 0:
        return rec
    arm = policy.arm
    mandatory = range(m0, tiles)
    bos = k12.bos_logit_reference(q, k, scale, units // k.shape[0]) if arm.bos else None
    p, pbos, live = gm.tile_probs(lm, mandatory, bos)
    lad = ladder(tiles, m0)
    keeps = [select(arm, lm, mandatory, mandatory, b, m0, tiles, units, 32, q=q, k=k, scale=scale) for _, b in lad]
    b95 = fz.sp.prefix_budget(tiles, tiles - m0, 0.95)
    k95 = select(arm, lm, mandatory, mandatory, b95, m0, tiles, units, 32, q=q, k=k, scale=scale)
    rec["parity95"] = bool(torch.equal(k95, cap["keep"]))
    rec["ladder_skip"] = [s for s, _ in lad]
    rec["ladder_b"] = [b for _, b in lad]
    rec["kept_opt"] = [float(kp[:, :m0].float().sum(1).mean()) for kp in keeps]
    est, preds, rs = est_block(p, pbos, live, keeps, m0, tiles, units, lambda x: x.mean(0))
    rec.update(est)
    rec.update(exact_block(q, k, v, scale, keeps, m0, wo, preds, rs, chunk=8 if model == "sdar" else 4))
    return rec


class SdarWrap:
    def __init__(self, inner, wo):
        self.inner, self.wo, self.layers = inner, wo, {}

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, layer, q, k, v):
        out = self.inner(layer, q, k, v)
        from experiments.gate1_14_sdar_runtime import SCALE
        self.layers[layer] = measure_layer("sdar", layer, q, k, v, SCALE, self.inner.policy,
                                           self.wo.get(layer) if self.wo else None)
        return out


def wrap_llada(route, wo, sink):
    orig = route.route

    def wrapped(q, k, v, layer, scale, instrument):
        out, kind, keep = orig(q, k, v, layer, scale, instrument)
        sink[layer] = measure_layer("llada", layer, q[0], k[0], v[0], scale, route.policy,
                                    wo.get(layer) if wo else None)
        return out, kind, keep
    route.route = wrapped
    return route


class StopObs:
    def step(self, ids, start, logits):
        raise StopCapture()


def probe_curves(probe):
    """Original / corrected capped minimax curves of the prefill probe (the H-MMX solve input)."""
    out = {}
    if not probe._lm:
        return out
    tiles, m0, units = probe.geom
    budgets = fz.probe_budgets(tiles, m0, fz.PROBE_LEVELS)
    for l in sorted(probe._lm):
        p, pbos, live = gm.tile_probs(probe._lm[l], range(m0, tiles), probe._bos.get(l))
        s = gm.priorities(p, pbos, live, m0)
        out[l] = dict(m0=m0, tiles=tiles, units=units, curve_b=budgets, lam_orig=gm.lam_original(s, budgets, m0),
                      lam_corr=gm.lam_corrected(s, budgets, m0), lam_real=[gm.realized(s, b, m0) for b in budgets])
    return out


def he_rows(model):
    from experiments import gate2s3_cohorts as he
    c.sealed_guard("humaneval_dev_slice")
    if model == "dg":
        rows = he.load_dg()[:c.HE_ITEMS]
        out = []
        for i, r in enumerate(rows):
            row = dict(r)
            row.update(_idx=i, cohort="humaneval", _qid=r["id"], max_tokens=int(r["budget"]),
                       item_key=c.item_key("dg", f"humaneval:{r['id']}"))
            out.append(row)
        return out
    rows = he.gate2s1_rows(model)[:c.HE_ITEMS]
    out = []
    for i, r in enumerate(rows):
        row = dict(r)
        row.update(_idx=i, cohort="humaneval", prompt=f"gate2g-he:{r['id']}", answer_prefix="",
                   item_key=c.item_key(model, f"humaneval:{r['id']}"))
        row.pop("problem", None)
        out.append(row)
    return out


def summarize(model, cname, row, layers, probe, extra=None):
    """Public per-item record: lengths and a few means (no prompt / ids / text / gold)."""
    ok = [r for r in layers.values() if not r.get("skipped") and r.get("m0", 0) > 0]
    pub = dict(gate="2G", model=model, cohort=cname, idx=row["_idx"], item_key=row["item_key"],
               prompt_tokens=len(row["ids"]) if row.get("ids") is not None else row.get("prompt_tokens"),
               layers=len(layers),
               layers_measured=len(ok))
    if ok:
        pub.update(m0=ok[0]["m0"], tiles=ok[0]["tiles"],
                   D_est_mean=sum(float(r["D_est"].mean()) for r in ok) / len(ok),
                   Dperm_est_mean=sum(float(r["Dperm_est"].mean()) for r in ok) / len(ok),
                   env_ess_mean=sum(float(r["env_ess"].mean()) for r in ok) / len(ok),
                   row_ess_mean=sum(float(r["row_ess"].mean()) for r in ok) / len(ok),
                   parity95=all(r.get("parity95", True) for r in ok),
                   projected=all("proj_rel_mean" in r for r in ok),
                   lamcap_active_frac=sum(sum(1 for a, b in zip(r["lam_orig"], r["lam_corr"]) if b > a + 1e-6)
                                          for r in ok) / max(1, sum(len(r["lam_orig"]) for r in ok)),
                   corr_equals_realized=all(abs(a - b) <= 1e-5 for r in ok for a, b in zip(r["lam_corr"],
                                                                                         r["lam_real"])))
    if probe:
        pub["probe_layers"] = len(probe)
    if extra:
        pub.update(extra)
    return pub


def run_sdar_llada(args, out, log):
    model = args.model
    r2e, r21, r22 = bind_harness()
    r21.STATE["model"] = model
    from scripts.llada_value_compile_gate import Gate
    cohorts = {}
    for name in args.cohorts:
        c.sealed_guard(name)
        if name == "humaneval":
            cohorts[name] = he_rows(model)
        else:
            cohorts[name] = r2e.load_cohort(name, model, 16 if model == "sdar" else 8)[0]
    all_rows = [r for rows in cohorts.values() for r in rows]
    t0 = time.perf_counter()
    h = r22.make_harness(r21, model, all_rows, c.STUDY)
    if model == "llada":
        STATE["r2d"] = r2d_
        r2d_.install_step_hook(h)
    log(f"harness {model} built in {time.perf_counter() - t0:.1f}s")
    if model == "sdar":
        wo = {l: h.engine.layers[l].self_attn.o_proj.weight for l in range(NL[model])}
    else:
        wo = find_wo(h, "layers.{}.attention.dense.weight", range(NL[model])) or \
            find_wo(h, "layers.{}.attention.o_proj.weight", range(NL[model]))
    log(f"output projection found for {len(wo)} layers")
    scale = h.rt.SCALE if model == "sdar" else 128 ** -0.5
    probe = fz.FusedProbe(scale, bos=True, robust=False)
    binding = dict(gate="2G", stage="capture", model=model, out=c.rel(out), utc=c.utc(), **c.git_identity(),
                   gate3=getattr(h, "gate3", None), cohorts={k: len(v) for k, v in cohorts.items()},
                   wo_layers=len(wo), read_only=c.read_only_clean(), observation="canvas 1 call 1, fix@95 path")
    if model == "sdar":
        binding["rmsnorm_pin"] = h.pin_receipt()
    c.write_public(c.RECEIPTS / f"binding_capture_{model}_{int(time.time())}.json", c.scrub_paths(binding))
    status = "complete"
    with Gate() as gate:
        try:
            for cname, rows in cohorts.items():
                sub = f"{model}_{cname}"
                rows = rows[:args.limit] if args.limit else rows
                shard_root = c.private_dir(c.PRIVATE / "capture" / c.run_key(out) / sub)
                for row in rows:
                    idx = row["_idx"]
                    row["_cname"] = cname
                    f = shard_root / f"item_{idx:03d}.pt"
                    if f.exists():
                        continue
                    if not args.no_lease:
                        c.checkpoint(args.stop_hours)
                    t_item = time.perf_counter()
                    p0 = (len(row["ids"]) // 32) * 32
                    probe.reset(p0)
                    undo = gp.install_sdar_probe(h.engine, probe) if model == "sdar" else \
                        gp.install_llada_probe(h.a.base, probe)
                    try:
                        prefill_s = h.prefill(row)
                    finally:
                        undo()
                    pc = probe_curves(probe)
                    probe.drop()
                    route = route95(h, model)
                    if model == "sdar":
                        from experiments.gate1_14_sdar_runtime import BLOCK, MASK_ID
                        p = len(row["ids"])
                        s = (p // BLOCK) * BLOCK
                        cur = torch.full((BLOCK,), MASK_ID, dtype=torch.long, device="cuda")
                        ids = torch.tensor(row["ids"], device="cuda")
                        cur[:p - s] = ids[s:p]
                        w = SdarWrap(route, wo)
                        w.new_request()
                        w.new_canvas(s, s + BLOCK)
                        w.begin_call(1)
                        h.engine.forward(cur, s, "denoise", w)
                        layers = w.layers
                    else:
                        layers = {}
                        wrap_llada(route, wo, layers)
                        r2d_.STATE["obs"] = StopObs()
                        try:
                            h.generate(row, route)
                        except StopCapture:
                            pass
                        finally:
                            r2d_.STATE["obs"] = None
                    torch.save(dict(model=model, cohort=cname, idx=idx, item_key=row["item_key"], layers=layers,
                                    probe=pc, prompt_tokens=len(row["ids"])), f)
                    os.chmod(f, 0o600)
                    pub = summarize(model, cname, row, layers, pc, dict(prefill_seconds=round(prefill_s, 3),
                                                                        seconds=round(time.perf_counter() - t_item, 3)))
                    c.append_public(out / sub / "records.jsonl", pub)
                    log(f"{sub} #{idx} P={len(row['ids'])} layers={pub['layers_measured']} "
                        f"D={pub.get('D_est_mean', 0):.3f} Dperm={pub.get('Dperm_est_mean', 0):.3f} "
                        f"par95={pub.get('parity95')} proj={pub.get('projected')} t={pub['seconds']:.1f}s")
                    del route, layers
                    gc.collect()
                    torch.cuda.empty_cache()
        except TimeoutError:
            status = "cutoff"
        binding["gate_cumulative"] = gate.snapshot()
    return status, binding


# ================================================================================================ DG
def cap_policy_dg(base):
    class CapDG(base):
        def principled_discovery(self, layer, q, length, mandatory, discover):
            lm, cols = super().principled_discovery(layer, q, length, mandatory, discover)
            self._g2g_last = (lm.clone(), cols)
            return lm, cols

        def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                    pool_discover=None, group_discover=None, instrument=True):
            keep = super().refresh(layer, q, length, mandatory, budget, kind=kind, call=call, eps=eps,
                                   discover=discover, pool_discover=pool_discover, group_discover=group_discover,
                                   instrument=instrument)
            sink = STATE.get("dg_sink")
            if sink is not None and layer not in sink and call == 1:
                sink[layer] = measure_dg(self, layer, q, length, mandatory, discover, keep)
            return keep
    CapDG.__name__ = CapDG.__qualname__ = f"G2GCapDG_{base.__name__}"
    return CapDG


def measure_dg(pol, layer, q, length, mandatory, discover, keep_pol):
    heads, n = q.shape[0], q.shape[1]
    qb = (n + 127) // 128
    units = heads * qb
    tiles = k10.tile_count(length)
    m0 = mandatory.start
    rec = dict(layer=layer, m0=m0, tiles=tiles, units=units, rows=n, canvas=pol.g2d_ctrl.canvas)
    if m0 <= 0 or getattr(pol, "_g2g_last", None) is None:
        return rec
    lm, cols = pol._g2g_last
    arm = pol.arm
    p, pbos, live = gm.tile_probs(lm, cols, None)                               # phantom BOS column is mandatory
    lad = ladder(tiles, m0)
    keeps = [select(arm, lm, cols, mandatory, b, m0, tiles, units, 128, dg=True) for _, b in lad]
    b95 = fz.sp.prefix_budget(tiles, tiles - m0, 0.95)
    rec["parity95"] = bool(torch.equal(select(arm, lm, cols, mandatory, b95, m0, tiles, units, 128, dg=True),
                                       keep_pol))
    rec["ladder_skip"] = [s for s, _ in lad]
    rec["ladder_b"] = [b for _, b in lad]
    rec["kept_opt"] = [float(kp[:, :m0].float().sum(1).mean()) for kp in keeps]
    W = lm.shape[1]
    ext = [torch.cat([kp, torch.ones((units, W - tiles), dtype=torch.bool, device=kp.device)], 1) for kp in keeps]
    # exact Q / K / V on every DG_ROW_STRIDE-th canvas row
    cache, table = pol.paged(discover)
    ps = cache.shape[2]
    pages = table[:(length + ps - 1) // ps].long()
    kv = cache[pages]                                                           # [P, KV, ps, 1024]
    K = kv[..., :512].transpose(0, 1).flatten(1, 2)[:, :length]
    V = kv[..., 512:].transpose(0, 1).flatten(1, 2)[:, :length]
    sub = list(range(0, n, DG_ROW_STRIDE))
    qs = q[:, sub].contiguous()
    # unit ordering check: exact tile masses vs FP8 masses under (head-major) and (block-major) unit ids
    order = STATE.get("dg_order")
    if order is None or STATE.get("dg_order_checks", 0) < 10:
        g = heads // K.shape[0]
        rsel = [r for r in range(len(sub)) if sub[r] // 128 == 0][:4] + [r for r in range(len(sub))
                                                                         if sub[r] // 128 == 1][:4]
        pe = {}
        for h in (0, 1, g, g + 1):
            s_ = qs[h, rsel].float() @ K[h // g].float().t()
            pr_ = torch.softmax(s_, -1)
            pr_[..., 0] = 0
            pe[h] = torch.nn.functional.pad(pr_, (0, tiles * 64 - length)).view(len(rsel), tiles, 64).sum(-1)
            del s_, pr_
        best = None
        for name, uo in (("head_major", lambda h, r: h * qb + sub[r] // 128),
                         ("block_major", lambda h, r: (sub[r] // 128) * heads + h)):
            a, b = [], []
            for h in pe:
                for j, r in enumerate(rsel):
                    a.append(pe[h][j, :m0])
                    b.append(p[uo(h, r), :m0, sub[r] % 128])
            cc = torch.corrcoef(torch.stack([torch.cat(a), torch.cat(b)]))[0, 1].item()
            if best is None or cc > best[1]:
                best = (name, cc)
        STATE["dg_order"] = order = best[0]
        STATE["dg_order_checks"] = STATE.get("dg_order_checks", 0) + 1
        STATE.setdefault("dg_order_corr", []).append(round(best[1], 4))
        del pe
    uo = (lambda h, r: h * qb + sub[r] // 128) if order == "head_major" else \
        (lambda h, r: (sub[r] // 128) * heads + h)
    rec["unit_order"] = order
    row_mean = (lambda x: x.view(heads, qb, 128).mean(0).flatten()) if order == "head_major" else \
        (lambda x: x.view(qb, heads, 128).mean(1).flatten())
    est, preds, rs = est_block(p, pbos, live, ext, m0, tiles, units, row_mean)
    rec.update(est)
    wo = STATE.get("dg_wo", {}).get(layer)
    rec.update(exact_block(qs, K, V, 1.0, keeps, m0, wo, preds, rs, chunk=1, unit_of=uo, sub_rows=sub))
    return rec


def run_dg(args, out, log):
    c.rebind_gate2e()
    from experiments import gate2e_dg as e2dg
    from experiments import gate2d_dg as d2
    from experiments import gate3_dg_e2e as e3
    from experiments.gate1_bvsa_selectors import prefix_budget
    ns, r = e2dg.bind()
    d2.STATE["observer"] = True
    binding = r.setup()
    from scripts.llada_value_compile_gate import Gate
    _, prep, _ = e3.gw45k_items()
    cohorts = {}
    for name in args.cohorts:
        c.sealed_guard(name)
        if name == "lbv1":
            cohorts[name] = e2dg.lbv1_rows()
        elif name == "lbv2":
            cohorts[name] = d2.lbv2_rows(24)
        elif name == "gw45k":
            cohorts[name] = d2.gw45k_rows()[0]
        elif name == "humaneval":
            cohorts[name] = he_rows("dg")
        else:
            raise SystemExit(f"unknown DG cohort {name}")
    t0 = time.time()
    rec0 = dict(gate="2G", stage="capture", model="dg", out=c.rel(out), utc=c.utc(), **c.git_identity(),
                cohorts={k: len(v) for k, v in cohorts.items()}, read_only=c.read_only_clean(),
                fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX") if k in binding}, mode="PIECEWISE",
                observation="first refresh of each GLOBAL layer (canvas 1, call 1), fix@95 path; one canvas")
    status = "complete"
    with torch.inference_mode(), Gate() as gate:
        worker, runner, gqa = d2.build_worker()
        log(f"DG built in {time.time() - t0:.0f}s")
        wo = find_wo(worker, "layers.{}.self_attn.o_proj.weight", c.DG_GLOBAL) or \
            find_wo_gc("layers.{}.self_attn.o_proj.weight", c.DG_GLOBAL)
        STATE["dg_wo"] = wo
        log(f"DG output projection found for {len(wo)} GLOBAL layers "
            f"{[(tuple(w.shape), str(w.dtype)) for w in list(wo.values())[:1]]}")
        rec0["wo_layers"] = len(wo)
        try:
            for cname, rows in cohorts.items():
                sub = f"dg_{cname}"
                rows = rows[:args.limit] if args.limit else rows
                shard_root = c.private_dir(c.PRIVATE / "capture" / c.run_key(out) / sub)
                for row in rows:
                    idx = row["_idx"]
                    f = shard_root / f"item_{idx:03d}.pt"
                    if f.exists():
                        continue
                    if not args.no_lease:
                        c.checkpoint(args.stop_hours)
                    if cname == "lbv1":
                        toks = list(row["ids"])
                    elif cname == "humaneval":
                        from experiments import gate2s3_cohorts as he
                        toks = he.tokens_of(row)
                    else:
                        toks = d2.tokens_of(row, prep)
                    t_item = time.perf_counter()
                    ctrl = fc.build("fix@95", "dg", c.DG_GLOBAL)
                    rt = worker.rt
                    rt.sota_route, rt.epsilon = None, None
                    pol = cap_policy_dg(fp.make_policy_dg(e3.fast_policy_class(), ctrl, c.DG_GLOBAL))
                    rt.policy = pol(p13.parse_arm113(d2.STATE["ns"].PRIMAL), kv_heads=2, fused=True)
                    rt.budget_rule = lambda tiles, mand: prefix_budget(tiles, mand, 0.95)
                    rt.mass_optional_budget = 128
                    worker.arm = "fix@95"
                    obs = d2.Observer(ctrl)
                    d2.STATE["obs"] = obs
                    STATE["dg_sink"] = sink = {}
                    try:
                        rr, _ = d2.request(worker, dict(row, max_tokens=min(int(row["max_tokens"]), 256)), toks,
                                           "geo")
                    finally:
                        d2.STATE["obs"] = None
                        STATE["dg_sink"] = None
                        worker.rt.policy = None
                    torch.save(dict(model="dg", cohort=cname, idx=idx, item_key=row["item_key"], layers=sink,
                                    probe={}, prompt_tokens=len(toks), N=rr["N"], C=rr["C"]), f)
                    os.chmod(f, 0o600)
                    row = dict(row, ids=None)
                    pub = summarize("dg", cname, row, sink, {}, dict(prompt_tokens=len(toks), N=rr["N"], C=rr["C"],
                                                                      seconds=round(time.perf_counter() - t_item, 3)))
                    c.append_public(out / sub / "records.jsonl", pub)
                    log(f"{sub} #{idx} P={len(toks)} layers={pub['layers_measured']} D={pub.get('D_est_mean', 0):.3f} "
                        f"Dperm={pub.get('Dperm_est_mean', 0):.3f} par95={pub.get('parity95')} "
                        f"order={STATE.get('dg_order')} proj={pub.get('projected')} t={pub['seconds']:.1f}s")
                    gc.collect()
                    torch.cuda.empty_cache()
        except TimeoutError:
            status = "cutoff"
        rec0["gate_cumulative"] = gate.snapshot()
    rec0["dg_unit_order"] = STATE.get("dg_order")
    rec0["dg_unit_order_corr"] = STATE.get("dg_order_corr")
    return status, rec0


# ================================================================================================ command
def cmd_run(args):
    os.umask(0o077)
    c.sealed_guard(args.out, *args.cohorts)
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY), out
    assert c.read(c.PROTOCOL).get("status") == "frozen", "Gate 2G runs require the frozen protocol"
    if not args.no_lease:
        c.checkpoint()
        c.lease_env()
    torch.set_grad_enabled(False)
    logf = c.private_dir(c.PRIVATE / "logs") / f"capture_{args.model}_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    if args.model == "dg":
        status, rec = run_dg(args, out, log)
    else:
        status, rec = run_sdar_llada(args, out, log)
    rec.update(status=status, finished_utc=c.utc(), lease_hours=None if args.no_lease else round(c.lease_hours(), 4))
    c.write_public(out / f"run_{args.model}_{status}_{int(time.time())}.json", c.scrub_paths(rec))
    log(f"capture {args.model} {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", choices=("sdar", "llada", "dg"), required=True)
    r.add_argument("--cohorts", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    r.add_argument("--no-lease", action="store_true")
    args = p.parse_args(argv)
    {"run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
