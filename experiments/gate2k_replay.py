"""Gate 2K (D-099) same-state replays on SDAR-8B-Chat-b32 and LLaDA2.2-mini (RULER-32K dev26, previously examined items).

``c2``   every denoising call of the dense trajectory is repeated with sparse attention at six skip levels from exactly
         the same input; the two logit tensors are compared position by position.
``obs``  the dense trajectory alone, with exact attention tensors: value norms by prefix mass (C3d), one selection at five
         per-head caps with the true output error (C4), and the drift of the omitted log-odds (C5c).

Per-position arrays stay in ``private/``; ``gate2k_report.py`` builds the public tables from them. One GPU worker.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2k_common as c  # noqa: E402

c.bind()
from experiments import gate2m_runner as gr  # noqa: E402

SKIPS = (.50, .75, .85, .90, .95, .97)
C2_ARMS = ("allkept_fa4",) + tuple(f"geo_fp8@{int(s * 100)}" for s in SKIPS) + ("geo_fp8_stale@95",)
MAX_CALLS = 12                                  # denoising calls per item in c2
CAPS = (1, 2, 3, 4, math.inf)
OBS_CALLS, OBS_BLOCKS = (1, 2, 3, 5, 9), (1, 2)
DRIFT_T = tuple(range(2, 10))                   # calls 2..9 = steps 1..8 after the selection at call 1
OBS_LAYERS = {"sdar": tuple(range(0, 36, 5)), "llada": tuple(range(0, 20, 3))}


def split_name(name):
    base, _, skip = name.partition("@")
    return base, int(skip) / 100 if skip else None


def route_of(h, name):
    from experiments import gate2k_arms as ka
    base, skip = split_name(name)
    if base == "allkept_fa4":
        route, view, _ = gr.route_for(h, base)
        return route, view
    route, arm = ka.build_route(h, base, skip)
    return route, gr.ArmView("inhouse", route, arm.fold)


class C2Log:
    """Collects one item: per-position arrays of every (arm, step) and per-step omitted mass."""

    def __init__(self, threshold):
        self.thr, self.pos, self.steps = threshold, [], []

    def add(self, arm, step, block, call, zd, zs, masked, om):
        import torch
        from experiments import gate2k_stats as s
        idx = torch.where(masked)[0]
        st = s.position_stats(zd[idx].float(), zs[idx].float())
        th = math.log(self.thr / (1 - self.thr))
        st.update(acc_d=st["lodds_d"] > th, acc_s=st["conf_s"] > self.thr)
        n = idx.numel()
        self.pos.append(dict(arm=arm, step=step, block=block, call=call, n=n,
                             **{k: v.double().cpu().numpy() for k, v in st.items()}))
        rm = torch.stack([o.amax(1) for o in om]) if om else torch.zeros(1, 1)
        self.steps.append(dict(arm=arm, step=step, block=block, call=call, masked=n, rmax=float(rm.max()),
                               rmax_head_mean=float(rm.mean()), rmax_head_p95=float(torch.quantile(rm.double().flatten(), .95)),
                               forced_d=not bool(st["acc_d"].any()), forced_s=not bool(st["acc_s"].any())))


def c2_sdar(h, row, log):
    """Teacher-forced dense trajectory; same loop as ``gate2m_runner.m2a_sdar`` with the logits handed to ``log``."""
    import torch
    from experiments import gate1_14_policy as p14
    rt, eng, prompt = h.rt, h.engine, h.ids
    p, cap = prompt.shape[0], row["budget"]
    blocks = (p + cap + rt.BLOCK - 1) // rt.BLOCK
    x = torch.full((blocks * rt.BLOCK,), rt.MASK_ID, dtype=torch.long, device=prompt.device)
    x[:p] = prompt
    first, counts = p // rt.BLOCK, rt.transfer_counts()
    dense = p14.DenseSDPA(audit=False)
    dense.new_request()
    arms = {}
    for n in C2_ARMS:
        route, view = route_of(h, n)
        holder = dict(om=[])
        probe = gr.SdarProbe(route, lambda pr, l, q, k, v, out, view=view, holder=holder: holder["om"].append(
            view.omitted(l, q, k, gr.SCALE)), prompt_len=p)
        probe.new_request()
        arms[n] = (probe, holder)
    step_no = 0
    for b in range(first, blocks):
        s, e = b * rt.BLOCK, (b + 1) * rt.BLOCK
        cur = x[s:e].clone()
        for r in [dense] + [a[0] for a in arms.values()]:
            r.new_canvas(s, e)
        for step in range(rt.STEPS + 1):
            masked = cur == rt.MASK_ID
            if not bool(masked.any()):
                eng.forward(cur, s, "commit", logits=False)
                break
            dense.begin_call(step + 1)
            zd = eng.forward(cur, s, "denoise", dense)
            for n, (probe, holder) in arms.items():
                holder["om"] = []
                probe.begin_call(step + 1)
                zs = eng.forward(cur, s, "denoise", probe)
                log.add(n, step_no, b - first + 1, step + 1, zd, zs, masked, holder["om"])
                del zs
            x0 = zd.argmax(-1)
            conf = torch.softmax(zd, -1).gather(-1, x0[:, None])[:, 0]
            conf = torch.where(masked, conf, torch.full_like(conf, -math.inf))
            high = conf > rt.THRESHOLD
            if int(high.sum()) < counts[min(step, rt.STEPS - 1)]:
                high = torch.zeros_like(high)
                high[torch.topk(conf, counts[min(step, rt.STEPS - 1)]).indices] = True
            cur[high] = x0[high]
            step_no += 1
            if step_no >= MAX_CALLS:
                return
        x[s:e] = cur
        if bool(torch.isin(x[p:], torch.tensor(rt.STOP_IDS, device=x.device)).any()):
            return


def c2_llada(h, row, log):
    """Native dense LLaDA trajectory; every sparse arm repeats each joint-decode forward on the identical input (as
    ``gate2m_runner.m2a_llada``)."""
    import torch
    a, hh = h.a, h.h
    rt = a.rt
    arms = {}
    for n in C2_ARMS:
        route, view = route_of(h, n)
        arms[n] = dict(route=route, view=view, block=None, fresh=True)
    state, base_forward = dict(step=0, block=None, canvas=0), hh._llada_forward

    def forward(input_ids=None, attention_mask=None, position_ids=None, **kw):
        result = base_forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, **kw)
        ids_all = input_ids if input_ids is not None else kw.get("inputs")
        start, end = rt.block_start, rt.block_end
        if not hh.in_joint or state["step"] >= MAX_CALLS:
            return result
        if (start, end) != state["block"]:
            state["block"] = (start, end)
            state["canvas"] += 1
        ids = ids_all[:, start:end]
        masked = ids[0] == c.MASK_ID["llada"]
        if not bool(masked.any()):
            return result
        zd, saved = result.logits.tensor[0], a.route
        positions = torch.arange(start, end, device=ids.device)[None]
        for n, st in arms.items():
            route, view = st["route"], st["view"]
            if st["fresh"]:
                route.policy.reset_request()
                route.packed.clear()
                st["fresh"] = False
            if st["block"] != (start, end):
                route.policy.new_canvas()
                route.packed.clear()
            st["block"], om = (start, end), []

            def dispatch(q, k, v, layer, scale, *, offset=0, block_size=0, route=route, view=view, om=om):
                if rt.phase != "denoise":
                    return saved(q, k, v, layer, scale, offset=offset, block_size=block_size)
                out, _, keep = route.route(q, k, v, layer, scale, False)
                om.append(view.omitted(layer, q[0], k[0], scale, keep=keep if view.kind == "inhouse" else None))
                return out
            a.route = dispatch
            try:
                hh.query_offset, hh.store_cache = start, False
                r = hh.model.model(input_ids=ids, position_ids=positions, attention_mask=None, use_cache=False,
                                   return_dict=True, output_router_logits=False)
                zs = hh.model.lm_head(r.last_hidden_state).float()[0]
            finally:
                a.route = saved
            log.add(n, state["step"], state["canvas"], rt.call_in_block, zd, zs, masked, om)
            del zs
        state["step"] += 1
        return result
    hh._llada_forward = forward
    try:
        h.generate(row, None)
    finally:
        hh._llada_forward = base_forward


# ================================================================================================ tensor observations
class Obs:
    """Drop-in for ``gate2m_runner.Observer`` (same calls from ``observe_item``): value norms, cap replay, drift."""

    def __init__(self, model, item_key, mode, layers, *, blocks=OBS_BLOCKS, parts=("norm", "cap", "drift")):
        self.model, self.key, self.layers = model, item_key, set(OBS_LAYERS.get(model, layers))
        self.blocks, self.parts = blocks, parts
        self.norm, self.caps, self.drifts, self.anchor = [], [], [], {}
        self.stride = 1                          # output errors, norms and drift use every ``stride``-th row (DiffusionGemma)

    def begin_call(self, canvas, call, masked):
        if call == 1:
            self.anchor = {}
        self.cur, self.masked = (canvas, call), masked

    def end_call(self):
        pass

    def layer(self, layer, q, k, v, start, scale):
        import torch
        from experiments import gate2k_stats as s
        from experiments import gate2m_diag as d
        from experiments.gate1_bvsa_selectors import prefix_budget
        block, call = self.cur
        m0 = start // 64
        if layer not in self.layers or block not in self.blocks or m0 < 8:
            return
        H, qs = q.shape[0], q[:, ::self.stride]
        tiles = -(-k.shape[1] // 64)
        mand = range(m0, tiles)
        tag = dict(layer=layer, block=block, call=call)
        if call in OBS_CALLS and ("norm" in self.parts or "cap" in self.parts):
            t = s.tile_values(qs, k, v, scale, start)
            B = self.budget(tiles, len(mand)) if hasattr(self, "budget") else prefix_budget(tiles, len(mand), .95)
            total = H * min(m0, math.ceil(B - 1e-9))
            ids, val, r0u = s.priority_table(d.log_mass_exact(q, k, scale, k.shape[1]), q, k, scale, mand)
            keep95, _ = s.cap_select(ids, val, min(m0, max(3, math.ceil(2 * B))), total, tiles, mand)
            err95, om95 = s.head_error(t, keep95[:, :m0])
            if "norm" in self.parts:
                n = s.value_norms(t)
                n.update(err=err95, om=om95)
                self.norm.append(dict(tag, m0=m0, **{a: b.float().cpu().numpy() for a, b in n.items()}))
            if "cap" in self.parts and call in (1, 5):
                from experiments.gate2k_arms import cap_of
                peak = t["pt"].amax((1, 2))                                     # sharpest single prefix tile of each head
                sharp = torch.zeros(H, dtype=torch.bool, device=q.device)
                sharp[peak.topk(max(1, H // 8)).indices] = True
                on = t["o"].norm(dim=-1).clamp_min(1e-6)
                for m in CAPS:
                    keep, info = s.cap_select(ids, val, cap_of(m, B, m0), total, tiles, mand)
                    e, om = s.head_error(t, keep[:, :m0])
                    he = e.mean(1)                                              # one number per head: mean over rows
                    self.caps.append(dict(tag, cap="inf" if m == math.inf else m, cap_tiles=cap_of(m, B, m0), **info,
                                          mean_head_err=float(he.mean()), mean_head_rel_err=float((e / on).mean()),
                                          worst_head_err=float(he.max()), sharp_head_err=float(he[sharp].max()),
                                          sharp_head_rel_err=float((e / on)[sharp].max()), max_omitted=float(om.max()),
                                          sharp_omitted=float(om[sharp].max())))
            if "drift" in self.parts and call == 1:
                self.anchor[layer] = (qs.clone(), s.keep_to_tokens(keep95, m0, start), k[:, :64 * m0].float().std(1))
            del t
        if "drift" in self.parts and call in DRIFT_T and layer in self.anchor:
            q0, keep, sigma = self.anchor[layer]
            dw, sp = s.drift(q0, qs, k[:, :64 * m0], scale, keep, sigma)
            self.drifts.append(dict(tag, masked=self.masked[::self.stride].numpy(), dw=dw.float().cpu().numpy(),
                                    spread=sp.float().cpu().numpy()))


def save_obs(obs, path, extra=None):
    """Numeric arrays only (no ids or text), kept private because they are per position."""
    import numpy as np
    c.private_dir(path.parent)
    arrays = {}
    for name, recs in (("norm", obs.norm), ("drift", obs.drifts)):
        for i, r in enumerate(recs):
            for k, v in r.items():
                arrays[f"{name}/{i}/{k}"] = np.asarray(v)
    np.savez_compressed(path, **arrays, caps=np.array(json.dumps(obs.caps)), extra=np.array(json.dumps(extra or {})))


# ================================================================================================ main
def run(args):
    os.umask(0o077)
    c.frozen_protocol()
    c.sealed_guard(args.model, args.stage)
    c.checkpoint()
    c.lease_env()
    import numpy as np
    import torch
    torch.set_grad_enabled(False)
    _, r21, _ = gr.bind()
    from experiments import gate2k_arms, gate2k_stats  # noqa: F401  (before the LLaDA harness swaps the package)
    r21.STATE["model"] = args.model
    rows, _, sha = gr.dev26(args.model)
    from scripts.llada_value_compile_gate import Gate
    h = gr.make_harness(args.model, rows)
    out = c.private_dir(c.PRIVATE / f"replay_{args.stage}" / args.model)
    pub = (c.S1 if args.stage == "c2" else c.S2) / f"replay_{args.stage}_{args.model}_items.jsonl"
    use = rows[:args.limit] if args.limit else rows
    status = "complete"
    print("ready", args.model, args.stage, f"lease={c.lease_hours():.3f}h", flush=True)
    try:
        with Gate() as gate:
            for row in use:
                key = c.g2m.item_key(args.model, row["id"])
                path = out / f"{key}.npz"
                if path.exists():
                    continue
                c.checkpoint(args.stop_hours)
                pre, t0 = h.prefill(row), time.perf_counter()
                if args.stage == "c2":
                    log = C2Log(c.THETA[args.model])
                    (c2_sdar if args.model == "sdar" else c2_llada)(h, row, log)
                    names = [k for k in log.pos[0] if k not in ("arm", "step", "block", "call", "n")]
                    arrays = {k: np.concatenate([p[k] for p in log.pos]) for k in names}
                    for k in ("step", "block", "call"):
                        arrays[k] = np.concatenate([np.full(p["n"], p[k]) for p in log.pos])
                    arrays["arm"] = np.concatenate([np.full(p["n"], C2_ARMS.index(p["arm"])) for p in log.pos])
                    np.savez_compressed(path, **arrays, steps=np.array(json.dumps(log.steps)), arms=np.array(json.dumps(C2_ARMS)))
                    info = dict(steps=len({s["step"] for s in log.steps}), positions=int(sum(p["n"] for p in log.pos)))
                else:
                    keepcls, made = gr.Observer, []

                    def factory(*a, **kw):
                        made.append(Obs(*a, **kw))
                        return made[0]
                    gr.Observer = factory
                    try:
                        _, res = gr.observe_item(h, row, "m1")
                    finally:
                        gr.Observer = keepcls
                    save_obs(made[0], path)
                    info = dict(N=res["N"], C=res["C"], norm_states=len(made[0].norm), cap_rows=len(made[0].caps),
                                drift_states=len(made[0].drifts))
                gr.release_gpu()
                c.append_public(pub, dict(item_key=key, idx=row["_idx"], task=row["task"], model=args.model, stage=args.stage,
                                          prefill_seconds=pre, seconds=time.perf_counter() - t0, lease_hours=round(c.lease_hours(), 4), **info))
                print(args.stage, args.model, row["_idx"], row["task"], info, f"{time.perf_counter() - t0:.1f}s lease={c.lease_hours():.3f}h", flush=True)
            snap = gate.snapshot()
    except TimeoutError:
        status, snap = "cutoff", None
    c.write_public(c.RECEIPTS / f"replay_{args.stage}_{args.model}_{int(time.time())}.json", c.scrub_paths(dict(
        gate="2K", stage=args.stage, model=args.model, status=status, utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
        arms=C2_ARMS if args.stage == "c2" else None, render_sha256=sha, gate_cumulative=snap, items=len(use),
        rmsnorm_pin=h.pin_receipt() if args.model == "sdar" else None, read_only=c.read_only_clean(), **c.git_identity())))
    print("done", args.model, args.stage, status, flush=True)
    os._exit(0 if status == "complete" else 4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("c2", "obs"))
    ap.add_argument("--model", choices=("sdar", "llada"), required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    run(ap.parse_args())
