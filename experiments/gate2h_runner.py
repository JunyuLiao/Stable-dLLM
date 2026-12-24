"""Gate 2H (D-090) Phase 2 live closed-loop GPU runner for SDAR-8B-Chat-b32 and LLaDA2.2-mini (exposed dev cohorts ONLY).

Runs item-major on a shared BF16 prefill (identical prefix KV bytes across all arms of an item). Supports all controls
(``allkept_fa4``, ``native_dense``, ``fix@95``, ``fix@95:rinf``, ``fix@95:r8``) and all Path A mechanisms
(``a1:*``, ``a2:*``, ``a3:*``, ``a4a:*``, ``a4b:*``) through ``gate2h_policy.DynamicRefreshController`` while keeping
all frozen production kernels and Gate 2E cohort renders strictly read-only.

Public records: ``<out>/<model>_<cohort>/<arm_dir>/records.jsonl`` (no prompts, gold, token ids, or text).
Private shards (0700): ``private/shards/<run_key>/<model>_<cohort>/<arm_dir>/item_<idx>.json``.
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
from experiments import gate2h_common as c  # noqa: E402
from experiments import gate2h_kernels as kh  # noqa: E402
from experiments import gate2h_policy as gp  # noqa: E402
from experiments.gate1_bvsa_selectors import prefix_budget  # noqa: E402

STATE = {}
COHORTS = ("ruler8k", "ruler16k", "lbv1", "ruler32k", "lbv2")


def arm_dir(name):
    return (name.replace("#", "_r").replace("|", "+").replace(":", "_").replace("@", "at")
            .replace("/", "_").replace("=", "").replace(">", "").replace(",", "_").replace("-", "m"))


def make_g2h_policy(base_cls, ctrl: gp.DynamicRefreshController):
    """Subclass ``Policy3`` (SDAR / LLaDA) to execute ``ctrl`` cleanly with zero frozen-file edits."""

    class G2HPolicy(base_cls):
        g2h_ctrl = ctrl

        def reset_request(self):
            super().reset_request()
            self.g2h_ctrl.reset_request()
            self._g2h_last_refresh = {}

        def new_canvas(self):
            super().new_canvas()
            self.g2h_ctrl.new_canvas()

        def event(self, layer, call):
            if layer == self.g2h_ctrl.first_layer:
                self.g2h_ctrl.begin_call(call)
            # Always dispatch into refresh19 so controller can evaluate zero-KV-read drift or reuse cached map
            # without forcing unnecessary pack when did_refresh_map is False!
            return "g2h"

        def on_commit(self, layer, q, k, length, start, scale):
            if not self.g2h_ctrl.needs_commit_hook:
                return
            m0 = start // 64
            tiles = k10.tile_count(length)
            if m0 <= 0:
                return
            f8 = self.fp8keys(layer, k, 64 * m0)
            units = q.shape[0]
            lm = self._work(("afp8_lm", units, tiles), lambda: torch.empty((units, tiles, 32), device=q.device))
            k3.fast_lse(q, k, f8.buf, f8.chan, scale, m0, length, out=lm)
            mode = self.g2h_ctrl.spec.s0_mode
            if mode == "commit_tail":
                lm = lm.clone()
                lm[:, :, :24] = -float("inf")
            elif mode == "commit_last1":
                lm = lm.clone()
                lm[:, :, :31] = -float("inf")
            b = prefix_budget(tiles, 1, self.g2h_ctrl.spec.skip)
            quota, cap, floor = p13.plan(self.arm, b, m0)
            must = range(m0, tiles)
            work = k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device)
            keep = k3.select_principled_fast(
                lm, must, cap, units * quota, form=self.arm.rank, tiles=tiles, mandatory_tiles=must,
                bos=self.arm.bos, q=q, k=k, scale=scale, units_per_kv=units // k.shape[0],
                workspace=work, floor=floor,
            ).clone()
            self.g2h_ctrl.commit_keep[layer] = (keep, m0)

        def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                      instrument=True):
            arm = self.arm
            units = q.shape[0]
            tiles = k10.tile_count(length)
            m0 = mandatory.start
            ctl = self.g2h_ctrl

            # Maintain FP8 keys + PrefixKeyStats incrementally
            prev_f8 = self.f8.get(layer)
            prev_filled = prev_f8.filled if prev_f8 is not None else 0
            f8 = self.fp8keys(layer, k, 64 * m0) if m0 > 0 else None
            if m0 > 0:
                ctl.ensure_key_stats(layer, k, 64 * m0, prev_filled, q.device)

            quota, cap, floor = p13.plan(arm, budget, m0)

            def disc_full():
                lm = self._work(("afp8_lm", units, tiles), lambda: torch.empty((units, tiles, 32), device=q.device))
                return k3.fast_lse(q, k, f8.buf, f8.chan, scale, m0, length, out=lm)

            def disc_pred(act, lm_buf, always_mand=False):
                return kh.fast_lse_predicated(q, k, f8.buf, f8.chan, act, scale, m0, length, out=lm_buf,
                                              always_mand=always_mand)

            def disc_pool(pool_idx, act, lm_buf):
                # Reset optional tiles of active KV heads to -inf before rescoring ONLY pool_idx tiles!
                g = units // k.shape[0]
                act_h = (act != 0).repeat_interleave(g)
                lm_buf[act_h, :m0, :] = -1e9
                return kh.fast_lse_pool(q, k, f8.buf, f8.chan, pool_idx, scale, m0, length, out=lm_buf, active=act)

            def sel(lm):
                work = k10.FloorWorkspace(units, tiles, 32, cap, tiles, q.device)
                return k3.select_principled_fast(
                    lm, mandatory, cap, units * quota, form=arm.rank, tiles=tiles, mandatory_tiles=mandatory,
                    bos=arm.bos, q=q, k=k, scale=scale, units_per_kv=units // k.shape[0],
                    workspace=work, floor=floor,
                ).clone()

            bos_fn = (lambda: k12.bos_logit_reference(q, k, scale, units // k.shape[0])) if arm.bos else None
            keep, did_ref = ctl.decide_and_select(
                layer, q, k, f8, length, m0, tiles, mandatory, budget, arm,
                bos_fn=bos_fn, discover_full_fn=disc_full, discover_pred_fn=disc_pred,
                discover_pool_fn=disc_pool, select_fn=sel,
            )
            self._g2h_last_refresh[layer] = did_ref
            self.cycle[layer] = dict(keep=keep, kind="full" if did_ref else "held")
            self.last[layer] = keep
            if did_ref and instrument:
                p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
            return keep

    G2HPolicy.__name__ = G2HPolicy.__qualname__ = f"G2HPolicy_{arm_dir(ctrl.spec.name)}"
    return G2HPolicy


def wrap_route_for_g2h(model, h, route, ctrl: gp.DynamicRefreshController, cur_masked_ref):
    """Wrap SDAR ``SparseRoute`` or LLaDA ``Route113`` to:
    (1) execute exact dense attention on Step 0 when ``ctrl.is_dense_step0()`` (Proposal A4b),
    (2) skip unnecessary ``FoldedSparse.pack`` / ``block_sparse_tensors`` on held calls when ``did_refresh`` is False,
    (3) keep exact per-call kept-tile accounting."""
    if model == "sdar":
        orig_call = route.__call__

        def sdar_call(layer, q, k, v):
            length = k.shape[1]
            tiles = (length + 63) // 64
            m0 = route.start // 64
            if layer == ctrl.first_layer:
                ctrl.masked_rows = cur_masked_ref[0]
            if ctrl.call == 0 and route.call == 1:
                pass
            if layer == ctrl.first_layer:
                ctrl.begin_call(route.call)
            if ctrl.is_dense_step0():
                out = h.engine.dense(q, k, v)
                ctrl.record_dense_s0_layer(layer, m0, tiles, q.shape[0])
                if route.audit:
                    route.acc.eligible += q.shape[0] * tiles
                    route.acc.optional += q.shape[0] * m0
                    route.acc.kept += q.shape[0] * tiles
                    route.acc.kept_optional += q.shape[0] * m0
                    route.acc.layer_calls += 1
                return out
            # Sparse call via policy
            must = range(m0, tiles)
            budget = route.prefix_budget(tiles, 1, route.skip)
            keep = route.policy.refresh19(layer, q, k, length, must, budget, h.rt.SCALE,
                                          discover=None, pool_discover=None, instrument=route.audit)
            did_ref = route.policy._g2h_last_refresh.get(layer, True)
            if did_ref or layer not in route.consumers:
                route.consumers[layer] = route._consumer(keep, tiles, q.device)
                if route.audit:
                    route.kcount[layer] = keep.sum(dtype=torch.float64)
                    route.kopt[layer] = keep[:, :m0].sum(dtype=torch.float64)
            out = route.consumers[layer](q, k, v)
            if route.audit:
                route.acc.eligible += q.shape[0] * tiles
                route.acc.optional += q.shape[0] * m0
                route.acc.kept += route.kcount[layer]
                route.acc.kept_optional += route.kopt[layer]
                route.acc.layer_calls += 1
                route.acc.refresh_layer_calls += int(did_ref)
            return out

        # Bind directly onto an adapter object (since __call__ is looked up on the type in Python!)
        class SdarRouteAdapter:
            def __init__(self, inner):
                self.inner = inner

            def __getattr__(self, name):
                return getattr(self.inner, name)

            def __call__(self, layer, q, k, v):
                return sdar_call(layer, q, k, v)

        return SdarRouteAdapter(route)

    else:
        # LLaDA Route113
        def llada_route(q, k, v, layer, scale, instrument):
            qh, kh, vh = q[0], k[0], v[0]
            length = kh.shape[1]
            tiles = (length + 63) // 64
            m0 = route.rt.block_start // 64
            must = range(m0, tiles)
            call = route.rt.call_in_block
            if layer == ctrl.first_layer:
                ctrl.masked_rows = cur_masked_ref[0]
                ctrl.begin_call(call)
            if ctrl.is_dense_step0():
                # Exact dense FA4 on Step 0 (A4b fused Commit || Step 0)
                out = h.a.base.v27_fa4.load()(qh.transpose(0, 1)[None], kh.transpose(0, 1)[None],
                                              vh.transpose(0, 1)[None], softmax_scale=scale, causal=False)[0]
                ctrl.record_dense_s0_layer(layer, m0, tiles, qh.shape[0])
                keep_all = torch.ones((qh.shape[0], tiles), dtype=torch.bool, device=qh.device)
                return out, "dense_s0", keep_all
            budget = route.prefix_budget(tiles, 1, route.skip)
            keep = route.policy.refresh19(layer, qh, kh, length, must, budget, scale,
                                          discover=None, pool_discover=None, instrument=instrument)
            did_ref = route.policy._g2h_last_refresh.get(layer, True)
            if did_ref or layer not in route.packed:
                route.packed[layer] = route.fa4.block_sparse_tensors(keep[None, :, None])
            cache = route.KVCache(kh, vh)
            kept = route.tail.llada_fa4(qh, kh, vh, route.packed[layer], scale, True)
            out = route.policy.merge(layer, qh, cache, kept.value, kept.log_z, scale)
            return out.transpose(0, 1)[None], ("full" if did_ref else None), keep

        route.route = llada_route
        return route


def run_arm(h, r2e, r21, r22, row, arm, prefill_s, panel, cur_masked_ref, active_policy_ref):
    model = h.model
    layers = tuple(range(c.LAYERS[model]))
    kv_heads = 8 if model == "sdar" else 4
    scale = h.rt.SCALE if model == "sdar" else 128 ** -0.5
    ctrl = None

    if arm in ("allkept_fa4", "native_dense"):
        spec = r22.Arm(arm, model)
        route = r22.make_route(h, r21, spec, audit=True)
        active_policy_ref[0] = None
    else:
        rspec = gp.parse_spec(arm)
        ctrl = gp.DynamicRefreshController(rspec, model, layers, kv_heads, 128, scale, dg=False)
        spec = r22.Arm(f"geo:2:disc=fast@{int(round(rspec.skip * 100))}", model)
        pol_cls = make_g2h_policy(h.Policy3, ctrl)
        raw_route = r22.make_route(h, r21, spec, audit=True, policy_cls=pol_cls)
        route = wrap_route_for_g2h(model, h, raw_route, ctrl, cur_masked_ref)
        active_policy_ref[0] = raw_route.policy

    torch.cuda.reset_peak_memory_stats()
    try:
        res = h.generate(row, route)
    finally:
        active_policy_ref[0] = None

    acc = r22.accounting(h, r21, spec, route if model != "sdar" or arm in ("allkept_fa4", "native_dense") else route.inner, res)
    rec = r22.public_record(row, spec, res, acc, prefill_s, panel, torch.cuda.max_memory_allocated() / 2 ** 30, None)
    score, parsed = r2e.judge(row, res["text"])
    rec.update(
        item_key=row["item_key"], arm=arm, base_arm=spec.name, gate="2H", model=model, cohort=row["cohort"],
        cohort_name=row.get("cohort_name", row["cohort"]), stratum=row.get("stratum"), task=row.get("task"),
        family=row.get("family"), length=row.get("length"), score=score, parsed=parsed,
    )
    rec.pop("panel", None)

    if ctrl is not None:
        cs = ctrl.summary()
        elig = max(float(acc.get("eligible_tiles", 0) or 0), 1.0)
        kept = float(acc.get("kept_tiles", 0) or 0)
        # Recompute exact EffKV/call accounting for partial KV-head / pool discovery!
        # Consumer KV reads + 0.25 * actual FP8 discovery optional tile reads
        effkv_call = (kept + 0.25 * cs["disc_opt_tiles"]) / elig
        # Also compute EffKV excluding fused-Commit Step 0's shared dense KV read (for A4b analysis)
        dense_s0_frac = cs["dense_s0_layer_calls"] / max(cs["layer_calls"], 1)
        rec.update(
            refresh_family=cs["family"],
            f_layer_refresh=round(cs["f_layer_refresh"], 5),
            f_kv_full=round(cs["f_kv_full"], 5),
            f_kv_pool=round(cs["f_kv_pool"], 5),
            f_kv_skip=round(cs["f_kv_skip"], 5),
            f_kv_eff_disc=round(cs["f_kv_eff_disc"], 5),
            dense_s0_frac=round(dense_s0_frac, 5),
            carry_s0_layer_calls=cs["carry_s0_layer_calls"],
            commit_guided_s0_layer_calls=cs["commit_guided_s0_layer_calls"],
            disc_opt_tiles=cs["disc_opt_tiles"],
            effkv_per_call=effkv_call,
            effkv_per_canvas=effkv_call * rec["N_over_C"],
            per_layer_refresh=cs["per_layer"],
        )
    else:
        rec["effkv_per_canvas"] = rec["effkv_per_call"] * rec["N_over_C"] if rec.get("effkv_per_call") is not None else None
        rec["refresh_family"] = "control"
        rec["f_kv_eff_disc"] = 0.0
        rec["f_layer_refresh"] = 0.0

    shard = dict(item=row["id"], idx=row["_idx"], tokens=res["tokens"], text=res["text"], public=rec)
    del route
    return rec, shard


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("sdar", "llada"), required=True)
    p.add_argument("--cohorts", nargs="+", required=True, choices=COHORTS)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--lbv2-per", type=int, default=8)
    p.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    args = p.parse_args(argv)

    os.umask(0o077)
    out = Path(args.out).resolve()
    c.sealed_guard(out, *args.cohorts)
    assert out.is_relative_to(c.STUDY)
    assert c.read(c.PROTOCOL).get("status") == "frozen"
    c.checkpoint(args.stop_hours)
    c.lease_env()
    torch.set_grad_enabled(False)

    # Validate arm specs up front
    for a in args.arms:
        if a not in ("allkept_fa4", "native_dense"):
            gp.parse_spec(a)

    c.rebind_gate2e()
    from experiments import gate2e_runner as r2e
    from scripts.llada_value_compile_gate import Gate
    nsa, r21, r22 = r2e.bind()
    r21.STATE["model"] = args.model

    cohorts = {name: r2e.load_cohort(name, args.model, args.lbv2_per) for name in args.cohorts}
    all_rows = [r for rows, _ in cohorts.values() for r in rows]
    logf = c.private_dir(c.PRIVATE / "logs") / f"phase2_{out.parent.name}_{args.model}_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")

    t0 = time.perf_counter()
    h = r22.make_harness(r21, args.model, all_rows, c.STUDY)
    log(f"harness {args.model} built in {time.perf_counter() - t0:.1f}s lease={c.lease_hours():.3f}h")

    # Install lightweight hooks for masked_rows + Commit pass (for A4a)
    cur_masked_ref = [None]
    active_policy_ref = [None]
    if args.model == "sdar":
        eng = h.engine
        orig_fwd = eng.forward

        def wrapped_sdar_fwd(ids, start, phase, route=None, logits=True):
            if phase == "denoise":
                cur_masked_ref[0] = (ids == c.MASK_ID["sdar"])
                return orig_fwd(ids, start, phase, route, logits)
            if phase == "commit" and active_policy_ref[0] is not None and active_policy_ref[0].g2h_ctrl.needs_commit_hook:
                n = ids.shape[0]
                end = start + n
                hh = eng.core.embed_tokens(ids[None])
                for i, layer in enumerate(eng.layers):
                    attn = layer.self_attn
                    r = layer.input_layernorm(hh)
                    q, k, v = eng._qkv(attn, r, start)
                    eng.kv.k[i, :, start:end] = k
                    eng.kv.v[i, :, start:end] = v
                    kall, vall = eng.kv.view(i, end)
                    active_policy_ref[0].on_commit(i, q, kall, end, start, h.rt.SCALE)
                    o = eng.dense(q, kall, vall)
                    hh = hh + attn.o_proj(o.reshape(1, n, 32 * 128))
                    hh = hh + layer.mlp(layer.post_attention_layernorm(hh))
                return None if not logits else eng.model.lm_head(eng.core.norm(hh))[0].float()
            return orig_fwd(ids, start, phase, route, logits)

        eng.forward = wrapped_sdar_fwd
    else:
        hh = h.h
        orig_lfwd = hh._llada_forward

        def wrapped_llada_fwd(input_ids=None, attention_mask=None, position_ids=None, **kw):
            ids_all = input_ids if input_ids is not None else kw.get("inputs")
            if hh.in_joint and ids_all is not None:
                s, e = hh.runtime.block_start, hh.runtime.block_end
                cur_masked_ref[0] = (ids_all[0, s:e] == c.MASK_ID["llada"])
            else:
                cur_masked_ref[0] = None
            return orig_lfwd(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, **kw)

        hh._llada_forward = wrapped_llada_fwd
        orig_orig_route = h.originals["route"]

        def wrapped_llada_non_denoise(q, k, v, layer, scale, *, offset=0, block_size=0):
            pol = active_policy_ref[0]
            if h.a.rt.phase == "commit" and pol is not None and pol.g2h_ctrl.needs_commit_hook:
                pol.on_commit(layer, q[0], k[0], k.shape[2], offset, scale)
            return orig_orig_route(q, k, v, layer, scale, offset=offset, block_size=block_size)

        h.originals["route"] = wrapped_llada_non_denoise

    binding = dict(
        gate="2H", model=args.model, out=c.rel(out), utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
        **c.git_identity(), gate3=h.gate3, rmsnorm_pin=h.pin_receipt() if args.model == "sdar" else None,
        cohorts={k: dict(n=len(v[0]), render_sha256=v[1]) for k, v in cohorts.items()},
        arms=list(args.arms), read_only=c.read_only_clean(),
    )
    c.write_public(c.RECEIPTS / f"binding_{out.parent.name}_{args.model}_{int(time.time())}.json",
                   c.scrub_paths(binding))

    status = "complete"
    try:
        with Gate() as gate:
            for cname, (rows, _) in cohorts.items():
                sub = f"{args.model}_{cname}"
                rows = rows[:args.limit] if args.limit else rows
                shard_root = c.private_dir(c.PRIVATE / "shards" / c.run_key(out) / sub)
                for row in rows:
                    idx = row["_idx"]
                    pending = [a for a in args.arms if not (shard_root / arm_dir(a) / f"item_{idx:03d}.json").exists()]
                    if not pending:
                        continue
                    c.checkpoint(args.stop_hours)
                    prefill_s = h.prefill(row)
                    t_item = time.perf_counter()
                    summary_line = {}
                    for a in pending:
                        rec, shard = run_arm(h, r2e, r21, r22, row, a, prefill_s, sub, cur_masked_ref, active_policy_ref)
                        rec["idx"] = idx
                        rec["lease_hours"] = round(c.lease_hours(), 4)
                        c.write_private(shard_root / arm_dir(a) / f"item_{idx:03d}.json", shard)
                        c.append_public(out / sub / arm_dir(a) / "records.jsonl", rec)
                        summary_line[a] = (round(rec["score"], 1), rec["N"], rec["C"],
                                           round(rec.get("f_kv_eff_disc", 0.0), 3))
                        gc.collect()
                        torch.cuda.empty_cache()
                    log(f"{sub} #{idx} P={len(row['ids'])} arms={time.perf_counter() - t_item:.1f}s "
                        f"lease={c.lease_hours():.3f}h " + json.dumps(summary_line))
            binding["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
        log("soft cutoff reached")

    fin = dict(gate="2H", model=args.model, out=c.rel(out), status=status, utc=c.utc(),
               lease_hours=round(c.lease_hours(), 4),
               rmsnorm_pin_end=h.pin_receipt() if args.model == "sdar" else None,
               gate_cumulative=binding.get("gate_cumulative"), **c.git_identity())
    c.write_public(out / f"run_{args.model}_{status}_{int(time.time())}.json", c.scrub_paths(fin))
    log(f"run {args.model} {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


if __name__ == "__main__":
    main()
