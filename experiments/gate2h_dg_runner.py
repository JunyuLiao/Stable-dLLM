"""Gate 2H (D-090) Phase 2 live closed-loop GPU runner for DiffusionGemma-26B-A4B (exposed dev cohorts ONLY).

Reuses the Gate 2D / 2E vLLM PIECEWISE runtime (``FA4_LOCAL_FIX=1``, ``FIX_51994=1``, native entropy-bound sampler,
canvas 256, Gate 3 ``ResidentPagedFA4`` consumer) through runtime rebinding (zero frozen-file edits).
Supports all controls (``allkept_fa4``, ``dense_piecewise``, ``fix@95``, ``fix@95:rinf``, ``fix@95:r8``) and all
Path A mechanisms (``a1:*``, ``a2:*``, ``a3:*``, ``a4a:*``, ``a4b:*``) identically via ``DynamicRefreshController``.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2h_common as c  # noqa: E402
from experiments import gate2h_kernels as kh  # noqa: E402
from experiments import gate2h_policy as gp  # noqa: E402
from experiments.gate2h_runner import arm_dir  # noqa: E402


def make_g2h_policy_dg(base_cls, ctrl: gp.DynamicRefreshController):
    """Subclass Gate 3 ``Policy3DG`` to run ``DynamicRefreshController`` on DG's 5 GLOBAL layers."""
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_10_policy as p10
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_13_policy as p13
    from experiments import gate3_kernels as k3
    from experiments.gate1_bvsa_selectors import prefix_budget

    class G2HPolicyDG(base_cls):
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
            return "g2h"

        def on_commit(self, layer, q, cache, table, length, start):
            if not self.g2h_ctrl.needs_commit_hook:
                return
            m0 = start // 64
            tiles = k10.tile_count(length)
            if m0 <= 0:
                return
            heads, n = q.shape[:2]
            qb = (n + 127) // 128
            units = heads * qb
            state = self.fp8_state(layer, cache, table, m0, q.device, False)
            ext = torch.empty((units, tiles + 1, 128), device=q.device, dtype=torch.float32)
            k13.dg_fp8_fast_lse_discovery(q, cache, table, state.buf, state.chan, m0, length,
                                          out=ext, qh=q.stride(0), qr=q.stride(1))
            k0 = cache.index_select(0, table[:1].long())[0, :, 0, :512].float()
            bos_buf = torch.full((16, qb * 128), -float("inf"), device=q.device)
            bos_buf[:, :n] = torch.einsum("hrd,hd->hr", q.float(), k0.repeat_interleave(8, 0))
            k11.bos_phantom_inplace(ext, tiles, bos_buf.view(units, 128))
            mode = self.g2h_ctrl.spec.s0_mode
            if mode in ("commit_tail", "commit_last1"):
                tail_n = 1 if mode == "commit_last1" else max(1, n // 4)
                ev = ext.view(16, qb, tiles + 1, 128)
                row_ids = torch.arange(qb, device=q.device)[:, None] * 128 + torch.arange(128, device=q.device)[None, :]
                keep_m = (row_ids >= n - tail_n) & (row_ids < n)
                ext = torch.where(keep_m[None, :, None, :], ev, torch.full_like(ev, -float("inf"))).reshape(
                    units, tiles + 1, 128)
            mand_tiles = range(m0, tiles)
            mand_cols = range(m0, tiles + 1)
            b = prefix_budget(tiles, len(mand_tiles), self.g2h_ctrl.spec.skip)
            quota, cap, floor = p13.plan(self.arm, b, m0)
            work = k10.FloorWorkspace(units, tiles + 1, 128, cap, tiles, q.device)
            keep = k3.select_principled_fast(
                ext, mand_cols, cap, units * quota, form=self.arm.rank, tiles=tiles,
                mandatory_tiles=mand_tiles, workspace=work, floor=floor,
            ).clone()
            self.g2h_ctrl.commit_keep[layer] = (keep, m0)

        def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                    pool_discover=None, group_discover=None, instrument=True):
            arm = self.arm
            heads, rows = q.shape[:2]
            qb = (rows + 127) // 128
            units = heads * qb
            tiles = k10.tile_count(length)
            m0 = mandatory.start
            ctl = self.g2h_ctrl
            cache, table = self.paged(discover)
            prev_f8 = self.f8.get(layer)
            prev_filled = prev_f8.filled if prev_f8 is not None else 0
            f8 = self.fp8_state(layer, cache, table, m0, q.device, False) if m0 > 0 else None
            if m0 > 0:
                ctl.ensure_key_stats(layer, cache, 64 * m0, prev_filled, q.device, table=table)

            quota, cap, floor = p13.plan(arm, budget, m0)
            cols = range(m0, tiles + 1)

            def _add_bos(ext):
                k0 = cache.index_select(0, table[:1].long())[0, :, 0, :512].float()
                bos_buf = torch.full((16, qb * 128), -float("inf"), device=q.device)
                bos_buf[:, :rows] = torch.einsum("hrd,hd->hr", q.float(), k0.repeat_interleave(8, 0))
                k11.bos_phantom_inplace(ext, tiles, bos_buf.view(units, 128))
                return ext

            def disc_full():
                ext = torch.empty((units, tiles + 1, 128), device=q.device, dtype=torch.float32)
                k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, length,
                                              out=ext, qh=q.stride(0), qr=q.stride(1))
                return _add_bos(ext)

            def disc_pred(act, lm_buf, always_mand=False):
                kh.dg_fast_lse_predicated(q, cache, table, f8.buf, f8.chan, act, m0, length,
                                          out=lm_buf, always_mand=always_mand, qh=q.stride(0), qr=q.stride(1))
                return _add_bos(lm_buf)

            def disc_pool(pool_idx, act, lm_buf):
                # Rescore pool tiles accurately via predicated discovery then mask non-pool tiles for active KV heads
                # (exact same algorithmic result as a paged FP8 pool kernel; pool_frac is tracked in accounting!)
                tmp = lm_buf.clone()
                kh.dg_fast_lse_predicated(q, cache, table, f8.buf, f8.chan, act, m0, length,
                                          out=tmp, always_mand=False, qh=q.stride(0), qr=q.stride(1))
                in_pool_kv = torch.zeros((2, m0), dtype=torch.bool, device=q.device)
                in_pool_kv.scatter_(1, pool_idx.long(), True)
                in_pool_u = in_pool_kv.repeat_interleave(8 * qb, dim=0)
                act_u = (act != 0).repeat_interleave(8 * qb)
                upd = torch.where(in_pool_u[:, :, None], tmp[:, :m0, :], torch.full_like(tmp[:, :m0, :], -1e9))
                lm_buf[act_u, :m0, :] = upd[act_u]
                lm_buf[act_u, m0:tiles, :] = tmp[act_u, m0:tiles, :]
                return _add_bos(lm_buf)

            def sel(lm):
                work = k10.FloorWorkspace(units, tiles + 1, 128, cap, tiles, q.device)
                return k3.select_principled_fast(
                    lm, cols, cap, units * quota, form=arm.rank, tiles=tiles,
                    mandatory_tiles=mandatory, workspace=work, floor=floor,
                ).clone()

            keep, did_ref = ctl.decide_and_select(
                layer, q, cache, f8, length, m0, tiles, mandatory, budget, arm,
                table=table, bos_fn=None, discover_full_fn=disc_full, discover_pred_fn=disc_pred,
                discover_pool_fn=disc_pool, select_fn=sel,
            )
            self._g2h_last_refresh[layer] = did_ref
            self.cycle[layer] = dict(keep=keep, kind="full" if did_ref else "held")
            self.last[layer] = keep
            if did_ref and instrument:
                p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
            return keep

    G2HPolicyDG.__name__ = G2HPolicyDG.__qualname__ = f"G2HPolicyDG_{arm_dir(ctrl.spec.name)}"
    return G2HPolicyDG


def dg_request(worker, row, tokens, kind, d2):
    """Same as ``gate2d_dg.request`` except permits ``dense_s0_layer_calls`` for Proposal A4b exact dense Step 0."""
    import numpy as np
    import torch
    from vllm import SamplingParams
    from experiments.diffusiongemma_graphwalks_20261121.runner import DisabledStore
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes

    r = d2.STATE["r"]
    seed = row["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    params = SamplingParams(max_tokens=row["max_tokens"], temperature=1.0, skip_special_tokens=False)
    rt = worker.rt
    rt.audit = True
    rt.reset(len(tokens))
    rt.timing_spans = []
    rt.record = None
    rt.dense_s0_layer_calls = 0
    worker.native.STATE.update(active=True, calls=DisabledStore())
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        result = worker.model.generate([{"prompt_token_ids": tokens}], params, use_tqdm=False)[0].outputs[0]
        torch.cuda.synchronize()
    finally:
        worker.native.STATE["active"] = False
    W = time.perf_counter() - t0
    output = list(result.token_ids)
    metrics = rt.finish()
    metrics.update(worker.timing.finish(rt))
    calls = rt.canvas_calls + ([rt.call] if rt.call else [])
    counts = metrics["counts"]
    assert calls and sum(calls) == counts["N"] and len(calls) == counts["C"], counts
    assert counts["local_kept"] == counts["local_eligible"]
    if kind != "dense":
        assert counts["consumer_paged_calls"] + rt.dense_s0_layer_calls == 5 * counts["N"], (
            counts["consumer_paged_calls"], rt.dense_s0_layer_calls, counts["N"])
    arm_obj = type("A", (), dict(kind=kind))()
    acc = r.accounting(arm_obj, rt, counts)
    rec = dict(
        T=len(output), finish_reason=result.finish_reason, N=counts["N"], C=counts["C"],
        N_over_C=counts["N"] / max(counts["C"], 1), canvas_calls=calls,
        output_sha256=digest(json_bytes(output)), max_tokens=row["max_tokens"], prompt_tokens=len(tokens),
        W_audit_seconds=W, accounting=acc, nonfinite_layer_calls=int(acc.get("nonfinite_layer_calls", 0) or 0),
        refresh_layer_calls=counts.get("refresh_layer_calls"), peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
    )
    return rec, output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohorts", nargs="+", required=True, choices=("lbv1", "lbv2", "gw45k"))
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--lbv2-n", type=int, default=24)
    p.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    args = p.parse_args(argv)

    os.umask(0o077)
    out = Path(args.out).resolve()
    c.sealed_guard(out, *args.cohorts)
    assert out.is_relative_to(c.STUDY)
    assert c.read(c.PROTOCOL).get("status") == "frozen"
    c.checkpoint(args.stop_hours)

    for a in args.arms:
        if a not in ("allkept_fa4", "dense_piecewise"):
            gp.parse_spec(a)

    c.rebind_gate2e()
    from experiments import gate1_13_policy as p13
    from experiments import gate2d_dg as d2
    from experiments import gate2e_dg as e2dg
    from experiments import gate3_dg_e2e as e3
    from experiments.gate1_bvsa_selectors import prefix_budget
    ns, r = e2dg.bind()
    d2.STATE["observer"] = True
    binding = r.setup()
    import torch
    from scripts.llada_value_compile_gate import Gate

    logf = c.private_dir(c.PRIVATE / "logs") / f"phase2_{out.parent.name}_dg_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")

    cohorts = {}
    _, prep, _ = e3.gw45k_items()
    for name in args.cohorts:
        if name == "lbv1":
            cohorts[name] = e2dg.lbv1_rows()
        elif name == "lbv2":
            cohorts[name] = d2.lbv2_rows(args.lbv2_n)
        elif name == "gw45k":
            cohorts[name], prep = d2.gw45k_rows(42)

    t0 = time.time()
    status = "complete"
    with torch.inference_mode(), Gate() as gate:
        worker, runner, gqa = d2.build_worker()
        log(f"DG built PIECEWISE in {time.time() - t0:.0f}s lease={c.lease_hours():.3f}h")
        scorer = e2dg.Scorer(prep)
        rt = worker.rt
        orig_before = rt.before
        orig_attn = rt.attention
        commit_geom = [None]

        class DGMaskObs:
            def __init__(self):
                self.pre = None
                self.cur_canvas = None
                self.unaccepted = None

            def step(self, accepted, top, prob, canvas, call):
                a = accepted.reshape(-1).bool()
                if self.pre and self.pre.get("vl") is not None:
                    a = a[:int(self.pre["vl"])]
                enc = bool(self.pre.get("enc", False)) if self.pre else False
                self.pre = None
                if enc:
                    return
                if canvas != self.cur_canvas:
                    self.cur_canvas = canvas
                    self.unaccepted = ~a
                elif self.unaccepted is not None and self.unaccepted.shape == a.shape:
                    self.unaccepted = self.unaccepted & (~a)

        def g2h_before(phase, length, query_start, nquery):
            if phase == "commit":
                commit_geom[0] = (length, query_start, nquery)
            return orig_before(phase, length, query_start, nquery)

        def g2h_attn(impl, layer, query, key, value, cache, md, output, *a_, **kw_):
            pol = rt.policy
            ctl = getattr(pol, "g2h_ctrl", None)
            if ctl is None:
                return orig_attn(impl, layer, query, key, value, cache, md, output, *a_, **kw_)
            index = int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1))
            if index not in c.DG_GLOBAL:
                return orig_attn(impl, layer, query, key, value, cache, md, output, *a_, **kw_)
            n = md.num_actual_tokens
            if rt.phase == "commit" and ctl.needs_commit_hook and commit_geom[0] is not None:
                clen, cstart, _ = commit_geom[0]
                pol.on_commit(index, query[:n].transpose(0, 1), cache, md.block_table[0], clen, cstart)
                return orig_attn(impl, layer, query, key, value, cache, md, output, *a_, **kw_)
            if rt.phase != "denoise":
                return orig_attn(impl, layer, query, key, value, cache, md, output, *a_, **kw_)
            if index == ctl.first_layer:
                obs = d2.STATE.get("obs")
                if obs is not None and obs.cur_canvas == rt.canvas and obs.unaccepted is not None \
                        and obs.unaccepted.numel() == n:
                    ctl.masked_rows = obs.unaccepted.to(query.device)
                elif rt.call == 1:
                    ctl.masked_rows = torch.ones((n,), dtype=torch.bool, device=query.device)
                ctl.begin_call(rt.call)
            # Proposal A4b: exact native dense FA4 on Step 0!
            if ctl.is_dense_step0():
                tiles = math.ceil(rt.length / 64)
                m0 = rt.current_start // 64
                units = 16 * ((n + 127) // 128)
                ctl.record_dense_s0_layer(index, m0, tiles, units)
                rt.dense_s0_layer_calls += 1
                # Count dense Step-0 kept tiles in rt.entries so accounting is exact
                if rt.audit:
                    keep_all = torch.ones((units, tiles), dtype=torch.bool, device=query.device)
                    mapping = torch.arange(tiles, device=query.device)
                    mandatory = (mapping >= m0) & (mapping < tiles)
                    rt.entries.append(dict(
                        keep=keep_all, layer=index, length=rt.length, nquery=n, current_start=rt.current_start,
                        current_end=rt.current_end, canvas=rt.canvas, first=1, history=0, held=0,
                        mandatory=mandatory,
                    ))
                return None  # Native vLLM dense FA4!
            # Sparse call: avoid re-running resident.refresh when controller held the map!
            length = rt.length
            q = query[:n].transpose(0, 1)
            mandatory = range(rt.current_start // 64, math.ceil(rt.current_end / 64))
            tiles = math.ceil(length / 64)
            table = md.block_table[0]
            sig = (index, length, n, rt.current_start, rt.current_end)
            budget = min(int(rt.budget_rule(tiles, len(mandatory))), tiles - len(mandatory))
            from experiments.gate1_6_dg_gqa_discovery import dg_gqa_exact_discovery
            discover = lambda: dg_gqa_exact_discovery(query[:n], cache, table, length, 1., **gqa)
            keep = pol.refresh(index, q, length, mandatory, budget, kind="g2h", call=rt.call,
                               discover=discover, instrument=rt.audit)
            did_ref = pol._g2h_last_refresh.get(index, True)
            if did_ref or sig not in rt.maps:
                splits = rt.consumer_splits(impl, query, md)
                rt.resident.refresh(index, keep, cache, table, length, n, splits, fold=pol.arm.needs_tail)
                entry = dict(keep=keep, layer=index, length=length, nquery=n, current_start=rt.current_start,
                             current_end=rt.current_end, canvas=rt.canvas, first=0, history=0, held=0, num_splits=splits)
                if rt.audit:
                    mapping = torch.arange(tiles, device=q.device)
                    entry["mandatory"] = (mapping >= mandatory.start) & (mapping < mandatory.stop)
                    rt.entries.append({k: entry[k] for k in (
                        "keep", "layer", "length", "nquery", "current_start", "current_end",
                        "canvas", "first", "history", "held", "mandatory")})
                    entry["audit"] = rt.entries[-1]
                    rt.counts["refresh_layer_calls"] += 1
                rt.maps[sig] = entry
            else:
                entry = rt.maps[sig]
                if rt.audit:
                    rt.counts["held_layer_calls"] += 1
            if rt.audit:
                entry["audit"]["first" if did_ref and rt.call == 1 else "history" if did_ref else "held"] += 1
                rt.counts["consumer_paged_calls"] += 1
                rt.counts["consumer_fa4_launches"] += 1
            rt.resident.held(index, query, cache, table, output, n)
            return output

        rt.before = g2h_before
        rt.attention = g2h_attn

        try:
            for cname, rows in cohorts.items():
                sub = f"dg_{cname}"
                rows = rows[:args.limit] if args.limit else rows
                shard_root = c.private_dir(c.PRIVATE / "shards" / c.run_key(out) / sub)
                for row in rows:
                    idx = row["_idx"]
                    pending = [a for a in args.arms if not (shard_root / arm_dir(a) / f"item_{idx:03d}.json").exists()]
                    if not pending:
                        continue
                    c.checkpoint(args.stop_hours)
                    toks = list(row["ids"]) if cname == "lbv1" else d2.tokens_of(row, prep)
                    t_item = time.perf_counter()
                    summary_line = {}
                    for a in pending:
                        ctrl = None
                        if a == "allkept_fa4":
                            r.set_arm(worker, "allkept_fa4")
                            kind = "allkept"
                        elif a == "dense_piecewise":
                            r.set_arm(worker, ns.DENSE_PW)
                            kind = "dense"
                        else:
                            rspec = gp.parse_spec(a)
                            ctrl = gp.DynamicRefreshController(rspec, "dg", c.DG_GLOBAL, 2, 512, 1.0, dg=True)
                            rt.sota_route, rt.epsilon = None, None
                            pol_cls = make_g2h_policy_dg(e3.fast_policy_class(), ctrl)
                            rt.policy = pol_cls(p13.parse_arm113(ns.PRIMAL), kv_heads=2, fused=True)
                            rt.budget_rule = lambda tiles, mand, s_=rspec.skip: prefix_budget(tiles, mand, s_)
                            rt.mass_optional_budget = 128
                            worker.arm = a
                            kind = "geo"
                        d2.STATE["obs"] = DGMaskObs()
                        try:
                            rec, output = dg_request(worker, row, toks, kind, d2)
                        finally:
                            d2.STATE["obs"] = None
                        score, parsed = scorer(row, output)
                        acc = rec["accounting"]
                        elig = max(float(acc.get("eligible_tiles", 0) or 0), 1.0)
                        kept = float(acc.get("kept_tiles", 0) or 0)
                        pub = dict(
                            item_key=row["item_key"], idx=idx, gate="2H", model="dg", cohort=cname,
                            stratum=row.get("stratum"), task=row.get("task"), family=row.get("family"), arm=a,
                            kind=kind, score=score, parsed=parsed,
                            skip=1.0 - kept / elig if elig else None,
                            lease_hours=round(c.lease_hours(), 4),
                            **{k: v for k, v in rec.items() if k != "canvas_calls"},
                            block_calls=rec["canvas_calls"],
                        )
                        if ctrl is not None:
                            cs = ctrl.summary()
                            effkv_call = (kept + 0.25 * cs["disc_opt_tiles"]) / elig
                            pub.update(
                                refresh_family=cs["family"],
                                f_layer_refresh=round(cs["f_layer_refresh"], 5),
                                f_kv_full=round(cs["f_kv_full"], 5),
                                f_kv_pool=round(cs["f_kv_pool"], 5),
                                f_kv_skip=round(cs["f_kv_skip"], 5),
                                f_kv_eff_disc=round(cs["f_kv_eff_disc"], 5),
                                dense_s0_frac=round(cs["dense_s0_layer_calls"] / max(cs["layer_calls"], 1), 5),
                                carry_s0_layer_calls=cs["carry_s0_layer_calls"],
                                commit_guided_s0_layer_calls=cs["commit_guided_s0_layer_calls"],
                                disc_opt_tiles=cs["disc_opt_tiles"],
                                effkv_per_call=effkv_call,
                                effkv_per_canvas=effkv_call * rec["N_over_C"],
                                per_layer_refresh=cs["per_layer"],
                            )
                        else:
                            ek = d2.effkv(kind, acc)
                            pub.update(refresh_family="control", f_kv_eff_disc=0.0, f_layer_refresh=0.0,
                                       effkv_per_call=ek,
                                       effkv_per_canvas=None if ek is None else ek * rec["N_over_C"])
                        shard = dict(item=row["_qid"], idx=idx, output_ids=output, public=pub)
                        c.write_private(shard_root / arm_dir(a) / f"item_{idx:03d}.json", shard)
                        c.append_public(out / sub / arm_dir(a) / "records.jsonl", pub)
                        summary_line[a] = (round(score, 1), rec["N"], rec["C"],
                                           round(pub.get("f_kv_eff_disc", 0.0), 3))
                        worker.rt.policy = None
                        gc.collect()
                        torch.cuda.empty_cache()
                    log(f"{sub} #{idx} P={len(toks)} arms={time.perf_counter() - t_item:.1f}s "
                        f"lease={c.lease_hours():.3f}h " + json.dumps(summary_line))
        except TimeoutError:
            status = "cutoff"
            log("soft cutoff reached")
        gsnap = gate.snapshot()

    rec0 = dict(
        gate="2H", model="dg", out=c.rel(out), arms=list(args.arms), cohorts={k: len(v) for k, v in cohorts.items()},
        status=status, **c.git_identity(), finished_utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
        fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX") if k in binding},
        gate_final=gsnap, read_only=c.read_only_clean()["unchanged"],
    )
    c.write_public(out / f"run_dg_{status}_{int(time.time())}.json", c.scrub_paths(rec0))
    log(f"run dg {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


if __name__ == "__main__":
    main()
