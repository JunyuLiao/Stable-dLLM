"""Gate 2H (D-090) Phase 3: Locked-clock 1755 MHz CUDA-graphed H100 E2E timing for surviving Path A mechanisms.

Measures attention-module, per-step, per-block (``Commit + N/C * denoise``), and total-request latency ``W`` on:
* SDAR-8B-Chat-b32 (36 layers): ``{1, 4, 8} x {16K, 32K}``
* LLaDA2.2-mini (20 layers): ``{4, 8} x {16K, 32K}`` and ``4 x 128K``
* DiffusionGemma-26B-A4B (5 GLOBAL layers): ``1 x {32K, 64K, 128K}``

Strict fairness invariants (D-090):
1. Locks H100 SM clock to ``1755 MHz`` and resets clocks (``-rgc``) on exit.
2. Uses ``Gate()`` to assert **0 timed CUDA graph captures and 0 timed compiles**.
3. Evaluates every A4b fused-commit sparse mechanism against **BOTH** ``dense_std`` (separate Commit + Dense)
   **AND** ``dense_fused`` (exact fused ``[Commit || Step 0]`` + Dense), plus frozen ``fix@95 (r=4)``.
4. Uses **real measured** ``C``, ``N/C``, per-layer refresh rates, and KV-head skip fractions from Phase 2
   (``per_layer_rates.json``).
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
from experiments import gate2h_common as c  # noqa: E402

DENSE_SPLITS = (1, 2, 4, 8, 16, 32)
FOLD_SPLITS = (1, 2, 4, 8)


def _best_split(cands, gate):
    from experiments.gate3_stage1 import med, time_ops
    s, _, _ = time_ops(cands, 5, 6, gate, seed=31)
    ms = {k: med(v) for k, v in s.items()}
    best = min(ms, key=ms.get)
    return int(best[1:])


def _make_pred_layer_fn(ls, m0, cons, maps, active_per_layer, fine_cfg, *, include_drift=True, pool_frac=0.0):
    """Build a 36L/20L attention closure for CUDA-graphed timing of A1 predicated refresh or A3 pool refresh.

    Uses the exact same adopted ``primal_plan`` + ``select_principled_fast(..., batch=ls.batch, total=ls.NH*quota)``
    path as frozen ``layer_refresh_fn`` so discovery + drift overhead are compared apples-to-apples against ``ref95``.
    """
    import torch
    from experiments import gate3_kernels as k3
    from experiments import gate2h_kernels as kh
    from experiments.gate1_18_screen import primal_plan

    U, KV, T, L, D, NKV = ls.U, ls.KV, ls.T, ls.L, ls.D, ls.NKV
    must = range(m0, T)
    b = max(1, int(round(float(maps[0][:, :m0].sum()) / U)))
    parm, quota, cap, floor = primal_plan(b, m0, ls.NH)
    total = ls.NH * quota
    work = ls.k10.FloorWorkspace(U, T, 32, cap, T, "cuda")
    if include_drift:
        # A1 caches per-layer log-masses so inactive KV heads reuse their previous scores
        lms = [torch.zeros((U, T, 32), device="cuda", dtype=torch.float32) for _ in range(L)]
    else:
        # Pure A3 periodic pool refresh overwrites pool slots on a shared scratch buffer (same L2 footprint as ref95)
        lm_shared = torch.full((U, T, 32), -1e9, device="cuda", dtype=torch.float32)
        lms = [lm_shared] * L
    q_refs = [ls.qs.contiguous().clone() for _ in range(L)]
    kstats = [(ls.f8[l].chan * 448.0).contiguous() for l in range(L)]
    req_act = torch.zeros((ls.batch,), dtype=torch.int32, device="cuda")
    drift_out = torch.empty((KV,), dtype=torch.float32, device="cuda")
    acts = []
    act_tmps = []
    pools = []
    mp = max(1, min(m0, math.ceil(pool_frac * m0))) if pool_frac > 0 else 0
    for l in range(L):
        fr = float(active_per_layer[l])
        n_act = int(round(fr * KV))
        a = torch.zeros((KV,), dtype=torch.int8, device="cuda")
        if n_act > 0:
            a[:n_act] = 1
        acts.append(a)
        act_tmps.append(torch.empty_like(a))
        if mp > 0:
            pools.append(torch.arange(mp, dtype=torch.int32, device="cuda")[None].expand(KV, mp).contiguous())
    maps_dev = [m.cuda().contiguous() for m in maps]

    def fn(l, q, k, v):
        if include_drift:
            kh.kv_drift_predicate(q, q_refs[l], kstats[l], ls.scale, 1e9, nkv_per_req=NKV,
                                  metric="rms", agg="mean", update_ref=False,
                                  active=act_tmps[l], req_active=req_act, drift_out=drift_out)
        fr = float(active_per_layer[l])
        if fr > 0.0:
            if mp > 0:
                kh.fast_lse_pool(q, k, ls.f8[l].buf, ls.f8[l].chan, pools[l], ls.scale, m0, ls.length,
                                 out=lms[l], active=acts[l] if fr < 1.0 else None)
            else:
                kh.fast_lse_predicated(q, k, ls.f8[l].buf, ls.f8[l].chan, acts[l], ls.scale, m0, ls.length,
                                       out=lms[l], cfg=fine_cfg)
            k3.select_principled_fast(
                lms[l], must, cap, total, workspace=work, q=q, k=k, form=parm.rank,
                tiles=T, mandatory_tiles=must, batch=ls.batch, bos=parm.bos, scale=ls.scale,
                units_per_kv=ls.NH // NKV, floor=floor,
            )
            cons[l].pack(maps_dev[l])
        return cons[l](q, k, v)

    return fn


def _bench_geom_sdar_llada(eng, make_step, model, batch, length, rates_list, args, gate):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_18_e2e as g18e
    from experiments import gate3_e2e_suite as es
    from experiments import gate2h_kernels as kh
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_bvsa_selectors import prefix_budget
    from experiments.gate2e_e2e import layer_refresh_fn
    from experiments.gate2h_phase1_bench import make_sdar_fused_step, make_llada_fused_step
    from experiments.gate3_stage1 import med, time_ops

    c.checkpoint()
    key = f"{batch}x{length}"
    ls_full = es.Layerset(model, batch, length + 32)
    T = math.ceil(length / 64)
    m0 = T - 1
    K_ext, V_ext = ls_full.K, ls_full.V
    K = [k[:, :length] for k in K_ext]
    V = [v[:, :length] for v in V_ext]
    U, KV, L, D, NKV = ls_full.U, ls_full.KV, ls_full.L, ls_full.D, ls_full.NKV
    qs = ls_full.qs
    f8 = [ls_full.k10.FP8Keys(KV, length + 64, D, "cuda").extend(K[l], 64 * m0) for l in range(L)]

    class _LSView:
        pass
    ls = _LSView()
    ls.model, ls.batch, ls.length, ls.NH, ls.NKV, ls.L, ls.D, ls.BLOCK = (
        model, batch, length, ls_full.NH, NKV, L, D, ls_full.BLOCK)
    ls.T, ls.U, ls.KV, ls.scale, ls.K, ls.V, ls.qs, ls.k10, ls.f8, ls.gen = (
        T, U, KV, ls_full.scale, K, V, qs, ls_full.k10, f8, ls_full.gen)

    q64 = torch.randn((U, 64, D), device="cuda", dtype=torch.bfloat16, generator=ls.gen) * 3
    ds = _best_split({f"s{s}": (lambda op=k8.SplitDenseFused(U, KV, length, s, ls.scale, "cuda"): op(qs, K[0], V[0]))
                      for s in DENSE_SPLITS}, gate)
    fs = _best_split({f"s{s}": (lambda op=kh.FusedCommitStep0Attn(U, KV, length + 32, s, ls.scale, "cuda"):
                                op(q64, K_ext[0], V_ext[0])) for s in DENSE_SPLITS}, gate)
    b95 = prefix_budget(T, 1, 0.95)
    cgen = torch.Generator().manual_seed(29)
    maps95 = g18e.synthetic_maps(U, T, m0, L, b95, cgen)
    fold_cands = {}
    for s in FOLD_SPLITS:
        cc = k8.FoldedSparse(U, T, s, ls.scale, "cuda", bos=True)
        cc.pack(maps95[0])
        fold_cands[f"s{s}"] = (lambda cc=cc: cc(qs, K[0], V[0]))
    p95s = _best_split(fold_cands, gate)
    del fold_cands
    torch.cuda.empty_cache()

    dense_op = k8.SplitDenseFused(U, KV, length, ds, ls.scale, "cuda")
    fused_op = kh.FusedCommitStep0Attn(U, KV, length + 32, fs, ls.scale, "cuda")
    cons95 = []
    for l in range(L):
        cc = k8.FoldedSparse(U, T, p95s, ls.scale, "cuda", bos=True)
        cc.pack(maps95[l])
        cons95.append(cc)

    fine_cfg = kh.predicated_lse_launch(KV, T)
    ref95_fn, _ = layer_refresh_fn(ls, m0, cons95, maps95)
    held95_fn = lambda l, q, k, v: cons95[l](q, k, v)
    dense_fn = lambda l, q, k, v: dense_op(q, k, v)
    fused_fn = lambda l, q, k, v: fused_op(q, k, v)

    # Path A primitive step variants (all CUDA-graphed!)
    a1_skip_fn = _make_pred_layer_fn(ls, m0, cons95, maps95, [0.0] * L, fine_cfg, include_drift=True, pool_frac=0.0)
    a1_p25_fn = _make_pred_layer_fn(ls, m0, cons95, maps95, [0.25] * L, fine_cfg, include_drift=True, pool_frac=0.0)
    a1_p50_fn = _make_pred_layer_fn(ls, m0, cons95, maps95, [0.50] * L, fine_cfg, include_drift=True, pool_frac=0.0)
    a3_pool20_fn = _make_pred_layer_fn(ls, m0, cons95, maps95, [1.0] * L, fine_cfg, include_drift=False, pool_frac=0.20)
    a1_a3_p25_fn = _make_pred_layer_fn(ls, m0, cons95, maps95, [0.25] * L, fine_cfg, include_drift=True, pool_frac=0.20)

    ids32 = torch.randint(1000, 150000, (batch, 32), device="cuda", generator=ls.gen)
    ids64 = torch.randint(1000, 150000, (batch, 64), device="cuda", generator=ls.gen)
    if model == "llada":
        eng.route_mode = "native"

    def _mk(fn):
        st, sid = make_step(batch, length, K, V, fn)
        sid.copy_(ids32)
        return st

    st_dense = _mk(dense_fn)
    st_held = _mk(held95_fn)
    st_ref = _mk(ref95_fn)
    st_a1_0 = _mk(a1_skip_fn)
    st_a1_25 = _mk(a1_p25_fn)
    st_a1_50 = _mk(a1_p50_fn)
    st_a3_20 = _mk(a3_pool20_fn)
    st_a1a3_25 = _mk(a1_a3_p25_fn)

    if model == "sdar":
        st_fused, sid_f = make_sdar_fused_step(eng, batch, length + 32, K_ext, V_ext, fused_fn)
        hid32 = torch.randn((batch, 32, eng.model.config.hidden_size), device="cuda", dtype=torch.bfloat16)
        lmhead_op = lambda: eng.model.lm_head(eng.core.norm(hid32))
    else:
        st_fused, sid_f = make_llada_fused_step(eng, batch, length + 32, K_ext, V_ext, fused_fn)
        from experiments.gate1_10_batched_e2e import rms
        hid32 = torch.randn((batch * 32, eng.norm.shape[0]), device="cuda", dtype=torch.bfloat16)
        lmhead_op = lambda: rms(hid32, eng.norm) @ eng.lm.T
    sid_f.copy_(ids64)
    commits = [_commit_op(ls.f8[l], K[l], 64 * m0 - 64, 64 * m0 - 32) for l in range(L)]

    ops = {
        "step_dense32": st_dense,
        "step_held95": st_held,
        "step_ref95": st_ref,
        "step_fused64": st_fused,
        "step_a1_0": st_a1_0,
        "step_a1_25": st_a1_25,
        "step_a1_50": st_a1_50,
        "step_a3_p20": st_a3_20,
        "step_a1a3_25": st_a1a3_25,
        "attn_dense32": lambda: [dense_fn(l, qs, K[l], V[l]) for l in range(L)][-1],
        "attn_held95": lambda: [held95_fn(l, qs, K[l], V[l]) for l in range(L)][-1],
        "attn_ref95": lambda: [ref95_fn(l, qs, K[l], V[l]) for l in range(L)][-1],
        "attn_fused64": lambda: [fused_fn(l, q64, K_ext[l], V_ext[l]) for l in range(L)][-1],
        "attn_a1_0": lambda: [a1_skip_fn(l, qs, K[l], V[l]) for l in range(L)][-1],
        "attn_a1_25": lambda: [a1_p25_fn(l, qs, K[l], V[l]) for l in range(L)][-1],
        "attn_a3_p20": lambda: [a3_pool20_fn(l, qs, K[l], V[l]) for l in range(L)][-1],
        "lmhead32": lmhead_op,
        "fp8_commit": lambda: [cm() for cm in commits][-1],
    }

    samples, _, _ = time_ops(ops, args.rounds, args.repeats, gate, seed=batch * 3001 + length + 17)
    ms = {k: med(v) / 1e3 for k, v in samples.items()}

    commit_dense = ms["step_dense32"] - ms["lmhead32"]
    fp8_c = ms["fp8_commit"]

    def interp_a1(f_kv_mid, pool_frac=0.0):
        """Conservative piecewise-linear interpolation of per-step cost given mid-block KV refresh fraction."""
        f = max(0.0, min(1.0, float(f_kv_mid)))
        if pool_frac > 0:
            if f <= 0.25:
                return ms["step_a1_0"] + (f / 0.25) * (ms["step_a1a3_25"] - ms["step_a1_0"])
            return ms["step_a1a3_25"] + ((f - 0.25) / 0.75) * (ms["step_a3_p20"] - ms["step_a1a3_25"])
        if f <= 0.25:
            return ms["step_a1_0"] + (f / 0.25) * (ms["step_a1_25"] - ms["step_a1_0"])
        if f <= 0.50:
            return ms["step_a1_25"] + ((f - 0.25) / 0.25) * (ms["step_a1_50"] - ms["step_a1_25"])
        return ms["step_a1_50"] + ((f - 0.50) / 0.50) * (ms["step_ref95"] - ms["step_a1_50"])

    out_rows = []
    # Emit raw step/attn primitive row
    out_rows.append(dict(
        row_type="primitives", model=model, config=key, batch=batch, length=length, cohort="primitives", arm="primitives",
        dense_split=ds, fused_split=fs, p95_split=p95s, fine_tpp=fine_cfg["tpp"],
        attn_dense32_ms=round(ms["attn_dense32"], 4), attn_held95_ms=round(ms["attn_held95"], 4),
        attn_ref95_ms=round(ms["attn_ref95"], 4), attn_fused64_ms=round(ms["attn_fused64"], 4),
        attn_a1_0_ms=round(ms["attn_a1_0"], 4), attn_a1_25_ms=round(ms["attn_a1_25"], 4),
        attn_a3_p20_ms=round(ms["attn_a3_p20"], 4),
        step_dense32_ms=round(ms["step_dense32"], 4), step_held95_ms=round(ms["step_held95"], 4),
        step_ref95_ms=round(ms["step_ref95"], 4), step_fused64_ms=round(ms["step_fused64"], 4),
        step_a1_0_ms=round(ms["step_a1_0"], 4), step_a1_25_ms=round(ms["step_a1_25"], 4),
        step_a1_50_ms=round(ms["step_a1_50"], 4), step_a3_p20_ms=round(ms["step_a3_p20"], 4),
        step_a1a3_25_ms=round(ms["step_a1a3_25"], 4),
        commit_dense_ms=round(commit_dense, 4), fp8_commit_ms=round(fp8_c, 4), lmhead32_ms=round(ms["lmhead32"], 4),
    ))

    # Compute real-rate E2E block & request latency for every measured Phase 2 (cohort, arm) of this model!
    # Group by cohort so every arm is compared against BOTH dense_std AND dense_fused using dense/allkept N/C!
    by_cohort = {}
    for entry in rates_list:
        if entry["model"] == model:
            by_cohort.setdefault(entry["cohort"], {})[entry["arm"]] = entry

    for cohort, arm_map in sorted(by_cohort.items()):
        # Reference C and N/C for dense baselines: use fix@95's matched cohort C and N/C (or allkept_fa4 if present)
        ref_d = arm_map.get("allkept_fa4") or arm_map.get("fix@95")
        if ref_d is None:
            continue
        C_ref = float(ref_d["C"])
        noc_ref = float(ref_d["N_over_C"])
        N_ref = float(ref_d["N"])
        # Standard dense: C * Commit + N * step_dense32  (note: last block commit omitted or 1 commit per block;
        # standard convention: (C - 1) inter-block commits + 1 final? Use C_ref blocks: (C-1) inter-block transitions
        # where A4b fuses Commit(c)+Step0(c+1), plus Block 1 [Prefill tail || Step 0(1)] if s0_mode=='dense_all'!)
        # Report BOTH steady-state per-block (Commit + N/C * step) AND total request W_req (with C-1 inter-block
        # commits + Block 1 Step 0)!
        # Steady-state per-block (1 Commit + N/C denoising steps):
        blk_dense_std = commit_dense + noc_ref * ms["step_dense32"]
        blk_dense_fused = ms["step_fused64"] + max(noc_ref - 1.0, 0.0) * ms["step_dense32"]
        W_dense_std = max(C_ref - 1.0, 0.0) * commit_dense + N_ref * ms["step_dense32"]
        # Fused dense fuses all (C - 1) inter-block [Commit(c) || Step 0(c+1)] transitions + Block 1 [Prefill tail || S0]
        # (for strict fairness, give dense_fused the EXACT same fusion scope as a4b:all — all C blocks fused!)
        W_dense_fused_all = C_ref * ms["step_fused64"] - commit_dense + max(N_ref - C_ref, 0.0) * ms["step_dense32"]
        W_dense_fused_c2 = max(C_ref - 1.0, 0.0) * ms["step_fused64"] + ms["step_dense32"] + max(N_ref - C_ref, 0.0) * ms["step_dense32"]

        fix_rec = arm_map.get("fix@95")
        blk_fix95 = None
        W_fix95 = None
        if fix_rec is not None:
            f_fix = float(fix_rec["f_kv_eff_disc"])
            noc_f = float(fix_rec["N_over_C"])
            C_f = float(fix_rec["C"])
            N_f = float(fix_rec["N"])
            step_fix = (1.0 - f_fix) * ms["step_held95"] + f_fix * ms["step_ref95"]
            blk_fix95 = commit_dense + fp8_c + noc_f * step_fix
            W_fix95 = max(C_f - 1.0, 0.0) * (commit_dense + fp8_c) + N_f * step_fix

        for arm, rec in sorted(arm_map.items()):
            C_a = float(rec["C"])
            noc_a = float(rec["N_over_C"])
            N_a = float(rec["N"])
            f_full = float(rec.get("f_kv_full") or 0.0)
            f_pool = float(rec.get("f_kv_pool") or 0.0)
            f_eff = float(rec.get("f_kv_eff_disc") or 0.0)
            ds0 = float(rec.get("dense_s0_frac") or 0.0)

            if arm in ("allkept_fa4", "native_dense"):
                continue
            elif arm.startswith("fix@"):
                step_a = (1.0 - f_eff) * ms["step_held95"] + f_eff * ms["step_ref95"]
                blk_a = commit_dense + fp8_c + noc_a * step_a
                W_a = max(C_a - 1.0, 0.0) * (commit_dense + fp8_c) + N_a * step_a
                uses_fusion = False
            elif arm.startswith("a4b:"):
                uses_fusion = True
                # Step 0 is fused into step_fused64! Step 1 is full ref95; remaining (noc_a - 2) steps use mid-block
                rem_steps = max(noc_a - 2.0, 0.0)
                if ":rinf" in arm:
                    step_mid = ms["step_held95"]
                elif ":p20_" in arm or ":p15_" in arm or ":p25_" in arm:
                    # mid-block periodic pool refresh
                    f_mid_pool = (f_pool * noc_a) / max(rem_steps, 1e-6) if rem_steps > 0 else 0.0
                    f_mid_pool = min(1.0, max(0.0, f_mid_pool))
                    step_mid = (1.0 - f_mid_pool) * ms["step_held95"] + f_mid_pool * ms["step_a3_p20"]
                elif "a1_" in arm:
                    # mid-block A1 predicated refresh (subtract 1.0 full Step-1 discovery per block!)
                    f_mid = max(0.0, (f_full * noc_a - 1.0) / max(rem_steps, 1e-6)) if rem_steps > 0 else 0.0
                    has_pool = ("_p20" in arm or "_p15" in arm or "_p25" in arm)
                    if has_pool:
                        f_mid_tot = max(0.0, ((f_full + f_pool) * noc_a - 1.0) / max(rem_steps, 1e-6)) if rem_steps > 0 else 0.0
                        step_mid = interp_a1(f_mid_tot, pool_frac=0.20)
                    else:
                        step_mid = interp_a1(f_mid, pool_frac=0.0)
                else:
                    # fixed r4/r8 after Step 1
                    f_mid = max(0.0, (f_full * noc_a - 1.0) / max(rem_steps, 1e-6)) if rem_steps > 0 else 0.0
                    step_mid = (1.0 - min(1.0, f_mid)) * ms["step_held95"] + min(1.0, f_mid) * ms["step_ref95"]
                s1_steps = min(max(noc_a - 1.0, 0.0), 1.0)
                blk_a = ms["step_fused64"] + fp8_c + s1_steps * ms["step_ref95"] + rem_steps * step_mid
                # Total request W_a using exact measured full/pool/fused counts (exact on both C=1 and C>1!)
                n_full_a = f_full * N_a
                n_pool_a = f_pool * N_a
                if arm.startswith("a4b:all"):
                    if "a1_" in arm:
                        W_a = C_a * (ms["step_fused64"] + fp8_c) - (commit_dense + fp8_c) + \
                              C_a * (s1_steps * ms["step_ref95"] + rem_steps * step_mid)
                    else:
                        n_held_a = max(N_a - C_a - n_full_a - n_pool_a, 0.0)
                        W_a = max(C_a - 1.0, 0.0) * (ms["step_fused64"] + fp8_c) + \
                              (ms["step_fused64"] - commit_dense) + \
                              n_full_a * ms["step_ref95"] + n_pool_a * ms["step_a3_p20"] + n_held_a * ms["step_held95"]
                else:
                    # c2 only: Block 1 runs normal Step 0 ref95, blocks 2..C fuse Commit+Step0
                    n_fus_a = max(C_a - 1.0, 0.0)
                    if "a1_" in arm:
                        W_a = n_fus_a * (ms["step_fused64"] + fp8_c) + ms["step_ref95"] + \
                              n_fus_a * s1_steps * ms["step_ref95"] + \
                              max(N_a - n_fus_a - 1.0 - n_fus_a * s1_steps, 0.0) * step_mid
                    else:
                        n_held_a = max(N_a - n_fus_a - n_full_a - n_pool_a, 0.0)
                        W_a = n_fus_a * (ms["step_fused64"] + fp8_c) + \
                              n_full_a * ms["step_ref95"] + n_pool_a * ms["step_a3_p20"] + n_held_a * ms["step_held95"]
            elif arm.startswith("a1:"):
                uses_fusion = False
                # Step 0 is full ref95; mid-block (noc_a - 1) steps run A1 drift + predicated fast_lse
                rem_steps = max(noc_a - 1.0, 0.0)
                f_mid = max(0.0, (f_full * noc_a - 1.0) / max(rem_steps, 1e-6)) if rem_steps > 0 else 0.0
                has_pool = ("pool=" in arm or "two=" in arm)
                step_mid = interp_a1(f_mid, pool_frac=0.20 if has_pool else 0.0)
                blk_a = commit_dense + fp8_c + ms["step_ref95"] + rem_steps * step_mid
                W_a = max(C_a - 1.0, 0.0) * (commit_dense + fp8_c) + C_a * (ms["step_ref95"] + rem_steps * step_mid)
            elif arm.startswith("a3:"):
                uses_fusion = False
                n_init = 1.0 if "from0" in arm else 2.0
                rem_steps = max(noc_a - n_init, 0.0)
                f_mid_pool = min(1.0, max(0.0, (f_pool * noc_a) / max(rem_steps, 1e-6))) if rem_steps > 0 else 0.0
                s_init = min(noc_a, n_init) * ms["step_ref95"]
                step_mid = (1.0 - f_mid_pool) * ms["step_held95"] + f_mid_pool * ms["step_a3_p20"]
                blk_a = commit_dense + fp8_c + s_init + rem_steps * step_mid
                W_a = max(C_a - 1.0, 0.0) * (commit_dense + fp8_c) + C_a * (s_init + rem_steps * step_mid)
            elif arm.startswith("a2:"):
                uses_fusion = False
                # Block c>=2 Step 0 carry (held95), Step 1 ref95, rest held/A1
                rem_steps = max(noc_a - 2.0, 0.0)
                step_mid = ms["step_held95"] if ":rinf" in arm else interp_a1(max(0.0, (f_full * noc_a - 1.0) / max(rem_steps, 1e-6)))
                blk_a = commit_dense + fp8_c + ms["step_held95"] + min(max(noc_a - 1.0, 0.0), 1.0) * ms["step_ref95"] + rem_steps * step_mid
                W_a = max(C_a - 1.0, 0.0) * (commit_dense + fp8_c) + C_a * (ms["step_held95"] + min(max(noc_a - 1.0, 0.0), 1.0) * ms["step_ref95"] + rem_steps * step_mid)
            else:
                continue

            W_df_fair = W_dense_fused_all if (uses_fusion and arm.startswith("a4b:all")) else W_dense_fused_c2
            out_rows.append(dict(
                row_type="e2e_arm", model=model, config=key, batch=batch, length=length,
                cohort=cohort, arm=arm, uses_fusion=uses_fusion,
                C=round(C_a, 3), N_over_C=round(noc_a, 3), N=round(N_a, 3),
                f_kv_full=round(f_full, 4), f_kv_pool=round(f_pool, 4), f_kv_eff_disc=round(f_eff, 4),
                block_ms=round(blk_a, 3),
                block_dense_std_ms=round(blk_dense_std, 3),
                block_dense_fused_ms=round(blk_dense_fused, 3),
                block_fix95_ms=round(blk_fix95, 3) if blk_fix95 else None,
                block_speedup_vs_dense_std=round(blk_dense_std / blk_a, 4),
                block_speedup_vs_dense_fused=round(blk_dense_fused / blk_a, 4),
                block_speedup_vs_fix95=round(blk_fix95 / blk_a, 4) if blk_fix95 else None,
                W_req_ms=round(W_a, 2),
                W_dense_std_ms=round(W_dense_std, 2),
                W_dense_fused_ms=round(W_df_fair, 2),
                W_fix95_ms=round(W_fix95, 2) if W_fix95 else None,
                W_speedup_vs_dense_std=round(W_dense_std / W_a, 4),
                W_speedup_vs_dense_fused=round(W_df_fair / W_a, 4),
                W_speedup_vs_fix95=round(W_fix95 / W_a, 4) if W_fix95 else None,
            ))

    print(f"[Phase3 {model} {key}] dense32={ms['step_dense32']:.2f} held95={ms['step_held95']:.2f} "
          f"ref95={ms['step_ref95']:.2f} fused64={ms['step_fused64']:.2f} | "
          f"a1(0/25/50%)={ms['step_a1_0']:.2f}/{ms['step_a1_25']:.2f}/{ms['step_a1_50']:.2f} "
          f"a3_p20={ms['step_a3_p20']:.2f}ms", flush=True)
    return out_rows


def bench_dg_phase3(rates_list, args, gate):
    import torch
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_10_latency as l10
    from experiments import gate3_dg_e2e as d3
    from experiments import gate3_dg_consumer as dg_c
    from experiments import gate2h_kernels as kh
    from experiments.gate1_bvsa_selectors import prefix_budget
    from experiments.gate3_stage1 import med, time_ops
    from experiments.numerical_qk_reuse import v27_fa4

    d3._paths()
    fa4 = v27_fa4.load()
    rows = []

    by_cohort = {}
    for entry in rates_list:
        if entry["model"] == "dg":
            by_cohort.setdefault(entry["cohort"], {})[entry["arm"]] = entry

    for length in (32768, 65536, 131072):
        c.checkpoint()
        T = math.ceil(length / 64)
        m0 = T - 4
        b95 = prefix_budget(T, 4, 0.95)
        st = d3.State(length, m0)
        maps = d3.primal_maps(st, b95, layers=5)
        res = dg_c.ResidentPagedFA4()
        dev_maps = [m.cuda().contiguous() for m in maps]
        for l, m in enumerate(dev_maps):
            res.refresh(l, m, st.cache, st.table, length, st.n, st.splits)
        sel = st.selector(b95, True)
        q3 = st.q3
        q3_c = q3.contiguous()
        q_ref = q3_c.clone()
        kstat = (st.f8.chan * 448.0).contiguous()
        act0 = torch.zeros((2,), dtype=torch.int8, device="cuda")
        act1 = torch.tensor([1, 0], dtype=torch.int8, device="cuda")
        act2 = torch.ones((2,), dtype=torch.int8, device="cuda")
        act_tmp = torch.empty((2,), dtype=torch.int8, device="cuda")
        req_act = torch.zeros((1,), dtype=torch.int32, device="cuda")
        drift_out = torch.empty((2,), dtype=torch.float32, device="cuda")

        k_pages = st.G.pages[..., :512]
        v_pages = st.G.pages[..., 512:]
        tbl2d = st.table[None]
        q512 = torch.cat([st.query, st.query], dim=0).contiguous()
        k256 = torch.randn((1, 256, 2, 512), device="cuda", dtype=torch.bfloat16)
        v256 = torch.randn((1, 256, 2, 512), device="cuda", dtype=torch.bfloat16)
        cuq512 = torch.tensor([0, 512], dtype=torch.int32, device="cuda")
        commit_op = l10._commit_op(st.f8, st.cache, 64 * m0 - 256, 64 * m0, table=st.table)

        def dense_5g():
            for _ in range(5):
                fa4(st.query, k_pages, v_pages, cu_seqlens_q=st.G.cuq, seqused_k=st.G.seq_lens,
                    max_seqlen_q=256, max_seqlen_k=length, page_table=tbl2d,
                    softmax_scale=1.0, causal=True, dynamic_causal=st.G.dense_flags,
                    pack_gqa=True, num_splits=st.splits)

        def fused512_5g():
            for _ in range(5):
                o_pre, lse_pre, *_ = fa4(q512, k_pages, v_pages, cu_seqlens_q=cuq512, seqused_k=st.G.seq_lens,
                                         max_seqlen_q=512, max_seqlen_k=length, page_table=tbl2d,
                                         softmax_scale=1.0, causal=True, dynamic_causal=st.G.dense_flags,
                                         pack_gqa=True, num_splits=st.splits, return_lse=True)
                o_s, lse_s, *_ = fa4(st.query[None], k256, v256, softmax_scale=1.0, causal=False, return_lse=True)
                lp, ls_ = lse_pre[:, 256:], lse_s[0]
                m_ = torch.maximum(lp, ls_)
                w1 = torch.exp(lp - m_).transpose(0, 1).unsqueeze(-1)
                w2 = torch.exp(ls_ - m_).transpose(0, 1).unsqueeze(-1)
                _ = ((w1 * o_pre[256:].float() + w2 * o_s[0].float()) / (w1 + w2)).to(torch.bfloat16)

        def held_5g():
            for l in range(5):
                res.held(l, st.query, st.cache, st.table, st.output, st.n)

        def ref_5g():
            for l in range(5):
                st.discover()
                sel(st.ext)
                res.refresh(l, dev_maps[l], st.cache, st.table, length, st.n, st.splits)
                res.held(l, st.query, st.cache, st.table, st.output, st.n)

        def pred_5g(act_t, do_sel):
            for l in range(5):
                kh.kv_drift_predicate(q3_c, q_ref, kstat, 1.0, 1e9, nkv_per_req=2,
                                      metric="rms", agg="mean", update_ref=False,
                                      active=act_tmp, req_active=req_act, drift_out=drift_out)
                if do_sel:
                    kh.dg_fast_lse_predicated(q3, st.cache, st.table, st.f8.buf, st.f8.chan, act_t, m0, length,
                                              out=st.ext, qh=q3.stride(0), qr=q3.stride(1))
                    k11.bos_phantom_inplace(st.ext, T, st.bos_logits())
                    sel(st.ext)
                    res.refresh(l, dev_maps[l], st.cache, st.table, length, st.n, st.splits)
                res.held(l, st.query, st.cache, st.table, st.output, st.n)

        ops = {
            "dense_5g": dense_5g,
            "fused512_5g": fused512_5g,
            "held_5g": held_5g,
            "ref_5g": ref_5g,
            "a1_0_5g": lambda: pred_5g(act0, False),
            "a1_50_5g": lambda: pred_5g(act1, True),
            "a1_100_5g": lambda: pred_5g(act2, True),
            "fp8_commit_5g": lambda: [commit_op() for _ in range(5)][-1],
        }
        samples, _, _ = time_ops(ops, args.rounds, args.repeats, gate, seed=length + 909)
        ms = {k: med(v) / 1e3 for k, v in samples.items()}
        rows.append(dict(
            row_type="primitives", model="dg", config=f"1x{length}", batch=1, length=length,
            cohort="primitives", arm="primitives",
            attn_dense32_ms=round(ms["dense_5g"], 4), attn_held95_ms=round(ms["held_5g"], 4),
            attn_ref95_ms=round(ms["ref_5g"], 4), attn_fused64_ms=round(ms["fused512_5g"], 4),
            attn_a1_0_ms=round(ms["a1_0_5g"], 4), attn_a1_50_ms=round(ms["a1_50_5g"], 4),
            attn_a1_100_ms=round(ms["a1_100_5g"], 4), fp8_commit_ms=round(ms["fp8_commit_5g"], 4),
        ))

        for cohort, arm_map in sorted(by_cohort.items()):
            ref_d = arm_map.get("allkept_fa4") or arm_map.get("fix@95")
            if not ref_d:
                continue
            C_ref, noc_ref, N_ref = float(ref_d["C"]), float(ref_d["N_over_C"]), float(ref_d["N"])
            blk_dense_std = (1.0 + noc_ref) * ms["dense_5g"]
            blk_dense_fused = ms["fused512_5g"] + max(noc_ref - 1.0, 0.0) * ms["dense_5g"]
            fix_rec = arm_map.get("fix@95")
            blk_fix95 = None
            if fix_rec:
                ff, noc_f = float(fix_rec["f_kv_eff_disc"]), float(fix_rec["N_over_C"])
                blk_fix95 = ms["dense_5g"] + ms["fp8_commit_5g"] + noc_f * ((1.0 - ff) * ms["held_5g"] + ff * ms["ref_5g"])

            for arm, rec in sorted(arm_map.items()):
                if arm in ("allkept_fa4", "dense_piecewise"):
                    continue
                C_a, noc_a, N_a = float(rec["C"]), float(rec["N_over_C"]), float(rec["N"])
                f_full = float(rec.get("f_kv_full") or 0.0)
                f_eff = float(rec.get("f_kv_eff_disc") or 0.0)
                uses_fusion = arm.startswith("a4b:")
                if arm.startswith("fix@"):
                    blk_a = ms["dense_5g"] + ms["fp8_commit_5g"] + noc_a * ((1.0 - f_eff) * ms["held_5g"] + f_eff * ms["ref_5g"])
                elif arm.startswith("a4b:"):
                    rem = max(noc_a - 2.0, 0.0)
                    s1 = min(max(noc_a - 1.0, 0.0), 1.0)
                    if ":rinf" in arm:
                        mid = ms["held_5g"]
                    else:
                        fm = min(1.0, max(0.0, (f_full * noc_a - 1.0) / max(rem, 1e-6))) if rem > 0 else 0.0
                        mid = (ms["a1_0_5g"] + (fm / 0.5) * (ms["a1_50_5g"] - ms["a1_0_5g"]) if fm <= 0.5
                               else ms["a1_50_5g"] + ((fm - 0.5) / 0.5) * (ms["a1_100_5g"] - ms["a1_50_5g"]))
                    blk_a = ms["fused512_5g"] + ms["fp8_commit_5g"] + s1 * ms["ref_5g"] + rem * mid
                elif arm.startswith("a1:"):
                    rem = max(noc_a - 1.0, 0.0)
                    fm = min(1.0, max(0.0, (f_full * noc_a - 1.0) / max(rem, 1e-6))) if rem > 0 else 0.0
                    mid = (ms["a1_0_5g"] + (fm / 0.5) * (ms["a1_50_5g"] - ms["a1_0_5g"]) if fm <= 0.5
                           else ms["a1_50_5g"] + ((fm - 0.5) / 0.5) * (ms["a1_100_5g"] - ms["a1_50_5g"]))
                    blk_a = ms["dense_5g"] + ms["fp8_commit_5g"] + ms["ref_5g"] + rem * mid
                elif arm.startswith("a2:"):
                    rem = max(noc_a - 2.0, 0.0)
                    s1 = min(max(noc_a - 1.0, 0.0), 1.0)
                    if ":rinf" in arm:
                        mid = ms["held_5g"]
                    else:
                        fm = min(1.0, max(0.0, (f_full * noc_a - 1.0) / max(rem, 1e-6))) if rem > 0 else 0.0
                        mid = (ms["a1_0_5g"] + (fm / 0.5) * (ms["a1_50_5g"] - ms["a1_0_5g"]) if fm <= 0.5
                               else ms["a1_50_5g"] + ((fm - 0.5) / 0.5) * (ms["a1_100_5g"] - ms["a1_50_5g"]))
                    blk_a = ms["dense_5g"] + ms["fp8_commit_5g"] + ms["held_5g"] + s1 * ms["ref_5g"] + rem * mid
                elif arm.startswith("a3:"):
                    # Pool refresh on DG: scales discovery portion by pool_frac (0.20)
                    rem = max(noc_a - 1.0, 0.0)
                    f_pool_dg = float(rec.get("f_kv_pool") or 0.0)
                    f_mid_p = min(1.0, max(0.0, (f_pool_dg * noc_a) / max(rem, 1e-6))) if rem > 0 else 0.0
                    # Conservative pool-step cost: held + 0.20 * (ref - held) + select/pack share
                    pool_step = ms["held_5g"] + 0.35 * (ms["ref_5g"] - ms["held_5g"])
                    mid = (1.0 - f_mid_p) * ms["held_5g"] + f_mid_p * pool_step
                    blk_a = ms["dense_5g"] + ms["fp8_commit_5g"] + ms["ref_5g"] + rem * mid
                else:
                    continue
                rows.append(dict(
                    row_type="e2e_5g_attn", model="dg", config=f"1x{length}", batch=1, length=length,
                    cohort=cohort, arm=arm, uses_fusion=uses_fusion,
                    C=round(C_a, 3), N_over_C=round(noc_a, 3), N=round(N_a, 3),
                    f_kv_full=round(f_full, 4), f_kv_eff_disc=round(f_eff, 4),
                    block_ms=round(blk_a, 3), block_dense_std_ms=round(blk_dense_std, 3),
                    block_dense_fused_ms=round(blk_dense_fused, 3),
                    block_fix95_ms=round(blk_fix95, 3) if blk_fix95 else None,
                    block_speedup_vs_dense_std=round(blk_dense_std / blk_a, 4),
                    block_speedup_vs_dense_fused=round(blk_dense_fused / blk_a, 4),
                    block_speedup_vs_fix95=round(blk_fix95 / blk_a, 4) if blk_fix95 else None,
                ))
        print(f"[Phase3 DG 1x{length}] 5G dense={ms['dense_5g']:.2f} fused512={ms['fused512_5g']:.2f} "
              f"held={ms['held_5g']:.2f} ref={ms['ref_5g']:.2f} a1(0/50/100%)={ms['a1_0_5g']:.2f}/{ms['a1_50_5g']:.2f}/{ms['a1_100_5g']:.2f}ms",
              flush=True)
        del st, res, maps, dev_maps, q512, k256, v256, ops, samples
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def _compute_sdar_llada_e2e_rows(model, key, batch, length, ms, rates_list):
    """Compute exact-N block and request E2E timings from measured 1755 MHz CUDA-graphed primitives.

    Uses exact total request calls ``N`` (and ``noc_eff = N / C`` so ``C * noc_eff == N`` identically, avoiding
    Jensen covariance bias ``E[C] * E[N/C] != E[N]``). Evaluates every arm against BOTH ``dense_std`` AND
    ``dense_fused``, plus ``fix@95``.
    """
    commit_dense = float(ms["step_dense32"]) - float(ms["lmhead32"])
    fp8_c = float(ms["fp8_commit"])

    def interp_a1(f_kv_mid, pool_frac=0.0):
        f = max(0.0, min(1.0, float(f_kv_mid)))
        if pool_frac > 0:
            if f <= 0.25:
                return ms["step_a1_0"] + (f / 0.25) * (ms["step_a1a3_25"] - ms["step_a1_0"])
            return ms["step_a1a3_25"] + ((f - 0.25) / 0.75) * (ms["step_a3_p20"] - ms["step_a1a3_25"])
        if f <= 0.25:
            return ms["step_a1_0"] + (f / 0.25) * (ms["step_a1_25"] - ms["step_a1_0"])
        if f <= 0.50:
            return ms["step_a1_25"] + ((f - 0.25) / 0.25) * (ms["step_a1_50"] - ms["step_a1_25"])
        return ms["step_a1_50"] + ((f - 0.50) / 0.50) * (ms["step_ref95"] - ms["step_a1_50"])

    def interp_a1_active_layer(f_layer_mid, f_kv_mid, pool_frac=0.0):
        """Conditional-layer blend: inactive layers (1 - f_layer_mid) pay step_a1_0; active layers pay interp_a1(f_cond)."""
        fl = max(0.0, min(1.0, float(f_layer_mid)))
        if fl <= 1e-9:
            return ms["step_a1_0"]
        fc = max(0.0, min(1.0, float(f_kv_mid) / fl))
        return (1.0 - fl) * ms["step_a1_0"] + fl * interp_a1(fc, pool_frac=pool_frac)

    out_rows = []
    by_cohort = {}
    for entry in rates_list:
        if entry["model"] == model:
            by_cohort.setdefault(entry["cohort"], {})[entry["arm"]] = entry

    for cohort, arm_map in sorted(by_cohort.items()):
        ref_d = arm_map.get("allkept_fa4") or arm_map.get("fix@95")
        if ref_d is None:
            continue
        C_ref = float(ref_d["C"])
        N_ref = float(ref_d["N"])
        noc_ref = N_ref / max(C_ref, 1e-6)
        blk_dense_std = commit_dense + noc_ref * ms["step_dense32"]
        blk_dense_fused = ms["step_fused64"] + max(noc_ref - 1.0, 0.0) * ms["step_dense32"]
        W_dense_std = max(C_ref - 1.0, 0.0) * commit_dense + N_ref * ms["step_dense32"]
        W_dense_fused_all = (max(C_ref - 1.0, 0.0) * ms["step_fused64"]
                             + (ms["step_fused64"] - commit_dense)
                             + max(N_ref - C_ref, 0.0) * ms["step_dense32"])
        W_dense_fused_c2 = (max(C_ref - 1.0, 0.0) * ms["step_fused64"]
                            + max(N_ref - max(C_ref - 1.0, 0.0), 0.0) * ms["step_dense32"])

        fix_rec = arm_map.get("fix@95")
        blk_fix95 = None
        W_fix95 = None
        if fix_rec is not None:
            f_fix = float(fix_rec["f_kv_eff_disc"])
            C_f = float(fix_rec["C"])
            N_f = float(fix_rec["N"])
            noc_f = N_f / max(C_f, 1e-6)
            step_fix = (1.0 - f_fix) * ms["step_held95"] + f_fix * ms["step_ref95"]
            blk_fix95 = commit_dense + fp8_c + noc_f * step_fix
            W_fix95 = max(C_f - 1.0, 0.0) * (commit_dense + fp8_c) + N_f * step_fix

        for arm, rec in sorted(arm_map.items()):
            if arm in ("allkept_fa4", "native_dense"):
                continue
            C_a = float(rec["C"])
            N_a = float(rec["N"])
            noc_a = N_a / max(C_a, 1e-6)
            f_full = float(rec.get("f_kv_full") or 0.0)
            f_pool = float(rec.get("f_kv_pool") or 0.0)
            f_eff = float(rec.get("f_kv_eff_disc") or 0.0)
            f_lay = float(rec.get("f_layer_refresh") or f_full)
            n_full_a = f_full * N_a
            n_pool_a = f_pool * N_a
            blk_a_pred_sel = None
            W_a_pred_sel = None

            if arm.startswith("fix@"):
                uses_fusion = False
                step_a = (1.0 - f_eff) * ms["step_held95"] + f_eff * ms["step_ref95"]
                blk_a = commit_dense + fp8_c + noc_a * step_a
                W_a = max(C_a - 1.0, 0.0) * (commit_dense + fp8_c) + N_a * step_a
            elif arm.startswith("a4b:"):
                uses_fusion = True
                s1_steps = min(max(noc_a - 1.0, 0.0), 1.0)
                rem_steps = max(noc_a - 1.0 - s1_steps, 0.0)
                if ":rinf" in arm:
                    step_mid = ms["step_held95"]
                    blk_a = ms["step_fused64"] + fp8_c + s1_steps * ms["step_ref95"] + rem_steps * step_mid
                elif ":p20_" in arm or ":p15_" in arm or ":p25_" in arm:
                    f_mid_pool = min(1.0, max(0.0, (f_pool * noc_a) / max(rem_steps, 1e-6))) if rem_steps > 0 else 0.0
                    step_mid = (1.0 - f_mid_pool) * ms["step_held95"] + f_mid_pool * ms["step_a3_p20"]
                    blk_a = ms["step_fused64"] + fp8_c + s1_steps * ms["step_ref95"] + rem_steps * step_mid
                elif "a1_" in arm:
                    has_pool = ("_p20" in arm or "_p15" in arm or "_p25" in arm)
                    f_kv_m = max(0.0, ((f_full + f_pool) * noc_a - s1_steps) / max(rem_steps, 1e-6)) if rem_steps > 0 else 0.0
                    f_ly_m = max(0.0, (f_lay * noc_a - s1_steps) / max(rem_steps, 1e-6)) if rem_steps > 0 else 0.0
                    step_mid = interp_a1(f_kv_m, pool_frac=0.20 if has_pool else 0.0)
                    step_mid_ps = interp_a1_active_layer(f_ly_m, f_kv_m, pool_frac=0.20 if has_pool else 0.0)
                    blk_a = ms["step_fused64"] + fp8_c + s1_steps * ms["step_ref95"] + rem_steps * step_mid
                    blk_a_pred_sel = ms["step_fused64"] + fp8_c + s1_steps * ms["step_ref95"] + rem_steps * step_mid_ps
                else:
                    f_mid = min(1.0, max(0.0, (f_full * noc_a - s1_steps) / max(rem_steps, 1e-6))) if rem_steps > 0 else 0.0
                    step_mid = (1.0 - f_mid) * ms["step_held95"] + f_mid * ms["step_ref95"]
                    blk_a = ms["step_fused64"] + fp8_c + s1_steps * ms["step_ref95"] + rem_steps * step_mid

                if arm.startswith("a4b:all"):
                    if "a1_" in arm:
                        n_s1 = min(C_a, max(N_a - C_a, 0.0))
                        n_mid = max(N_a - C_a - n_s1, 0.0)
                        has_pool = ("_p20" in arm or "_p15" in arm or "_p25" in arm)
                        f_kv_m = max(0.0, (n_full_a + n_pool_a - n_s1) / max(n_mid, 1e-6)) if n_mid > 0 else 0.0
                        f_ly_m = max(0.0, (f_lay * N_a - n_s1) / max(n_mid, 1e-6)) if n_mid > 0 else 0.0
                        sm_w = interp_a1(f_kv_m, pool_frac=0.20 if has_pool else 0.0)
                        sm_wps = interp_a1_active_layer(f_ly_m, f_kv_m, pool_frac=0.20 if has_pool else 0.0)
                        base_f = max(C_a - 1.0, 0.0) * (ms["step_fused64"] + fp8_c) + (ms["step_fused64"] - commit_dense)
                        W_a = base_f + n_s1 * ms["step_ref95"] + n_mid * sm_w
                        W_a_pred_sel = base_f + n_s1 * ms["step_ref95"] + n_mid * sm_wps
                    else:
                        n_held_a = max(N_a - C_a - n_full_a - n_pool_a, 0.0)
                        W_a = (max(C_a - 1.0, 0.0) * (ms["step_fused64"] + fp8_c)
                               + (ms["step_fused64"] - commit_dense)
                               + n_full_a * ms["step_ref95"] + n_pool_a * ms["step_a3_p20"]
                               + n_held_a * ms["step_held95"])
                else:
                    n_fus_a = max(C_a - 1.0, 0.0)
                    if "a1_" in arm:
                        n_s01 = min(N_a - n_fus_a, C_a)
                        n_mid = max(N_a - n_fus_a - n_s01, 0.0)
                        has_pool = ("_p20" in arm or "_p15" in arm or "_p25" in arm)
                        f_kv_m = max(0.0, (n_full_a + n_pool_a - n_s01) / max(n_mid, 1e-6)) if n_mid > 0 else 0.0
                        f_ly_m = max(0.0, (f_lay * N_a - n_s01) / max(n_mid, 1e-6)) if n_mid > 0 else 0.0
                        sm_w = interp_a1(f_kv_m, pool_frac=0.20 if has_pool else 0.0)
                        sm_wps = interp_a1_active_layer(f_ly_m, f_kv_m, pool_frac=0.20 if has_pool else 0.0)
                        W_a = n_fus_a * (ms["step_fused64"] + fp8_c) + n_s01 * ms["step_ref95"] + n_mid * sm_w
                        W_a_pred_sel = n_fus_a * (ms["step_fused64"] + fp8_c) + n_s01 * ms["step_ref95"] + n_mid * sm_wps
                    else:
                        n_held_a = max(N_a - n_fus_a - n_full_a - n_pool_a, 0.0)
                        W_a = (n_fus_a * (ms["step_fused64"] + fp8_c)
                               + n_full_a * ms["step_ref95"] + n_pool_a * ms["step_a3_p20"]
                               + n_held_a * ms["step_held95"])
            elif arm.startswith("a1:"):
                uses_fusion = False
                n_s0 = min(C_a, N_a)
                n_mid = max(N_a - n_s0, 0.0)
                has_pool = ("pool=" in arm or "two=" in arm)
                f_kv_m = max(0.0, (n_full_a + n_pool_a - n_s0) / max(n_mid, 1e-6)) if n_mid > 0 else 0.0
                f_ly_m = max(0.0, (f_lay * N_a - n_s0) / max(n_mid, 1e-6)) if n_mid > 0 else 0.0
                # Note: min_t=2 makes Step 1 (1 step/block) host-deterministic held95!
                n_mint = min(C_a, n_mid) if "min_t=2" in arm else 0.0
                n_chk = max(n_mid - n_mint, 0.0)
                f_kv_c = max(0.0, (n_full_a + n_pool_a - n_s0) / max(n_chk, 1e-6)) if n_chk > 0 else 0.0
                f_ly_c = max(0.0, (f_lay * N_a - n_s0) / max(n_chk, 1e-6)) if n_chk > 0 else 0.0
                step_chk = interp_a1(f_kv_c, pool_frac=0.20 if has_pool else 0.0)
                step_chk_ps = interp_a1_active_layer(f_ly_c, f_kv_c, pool_frac=0.20 if has_pool else 0.0)
                W_a = max(C_a - 1.0, 0.0) * (commit_dense + fp8_c) + n_s0 * ms["step_ref95"] + n_mint * ms["step_held95"] + n_chk * step_chk
                W_a_pred_sel = max(C_a - 1.0, 0.0) * (commit_dense + fp8_c) + n_s0 * ms["step_ref95"] + n_mint * ms["step_held95"] + n_chk * step_chk_ps
                rem_b = max(noc_a - 1.0, 0.0)
                mint_b = min(1.0, rem_b) if "min_t=2" in arm else 0.0
                chk_b = max(rem_b - mint_b, 0.0)
                blk_a = commit_dense + fp8_c + ms["step_ref95"] + mint_b * ms["step_held95"] + chk_b * step_chk
                blk_a_pred_sel = commit_dense + fp8_c + ms["step_ref95"] + mint_b * ms["step_held95"] + chk_b * step_chk_ps
            elif arm.startswith("a3:"):
                uses_fusion = False
                n_held_a = max(N_a - n_full_a - n_pool_a, 0.0)
                W_a = (max(C_a - 1.0, 0.0) * (commit_dense + fp8_c)
                       + n_full_a * ms["step_ref95"] + n_pool_a * ms["step_a3_p20"]
                       + n_held_a * ms["step_held95"])
                f_held = max(1.0 - f_full - f_pool, 0.0)
                blk_a = commit_dense + fp8_c + noc_a * (f_full * ms["step_ref95"] + f_pool * ms["step_a3_p20"] + f_held * ms["step_held95"])
            elif arm.startswith("a2:"):
                uses_fusion = False
                if ":rinf" in arm:
                    n_held_a = max(N_a - n_full_a, 0.0)
                    W_a = max(C_a - 1.0, 0.0) * (commit_dense + fp8_c) + n_full_a * ms["step_ref95"] + n_held_a * ms["step_held95"]
                    blk_a = commit_dense + fp8_c + noc_a * (f_full * ms["step_ref95"] + max(1.0 - f_full, 0.0) * ms["step_held95"])
                else:
                    n_carry = max(C_a - 1.0, 0.0)
                    n_s1 = min(C_a, max(N_a - n_carry, 0.0))
                    n_mid = max(N_a - n_carry - n_s1, 0.0)
                    f_kv_m = max(0.0, (n_full_a - n_s1) / max(n_mid, 1e-6)) if n_mid > 0 else 0.0
                    f_ly_m = max(0.0, (f_lay * N_a - n_s1) / max(n_mid, 1e-6)) if n_mid > 0 else 0.0
                    sm_w = interp_a1(f_kv_m)
                    sm_wps = interp_a1_active_layer(f_ly_m, f_kv_m)
                    W_a = max(C_a - 1.0, 0.0) * (commit_dense + fp8_c) + n_carry * ms["step_held95"] + n_s1 * ms["step_ref95"] + n_mid * sm_w
                    W_a_pred_sel = max(C_a - 1.0, 0.0) * (commit_dense + fp8_c) + n_carry * ms["step_held95"] + n_s1 * ms["step_ref95"] + n_mid * sm_wps
                    rem_b = max(noc_a - 2.0, 0.0)
                    s1_b = min(max(noc_a - 1.0, 0.0), 1.0)
                    blk_a = commit_dense + fp8_c + ms["step_held95"] + s1_b * ms["step_ref95"] + rem_b * sm_w
                    blk_a_pred_sel = commit_dense + fp8_c + ms["step_held95"] + s1_b * ms["step_ref95"] + rem_b * sm_wps
            else:
                continue

            W_df_fair = W_dense_fused_all if (uses_fusion and arm.startswith("a4b:all")) else W_dense_fused_c2
            row = dict(
                row_type="e2e_arm", model=model, config=key, batch=batch, length=length,
                cohort=cohort, arm=arm, uses_fusion=uses_fusion,
                C=round(C_a, 3), N_over_C=round(noc_a, 3), N=round(N_a, 3),
                f_layer_refresh=round(f_lay, 4), f_kv_full=round(f_full, 4),
                f_kv_pool=round(f_pool, 4), f_kv_eff_disc=round(f_eff, 4),
                block_ms=round(blk_a, 3),
                block_dense_std_ms=round(blk_dense_std, 3),
                block_dense_fused_ms=round(blk_dense_fused, 3),
                block_fix95_ms=round(blk_fix95, 3) if blk_fix95 else None,
                block_speedup_vs_dense_std=round(blk_dense_std / blk_a, 4),
                block_speedup_vs_dense_fused=round(blk_dense_fused / blk_a, 4),
                block_speedup_vs_fix95=round(blk_fix95 / blk_a, 4) if blk_fix95 else None,
                W_req_ms=round(W_a, 2),
                W_dense_std_ms=round(W_dense_std, 2),
                W_dense_fused_ms=round(W_df_fair, 2),
                W_fix95_ms=round(W_fix95, 2) if W_fix95 else None,
                W_speedup_vs_dense_std=round(W_dense_std / W_a, 4),
                W_speedup_vs_dense_fused=round(W_df_fair / W_a, 4),
                W_speedup_vs_fix95=round(W_fix95 / W_a, 4) if W_fix95 else None,
                block_ms_pred_sel=round(blk_a_pred_sel, 3) if blk_a_pred_sel else None,
                W_req_ms_pred_sel=round(W_a_pred_sel, 2) if W_a_pred_sel else None,
                W_speedup_vs_fix95_pred_sel=round(W_fix95 / W_a_pred_sel, 4) if (W_fix95 and W_a_pred_sel) else None,
            )
            out_rows.append(row)
    return out_rows


def _compute_dg_e2e_rows(length, ms, rates_list):
    """Exact-N 5-GLOBAL attention module timings for DG from measured 1755 MHz primitives."""
    rows = []
    by_cohort = {}
    for entry in rates_list:
        if entry["model"] == "dg":
            by_cohort.setdefault(entry["cohort"], {})[entry["arm"]] = entry

    def interp_dg(fm):
        f = max(0.0, min(1.0, float(fm)))
        if f <= 0.5:
            return ms["a1_0_5g"] + (f / 0.5) * (ms["a1_50_5g"] - ms["a1_0_5g"])
        return ms["a1_50_5g"] + ((f - 0.5) / 0.5) * (ms["a1_100_5g"] - ms["a1_50_5g"])

    for cohort, arm_map in sorted(by_cohort.items()):
        ref_d = arm_map.get("allkept_fa4") or arm_map.get("fix@95")
        if not ref_d:
            continue
        C_ref, N_ref = float(ref_d["C"]), float(ref_d["N"])
        noc_ref = N_ref / max(C_ref, 1e-6)
        blk_dense_std = (1.0 + noc_ref) * ms["dense_5g"]
        blk_dense_fused = ms["fused512_5g"] + max(noc_ref - 1.0, 0.0) * ms["dense_5g"]
        W_dense_std = (max(C_ref - 1.0, 0.0) + N_ref) * ms["dense_5g"]
        W_dense_fused_c2 = max(C_ref - 1.0, 0.0) * ms["fused512_5g"] + max(N_ref - max(C_ref - 1.0, 0.0), 0.0) * ms["dense_5g"]
        W_dense_fused_all = max(C_ref - 1.0, 0.0) * ms["fused512_5g"] + (ms["fused512_5g"] - ms["dense_5g"]) + max(N_ref - C_ref, 0.0) * ms["dense_5g"]

        fix_rec = arm_map.get("fix@95")
        blk_fix95 = W_fix95 = None
        if fix_rec:
            ff, C_f, N_f = float(fix_rec["f_kv_eff_disc"]), float(fix_rec["C"]), float(fix_rec["N"])
            noc_f = N_f / max(C_f, 1e-6)
            sf = (1.0 - ff) * ms["held_5g"] + ff * ms["ref_5g"]
            blk_fix95 = ms["dense_5g"] + ms["fp8_commit_5g"] + noc_f * sf
            W_fix95 = max(C_f - 1.0, 0.0) * (ms["dense_5g"] + ms["fp8_commit_5g"]) + N_f * sf

        for arm, rec in sorted(arm_map.items()):
            if arm in ("allkept_fa4", "dense_piecewise"):
                continue
            C_a, N_a = float(rec["C"]), float(rec["N"])
            noc_a = N_a / max(C_a, 1e-6)
            f_full = float(rec.get("f_kv_full") or 0.0)
            f_pool = float(rec.get("f_kv_pool") or 0.0)
            f_eff = float(rec.get("f_kv_eff_disc") or 0.0)
            f_lay = float(rec.get("f_layer_refresh") or f_full)
            uses_fusion = arm.startswith("a4b:")
            pool_step = ms["held_5g"] + 0.35 * (ms["ref_5g"] - ms["held_5g"])

            if arm.startswith("fix@"):
                sa = (1.0 - f_eff) * ms["held_5g"] + f_eff * ms["ref_5g"]
                blk_a = ms["dense_5g"] + ms["fp8_commit_5g"] + noc_a * sa
                W_a = max(C_a - 1.0, 0.0) * (ms["dense_5g"] + ms["fp8_commit_5g"]) + N_a * sa
            elif arm.startswith("a4b:"):
                s1 = min(max(noc_a - 1.0, 0.0), 1.0)
                rem = max(noc_a - 1.0 - s1, 0.0)
                if ":rinf" in arm:
                    mid = ms["held_5g"]
                elif ":p20_" in arm:
                    f_mp = min(1.0, max(0.0, (f_pool * noc_a) / max(rem, 1e-6))) if rem > 0 else 0.0
                    mid = (1.0 - f_mp) * ms["held_5g"] + f_mp * pool_step
                elif "a1_" in arm:
                    fm = min(1.0, max(0.0, (f_full * noc_a - s1) / max(rem, 1e-6))) if rem > 0 else 0.0
                    mid = interp_dg(fm)
                else:
                    fm = min(1.0, max(0.0, (f_full * noc_a - s1) / max(rem, 1e-6))) if rem > 0 else 0.0
                    mid = (1.0 - fm) * ms["held_5g"] + fm * ms["ref_5g"]
                blk_a = ms["fused512_5g"] + ms["fp8_commit_5g"] + s1 * ms["ref_5g"] + rem * mid
                if arm.startswith("a4b:all"):
                    n_s1 = min(C_a, max(N_a - C_a, 0.0))
                    n_mid = max(N_a - C_a - n_s1, 0.0)
                    W_a = max(C_a - 1.0, 0.0) * (ms["fused512_5g"] + ms["fp8_commit_5g"]) + (ms["fused512_5g"] - ms["dense_5g"]) + n_s1 * ms["ref_5g"] + n_mid * mid
                else:
                    n_fus = max(C_a - 1.0, 0.0)
                    n_full = f_full * N_a
                    n_pool = f_pool * N_a
                    n_held = max(N_a - n_fus - n_full - n_pool, 0.0)
                    W_a = n_fus * (ms["fused512_5g"] + ms["fp8_commit_5g"]) + n_full * ms["ref_5g"] + n_pool * pool_step + n_held * ms["held_5g"]
            elif arm.startswith("a1:"):
                n_s0 = min(C_a, N_a)
                n_mid = max(N_a - n_s0, 0.0)
                n_mint = min(C_a, n_mid) if "min_t=2" in arm else 0.0
                n_chk = max(n_mid - n_mint, 0.0)
                fm = min(1.0, max(0.0, (f_full * N_a - n_s0) / max(n_chk, 1e-6))) if n_chk > 0 else 0.0
                mid = interp_dg(fm)
                W_a = max(C_a - 1.0, 0.0) * (ms["dense_5g"] + ms["fp8_commit_5g"]) + n_s0 * ms["ref_5g"] + n_mint * ms["held_5g"] + n_chk * mid
                rem_b = max(noc_a - 1.0, 0.0)
                mint_b = min(1.0, rem_b) if "min_t=2" in arm else 0.0
                blk_a = ms["dense_5g"] + ms["fp8_commit_5g"] + ms["ref_5g"] + mint_b * ms["held_5g"] + max(rem_b - mint_b, 0.0) * mid
            elif arm.startswith("a2:"):
                if ":rinf" in arm:
                    n_full = f_full * N_a
                    n_held = max(N_a - n_full, 0.0)
                    W_a = max(C_a - 1.0, 0.0) * (ms["dense_5g"] + ms["fp8_commit_5g"]) + n_full * ms["ref_5g"] + n_held * ms["held_5g"]
                    blk_a = ms["dense_5g"] + ms["fp8_commit_5g"] + noc_a * (f_full * ms["ref_5g"] + max(1.0 - f_full, 0.0) * ms["held_5g"])
                else:
                    n_carry = max(C_a - 1.0, 0.0)
                    n_s1 = min(C_a, max(N_a - n_carry, 0.0))
                    n_mid = max(N_a - n_carry - n_s1, 0.0)
                    fm = min(1.0, max(0.0, (f_full * N_a - n_s1) / max(n_mid, 1e-6))) if n_mid > 0 else 0.0
                    mid = interp_dg(fm)
                    W_a = max(C_a - 1.0, 0.0) * (ms["dense_5g"] + ms["fp8_commit_5g"]) + n_carry * ms["held_5g"] + n_s1 * ms["ref_5g"] + n_mid * mid
                    rem_b = max(noc_a - 2.0, 0.0)
                    s1_b = min(max(noc_a - 1.0, 0.0), 1.0)
                    blk_a = ms["dense_5g"] + ms["fp8_commit_5g"] + ms["held_5g"] + s1_b * ms["ref_5g"] + rem_b * mid
            elif arm.startswith("a3:"):
                n_full = f_full * N_a
                n_pool = f_pool * N_a
                n_held = max(N_a - n_full - n_pool, 0.0)
                W_a = max(C_a - 1.0, 0.0) * (ms["dense_5g"] + ms["fp8_commit_5g"]) + n_full * ms["ref_5g"] + n_pool * pool_step + n_held * ms["held_5g"]
                blk_a = ms["dense_5g"] + ms["fp8_commit_5g"] + noc_a * (f_full * ms["ref_5g"] + f_pool * pool_step + max(1.0 - f_full - f_pool, 0.0) * ms["held_5g"])
            else:
                continue

            W_df = W_dense_fused_all if (uses_fusion and arm.startswith("a4b:all")) else W_dense_fused_c2
            rows.append(dict(
                row_type="e2e_5g_attn", model="dg", config=f"1x{length}", batch=1, length=length,
                cohort=cohort, arm=arm, uses_fusion=uses_fusion,
                C=round(C_a, 3), N_over_C=round(noc_a, 3), N=round(N_a, 3),
                f_layer_refresh=round(f_lay, 4), f_kv_full=round(f_full, 4),
                f_kv_pool=round(f_pool, 4), f_kv_eff_disc=round(f_eff, 4),
                block_ms=round(blk_a, 3), block_dense_std_ms=round(blk_dense_std, 3),
                block_dense_fused_ms=round(blk_dense_fused, 3),
                block_fix95_ms=round(blk_fix95, 3) if blk_fix95 else None,
                block_speedup_vs_dense_std=round(blk_dense_std / blk_a, 4),
                block_speedup_vs_dense_fused=round(blk_dense_fused / blk_a, 4),
                block_speedup_vs_fix95=round(blk_fix95 / blk_a, 4) if blk_fix95 else None,
                W_req_ms=round(W_a, 2), W_dense_std_ms=round(W_dense_std, 2),
                W_dense_fused_ms=round(W_df, 2), W_fix95_ms=round(W_fix95, 2) if W_fix95 else None,
                W_speedup_vs_dense_std=round(W_dense_std / W_a, 4),
                W_speedup_vs_dense_fused=round(W_df / W_a, 4),
                W_speedup_vs_fix95=round(W_fix95 / W_a, 4) if W_fix95 else None,
            ))
    return rows


def recompute_from_primitives(prim_dir: Path, rates_json: Path, out_csv: Path):
    """Pure-CPU deterministic rebuild of ``phase3_e2e_h100_1755mhz.csv`` from measured 1755 MHz primitives."""
    import csv as _csv
    rates_data = json.loads(rates_json.read_text())
    rates_list = list(rates_data.values()) if isinstance(rates_data, dict) else list(rates_data)
    all_rows = []
    for m in ("sdar", "llada", "dg"):
        with open(prim_dir / f"phase3_{m}.csv") as f:
            for r in _csv.DictReader(f):
                if r["row_type"] != "primitives":
                    continue
                all_rows.append(dict(r))
                if m in ("sdar", "llada"):
                    ms = {
                        "step_dense32": float(r["step_dense32_ms"]),
                        "step_held95": float(r["step_held95_ms"]),
                        "step_ref95": float(r["step_ref95_ms"]),
                        "step_fused64": float(r["step_fused64_ms"]),
                        "step_a1_0": float(r["step_a1_0_ms"]),
                        "step_a1_25": float(r["step_a1_25_ms"]),
                        "step_a1_50": float(r["step_a1_50_ms"]),
                        "step_a3_p20": float(r["step_a3_p20_ms"]),
                        "step_a1a3_25": float(r["step_a1a3_25_ms"]),
                        "lmhead32": float(r["lmhead32_ms"]),
                        "fp8_commit": float(r["fp8_commit_ms"]),
                    }
                    all_rows.extend(_compute_sdar_llada_e2e_rows(
                        m, r["config"], int(r["batch"]), int(r["length"]), ms, rates_list))
                else:
                    ms = {
                        "dense_5g": float(r["attn_dense32_ms"]),
                        "held_5g": float(r["attn_held95_ms"]),
                        "ref_5g": float(r["attn_ref95_ms"]),
                        "fused512_5g": float(r["attn_fused64_ms"]),
                        "a1_0_5g": float(r["attn_a1_0_ms"]),
                        "a1_50_5g": float(r["attn_a1_50_ms"]),
                        "a1_100_5g": float(r["attn_a1_100_ms"]),
                        "fp8_commit_5g": float(r["fp8_commit_ms"]),
                    }
                    all_rows.extend(_compute_dg_e2e_rows(int(r["length"]), ms, rates_list))
    keys = []
    for r in all_rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    norm_rows = [{k: ("" if r.get(k) is None else r.get(k, "")) for k in keys} for r in all_rows]
    c.write_csv(out_csv, norm_rows)
    return norm_rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("sdar", "llada", "dg"), default=None)
    p.add_argument("--rates-json", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--recompute-from", default=None,
                   help="Pure-CPU rebuild of combined CSV from measured 1755 MHz primitives directory")
    p.add_argument("--rounds", type=int, default=21)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--lock", type=int, default=1755)
    args = p.parse_args(argv)

    if args.recompute_from:
        rows = recompute_from_primitives(Path(args.recompute_from).resolve(),
                                         Path(args.rates_json).resolve(),
                                         Path(args.output).resolve())
        print(f"Recomputed {len(rows)} rows -> {args.output}", flush=True)
        return
    assert args.model is not None, "--model required when not using --recompute-from"

    os.umask(0o077)
    out = Path(args.output).resolve()
    c.sealed_guard(out)
    assert out.is_relative_to(c.STUDY)
    assert c.read(c.PROTOCOL).get("status") == "frozen"
    out.mkdir(parents=True, exist_ok=True)
    g3 = c.repoint_g3(out)
    g3.setup_worker()
    import torch
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_18_e2e as g18e
    from experiments.gate3_kernels import install_fast_lse_adoption, install_selector_adoption
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate

    k13.require_adoption()
    install_fast_lse_adoption(g3.S1 / "lse" / "gate3_fast_lse_adoption.json")
    install_selector_adoption(g3.S1 / "selector_adoption.json")

    rates_data = json.loads(Path(args.rates_json).read_text())
    rates_list = list(rates_data.values()) if isinstance(rates_data, dict) else list(rates_data)

    t0 = time.time()
    rec = dict(gate="2H", stage="phase3_e2e", model=args.model, **c.git_identity(),
               started_utc=c.utc(), lease_hours_start=round(c.lease_hours(), 4))
    all_rows = []
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
        rec["clock"] = clk
        if args.model in ("sdar", "llada"):
            eng, make_step = e16.load_engine(args.model)
            if args.model == "llada":
                g18e.install_routing(eng)
            else:
                kern = sys.modules["flash_attn.ops.triton.layer_norm"]._layer_norm_fwd_1pass_kernel
                assert getattr(kern, "gate116_pinned", False)
            cfgs = ([(1, 16384), (4, 16384), (8, 16384), (1, 32768), (4, 32768), (8, 32768)]
                    if args.model == "sdar"
                    else [(4, 16384), (8, 16384), (4, 32768), (8, 32768), (4, 131072)])
            for b, L_len in cfgs:
                all_rows.extend(_bench_geom_sdar_llada(eng, make_step, args.model, b, L_len, rates_list, args, gate))
                gc.collect()
                torch.cuda.empty_cache()
        else:
            all_rows.extend(bench_dg_phase3(rates_list, args, gate))
        rec["gate_final"] = gate.snapshot()

    rec.update(status="complete", rows=len(all_rows), seconds=round(time.time() - t0, 2),
               finished_utc=c.utc(), lease_hours_end=round(c.lease_hours(), 4))
    c.write_public(out / f"phase3_{args.model}.json", rec)
    if all_rows:
        # Normalize union fieldnames so write_csv writes every column from both primitive and e2e rows
        keys = []
        for r in all_rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        norm_rows = [{k: r.get(k, "") for k in keys} for r in all_rows]
        c.write_csv(out / f"phase3_{args.model}.csv", norm_rows)
    print(f"phase3 e2e {args.model} complete in {rec['seconds']}s ({len(all_rows)} rows)", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
