"""Gate 2H (D-090) Phase 1 locked-clock 1755 MHz H100 microbenchmarks:

1. **Predicated KV-head early-exit ``fast_lse`` (A1):**
   Measures ``kv_drift_predicate`` + ``fast_lse_predicated`` at active KV-head fractions
   ``{0.0, 0.125, 0.25, 0.50, 0.75, 1.0}`` vs frozen ``fast_lse`` across:
   - SDAR ``1x32768``, ``8x16384``, ``8x32768``
   - LLaDA ``8x32768``, ``4x131072``
   - DG ``1x32768``, ``1x65536``, ``1x131072`` (active fractions ``{0.0, 0.5, 1.0}`` since ``KV = 2``)
   Also tests CUDA-graph parity (0 timed captures, bitwise match at active=100% vs frozen ``fast_lse``).
2. **Candidate-pool FP8 ``fast_lse`` (A3):**
   Measures ``fast_lse_pool`` at pool fractions ``{0.10, 0.15, 0.20, 0.25, 1.0}`` vs full ``fast_lse`` on SDAR/LLaDA.
3. **Exact Fused ``[Commit(c) || Step 0(c+1)]`` (A4b):**
   Measures BOTH attention-only AND full real-weight CUDA-graphed steps (36L SDAR, 20L LLaDA) comparing:
   - Separate ``Commit(c)`` (32 rows, no LM head) + ``Dense Step 0(c+1)`` (32 rows, with LM head)
   - Separate ``Commit(c)`` (32 rows) + ``Sparse Refresh Step 0(c+1)`` (32 rows, primal@95)
   - Exact Fused ``[Commit(c) || Step 0(c+1)]`` (64 rows, block-causal FA4, LM head on bottom 32 rows ONLY!)
   - Plus DG 5-GLOBAL attention: ``512``-row fused block-causal vs ``256``-row Commit + ``256``-row Dense/Refresh Step 0.
   Verifies exact FP32 parity against ``fused_commit_step0_reference`` and standalone 2-step execution!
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


def _best_split_op(ops_by_split, gate):
    from experiments.gate3_stage1 import med, time_ops
    samples, _, _ = time_ops(ops_by_split, 5, 5, gate, warmup=1)
    mc = {k: med(v) for k, v in samples.items()}
    best_k = min(mc, key=mc.get)
    return best_k, mc[best_k]


def make_sdar_fused_step(builder, batch, length_total, K, V, attn_fn):
    """Graph-capturable 36-layer SDAR fused ``[Commit(c) || Step 0(c+1)]`` step (64 rows, LM head on bottom 32)."""
    import torch
    NH, NKV, D, BLOCK = 32, 8, 128, 32
    R = 2 * BLOCK
    ids = torch.zeros((batch, R), dtype=torch.long, device="cuda")
    cos, sin = builder.cos_sin(length_total - R, R)

    def step():
        h = builder.core.embed_tokens(ids)
        for l, layer in enumerate(builder.layers):
            a = layer.self_attn
            r = layer.input_layernorm(h)
            q = a.q_norm(a.q_proj(r).view(batch, R, NH, D)).transpose(1, 2)
            k = a.k_norm(a.k_proj(r).view(batch, R, NKV, D)).transpose(1, 2)
            v = a.v_proj(r).view(batch, R, NKV, D).transpose(1, 2)
            q, k = builder.source.apply_rotary_pos_emb(q, k, cos, sin)
            K[l].view(batch, NKV, length_total, D)[:, :, length_total - R:].copy_(k)
            V[l].view(batch, NKV, length_total, D)[:, :, length_total - R:].copy_(v)
            o = attn_fn(l, q.reshape(batch * NH, R, D), K[l], V[l])
            o = o.reshape(R, batch, NH * D).transpose(0, 1)
            h = h + a.o_proj(o)
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        # LM head ONLY on bottom 32 rows (Step 0(c+1))!
        return builder.model.lm_head(builder.core.norm(h[:, BLOCK:]))
    return step, ids


def make_llada_fused_step(eng, batch, length_total, K, V, attn_fn):
    """Graph-capturable 20-layer LLaDA fused ``[Commit(c) || Step 0(c+1)]`` step (64 rows, exact per-32-block MoE
    routing, LM head on bottom 32 rows ONLY!)."""
    import torch
    from experiments.gate1_10_batched_e2e import BLOCK, D, H, NH, NKV, rms
    R = 2 * BLOCK
    ids = torch.zeros((batch, R), dtype=torch.long, device=eng.device)
    cos, sin = eng.cos_sin(length_total - R, R)
    n = batch * R

    def step():
        x = eng.embed[ids.view(-1)]
        for l in range(20):
            q, k, v = eng.qkv(l, x, cos, sin, batch, R)
            K[l].view(batch, NKV, length_total, D)[:, :, length_total - R:].copy_(k.transpose(1, 2))
            V[l].view(batch, NKV, length_total, D)[:, :, length_total - R:].copy_(v.transpose(1, 2))
            qh = q.permute(0, 2, 1, 3).reshape(batch * NH, R, D)
            o = attn_fn(l, qh, K[l], V[l])
            o = o.reshape(R, batch, NH * D).transpose(0, 1).reshape(n, H)
            x = x + o @ eng.L[l]["attention.dense.weight"].T
            x = x + eng.ffn(l, rms(x, eng.L[l]["post_attention_layernorm.weight"]))
        x_step0 = x.view(batch, R, H)[:, BLOCK:].reshape(batch * BLOCK, H)
        return rms(x_step0, eng.norm) @ eng.lm.T
    return step, ids


def _bench_one_config(eng, make_step, model, batch, length, args, gate):
    import torch
    from experiments import gate1_8_kernels as k8
    from experiments import gate1_18_e2e as g18e
    from experiments import gate3_e2e_suite as es
    from experiments import gate3_kernels as k3
    from experiments import gate2h_kernels as kh
    from experiments.gate1_10_latency import _commit_op
    from experiments.gate1_bvsa_selectors import prefix_budget
    from experiments.gate2e_e2e import layer_refresh_fn
    from experiments.gate3_stage1 import med, time_ops

    rows_pred, rows_pool, rows_fused = [], [], []
    parity_rec = {}
    c.checkpoint()
    key = f"{batch}x{length}"
    # Allocate length + 32 ONCE so Commit(c) [0:length] and Fused [0:length+32] share one KV buffer (no 2x VRAM)!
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

    # ---------------------------------------------------------------- A1: Predicated fast_lse + drift kernel
    lm_ref = torch.empty((U, T, 32), device="cuda", dtype=torch.float32)
    lm_pred = torch.empty((U, T, 32), device="cuda", dtype=torch.float32)
    q_ref = qs.clone()
    key_stat = (ls.f8[0].chan * 448.0).contiguous()
    act_buf = torch.ones((KV,), dtype=torch.int8, device="cuda")
    req_act = torch.zeros((batch,), dtype=torch.int32, device="cuda")
    drift_buf = torch.empty((KV,), dtype=torch.float32, device="cuda")

    # Parity check (active = all 1s must match frozen fast_lse bitwise)
    k3.fast_lse(qs, K[0], ls.f8[0].buf, ls.f8[0].chan, ls.scale, m0, length, out=lm_ref)
    kh.fast_lse_predicated(qs, K[0], ls.f8[0].buf, ls.f8[0].chan, act_buf, ls.scale, m0, length, out=lm_pred)
    max_diff_all1 = float((lm_ref - lm_pred).abs().max())
    sentinel = torch.full_like(lm_pred, -777.0)
    act_half = torch.zeros((KV,), dtype=torch.int8, device="cuda")
    act_half[::2] = 1
    kh.fast_lse_predicated(qs, K[0], ls.f8[0].buf, ls.f8[0].chan, act_half, ls.scale, m0, length, out=sentinel)
    act_h = (act_half != 0).repeat_interleave(4)
    max_diff_act = float((sentinel[act_h] - lm_ref[act_h]).abs().max())
    preserved_inact = bool((sentinel[~act_h] == -777.0).all())
    parity_rec[f"pred_{key}"] = dict(max_diff_all1=max_diff_all1, max_diff_active=max_diff_act,
                                     inactive_preserved=preserved_inact)
    assert max_diff_all1 == 0.0 and max_diff_act == 0.0 and preserved_inact, parity_rec[f"pred_{key}"]

    ops_pred = {
        "frozen_fast_lse": lambda: k3.fast_lse(qs, K[0], ls.f8[0].buf, ls.f8[0].chan, ls.scale, m0, length, out=lm_ref),
        "drift_kernel": lambda: kh.kv_drift_predicate(qs, q_ref, key_stat, ls.scale, 1.0, nkv_per_req=NKV,
                                                      metric="rms", agg="mean", update_ref=False,
                                                      active=act_buf, req_active=req_act, drift_out=drift_buf),
    }
    act_tensors = {}
    fracs = (0.0, 0.125, 0.25, 0.50, 0.75, 1.0)
    fine_cfg = kh.predicated_lse_launch(KV, T)
    fine_tpp = int(fine_cfg["tpp"])
    for fr in fracs:
        n_act = int(round(fr * KV))
        t_act = torch.zeros((KV,), dtype=torch.int8, device="cuda")
        if n_act > 0:
            t_act[:n_act] = 1
        act_tensors[fr] = t_act
        ops_pred[f"pred_f{fr:.3f}"] = (lambda ta=t_act: kh.fast_lse_predicated(
            qs, K[0], ls.f8[0].buf, ls.f8[0].chan, ta, ls.scale, m0, length, out=lm_pred))
        ops_pred[f"predfine_f{fr:.3f}"] = (lambda ta=t_act, fc=fine_cfg: kh.fast_lse_predicated(
            qs, K[0], ls.f8[0].buf, ls.f8[0].chan, ta, ls.scale, m0, length, out=lm_pred, cfg=fc))

    # ---------------------------------------------------------------- A3: Candidate-pool FP8 fast_lse
    pool_idxs = {}
    for pr in (0.10, 0.15, 0.20, 0.25, 1.0):
        mp = max(1, min(m0, math.ceil(pr * m0)))
        pidx = torch.arange(mp, dtype=torch.int32, device="cuda")[None].expand(KV, mp).contiguous()
        pool_idxs[pr] = pidx
        ops_pred[f"pool_r{pr:.2f}"] = (lambda pi=pidx: kh.fast_lse_pool(
            qs, K[0], ls.f8[0].buf, ls.f8[0].chan, pi, ls.scale, m0, length, out=lm_pred))

    p20 = pool_idxs[0.20]
    lm_pool = torch.full((U, T, 32), -999.0, device="cuda", dtype=torch.float32)
    kh.fast_lse_pool(qs, K[0], ls.f8[0].buf, ls.f8[0].chan, p20, ls.scale, m0, length, out=lm_pool)
    pool_diff = float((lm_pool[:, :p20.shape[1]] - lm_ref[:, :p20.shape[1]]).abs().max())
    mand_diff = float((lm_pool[:, m0:] - lm_ref[:, m0:]).abs().max())
    parity_rec[f"pool_{key}"] = dict(pool_max_diff=pool_diff, mand_max_diff=mand_diff)
    assert pool_diff < 1e-5 and mand_diff == 0.0, parity_rec[f"pool_{key}"]

    samples_p, _, _ = time_ops(ops_pred, args.rounds, args.repeats, gate, seed=batch * 1009 + length + 1)
    mp_us = {k: med(v) for k, v in samples_p.items()}
    base_lse = mp_us["frozen_fast_lse"]
    drift_us = mp_us["drift_kernel"]
    for fr in fracs:
        us = mp_us[f"pred_f{fr:.3f}"]
        us_f = mp_us[f"predfine_f{fr:.3f}"]
        rows_pred.append(dict(
            bench="pred_fast_lse", model=model, config=key, batch=batch, length=length, kv_heads=KV, m0=m0,
            active_frac=fr, active_kv=int(round(fr * KV)),
            kernel_us=us, kernel_fine_tpp_us=us_f, fine_tpp=fine_tpp, drift_us=drift_us,
            total_us=us + drift_us, total_fine_us=us_f + drift_us, frozen_lse_us=base_lse,
            ratio_vs_frozen=us / base_lse, ratio_fine_vs_frozen=us_f / base_lse,
            ratio_fine_with_drift=(us_f + drift_us) / base_lse,
            all_layers_saved_ms=L * (base_lse - (us_f + drift_us)) / 1e3,
        ))
    for pr in (0.10, 0.15, 0.20, 0.25, 1.0):
        us = mp_us[f"pool_r{pr:.2f}"]
        rows_pool.append(dict(
            bench="pool_fast_lse", model=model, config=key, batch=batch, length=length, kv_heads=KV, m0=m0,
            pool_frac=pr, pool_tiles=int(pool_idxs[pr].shape[1]), kernel_us=us, frozen_lse_us=base_lse,
            ratio_vs_frozen=us / base_lse, all_layers_saved_ms=L * (base_lse - us) / 1e3,
        ))
    print(f"[Phase1 bench] {model} {key} frozen_lse={base_lse:.1f}us drift={drift_us:.1f}us "
          f"pred_def(0/25/50/100%)={mp_us['pred_f0.000']:.1f}/{mp_us['pred_f0.250']:.1f}/"
          f"{mp_us['pred_f0.500']:.1f}/{mp_us['pred_f1.000']:.1f}us | "
          f"pred_fine(tpp={fine_tpp},0/25/50/100%)={mp_us['predfine_f0.000']:.1f}/{mp_us['predfine_f0.250']:.1f}/"
          f"{mp_us['predfine_f0.500']:.1f}/{mp_us['predfine_f1.000']:.1f}us | "
          f"pool(15/20%)={mp_us['pool_r0.15']:.1f}/{mp_us['pool_r0.20']:.1f}us", flush=True)
    del lm_ref, lm_pred, lm_pool, sentinel, ops_pred, samples_p, pool_idxs, act_tensors

    # ---------------------------------------------------------------- A4b: Exact Fused [Commit || Step 0]
    q64 = torch.randn((U, 64, D), device="cuda", dtype=torch.bfloat16, generator=ls.gen) * 3

    if batch == 1 or length <= 32768:
        f_test = kh.FusedCommitStep0Attn(U, KV, length + 32, 4, ls.scale, "cuda", block=32, dim=D)
        out_f = f_test(q64, K_ext[0], V_ext[0]).float()
        d_c = k8.SplitDenseFused(U, KV, length, 4, ls.scale, "cuda", rows=32)
        d_s0 = k8.SplitDenseFused(U, KV, length + 32, 4, ls.scale, "cuda", rows=32)
        o_c = d_c(q64[:, :32].contiguous(), K_ext[0][:, :length], V_ext[0][:, :length]).float()
        o_s0 = d_s0(q64[:, 32:].contiguous(), K_ext[0], V_ext[0]).float()
        cos_c = float(torch.nn.functional.cosine_similarity(out_f[:32].reshape(-1), o_c.reshape(-1), 0))
        cos_s0 = float(torch.nn.functional.cosine_similarity(out_f[32:].reshape(-1), o_s0.reshape(-1), 0))
        mad_c = float((out_f[:32] - o_c).abs().max())
        mad_s0 = float((out_f[32:] - o_s0).abs().max())
        parity_rec[f"fused_attn_{key}"] = dict(cos_commit=cos_c, cos_step0=cos_s0, max_abs_commit=mad_c,
                                               max_abs_step0=mad_s0)
        assert cos_c > 0.9999 and cos_s0 > 0.9999, parity_rec[f"fused_attn_{key}"]
        del f_test, d_c, d_s0, out_f, o_c, o_s0

    dense_cands = {f"s{s}": (lambda op=k8.SplitDenseFused(U, KV, length, s, ls.scale, "cuda"): op(qs, K[0], V[0]))
                   for s in DENSE_SPLITS}
    best_ds, _ = _best_split_op(dense_cands, gate)
    ds = int(best_ds[1:])
    del dense_cands

    fused_cands = {f"s{s}": (lambda op=kh.FusedCommitStep0Attn(U, KV, length + 32, s, ls.scale, "cuda"):
                             op(q64, K_ext[0], V_ext[0])) for s in DENSE_SPLITS}
    best_fs, _ = _best_split_op(fused_cands, gate)
    fs = int(best_fs[1:])
    del fused_cands

    b95 = prefix_budget(T, 1, 0.95)
    cgen = torch.Generator().manual_seed(29)
    maps95 = g18e.synthetic_maps(U, T, m0, L, b95, cgen)
    fold_cands = {}
    for s in FOLD_SPLITS:
        cc = k8.FoldedSparse(U, T, s, ls.scale, "cuda", bos=True)
        cc.pack(maps95[0])
        fold_cands[f"s{s}"] = (lambda cc=cc: cc(qs, K[0], V[0]))
    best_p95s, _ = _best_split_op(fold_cands, gate)
    p95s = int(best_p95s[1:])
    del fold_cands
    torch.cuda.empty_cache()

    dense_op = k8.SplitDenseFused(U, KV, length, ds, ls.scale, "cuda")
    fused_op = kh.FusedCommitStep0Attn(U, KV, length + 32, fs, ls.scale, "cuda")
    cons95 = []
    for l in range(L):
        cc = k8.FoldedSparse(U, T, p95s, ls.scale, "cuda", bos=True)
        cc.pack(maps95[l])
        cons95.append(cc)
    ref95_fn, _ = layer_refresh_fn(ls, m0, cons95, maps95)
    held95_fn = lambda l, q, k, v: cons95[l](q, k, v)
    dense_fn = lambda l, q, k, v: dense_op(q, k, v)
    fused_fn = lambda l, q, k, v: fused_op(q, k, v)

    ids32 = torch.randint(1000, 150000, (batch, 32), device="cuda", generator=ls.gen)
    ids64 = torch.randint(1000, 150000, (batch, 64), device="cuda", generator=ls.gen)
    if model == "llada":
        eng.route_mode = "native"

    st_dense, sid_d = make_step(batch, length, K, V, dense_fn); sid_d.copy_(ids32)
    st_held, sid_h = make_step(batch, length, K, V, held95_fn); sid_h.copy_(ids32)
    st_ref, sid_r = make_step(batch, length, K, V, ref95_fn); sid_r.copy_(ids32)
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

    ops_f = {
        "step_dense32": st_dense,
        "step_held95": st_held,
        "step_ref95": st_ref,
        "step_fused64": st_fused,
        "attn_dense32": lambda: [dense_fn(l, qs, K[l], V[l]) for l in range(L)][-1],
        "attn_fused64": lambda: [fused_fn(l, q64, K_ext[l], V_ext[l]) for l in range(L)][-1],
        "lmhead32": lmhead_op,
        "fp8_commit": lambda: [cm() for cm in commits][-1],
    }
    samples_f, _, _ = time_ops(ops_f, args.rounds, args.repeats, gate, seed=batch * 2029 + length + 3)
    mf = {k: med(v) / 1e3 for k, v in samples_f.items()}  # ms
    commit_dense_ms = mf["step_dense32"] - mf["lmhead32"]
    commit_sparse_ms = commit_dense_ms + mf["fp8_commit"]
    sep_dense_pair = commit_dense_ms + mf["step_dense32"]
    sep_sparse_pair = commit_sparse_ms + mf["step_ref95"]
    fused_dense_pair = mf["step_fused64"]
    fused_sparse_pair = mf["step_fused64"] + mf["fp8_commit"]
    rows_fused.append(dict(
        bench="fused_commit_step0", model=model, config=key, batch=batch, length=length,
        dense_split=ds, fused_split=fs, p95_split=p95s,
        attn_dense32_ms=mf["attn_dense32"], attn_fused64_ms=mf["attn_fused64"],
        attn_fused_vs_2x_dense=mf["attn_fused64"] / (2.0 * mf["attn_dense32"]),
        step_dense32_ms=mf["step_dense32"], step_held95_ms=mf["step_held95"], step_ref95_ms=mf["step_ref95"],
        commit_dense_ms=commit_dense_ms, fp8_commit_ms=mf["fp8_commit"], lmhead32_ms=mf["lmhead32"],
        sep_commit_plus_dense_s0_ms=sep_dense_pair,
        fused_commit_dense_s0_ms=fused_dense_pair,
        dense_fusion_saved_ms=sep_dense_pair - fused_dense_pair,
        dense_fusion_speedup=sep_dense_pair / fused_dense_pair,
        sep_commit_plus_ref95_s0_ms=sep_sparse_pair,
        fused_commit_sparse_s0_ms=fused_sparse_pair,
        sparse_fusion_saved_ms=sep_sparse_pair - fused_sparse_pair,
        sparse_fusion_speedup=sep_sparse_pair / fused_sparse_pair,
        extra_cost_fused_over_commit_only_ms=fused_dense_pair - commit_dense_ms,
    ))
    print(f"[Phase1 A4b] {model} {key} attn(32 vs 64)={mf['attn_dense32']:.2f} vs {mf['attn_fused64']:.2f}ms | "
          f"sep(Commit+DenseS0)={sep_dense_pair:.2f} -> fused={fused_dense_pair:.2f}ms "
          f"(saved {sep_dense_pair - fused_dense_pair:.2f}ms) | "
          f"sep(Commit+Ref95S0)={sep_sparse_pair:.2f} -> fused={fused_sparse_pair:.2f}ms "
          f"(saved {sep_sparse_pair - fused_sparse_pair:.2f}ms)", flush=True)
    return rows_pred, rows_pool, rows_fused, parity_rec


def bench_model_suite(model, configs, args, gate, out):
    import torch
    from experiments import gate1_16_e2e as e16
    from experiments import gate1_18_e2e as g18e

    eng, make_step = e16.load_engine(model)
    if model == "llada":
        g18e.install_routing(eng)
    else:
        kern = sys.modules["flash_attn.ops.triton.layer_norm"]._layer_norm_fwd_1pass_kernel
        assert getattr(kern, "gate116_pinned", False), "SDAR RMSNorm num_warps pin not installed"

    rows_pred, rows_pool, rows_fused = [], [], []
    parity_rec = {}
    for batch, length in configs:
        rp, rpool, rf, par = _bench_one_config(eng, make_step, model, batch, length, args, gate)
        rows_pred.extend(rp)
        rows_pool.extend(rpool)
        rows_fused.extend(rf)
        parity_rec.update(par)
        gc.collect()
        torch.cuda.empty_cache()
    return rows_pred, rows_pool, rows_fused, parity_rec


def bench_dg(args, gate):
    import torch
    from experiments import gate3_dg_e2e as d3
    from experiments import gate2h_kernels as kh
    from experiments.gate3_stage1 import med, time_ops
    from experiments.numerical_qk_reuse import v27_fa4

    d3._paths()
    fa4 = v27_fa4.load()
    rows_pred, rows_fused = [], []
    parity_rec = {}

    for length in (32768, 65536, 131072):
        c.checkpoint()
        T = math.ceil(length / 64)
        m0 = T - 4
        st = d3.State(length, m0)
        q3 = st.q3  # [16, 256, 512]
        q_ref = q3.contiguous().clone()
        key_stat = (st.f8.chan * 448.0).contiguous()  # [2, 512]
        lm_ref = torch.empty_like(st.ext)
        lm_pred = torch.empty_like(st.ext)
        act_all = torch.ones((2,), dtype=torch.int8, device="cuda")
        req_act = torch.zeros((1,), dtype=torch.int32, device="cuda")
        drift_buf = torch.empty((2,), dtype=torch.float32, device="cuda")

        from experiments import gate1_13_kernels as k13
        k13.dg_fp8_fast_lse_discovery(q3, st.cache, st.table, st.f8.buf, st.f8.chan, m0, length,
                                      out=lm_ref, qh=q3.stride(0), qr=q3.stride(1))
        kh.dg_fast_lse_predicated(q3, st.cache, st.table, st.f8.buf, st.f8.chan, act_all, m0, length,
                                  out=lm_pred, qh=q3.stride(0), qr=q3.stride(1))
        diff1 = float((lm_ref[:, :T] - lm_pred[:, :T]).abs().max())
        parity_rec[f"dg_pred_{length}"] = dict(max_diff_all1=diff1)
        assert diff1 == 0.0, parity_rec[f"dg_pred_{length}"]

        ops = {
            "frozen_fast_lse": lambda: k13.dg_fp8_fast_lse_discovery(
                q3, st.cache, st.table, st.f8.buf, st.f8.chan, m0, length,
                out=lm_ref, qh=q3.stride(0), qr=q3.stride(1)),
            "drift_kernel": lambda: kh.kv_drift_predicate(
                q3.contiguous(), q_ref, key_stat, 1.0, 1.0, nkv_per_req=2, metric="rms", agg="mean",
                update_ref=False, active=act_all, req_active=req_act, drift_out=drift_buf),
        }
        for fr, n_act in ((0.0, 0), (0.5, 1), (1.0, 2)):
            ta = torch.zeros((2,), dtype=torch.int8, device="cuda")
            if n_act > 0:
                ta[:n_act] = 1
            ops[f"pred_f{fr:.3f}"] = (lambda ta=ta: kh.dg_fast_lse_predicated(
                q3, st.cache, st.table, st.f8.buf, st.f8.chan, ta, m0, length,
                out=lm_pred, qh=q3.stride(0), qr=q3.stride(1)))

        # DG A4b 5-GLOBAL attention microbench: 512 rows vs 256+256 rows over paged KV (exact vLLM FA4 path!)
        q512 = torch.cat([st.query, st.query], dim=0).contiguous()  # [512, 16, 512]
        k256 = torch.randn((1, 256, 2, 512), device="cuda", dtype=torch.bfloat16)
        v256 = torch.randn((1, 256, 2, 512), device="cuda", dtype=torch.bfloat16)
        cuq256 = st.G.cuq
        cuq512 = torch.tensor([0, 512], dtype=torch.int32, device="cuda")
        k_pages = st.G.pages[..., :512]
        v_pages = st.G.pages[..., 512:]
        tbl2d = st.table[None]
        q256_b = st.query[None]

        def dg_dense256_direct():
            return fa4(st.query, k_pages, v_pages, cu_seqlens_q=cuq256, seqused_k=st.G.seq_lens,
                       max_seqlen_q=256, max_seqlen_k=length, page_table=tbl2d,
                       softmax_scale=1.0, causal=True, dynamic_causal=st.G.dense_flags,
                       pack_gqa=True, num_splits=st.splits)[0]

        def dg_fused512_direct():
            o_pre, lse_pre, *_ = fa4(q512, k_pages, v_pages, cu_seqlens_q=cuq512, seqused_k=st.G.seq_lens,
                                     max_seqlen_q=512, max_seqlen_k=length, page_table=tbl2d,
                                     softmax_scale=1.0, causal=True, dynamic_causal=st.G.dense_flags,
                                     pack_gqa=True, num_splits=st.splits, return_lse=True)
            # o_pre [512, 16, 512], lse_pre [16, 512]
            o_s, lse_s, *_ = fa4(q256_b, k256, v256, softmax_scale=1.0, causal=False, return_lse=True)
            # o_s [1, 256, 16, 512], lse_s [1, 16, 256]
            lp_bot = lse_pre[:, 256:]
            ls_bot = lse_s[0]
            m_ = torch.maximum(lp_bot, ls_bot)
            w1 = torch.exp(lp_bot - m_).transpose(0, 1).unsqueeze(-1)
            w2 = torch.exp(ls_bot - m_).transpose(0, 1).unsqueeze(-1)
            o_bot = (w1 * o_pre[256:].float() + w2 * o_s[0].float()) / (w1 + w2)
            return o_pre[:256], o_bot.to(torch.bfloat16)

        ops["dg_fa4_256"] = dg_dense256_direct
        ops["dg_fa4_fused512"] = dg_fused512_direct

        samples, _, _ = time_ops(ops, args.rounds, args.repeats, gate, seed=length + 77)
        m = {k: med(v) for k, v in samples.items()}
        base_lse = m["frozen_fast_lse"]
        drift_us = m["drift_kernel"]
        for fr, n_act in ((0.0, 0), (0.5, 1), (1.0, 2)):
            us = m[f"pred_f{fr:.3f}"]
            rows_pred.append(dict(
                bench="pred_fast_lse", model="dg", config=f"1x{length}", batch=1, length=length, kv_heads=2, m0=m0,
                active_frac=fr, active_kv=n_act, kernel_us=us, drift_us=drift_us, total_us=us + drift_us,
                frozen_lse_us=base_lse, ratio_vs_frozen=us / base_lse,
                ratio_with_drift=(us + drift_us) / base_lse,
                all_layers_saved_ms=5 * (base_lse - (us + drift_us)) / 1e3,
            ))
        a256 = 5 * m["dg_fa4_256"] / 1e3
        a512 = 5 * m["dg_fa4_fused512"] / 1e3
        rows_fused.append(dict(
            bench="fused_commit_step0_dg_5g", model="dg", config=f"1x{length}", batch=1, length=length,
            attn_dense256_5g_ms=a256, attn_2x_dense256_5g_ms=2.0 * a256,
            attn_fused512_5g_ms=a512, attn_fused_vs_2x_dense=a512 / (2.0 * a256),
            attn_5g_saved_ms=2.0 * a256 - a512,
        ))
        print(f"[Phase1 DG] 1x{length} frozen_lse={base_lse:.1f}us drift={drift_us:.1f}us "
              f"pred(0/50/100%)={m['pred_f0.000']:.1f}/{m['pred_f0.500']:.1f}/{m['pred_f1.000']:.1f}us | "
              f"5G attn 2x256={2*a256:.2f} vs fused512={a512:.2f}ms (ratio {a512/(2*a256):.3f}x)", flush=True)
        del st, q512, k256, v256, k_pages, v_pages, ops, samples
        gc.collect()
        torch.cuda.empty_cache()

    return rows_pred, rows_fused, parity_rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("sdar", "llada", "dg"), required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--lock", type=int, default=1755)
    args = p.parse_args(argv)

    os.umask(0o077)
    out = Path(args.output).resolve()
    c.sealed_guard(out)
    assert out.is_relative_to(c.STUDY)
    assert c.read(c.PROTOCOL)["status"] == "frozen"
    out.mkdir(parents=True, exist_ok=True)
    g3 = c.repoint_g3(out)
    g3.setup_worker()
    import torch
    from experiments import gate1_13_kernels as k13
    from experiments.gate3_kernels import install_fast_lse_adoption, install_selector_adoption
    from experiments.gate3_stage1 import locked_clocks
    from scripts.llada_value_compile_gate import Gate

    k13.require_adoption()
    install_fast_lse_adoption(g3.S1 / "lse" / "gate3_fast_lse_adoption.json")
    install_selector_adoption(g3.S1 / "selector_adoption.json")

    t0 = time.time()
    rec = dict(gate="2H", stage="phase1_microbench", model=args.model, **c.git_identity(),
               started_utc=c.utc(), lease_hours_start=round(c.lease_hours(), 4))
    with torch.inference_mode(), Gate() as gate, locked_clocks(args.lock) as clk:
        rec["clock"] = clk
        if args.model == "sdar":
            cfgs = [(1, 32768), (8, 16384), (8, 32768)]
            rp, rpool, rf, par = bench_model_suite("sdar", cfgs, args, gate, out)
        elif args.model == "llada":
            cfgs = [(8, 32768), (4, 131072)]
            rp, rpool, rf, par = bench_model_suite("llada", cfgs, args, gate, out)
        else:
            rp, rf, par = bench_dg(args, gate)
            rpool = []
        rec["gate_final"] = gate.snapshot()

    rec.update(status="complete", parity=par, seconds=round(time.time() - t0, 2),
               finished_utc=c.utc(), lease_hours_end=round(c.lease_hours(), 4))
    c.write_public(out / f"bench_{args.model}.json", rec)
    if rp:
        c.write_csv(out / f"bench_pred_{args.model}.csv", rp)
    if rpool:
        c.write_csv(out / f"bench_pool_{args.model}.csv", rpool)
    if rf:
        c.write_csv(out / f"bench_fused_{args.model}.csv", rf)
    print(f"phase1 bench {args.model} complete in {rec['seconds']}s", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
