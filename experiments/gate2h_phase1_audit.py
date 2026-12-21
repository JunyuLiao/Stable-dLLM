"""Gate 2H (D-090) Phase 1 Mechanistic Drift, Cross-Block Alignment & Candidate-Pool Audit across SDAR-8B-Chat-b32,
LLaDA2.2-mini, and DiffusionGemma-26B-A4B on exposed dev cohorts ONLY.

Runs on the native dense / all-kept trajectory (zero sparse-feedback confounder) and observes EVERY layer, EVERY KV
head, EVERY denoising step ``t = 0, 1, ...`` (up to ``max_canvases`` blocks per item), AND every Commit pass:

1. **A1 zero-KV-read drift signals vs ground-truth ``fix@95`` map drift:**
   Computes per-(layer, kv_head) ``dz_max`` (from existing ``FP8Keys.chan``), ``dz_rms``, ``dz_std`` (mean-centered),
   ``dz_cov`` (exact empirical logit std via centered prefix key covariance), ``cos``, ``rel_l2`` across aggregations
   (``mean``, ``max``, ``head_max_row_mean``, plus ``masked_mean`` on still-masked rows), paired against ground-truth
   ``jaccard``, ``mass_recall``, ``rmax_fresh``, ``rmax_stale``, and ``rmax_jump`` vs Step 0 (``t >= 1``) AND vs
   Step 1 (``t >= 2``, the post-shock baseline for A2 / A4b).
2. **A2 (``carry_first``) vs A4a (Commit-pass attention) cross-block Step-0 alignment:**
   For every block ``c >= 2`` Step 0, compares true ``@95`` Step-0 map against:
   (a) ``carry_first`` (Block c-1 last denoise mask),
   (b) ``commit_all`` (Block c-1 dense Commit pass all rows),
   (c) ``commit_tail`` (trailing 1/4 of Block c-1 Commit rows),
   (d) ``commit_last1`` (final token of Block c-1 Commit pass),
   plus cross-block query drift (``q(c, Step 0)`` vs ``q(c-1, last)`` and ``q(c, Step 1)`` vs ``q(c-1, last)``).
3. **A3 candidate-pool recall & Rmax degradation (10% / 15% / 20% / 25% of optional tiles):**
   Measures tile recall and ``rmax_pool - rmax_fresh`` for pools built from Step 0 vs built from Step 1.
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
from experiments import gate1_11_kernels as k11  # noqa: E402,F401
from experiments import gate1_12_kernels as k12  # noqa: E402,F401
from experiments import gate1_13_kernels as k13  # noqa: E402,F401
from experiments import gate1_13_policy as p13  # noqa: E402,F401
from experiments import gate3_kernels as k3  # noqa: E402,F401
from experiments import gate2h_common as c  # noqa: E402
from experiments import gate2h_kernels as kh  # noqa: E402
from experiments import gate2g_math as gm  # noqa: E402
from experiments.gate1_bvsa_selectors import prefix_budget  # noqa: E402

POOL_FRACS = (0.10, 0.15, 0.20, 0.25)
NL = {"sdar": 36, "llada": 20, "dg": 5}
DG_GLOBAL = (5, 11, 17, 23, 29)


def _select95(lm, mand_cols, mand_tiles, b95, m0, tiles, units, rows, *, arm, q=None, k=None, scale=None, dg=False):
    quota, cap, floor = p13.plan(arm, b95, m0)
    if m0 <= 0 or quota >= m0:
        return torch.ones((units, tiles), dtype=torch.bool, device=lm.device)
    work = k10.FloorWorkspace(units, lm.shape[1], rows, cap, tiles, lm.device)
    if dg:
        return k3.select_principled_fast(
            lm.clone(), mand_cols, cap, units * quota, form=arm.rank, tiles=tiles,
            mandatory_tiles=mand_tiles, workspace=work, floor=floor,
        ).clone()
    return k3.select_principled_fast(
        lm.clone(), mand_tiles, cap, units * quota, workspace=work, form=arm.rank, tiles=tiles,
        mandatory_tiles=mand_tiles, bos=arm.bos, q=q, k=k, scale=scale,
        units_per_kv=units // k.shape[0], floor=floor,
    ).clone()


def _eval_mask_per_kv(p_opt, live, keep_ref, keep_fresh, kv_heads):
    """Per-KV-head metrics comparing ``keep_ref [U, m0]`` against ``keep_fresh [U, m0]`` under current probabilities
    ``p_opt [U, m0, R]`` and ``live [U, R]``."""
    U, m0, R = p_opt.shape
    upg = U // kv_heads
    kr = keep_ref[:, :m0].bool()
    kf = keep_fresh[:, :m0].bool()
    # Jaccard per KV head (micro-averaged across its upg units)
    inter = (kr & kf).reshape(kv_heads, upg * m0).float().sum(1)
    union = (kr | kf).reshape(kv_heads, upg * m0).float().sum(1).clamp_min(1.0)
    jacc = inter / union
    # Max-row tile mass recall
    umax = (p_opt * live[:, None, :].float()).amax(dim=2)  # [U, m0]
    m_ref = (umax * kr.float()).reshape(kv_heads, upg * m0).sum(1)
    m_fresh = (umax * kf.float()).reshape(kv_heads, upg * m0).sum(1).clamp_min(1e-12)
    mrec = (m_ref / m_fresh).clamp(0.0, 1.0)
    # Worst-row omitted optional mass Rmax per KV head (max over rows and units in KV group, and mean over units)
    r_ref = (p_opt * (~kr[:, :, None]).float()).sum(dim=1) * live.float()  # [U, R]
    r_fresh = (p_opt * (~kf[:, :, None]).float()).sum(dim=1) * live.float()
    rmax_ref_u = r_ref.amax(dim=1).reshape(kv_heads, upg)
    rmax_fresh_u = r_fresh.amax(dim=1).reshape(kv_heads, upg)
    return dict(
        jacc=jacc.cpu().tolist(),
        mass_recall=mrec.cpu().tolist(),
        rmax_ref_max=rmax_ref_u.amax(dim=1).cpu().tolist(),
        rmax_ref_mean=rmax_ref_u.mean(dim=1).cpu().tolist(),
        rmax_fresh_max=rmax_fresh_u.amax(dim=1).cpu().tolist(),
        rmax_fresh_mean=rmax_fresh_u.mean(dim=1).cpu().tolist(),
        rmax_jump_max=(rmax_ref_u.amax(dim=1) - rmax_fresh_u.amax(dim=1)).cpu().tolist(),
        rmax_jump_mean=(rmax_ref_u.mean(dim=1) - rmax_fresh_u.mean(dim=1)).cpu().tolist(),
    )


def _adapt_prev_keep(prev_keep, prev_m0, m0, tiles):
    """Extend a previous canvas's keep map ``[U, T_prev]`` to ``[U, tiles]`` for carry_first / A4a.
    Any newly committed prefix tiles ``[prev_m0, m0)`` are set to True (they were mandatory in Block c-1),
    and the new mandatory tiles ``[m0, tiles)`` are set to True."""
    U = prev_keep.shape[0]
    out = torch.zeros((U, tiles), dtype=torch.bool, device=prev_keep.device)
    copy_m = min(prev_m0, m0)
    if copy_m > 0:
        out[:, :copy_m] = prev_keep[:, :copy_m]
    if m0 > copy_m:
        # Newly committed tiles from Block c-1: keep them (or wait—we also measure strict-budget carry below!)
        out[:, copy_m:m0] = True
    out[:, m0:tiles] = True
    return out


def _adapt_prev_keep_strict(prev_keep, prev_m0, m0, tiles):
    """Same as ``_adapt_prev_keep`` EXCEPT newly committed tiles ``[prev_m0, m0)`` are NOT forced kept
    (keeps exact prior optional set without inflating budget by +1 tile)."""
    U = prev_keep.shape[0]
    out = torch.zeros((U, tiles), dtype=torch.bool, device=prev_keep.device)
    copy_m = min(prev_m0, m0)
    if copy_m > 0:
        out[:, :copy_m] = prev_keep[:, :copy_m]
    out[:, m0:tiles] = True
    return out


def _build_pools(p_opt, live, kv_heads, m0):
    """Build top-M candidate tile indices ``[KV, M]`` per KV head ranked by max over (G units, live rows)."""
    U, _, _ = p_opt.shape
    upg = U // kv_heads
    # Score per (kv_head, tile)
    score = (p_opt * live[:, None, :].float()).amax(dim=2).reshape(kv_heads, upg, m0).amax(dim=1)  # [KV, m0]
    order = torch.argsort(score, dim=1, descending=True)
    pools = {}
    for fr in POOL_FRACS:
        mp = max(1, min(m0, math.ceil(fr * m0)))
        pools[fr] = order[:, :mp].to(torch.int32).contiguous()
    return pools


def _eval_pools(lm, p_opt, live, keep_fresh, pools, kv_heads, m0, tiles, mand_cols, mand_tiles, b95, rows, *,
                arm, q=None, k=None, scale=None, dg=False):
    """Evaluate tile recall and Rmax degradation when re-selecting @95 strictly inside each candidate pool."""
    U = lm.shape[0]
    upg = U // kv_heads
    kf_opt = keep_fresh[:, :m0].bool()
    res = {}
    for fr, pidx in pools.items():
        # Tile recall: fraction of fresh @95 optional tiles present in the KV head's candidate pool
        in_pool_kv = torch.zeros((kv_heads, m0), dtype=torch.bool, device=lm.device)
        in_pool_kv.scatter_(1, pidx.long(), True)
        in_pool_u = in_pool_kv.repeat_interleave(upg, dim=0)  # [U, m0]
        hit = (kf_opt & in_pool_u).reshape(kv_heads, upg * m0).float().sum(1)
        tot = kf_opt.reshape(kv_heads, upg * m0).float().sum(1).clamp_min(1.0)
        tile_recall = (hit / tot).cpu().tolist()
        # Reselect @95 strictly inside candidate pool
        lm_p = lm.clone()
        lm_p[:, :m0, :] = torch.where(in_pool_u[:, :, None], lm_p[:, :m0, :], torch.full_like(lm_p[:, :m0, :], -1e9))
        kp = _select95(lm_p, mand_cols, mand_tiles, b95, m0, tiles, U, rows, arm=arm, q=q, k=k, scale=scale, dg=dg)
        ev = _eval_mask_per_kv(p_opt, live, kp, keep_fresh, kv_heads)
        res[f"p{int(round(fr*100))}"] = dict(
            tile_recall=tile_recall,
            jacc=ev["jacc"],
            rmax_jump_max=ev["rmax_jump_max"],
            rmax_jump_mean=ev["rmax_jump_mean"],
        )
    return res


def _drift_bundle(q, q_ref, scale, kstats, f8_chan, kv_heads, row_mask=None):
    """Compute all candidate zero-KV-read drift metrics per KV head."""
    dm = kh.compute_drift_metrics_ref(
        q, q_ref, scale,
        chan_max=f8_chan * kh.FP8_MAX,
        key_rms=kstats.rms,
        key_std=kstats.std,
        key_cov=kstats.cov,
    )
    out = {}
    for name in ("dz_max", "dz_rms", "dz_std", "dz_cov", "cos", "rel_l2"):
        t = dm[name]
        for agg in ("mean", "max", "head_max_row_mean"):
            out[f"{name}_{agg}"] = kh.aggregate_kv_drift(t, kv_heads, mode=agg).cpu().tolist()
        if row_mask is not None and bool(row_mask.any()):
            out[f"{name}_masked_mean"] = kh.aggregate_kv_drift(t, kv_heads, mode="mean", row_mask=row_mask).cpu().tolist()
    return out


class DriftAuditor:
    """Model-agnostic per-item mechanistic drift auditor for SDAR, LLaDA, and DG."""

    def __init__(self, model, layers, kv_heads, head_dim, scale, arm, max_canvases=6, dg=False):
        self.model = model
        self.layers = tuple(layers)
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.scale = scale
        self.arm = arm
        self.max_canvases = max_canvases
        self.dg = dg
        self.reset_request()

    def reset_request(self):
        self.kstats = {}
        self.f8 = {}
        self.canvas_idx = 0
        self.cur_start = None
        self.call_in_canvas = 0
        self.s0 = {}            # layer -> dict(q, keep, pools, m0)
        self.s1 = {}            # layer -> dict(q, keep, pools, m0)
        self.prev = {}          # layer -> dict(q, keep, m0)
        self.prev_canvas_last = {}    # layer -> dict(q, keep, m0)
        self.prev_canvas_commit = {}  # layer -> dict(q, keep_all, keep_tail, keep_last1, m0)
        self.within_rows = []
        self.cross_rows = []
        self.pool_rows = []
        self.commit_seen = 0

    def _ensure_prefix(self, layer, k_src, upto, device, table=None):
        if layer not in self.f8 or upto > self.f8[layer].buf.shape[1]:
            old = self.f8.get(layer)
            cap = max(upto + 2048, (k_src.shape[1] if table is None else upto) + 2048)
            f8 = k10.FP8Keys(self.kv_heads, cap, self.head_dim, device)
            if old is not None:
                f8.chan.copy_(old.chan)
                f8.buf[:, :old.filled].copy_(old.buf[:, :old.filled])
                f8.filled = old.filled
            self.f8[layer] = f8
        f8 = self.f8[layer]
        prev_filled = f8.filled
        if upto > prev_filled:
            f8.extend(k_src, upto, table=table)
            if layer not in self.kstats:
                self.kstats[layer] = kh.PrefixKeyStats(self.kv_heads, self.head_dim, device, with_cov=True)
            if table is None:
                k_new = k_src[:, prev_filled:upto]
            else:
                ps = k_src.shape[2]
                pages = table[:(upto + ps - 1) // ps].long()
                k_flat = k_src[pages, :, :, :self.head_dim].transpose(0, 1).flatten(1, 2)
                k_new = k_flat[:, prev_filled:upto]
            self.kstats[layer].extend(k_new)
        return f8, self.kstats[layer]

    def _discover_and_probs(self, layer, q, k_src, length, m0, tiles, f8, *, table=None):
        units = q.shape[0] * ((q.shape[1] + 127) // 128) if self.dg else q.shape[0]
        if self.dg:
            n = q.shape[1]
            ext = torch.empty((units, tiles + 1, 128), device=q.device, dtype=torch.float32)
            k13.dg_fp8_fast_lse_discovery(q, k_src, table, f8.buf, f8.chan, m0, length,
                                          out=ext, qh=q.stride(0), qr=q.stride(1))
            k0 = k_src.index_select(0, table[:1].long())[0, :, 0, :512].float()
            bos_buf = torch.full((16, ((n + 127) // 128) * 128), -float("inf"), device=q.device)
            bos_buf[:, :n] = torch.einsum("hrd,hd->hr", q.float(), k0.repeat_interleave(8, 0))
            k11.bos_phantom_inplace(ext, tiles, bos_buf.view(units, 128))
            mand_cols = range(m0, tiles + 1)
            mand_tiles = range(m0, tiles)
            p, pbos, live = gm.tile_probs(ext, mand_cols, None)
            return ext, mand_cols, mand_tiles, p, live, units, 128
        else:
            lm = torch.empty((units, tiles, 32), device=q.device, dtype=torch.float32)
            k3.fast_lse(q, k_src, f8.buf, f8.chan, self.scale, m0, length, out=lm)
            mand_tiles = range(m0, tiles)
            bos = k12.bos_logit_reference(q, k_src, self.scale, units // self.kv_heads)
            p, pbos, live = gm.tile_probs(lm, mand_tiles, bos)
            return lm, mand_tiles, mand_tiles, p, live, units, 32

    def on_commit_layer(self, layer, q, k_src, length, start, *, table=None):
        """Record A4a commit-pass masks (all rows, trailing 1/4 rows, last 1 row) for predicting next block Step 0."""
        if layer not in self.layers or self.canvas_idx > self.max_canvases:
            return
        m0 = start // 64
        tiles = k10.tile_count(length)
        if m0 <= 0:
            return
        f8, _ = self._ensure_prefix(layer, k_src, 64 * m0, q.device, table=table)
        lm, mand_cols, mand_tiles, p, live, units, rows = self._discover_and_probs(
            layer, q, k_src, length, m0, tiles, f8, table=table)
        b95 = prefix_budget(tiles, len(mand_tiles), 0.95)
        k_kw = dict(arm=self.arm, q=None if self.dg else q, k=None if self.dg else k_src,
                    scale=self.scale, dg=self.dg)
        keep_all = _select95(lm, mand_cols, mand_tiles, b95, m0, tiles, units, rows, **k_kw)
        # Trailing 1/4 rows (last 8 rows on SDAR/LLaDA, last 64 rows on DG) and final 1 row
        n_q = q.shape[1]
        tail_n = max(1, n_q // 4)
        if not self.dg:
            lm_tail = lm.clone()
            lm_tail[:, :, :n_q - tail_n] = -float("inf")
            keep_tail = _select95(lm_tail, mand_cols, mand_tiles, b95, m0, tiles, units, rows, **k_kw)
            lm_last1 = lm.clone()
            lm_last1[:, :, :n_q - 1] = -float("inf")
            keep_last1 = _select95(lm_last1, mand_cols, mand_tiles, b95, m0, tiles, units, rows, **k_kw)
        else:
            # DG units = 16 heads * qb (rows per unit = 128; live rows in [0, n_q))
            qb = (n_q + 127) // 128
            lm_tail = lm.clone().view(16, qb, lm.shape[1], 128)
            lm_last1 = lm.clone().view(16, qb, lm.shape[1], 128)
            row_ids = (torch.arange(qb, device=q.device)[:, None] * 128 + torch.arange(128, device=q.device)[None, :])
            keep_tmask = (row_ids >= n_q - tail_n) & (row_ids < n_q)
            keep_l1mask = (row_ids == n_q - 1)
            lm_tail = torch.where(keep_tmask[None, :, None, :], lm_tail, torch.full_like(lm_tail, -float("inf")))
            lm_last1 = torch.where(keep_l1mask[None, :, None, :], lm_last1, torch.full_like(lm_last1, -float("inf")))
            keep_tail = _select95(lm_tail.reshape(units, lm.shape[1], 128), mand_cols, mand_tiles, b95, m0, tiles,
                                  units, rows, **k_kw)
            keep_last1 = _select95(lm_last1.reshape(units, lm.shape[1], 128), mand_cols, mand_tiles, b95, m0, tiles,
                                   units, rows, **k_kw)
        self.prev_canvas_commit[layer] = dict(
            q=q.detach().clone(), keep_all=keep_all, keep_tail=keep_tail, keep_last1=keep_last1,
            m0=m0, tiles=tiles, n_q=n_q,
        )
        if layer == self.layers[0]:
            self.commit_seen += 1

    def on_denoise_layer(self, layer, q, k_src, length, start, masked_rows, *, table=None):
        """Record within-block drift, cross-block Step-0 alignment, and candidate-pool recall for one layer call."""
        if layer not in self.layers:
            return
        if layer == self.layers[0]:
            if start != self.cur_start:
                # Transition to new canvas: save last denoising state as prev_canvas_last
                if self.cur_start is not None:
                    self.prev_canvas_last = dict(self.prev)
                self.cur_start = start
                self.canvas_idx += 1
                self.call_in_canvas = 0
                self.s0.clear()
                self.s1.clear()
                self.prev.clear()
            self.call_in_canvas += 1
        if self.canvas_idx > self.max_canvases:
            return
        m0 = start // 64
        tiles = k10.tile_count(length)
        if m0 < 4:
            return
        f8, kstats = self._ensure_prefix(layer, k_src, 64 * m0, q.device, table=table)
        lm, mand_cols, mand_tiles, p, live, units, rows = self._discover_and_probs(
            layer, q, k_src, length, m0, tiles, f8, table=table)
        b95 = prefix_budget(tiles, len(mand_tiles), 0.95)
        k_kw = dict(arm=self.arm, q=None if self.dg else q, k=None if self.dg else k_src,
                    scale=self.scale, dg=self.dg)
        keep = _select95(lm, mand_cols, mand_tiles, b95, m0, tiles, units, rows, **k_kw)
        p_opt = p[:, :m0, :]
        t = self.call_in_canvas - 1  # 0-indexed step within canvas
        unmasked_frac = float((~masked_rows).float().mean()) if masked_rows is not None else float("nan")
        n_q = q.shape[1]

        if t == 0:
            pools_s0 = _build_pools(p_opt, live, self.kv_heads, m0)
            self.s0[layer] = dict(q=q.detach().clone(), keep=keep, pools=pools_s0, m0=m0, n_q=n_q)
            # Cross-block Step-0 alignment (canvas >= 2)
            if self.canvas_idx >= 2 and layer in self.prev_canvas_last:
                pl = self.prev_canvas_last[layer]
                rec = dict(canvas=self.canvas_idx, layer=layer, m0=m0, tiles=tiles, b95=b95)
                if pl["keep"].shape[0] == units:
                    cf_keep = _adapt_prev_keep(pl["keep"], pl["m0"], m0, tiles)
                    cf_strict = _adapt_prev_keep_strict(pl["keep"], pl["m0"], m0, tiles)
                    rec["carry_first"] = _eval_mask_per_kv(p_opt, live, cf_keep, keep, self.kv_heads)
                    rec["carry_strict"] = _eval_mask_per_kv(p_opt, live, cf_strict, keep, self.kv_heads)
                    if pl["q"].shape == q.shape:
                        rec["drift_vs_prev_last"] = _drift_bundle(q, pl["q"], self.scale, kstats, f8.chan, self.kv_heads)
                if layer in self.prev_canvas_commit:
                    pc = self.prev_canvas_commit[layer]
                    if pc["keep_all"].shape[0] == units:
                        for cname in ("keep_all", "keep_tail", "keep_last1"):
                            ak = _adapt_prev_keep(pc[cname], pc["m0"], m0, tiles)
                            rec[f"commit_{cname[5:]}"] = _eval_mask_per_kv(p_opt, live, ak, keep, self.kv_heads)
                        if pc["q"].shape == q.shape:
                            rec["drift_vs_commit"] = _drift_bundle(q, pc["q"], self.scale, kstats, f8.chan, self.kv_heads)
                self.cross_rows.append(rec)
        else:
            if t == 1:
                pools_s1 = _build_pools(p_opt, live, self.kv_heads, m0)
                self.s1[layer] = dict(q=q.detach().clone(), keep=keep, pools=pools_s1, m0=m0, n_q=n_q)
            s0 = self.s0.get(layer)
            if s0 is not None and s0["q"].shape == q.shape:
                ev_s0 = _eval_mask_per_kv(p_opt, live, s0["keep"], keep, self.kv_heads)
                dr_s0 = _drift_bundle(q, s0["q"], self.scale, kstats, f8.chan, self.kv_heads, row_mask=masked_rows)
                row = dict(
                    canvas=self.canvas_idx, step=t, layer=layer, m0=m0, tiles=tiles, b95=b95,
                    unmasked_frac=unmasked_frac, vs_s0_eval=ev_s0, vs_s0_drift=dr_s0,
                )
                # Also vs Step 1 (for t >= 2)
                s1 = self.s1.get(layer)
                if t >= 2 and s1 is not None and s1["q"].shape == q.shape:
                    row["vs_s1_eval"] = _eval_mask_per_kv(p_opt, live, s1["keep"], keep, self.kv_heads)
                    row["vs_s1_drift"] = _drift_bundle(q, s1["q"], self.scale, kstats, f8.chan, self.kv_heads,
                                                       row_mask=masked_rows)
                # Also vs prev_canvas_last at Step 1 (checks whether cross-block carry can even skip Step 1!)
                if t == 1 and self.canvas_idx >= 2 and layer in self.prev_canvas_last:
                    pl = self.prev_canvas_last[layer]
                    if pl["keep"].shape[0] == units and pl["q"].shape == q.shape:
                        cf = _adapt_prev_keep(pl["keep"], pl["m0"], m0, tiles)
                        row["s1_vs_prev_canvas_eval"] = _eval_mask_per_kv(p_opt, live, cf, keep, self.kv_heads)
                        row["s1_vs_prev_canvas_drift"] = _drift_bundle(q, pl["q"], self.scale, kstats, f8.chan,
                                                                       self.kv_heads)
                self.within_rows.append(row)

                # Candidate pool audit (sampled at key steps t in {1, 2, 3, 4, 6, 8, 12} to keep runtime fast!)
                if t in (1, 2, 3, 4, 6, 8, 12):
                    prow = dict(canvas=self.canvas_idx, step=t, layer=layer, m0=m0, b95=b95)
                    prow["pool_from_s0"] = _eval_pools(
                        lm, p_opt, live, keep, s0["pools"], self.kv_heads, m0, tiles, mand_cols, mand_tiles,
                        b95, rows, **k_kw)
                    if t >= 2 and s1 is not None:
                        prow["pool_from_s1"] = _eval_pools(
                            lm, p_opt, live, keep, s1["pools"], self.kv_heads, m0, tiles, mand_cols, mand_tiles,
                            b95, rows, **k_kw)
                    self.pool_rows.append(prow)

        self.prev[layer] = dict(q=q.detach().clone(), keep=keep, m0=m0, n_q=n_q)


# ================================================================================================ SDAR / LLaDA runner
def run_sdar_llada(args, out, log):
    c.rebind_gate2e()
    from experiments import gate2e_runner as r2e
    from scripts.llada_value_compile_gate import Gate
    nsa, r21, r22 = r2e.bind()
    model = args.model
    r21.STATE["model"] = model
    cohorts = {}
    for spec in args.cohorts:
        name, lim = (spec.split(":") + ["0"])[:2]
        c.sealed_guard(name)
        rows = r2e.load_cohort(name, model, 8)[0]
        if int(lim) > 0:
            rows = rows[:int(lim)]
        cohorts[name] = rows
    all_rows = [r for rs in cohorts.values() for r in rs]
    t0 = time.perf_counter()
    h = r22.make_harness(r21, model, all_rows, c.STUDY)
    log(f"harness {model} built in {time.perf_counter() - t0:.1f}s")
    arm = p13.parse_arm113("geo:2:disc=fast")
    scale = h.rt.SCALE if model == "sdar" else 128 ** -0.5
    kv_heads = 8 if model == "sdar" else 4
    layers = tuple(range(NL[model]))
    auditor = DriftAuditor(model, layers, kv_heads, 128, scale, arm, max_canvases=args.max_canvases, dg=False)

    # Hook forward/route to capture denoise + commit queries/keys + current masked_rows without altering trajectory!
    cur_masked = [None]
    if model == "sdar":
        eng = h.engine
        orig_fwd = eng.forward

        def audit_forward(ids, start, phase, route=None, logits=True):
            if phase == "denoise":
                cur_masked[0] = (ids == c.MASK_ID["sdar"])
            elif phase == "commit":
                cur_masked[0] = None
            if phase not in ("denoise", "commit"):
                return orig_fwd(ids, start, phase, route, logits)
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
                if phase == "denoise":
                    auditor.on_denoise_layer(i, q, kall, end, start, cur_masked[0])
                    o = route(i, q, kall, vall)
                else:
                    auditor.on_commit_layer(i, q, kall, end, start)
                    o = eng.dense(q, kall, vall)
                hh = hh + attn.o_proj(o.reshape(1, n, 32 * 128))
                hh = hh + layer.mlp(layer.post_attention_layernorm(hh))
            if not logits:
                return None
            return eng.model.lm_head(eng.core.norm(hh))[0].float()

        eng.forward = audit_forward
    else:
        hh = h.h
        orig_lfwd = hh._llada_forward

        def audit_llada_fwd(input_ids=None, attention_mask=None, position_ids=None, **kw):
            ids_all = input_ids if input_ids is not None else kw.get("inputs")
            if hh.in_joint and ids_all is not None:
                s, e = hh.runtime.block_start, hh.runtime.block_end
                cur_masked[0] = (ids_all[0, s:e] == c.MASK_ID["llada"])
            else:
                cur_masked[0] = None
            return orig_lfwd(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, **kw)

        hh._llada_forward = audit_llada_fwd

    status = "complete"
    with Gate() as gate:
        try:
            for cname, rows in cohorts.items():
                sub = f"{model}_{cname}"
                shard_dir = c.private_dir(c.PRIVATE / "phase1_audit" / c.run_key(out) / sub)
                for row in rows:
                    idx = row["_idx"]
                    sf = shard_dir / f"item_{idx:03d}.json"
                    if sf.exists():
                        continue
                    c.checkpoint(args.stop_hours)
                    t_item = time.perf_counter()
                    prefill_s = h.prefill(row)
                    auditor.reset_request()
                    spec = r22.Arm("allkept_fa4", model)
                    route = r22.make_route(h, r21, spec, audit=True)
                    if model == "llada":
                        # Wrap both denoise and commit through adapter.route via route wrapper + originals['route']
                        orig_r = route.route

                        def w_route(q, k, v, layer, scale_, instrument):
                            auditor.on_denoise_layer(layer, q[0], k[0], k.shape[2], h.a.rt.block_start, cur_masked[0])
                            return orig_r(q, k, v, layer, scale_, instrument)

                        route.route = w_route
                        orig_orig = h.originals["route"]

                        def w_non_denoise(q, k, v, layer, scale_, *, offset=0, block_size=0):
                            if h.a.rt.phase == "commit":
                                auditor.on_commit_layer(layer, q[0], k[0], k.shape[2], offset)
                            return orig_orig(q, k, v, layer, scale_, offset=offset, block_size=block_size)

                        h.originals["route"] = w_non_denoise
                    try:
                        res = h.generate(row, route)
                    finally:
                        if model == "llada":
                            h.originals["route"] = orig_orig
                    payload = dict(
                        model=model, cohort=cname, idx=idx, item_key=row["item_key"],
                        prompt_tokens=len(row["ids"]), N=res["N"], C=res["C"],
                        block_calls=res["block_calls"], commit_seen=auditor.commit_seen,
                        within=auditor.within_rows, cross=auditor.cross_rows, pools=auditor.pool_rows,
                    )
                    c.write_private(sf, payload)
                    pub = dict(
                        gate="2H", stage="phase1_audit", model=model, cohort=cname, idx=idx,
                        item_key=row["item_key"], prompt_tokens=len(row["ids"]), N=res["N"], C=res["C"],
                        commit_seen=auditor.commit_seen,
                        n_within=len(auditor.within_rows), n_cross=len(auditor.cross_rows),
                        n_pools=len(auditor.pool_rows), seconds=round(time.perf_counter() - t_item, 2),
                        lease_hours=round(c.lease_hours(), 4),
                    )
                    c.append_public(out / sub / "records.jsonl", pub)
                    log(f"{sub} #{idx} P={len(row['ids'])} N={res['N']} C={res['C']} commits={auditor.commit_seen} "
                        f"within={len(auditor.within_rows)} cross={len(auditor.cross_rows)} t={pub['seconds']:.1f}s")
                    del route, payload
                    gc.collect()
                    torch.cuda.empty_cache()
        except TimeoutError:
            status = "cutoff"
        gsnap = gate.snapshot()
    return status, dict(gate="2H", stage="phase1_audit", model=model, status=status, gate_final=gsnap,
                        **c.git_identity(), finished_utc=c.utc(), lease_hours=round(c.lease_hours(), 4))


# ================================================================================================ DG runner
def run_dg(args, out, log):
    c.rebind_gate2e()
    from experiments import gate2e_dg as e2dg
    from experiments import gate2d_dg as d2
    from experiments import gate3_dg_e2e as e3
    from scripts.llada_value_compile_gate import Gate
    ns, r = e2dg.bind()
    d2.STATE["observer"] = True
    binding = r.setup()
    _, prep, _ = e3.gw45k_items()

    cohorts = {}
    for spec in args.cohorts:
        name, lim = (spec.split(":") + ["0"])[:2]
        c.sealed_guard(name)
        if name == "lbv1":
            rows = e2dg.lbv1_rows()
        elif name == "lbv2":
            rows = d2.lbv2_rows(24)
        elif name == "gw45k":
            rows = d2.gw45k_rows()[0]
        else:
            raise SystemExit(f"unknown DG cohort {name}")
        if int(lim) > 0:
            rows = rows[:int(lim)]
        cohorts[name] = rows

    arm = p13.parse_arm113(d2.STATE["ns"].PRIMAL)
    auditor = DriftAuditor("dg", DG_GLOBAL, 2, 512, 1.0, arm, max_canvases=args.max_canvases, dg=True)

    t0 = time.time()
    status = "complete"
    with torch.inference_mode(), Gate() as gate:
        worker, runner, gqa = d2.build_worker()
        log(f"DG built in {time.time() - t0:.0f}s")
        rt = worker.rt
        orig_before = rt.before
        orig_attn = rt.attention
        commit_geom = [None]
        cur_masked = [None]

        # Track exact still-unaccepted (masked) positions via DiffusionGemma's native sampler observer
        class MaskObs:
            def __init__(self):
                self.pre = None
                self.steps = []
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

        def audit_before(phase, length, query_start, nquery):
            if phase == "commit":
                commit_geom[0] = (length, query_start, nquery)
            return orig_before(phase, length, query_start, nquery)

        def audit_attn(impl, layer, query, key, value, cache, md, output, *args_, **kwargs_):
            import re
            index = int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1))
            if index in DG_GLOBAL:
                n = md.num_actual_tokens
                q = query[:n].transpose(0, 1)
                table = md.block_table[0]
                if rt.phase == "denoise":
                    obs = d2.STATE.get("obs")
                    mm = None
                    if obs is not None and obs.cur_canvas == rt.canvas and obs.unaccepted is not None \
                            and obs.unaccepted.numel() == n:
                        mm = obs.unaccepted.to(q.device)
                    elif rt.call == 1:
                        mm = torch.ones((n,), dtype=torch.bool, device=q.device)
                    auditor.on_denoise_layer(index, q, cache, rt.length, rt.current_start, mm, table=table)
                elif rt.phase == "commit" and commit_geom[0] is not None:
                    clen, cstart, cn = commit_geom[0]
                    auditor.on_commit_layer(index, q, cache, clen, cstart, table=table)
            return orig_attn(impl, layer, query, key, value, cache, md, output, *args_, **kwargs_)

        rt.before = audit_before
        rt.attention = audit_attn
        try:
            for cname, rows in cohorts.items():
                sub = f"dg_{cname}"
                shard_dir = c.private_dir(c.PRIVATE / "phase1_audit" / c.run_key(out) / sub)
                for row in rows:
                    idx = row["_idx"]
                    sf = shard_dir / f"item_{idx:03d}.json"
                    if sf.exists():
                        continue
                    c.checkpoint(args.stop_hours)
                    toks = list(row["ids"]) if cname == "lbv1" else d2.tokens_of(row, prep)
                    t_item = time.perf_counter()
                    auditor.reset_request()
                    r.set_arm(worker, "allkept_fa4")
                    d2.STATE["obs"] = MaskObs()
                    # Cap generation to max_canvases * 256 tokens so multi-block audit is fast and bounded!
                    cap_row = dict(row, max_tokens=min(int(row["max_tokens"]), args.max_canvases * 256))
                    try:
                        rr, _ = d2.request(worker, cap_row, toks, "allkept")
                    finally:
                        d2.STATE["obs"] = None
                    payload = dict(
                        model="dg", cohort=cname, idx=idx, item_key=row["item_key"],
                        prompt_tokens=len(toks), N=rr["N"], C=rr["C"], block_calls=rr["canvas_calls"],
                        commit_seen=auditor.commit_seen,
                        within=auditor.within_rows, cross=auditor.cross_rows, pools=auditor.pool_rows,
                    )
                    c.write_private(sf, payload)
                    pub = dict(
                        gate="2H", stage="phase1_audit", model="dg", cohort=cname, idx=idx,
                        item_key=row["item_key"], prompt_tokens=len(toks), N=rr["N"], C=rr["C"],
                        commit_seen=auditor.commit_seen,
                        n_within=len(auditor.within_rows), n_cross=len(auditor.cross_rows),
                        n_pools=len(auditor.pool_rows), seconds=round(time.perf_counter() - t_item, 2),
                        lease_hours=round(c.lease_hours(), 4),
                    )
                    c.append_public(out / sub / "records.jsonl", pub)
                    log(f"{sub} #{idx} P={len(toks)} N={rr['N']} C={rr['C']} commits={auditor.commit_seen} "
                        f"within={len(auditor.within_rows)} cross={len(auditor.cross_rows)} t={pub['seconds']:.1f}s")
                    del payload
                    gc.collect()
                    torch.cuda.empty_cache()
        except TimeoutError:
            status = "cutoff"
        gsnap = gate.snapshot()
    return status, dict(gate="2H", stage="phase1_audit", model="dg", status=status, gate_final=gsnap,
                        fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX") if k in binding},
                        **c.git_identity(), finished_utc=c.utc(), lease_hours=round(c.lease_hours(), 4))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("sdar", "llada", "dg"), required=True)
    p.add_argument("--cohorts", nargs="+", required=True, help="e.g. lbv1:6 ruler16k:4 ruler32k:4")
    p.add_argument("--out", required=True)
    p.add_argument("--max-canvases", type=int, default=6)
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
    logf = c.private_dir(c.PRIVATE / "logs") / f"phase1_audit_{args.model}_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")

    if args.model == "dg":
        status, rec = run_dg(args, out, log)
    else:
        status, rec = run_sdar_llada(args, out, log)
    c.write_public(out / f"audit_{args.model}_{status}_{int(time.time())}.json", c.scrub_paths(rec))
    log(f"phase1 audit {args.model} {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


if __name__ == "__main__":
    main()
