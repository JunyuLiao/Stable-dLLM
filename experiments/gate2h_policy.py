"""Gate 2H (D-090) Path A Dynamic Refresh & Commit-Coupled Block-Transition Policies (SDAR, LLaDA, DG).

Unifies all Path A mechanisms on top of the frozen ``Stable-dLLM`` allocator (``geo:2:disc=fast@95`` =
``fast_lse`` + ``select_principled_fast`` with ``cap = 2B``, exact ``bos_subtract``):

Supported arm specs (``parse_spec(name)``):
* Controls:
  - ``allkept_fa4``           matched sparse-consumer control (all tiles kept)
  - ``native_dense``          native dense attention control
  - ``fix@95``                frozen Stable-dLLM r=4 baseline (calls 1, 5, 9, ...)
  - ``fix@95:rinf``           one-shot per block (call 1 only; no mid-block refresh)
  - ``fix@95:r8``             fixed r=8 baseline (calls 1, 9, 17, ...)
  - ``fix@95:r2``             fixed r=2 reference (calls 1, 3, 5, ...)
* Proposal A1 (zero-KV-read query-drift logit-bound predicated refresh):
  - ``a1:<metric>:<agg>:<tau>[:cross=<0|1>][:pool=<frac>][:two=<tau_hi>:<pool>][:layer=<0|1>][:min_t=<k>][:s1=<0|1>]``
    where ``metric`` in ``{std, rms, max, cov, cos}``, ``agg`` in ``{mean, max, hmax, mmean}``,
    ``tau`` = dimensionless logit/cosine threshold.
    On active KV heads, recomputes tile log-masses (full or candidate pool) and updates ``q_ref``; inactive KV heads
    reuse cached log-masses (0 FP8 key reads). If 0 KV heads trigger in a layer, skips selection & pack completely.
* Proposal A2 (cross-block ``carry_first``):
  - ``a2:carry:<after>``      on block c >= 2 Step 0, carry block c-1 final keep map (0 discovery), then refresh at
    Step 1 and follow ``<after>`` in ``{r4, r8, rinf, a1_...}`` (``:strict=1`` drops newly-committed prev block tile).
* Proposal A3 (post-Step-1 candidate-pool mid-block refresh):
  - ``a3:p<pct>:<from0|from1>:<r4|r8>``  builds top ``pct%`` candidate pool per KV head from Step 0 or Step 1, then
    rescans only the pool on subsequent scheduled mid-block refreshes.
* Proposal A4a (commit-guided Step-0 mask):
  - ``a4a:<all|tail|last1>:<after>``     uses Block c-1's dense Commit pass log-masses to select Block c's Step-0
    mask (0 Step-0 discovery), then refreshes at Step 1 and follows ``<after>``.
* Proposal A4b (exact fused ``[Commit(c) || Step 0(c+1)]`` / ``[Prefill Tail || Block 1 Step 0]``):
  - ``a4b:<all|c2>:<after>``  exact dense attention on Step 0 (for all blocks ``c >= 1`` if ``all``, or ``c >= 2``
    if ``c2``), shifting first sparse discovery to already-unmasked Step 1, then following ``<after>`` in
    ``{rinf, r4, r8, a1_..., pool<pct>_...}``.

Every policy tracks exact per-request refresh accounting:
  ``kv_total``, ``kv_full``, ``kv_pool``, ``kv_skip``, ``pool_frac_sum``, ``layer_calls``,
  ``layer_any_refresh``, ``layer_zero_refresh``, ``dense_s0_layer_calls``, ``carry_s0_layer_calls``,
  ``commit_guided_s0_layer_calls``, plus per-layer refresh rates for Phase 3 real-rate E2E timing!
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math

import torch

from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10
from experiments import gate1_11_kernels as k11
from experiments import gate1_12_kernels as k12
from experiments import gate1_13_kernels as k13
from experiments import gate1_13_policy as p13
from experiments import gate3_kernels as k3
from experiments import gate2g_math as gm
from experiments import gate2h_kernels as kh


@dataclass(frozen=True)
class RefreshSpec:
    name: str
    family: str                        # fixed | a1 | a2 | a3 | a4a | a4b
    skip: float = 0.95
    # fixed cadence (0 = rinf, 4 = r4, etc.)
    period: int = 4
    # A1 drift config
    metric: str = "std"                # std | rms | max | cov | cos
    agg: str = "mean"                  # mean | max | hmax | mmean
    tau: float = 0.35
    tau_hi: float = 0.0                # >0 enables two-tier (tau -> pool, tau_hi -> full)
    cross_carry: bool = False          # apply A1 predicate across block boundary (c>=2 Step 0)
    layer_level: bool = False          # trigger whole layer if mean/max across KV heads > tau
    force_s1: bool = False             # always refresh at Step 1 (t=1)
    # A2 / A4a / A4b transition config
    s0_mode: str = "full"              # full | carry | carry_strict | commit_all | commit_tail | commit_last1 | dense_all | dense_c2
    s1_refresh: bool = False           # refresh at Step 1 (call == 2)
    # A3 candidate pool config
    pool_frac: float = 0.0             # >0 rescans top pool_frac of optional tiles on mid-block refreshes
    pool_from: str = "s1"              # s0 | s1 (which step builds the candidate pool)
    use_a1_after: bool = False         # use A1 predicate for mid-block refreshes after Step 1
    always_mand: bool = False          # update mandatory tile log-mass even for skipped KV heads
    min_step_a1: int = 1               # earliest 0-indexed step where A1 predicate can fire (1 = Step 1, 2 = Step 2)
    cooldown: int = 1                  # minimum calls between refreshes per KV head (1 = every step, 2 = skip adjacent)


def _parse_a1_sub(s):
    """Parse ``a1_<metric>_<agg>_<tau>`` or ``a1_<metric>_<tau>`` suffix inside a2/a4a/a4b."""
    parts = s.split("_")
    assert parts[0] == "a1", s
    if len(parts) == 3:
        return dict(metric=parts[1], agg="mean", tau=float(parts[2]), use_a1_after=True)
    if len(parts) == 4:
        return dict(metric=parts[1], agg=parts[2], tau=float(parts[3]), use_a1_after=True)
    if len(parts) == 5 and parts[4].startswith("p"):
        return dict(metric=parts[1], agg=parts[2], tau=float(parts[3]), pool_frac=float(parts[4][1:]) / 100.0,
                    use_a1_after=True)
    if len(parts) == 6 and parts[4].startswith("hi"):
        return dict(metric=parts[1], agg=parts[2], tau=float(parts[3]), tau_hi=float(parts[4][2:]),
                    pool_frac=float(parts[5][1:]) / 100.0, use_a1_after=True)
    raise ValueError(f"Unrecognized A1 subspec {s!r}")


def _parse_after(after):
    if after == "rinf":
        return dict(period=0, use_a1_after=False)
    if after.startswith("r") and after[1:].isdigit():
        return dict(period=int(after[1:]), use_a1_after=False)
    if after.startswith("a1_"):
        return _parse_a1_sub(after)
    if after.startswith("p") and "_r" in after:
        pstr, rstr = after.split("_", 1)
        return dict(pool_frac=float(pstr[1:]) / 100.0, pool_from="s1",
                    period=0 if rstr == "rinf" else int(rstr[1:]), use_a1_after=False)
    raise ValueError(f"Unrecognized after-schedule {after!r}")


def parse_spec(name):
    if name == "fix@95":
        return RefreshSpec(name=name, family="fixed", skip=0.95, period=4)
    if name.startswith("fix@"):
        parts = name.split(":")
        skip = int(parts[0][4:]) / 100.0
        period = 4
        for p in parts[1:]:
            if p == "rinf":
                period = 0
            elif p.startswith("r") and p[1:].isdigit():
                period = int(p[1:])
            else:
                raise ValueError(f"Unknown fix@ option {p!r} in {name!r}")
        return RefreshSpec(name=name, family="fixed", skip=skip, period=period)

    parts = name.split(":")
    head = parts[0]

    if head == "a1":
        # a1:<metric>:<agg>:<tau>[:key=val...]
        metric, agg, tau = parts[1], parts[2], float(parts[3])
        kw = dict(metric=metric, agg=agg, tau=tau, use_a1_after=True, period=0)
        for p in parts[4:]:
            k, v = p.split("=", 1)
            if k == "cross":
                kw["cross_carry"] = bool(int(v))
            elif k == "pool":
                kw["pool_frac"] = float(v)
                kw.setdefault("pool_from", "s0")
            elif k == "two":
                thi, pf = v.split(",")
                kw["tau_hi"] = float(thi)
                kw["pool_frac"] = float(pf)
                kw.setdefault("pool_from", "s0")
            elif k == "layer":
                kw["layer_level"] = bool(int(v))
            elif k == "s1":
                kw["force_s1"] = bool(int(v))
                if bool(int(v)):
                    kw["pool_from"] = "s1"
            elif k == "mand":
                kw["always_mand"] = bool(int(v))
            elif k == "skip":
                kw["skip"] = float(v)
            elif k == "min_t":
                kw["min_step_a1"] = int(v)
            elif k == "cool":
                kw["cooldown"] = int(v)
            else:
                raise ValueError(f"Unknown a1 option {k!r} in {name!r}")
        return RefreshSpec(name=name, family="a1", **kw)

    if head == "a2":
        # a2:<carry|carry_strict>:<after>[:s1=0|1]
        s0_mode = parts[1]
        assert s0_mode in ("carry", "carry_strict"), name
        kw = _parse_after(parts[2])
        kw.setdefault("s1_refresh", True)
        for p in parts[3:]:
            k, v = p.split("=", 1)
            if k == "s1":
                kw["s1_refresh"] = bool(int(v))
            elif k == "cross":
                kw["cross_carry"] = bool(int(v))
            elif k == "min_t":
                kw["min_step_a1"] = int(v)
            elif k == "cool":
                kw["cooldown"] = int(v)
            else:
                raise ValueError(f"Unknown a2 option {k!r} in {name!r}")
        return RefreshSpec(name=name, family="a2", s0_mode=s0_mode, **kw)

    if head == "a3":
        # a3:p20:from1:r4 or a3:p20:from0:r4
        assert parts[1].startswith("p"), name
        pf = float(parts[1][1:]) / 100.0
        pfrom = parts[2].replace("from", "s")
        assert pfrom in ("s0", "s1"), name
        kw = _parse_after(parts[3])
        return RefreshSpec(name=name, family="a3", pool_frac=pf, pool_from=pfrom,
                           s1_refresh=(pfrom == "s1"), **kw)

    if head == "a4a":
        # a4a:<all|tail|last1>:<after>[:s1=0|1]
        sub = parts[1]
        assert sub in ("all", "tail", "last1"), name
        kw = _parse_after(parts[2])
        kw.setdefault("s1_refresh", True)
        for p in parts[3:]:
            k, v = p.split("=", 1)
            if k == "s1":
                kw["s1_refresh"] = bool(int(v))
            else:
                raise ValueError(f"Unknown a4a option {k!r} in {name!r}")
        return RefreshSpec(name=name, family="a4a", s0_mode=f"commit_{sub}", **kw)

    if head == "a4b":
        # a4b:<all|c2>:<after>[:s1=0|1][:cross=0|1]
        scope = parts[1]
        assert scope in ("all", "c2"), name
        kw = _parse_after(parts[2])
        kw.setdefault("s1_refresh", True)
        for p in parts[3:]:
            k, v = p.split("=", 1)
            if k == "s1":
                kw["s1_refresh"] = bool(int(v))
            elif k == "cross":
                kw["cross_carry"] = bool(int(v))
            elif k == "layer":
                kw["layer_level"] = bool(int(v))
            elif k == "min_t":
                kw["min_step_a1"] = int(v)
            elif k == "cool":
                kw["cooldown"] = int(v)
            else:
                raise ValueError(f"Unknown a4b option {k!r} in {name!r}")
        return RefreshSpec(name=name, family="a4b", s0_mode=f"dense_{scope}", **kw)

    raise ValueError(f"Unknown Gate 2H arm spec {name!r}")


def _adapt_keep(prev_keep, prev_m0, m0, tiles, *, keep_new_committed=True):
    U = prev_keep.shape[0]
    out = torch.zeros((U, tiles), dtype=torch.bool, device=prev_keep.device)
    copy_m = min(prev_m0, m0)
    if copy_m > 0:
        out[:, :copy_m] = prev_keep[:, :copy_m]
    if keep_new_committed and m0 > copy_m:
        out[:, copy_m:m0] = True
    out[:, m0:tiles] = True
    return out


class DynamicRefreshController:
    """Stateful per-request controller implementing Path A mechanisms identically across SDAR, LLaDA, and DG."""

    def __init__(self, spec: RefreshSpec, model: str, layers, kv_heads: int, head_dim: int, scale: float, *,
                 dg: bool = False):
        self.spec = spec
        self.model = model
        self.layers = tuple(layers)
        self.first_layer = min(self.layers)
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.scale = scale
        self.dg = dg
        self.needs_commit_hook = spec.s0_mode.startswith("commit_")
        self.needs_cov = (spec.metric == "cov")
        self.reset_request()

    def reset_request(self):
        self.canvas = 0
        self.call = 0
        self.kstats = {}                # layer -> PrefixKeyStats
        self.q_ref = {}                 # layer -> [H, R, D] (per-KV-head reference queries from last refresh)
        self.lm_cache = {}              # layer -> [U, W, R] cached log-masses
        self.keep_cur = {}              # layer -> [U, T] current keep map
        self.m0_cur = {}                # layer -> int m0
        self.pools = {}                 # layer -> [KV, M] int32 candidate tile indices
        self.last_ref_call = {}         # layer -> [KV] int64 call index of each KV head's last refresh
        self.prev_canvas_keep = {}      # layer -> (keep, m0) from previous block's final denoising step
        self.prev_canvas_q = {}         # layer -> q from previous block's last refresh
        self.prev_canvas_lm = {}        # layer -> (lm, m0) from previous block
        self.commit_keep = {}           # layer -> (keep, m0) from Block c-1 Commit pass (for A4a)
        self.masked_rows = None         # optional [R] bool tensor for mmean
        # Accounting
        self.counts = defaultdict(float)
        self.per_layer_kv_full = defaultdict(int)
        self.per_layer_kv_pool = defaultdict(int)
        self.per_layer_kv_skip = defaultdict(int)
        self.per_layer_calls = defaultdict(int)
        self.per_layer_any_ref = defaultdict(int)
        self.per_layer_dense_s0 = defaultdict(int)

    def new_canvas(self):
        if self.canvas > 0:
            for l in list(self.keep_cur.keys()):
                self.prev_canvas_keep[l] = (self.keep_cur[l].clone(), self.m0_cur[l])
            for l in list(self.q_ref.keys()):
                self.prev_canvas_q[l] = self.q_ref[l].clone()
            for l in list(self.lm_cache.keys()):
                self.prev_canvas_lm[l] = (self.lm_cache[l].clone(), self.m0_cur[l])
        self.canvas += 1
        self.call = 0
        self.keep_cur.clear()
        self.m0_cur.clear()
        self.pools.clear()
        self.last_ref_call.clear()
        if not self.spec.cross_carry:
            self.q_ref.clear()
            self.lm_cache.clear()

    def begin_call(self, call):
        self.call = int(call)

    def is_dense_step0(self):
        """True if this call executes exact dense attention (Proposal A4b fused Commit || Step 0)."""
        if self.call != 1:
            return False
        if self.spec.s0_mode == "dense_all":
            return True
        if self.spec.s0_mode == "dense_c2" and self.canvas >= 2:
            return True
        return False

    def ensure_key_stats(self, layer, k_src, upto, prev_filled, device, table=None):
        if layer not in self.kstats:
            self.kstats[layer] = kh.PrefixKeyStats(self.kv_heads, self.head_dim, device, with_cov=self.needs_cov)
        if upto > prev_filled:
            if table is None:
                k_new = k_src[:, prev_filled:upto]
            else:
                ps = k_src.shape[2]
                pages = table[:(upto + ps - 1) // ps].long()
                k_new = k_src[pages, :, :, :self.head_dim].transpose(0, 1).flatten(1, 2)[:, prev_filled:upto]
            self.kstats[layer].extend(k_new)
        return self.kstats[layer]

    def _compute_drift_kv(self, layer, q, f8_chan, kstats):
        q_ref = self.q_ref[layer]
        dm = kh.compute_drift_metrics_ref(
            q, q_ref, self.scale,
            chan_max=f8_chan * kh.FP8_MAX if self.spec.metric == "max" else None,
            key_rms=kstats.rms if self.spec.metric == "rms" else None,
            key_std=kstats.std if self.spec.metric == "std" else None,
            key_cov=kstats.cov if self.spec.metric == "cov" else None,
        )
        mkey = {"std": "dz_std", "rms": "dz_rms", "max": "dz_max", "cov": "dz_cov", "cos": "cos"}[self.spec.metric]
        agg = self.spec.agg
        row_mask = self.masked_rows if agg == "mmean" else None
        mode = {"mean": "mean", "max": "max", "hmax": "head_max_row_mean", "mmean": "mean"}[agg]
        return kh.aggregate_kv_drift(dm[mkey], self.kv_heads, mode=mode, row_mask=row_mask)  # [KV]

    def _build_pool_from_lm(self, lm, mand_cols, m0, bos_logit):
        if self.spec.pool_frac <= 0 or m0 <= 0:
            return None
        p, _, live = gm.tile_probs(lm, mand_cols, bos_logit)
        p_opt = p[:, :m0, :]
        U = p_opt.shape[0]
        upg = U // self.kv_heads
        score = (p_opt * live[:, None, :].float()).amax(dim=2).reshape(self.kv_heads, upg, m0).amax(dim=1)
        mp = max(1, min(m0, math.ceil(self.spec.pool_frac * m0)))
        return torch.topk(score, k=mp, dim=1).indices.to(torch.int32).contiguous()

    def record_dense_s0_layer(self, layer, m0, tiles, units):
        self.per_layer_calls[layer] += 1
        self.per_layer_dense_s0[layer] += 1
        self.counts["layer_calls"] += 1
        self.counts["dense_s0_layer_calls"] += 1
        self.counts["kv_total"] += self.kv_heads
        self.counts["kv_skip"] += self.kv_heads
        self.counts["eligible_opt_tiles"] += units * m0

    def decide_and_select(self, layer, q, k_src, f8, length, m0, tiles, mandatory, budget, arm, *,
                          table=None, bos_fn=None, discover_full_fn=None, discover_pred_fn=None,
                          discover_pool_fn=None, select_fn=None):
        """Core Path A decision engine for one (layer, call).

        Returns ``(keep [U, tiles], did_refresh_map: bool)``.
        Updates exact per-KV-head and per-layer discovery accounting!
        """
        spec = self.spec
        call = self.call
        units = q.shape[0] * ((q.shape[1] + 127) // 128) if self.dg else q.shape[0]
        kv = self.kv_heads
        self.per_layer_calls[layer] += 1
        self.counts["layer_calls"] += 1
        self.counts["kv_total"] += kv
        self.counts["eligible_opt_tiles"] += units * m0

        if m0 <= 0:
            keep = torch.ones((units, tiles), dtype=torch.bool, device=q.device)
            self.keep_cur[layer] = keep
            self.m0_cur[layer] = 0
            self.per_layer_kv_skip[layer] += kv
            self.counts["kv_skip"] += kv
            return keep, (call == 1)

        kstats = self.kstats.get(layer)

        # ---- Step 0 (call == 1): handle carry_first (A2), commit_guided (A4a), cross-block A1, or standard full
        if call == 1:
            if spec.s0_mode in ("carry", "carry_strict") and self.canvas >= 2 and layer in self.prev_canvas_keep:
                pk, pm0 = self.prev_canvas_keep[layer]
                if pk.shape[0] == units:
                    keep = _adapt_keep(pk, pm0, m0, tiles, keep_new_committed=(spec.s0_mode == "carry"))
                    self.keep_cur[layer] = keep
                    self.m0_cur[layer] = m0
                    self.per_layer_kv_skip[layer] += kv
                    self.counts["kv_skip"] += kv
                    self.counts["carry_s0_layer_calls"] += 1
                    self.counts["layer_zero_refresh"] += 1
                    return keep, True  # need consumer repack for new canvas tiles, 0 discovery!

            if spec.s0_mode.startswith("commit_") and self.canvas >= 2 and layer in self.commit_keep:
                ck, cm0 = self.commit_keep[layer]
                if ck.shape[0] == units:
                    keep = _adapt_keep(ck, cm0, m0, tiles, keep_new_committed=True)
                    self.keep_cur[layer] = keep
                    self.m0_cur[layer] = m0
                    self.per_layer_kv_skip[layer] += kv
                    self.counts["kv_skip"] += kv
                    self.counts["commit_guided_s0_layer_calls"] += 1
                    self.counts["layer_zero_refresh"] += 1
                    return keep, True  # 0 discovery!

            if spec.cross_carry and self.canvas >= 2 and layer in self.prev_canvas_q and layer in self.prev_canvas_lm:
                pq = self.prev_canvas_q[layer]
                plm, pm0 = self.prev_canvas_lm[layer]
                if pq.shape == q.shape and plm.shape[0] == units and kstats is not None:
                    self.q_ref[layer] = pq.clone()
                    drift_kv = self._compute_drift_kv(layer, q, f8.chan, kstats)
                    if spec.layer_level:
                        act = torch.full((kv,), int(float(drift_kv.mean()) > spec.tau), dtype=torch.int8, device=q.device)
                    else:
                        act = (drift_kv > spec.tau).to(torch.int8)
                    n_act = int(act.sum())
                    # Build aligned lm buffer from previous canvas (pad newly committed tiles / mandatory)
                    W_cur = tiles + 1 if self.dg else tiles
                    lm_aligned = torch.full((units, W_cur, plm.shape[2]), -1e9, device=q.device, dtype=torch.float32)
                    copy_m = min(pm0, m0)
                    if copy_m > 0:
                        lm_aligned[:, :copy_m, :] = plm[:, :copy_m, :]
                    if n_act == 0 and layer in self.prev_canvas_keep and self.prev_canvas_keep[layer][0].shape[0] == units:
                        pk, pm0_k = self.prev_canvas_keep[layer]
                        keep = _adapt_keep(pk, pm0_k, m0, tiles, keep_new_committed=True)
                        self.lm_cache[layer] = lm_aligned
                        self.keep_cur[layer] = keep
                        self.m0_cur[layer] = m0
                        self.per_layer_kv_skip[layer] += kv
                        self.counts["kv_skip"] += kv
                        self.counts["carry_s0_layer_calls"] += 1
                        self.counts["layer_zero_refresh"] += 1
                        return keep, True
                    # Refresh active KV heads (and mandatory tiles for all heads!)
                    lm = discover_pred_fn(act, lm_aligned, always_mand=True)
                    keep = select_fn(lm)
                    # Update q_ref for active KV heads
                    g = q.shape[0] // kv
                    qv = q.reshape(kv, g, q.shape[1], q.shape[2])
                    qrv = self.q_ref[layer].view(kv, g, q.shape[1], q.shape[2])
                    qrv[act != 0] = qv[act != 0]
                    self.lm_cache[layer] = lm.clone()
                    self.keep_cur[layer] = keep
                    self.m0_cur[layer] = m0
                    if spec.pool_frac > 0 and spec.pool_from == "s0":
                        self.pools[layer] = self._build_pool_from_lm(lm, range(m0, tiles + (1 if self.dg else 0)),
                                                                     m0, bos_fn() if bos_fn else None)
                    self.per_layer_kv_full[layer] += n_act
                    self.per_layer_kv_skip[layer] += (kv - n_act)
                    self.per_layer_any_ref[layer] += 1
                    self.counts["kv_full"] += n_act
                    self.counts["kv_skip"] += (kv - n_act)
                    self.counts["layer_any_refresh"] += 1
                    self.counts["disc_opt_tiles"] += units * m0 * (n_act / kv)
                    return keep, True

            # Default Step 0: full discovery
            lm = discover_full_fn()
            keep = select_fn(lm)
            self.q_ref[layer] = q.detach().contiguous().clone()
            self.lm_cache[layer] = lm.clone()
            self.keep_cur[layer] = keep
            self.m0_cur[layer] = m0
            self.last_ref_call[layer] = torch.full((kv,), call, dtype=torch.int64, device=q.device)
            if spec.pool_frac > 0 and (spec.pool_from == "s0" or (spec.s0_mode in ("dense_c2", "carry", "carry_strict") and self.canvas == 1)):
                self.pools[layer] = self._build_pool_from_lm(lm, range(m0, tiles + (1 if self.dg else 0)),
                                                             m0, bos_fn() if bos_fn else None)
            self.per_layer_kv_full[layer] += kv
            self.per_layer_any_ref[layer] += 1
            self.counts["kv_full"] += kv
            self.counts["layer_any_refresh"] += 1
            self.counts["disc_opt_tiles"] += units * m0
            return keep, True

        # ---- Step 1 (call == 2): forced first sparse discovery ONLY when Step 0 did not run full discovery
        # (i.e., dense_all on any block, dense_c2 / carry / commit on canvas >= 2, a3 from1, or explicit force_s1).
        s0_was_deferred = (
            spec.s0_mode == "dense_all"
            or (spec.s0_mode in ("dense_c2", "carry", "carry_strict") and self.canvas >= 2)
            or (spec.s0_mode.startswith("commit_") and self.canvas >= 2)
            or (spec.family == "a3" and spec.pool_from == "s1")
        )
        need_init_s1 = (layer not in self.keep_cur) or (call == 2 and ((spec.s1_refresh and s0_was_deferred) or spec.force_s1))
        if need_init_s1:
            # Optional cross-block carry check even at Step 1 for A4b with cross=1!
            if spec.cross_carry and call == 2 and self.canvas >= 2 and layer in self.prev_canvas_q \
                    and layer in self.prev_canvas_lm and kstats is not None:
                pq = self.prev_canvas_q[layer]
                plm, pm0 = self.prev_canvas_lm[layer]
                if pq.shape == q.shape and plm.shape[0] == units:
                    self.q_ref[layer] = pq.clone()
                    drift_kv = self._compute_drift_kv(layer, q, f8.chan, kstats)
                    act = (torch.full((kv,), int(float(drift_kv.mean()) > spec.tau), dtype=torch.int8, device=q.device)
                           if spec.layer_level else (drift_kv > spec.tau).to(torch.int8))
                    n_act = int(act.sum())
                    W_cur = tiles + 1 if self.dg else tiles
                    lm_aligned = torch.full((units, W_cur, plm.shape[2]), -1e9, device=q.device, dtype=torch.float32)
                    copy_m = min(pm0, m0)
                    if copy_m > 0:
                        lm_aligned[:, :copy_m, :] = plm[:, :copy_m, :]
                    if n_act == 0 and layer in self.prev_canvas_keep and self.prev_canvas_keep[layer][0].shape[0] == units:
                        pk, pm0_k = self.prev_canvas_keep[layer]
                        keep = _adapt_keep(pk, pm0_k, m0, tiles, keep_new_committed=True)
                        self.lm_cache[layer] = lm_aligned
                        self.keep_cur[layer] = keep
                        self.m0_cur[layer] = m0
                        self.per_layer_kv_skip[layer] += kv
                        self.counts["kv_skip"] += kv
                        self.counts["layer_zero_refresh"] += 1
                        return keep, True
                    lm = discover_pred_fn(act, lm_aligned, always_mand=True)
                    keep = select_fn(lm)
                    g = q.shape[0] // kv
                    self.q_ref[layer].view(kv, g, q.shape[1], q.shape[2])[act != 0] = \
                        q.reshape(kv, g, q.shape[1], q.shape[2])[act != 0]
                    self.lm_cache[layer] = lm.clone()
                    self.keep_cur[layer] = keep
                    self.m0_cur[layer] = m0
                    self.per_layer_kv_full[layer] += n_act
                    self.per_layer_kv_skip[layer] += (kv - n_act)
                    self.per_layer_any_ref[layer] += 1
                    self.counts["kv_full"] += n_act
                    self.counts["kv_skip"] += (kv - n_act)
                    self.counts["layer_any_refresh"] += 1
                    self.counts["disc_opt_tiles"] += units * m0 * (n_act / kv)
                    return keep, True

            lm = discover_full_fn()
            keep = select_fn(lm)
            self.q_ref[layer] = q.detach().contiguous().clone()
            self.lm_cache[layer] = lm.clone()
            self.keep_cur[layer] = keep
            self.m0_cur[layer] = m0
            self.last_ref_call[layer] = torch.full((kv,), call, dtype=torch.int64, device=q.device)
            if spec.pool_frac > 0:
                self.pools[layer] = self._build_pool_from_lm(lm, range(m0, tiles + (1 if self.dg else 0)),
                                                             m0, bos_fn() if bos_fn else None)
            self.per_layer_kv_full[layer] += kv
            self.per_layer_any_ref[layer] += 1
            self.counts["kv_full"] += kv
            self.counts["layer_any_refresh"] += 1
            self.counts["disc_opt_tiles"] += units * m0
            return keep, True

        # ---- Mid-block steps (call >= 2 after initialization)
        if spec.use_a1_after:
            if (call - 1) < spec.min_step_a1:
                self.per_layer_kv_skip[layer] += kv
                self.counts["kv_skip"] += kv
                self.counts["layer_zero_refresh"] += 1
                return self.keep_cur[layer], False
            drift_kv = self._compute_drift_kv(layer, q, f8.chan, kstats)
            if spec.layer_level:
                d_val = float(drift_kv.mean())
                act_any = torch.full((kv,), int(d_val > spec.tau), dtype=torch.int8, device=q.device)
                act_full = torch.full((kv,), int(d_val > spec.tau_hi), dtype=torch.int8, device=q.device) \
                    if spec.tau_hi > 0 else act_any
            else:
                act_any = (drift_kv > spec.tau).to(torch.int8)
                act_full = (drift_kv > spec.tau_hi).to(torch.int8) if spec.tau_hi > 0 else act_any
            if spec.cooldown > 1 and layer in self.last_ref_call:
                ready = (call - self.last_ref_call[layer]) >= spec.cooldown
                act_any = (act_any.bool() & ready).to(torch.int8)
                act_full = (act_full.bool() & ready).to(torch.int8)

            n_any = int(act_any.sum())
            if n_any == 0:
                self.per_layer_kv_skip[layer] += kv
                self.counts["kv_skip"] += kv
                self.counts["layer_zero_refresh"] += 1
                return self.keep_cur[layer], False

            g = q.shape[0] // kv
            lm = self.lm_cache[layer].clone()
            n_full = 0
            n_pool = 0
            if spec.pool_frac > 0 and layer in self.pools:
                if spec.tau_hi > 0:
                    # Two-tier: act_full -> full scan; act_pool = act_any & ~act_full -> candidate-pool scan
                    act_pool = ((act_any != 0) & (act_full == 0)).to(torch.int8)
                    n_full = int(act_full.sum())
                    n_pool = int(act_pool.sum())
                    if n_full > 0:
                        lm = discover_pred_fn(act_full, lm, always_mand=spec.always_mand)
                    if n_pool > 0:
                        lm = discover_pool_fn(self.pools[layer], act_pool, lm)
                else:
                    n_pool = n_any
                    lm = discover_pool_fn(self.pools[layer], act_any, lm)
            else:
                n_full = n_any
                lm = discover_pred_fn(act_any, lm, always_mand=spec.always_mand)

            keep = select_fn(lm)
            self.q_ref[layer].view(kv, g, q.shape[1], q.shape[2])[act_any != 0] = \
                q.reshape(kv, g, q.shape[1], q.shape[2])[act_any != 0]
            if layer in self.last_ref_call:
                self.last_ref_call[layer][act_any != 0] = call
            else:
                self.last_ref_call[layer] = torch.full((kv,), call, dtype=torch.int64, device=q.device)
            self.lm_cache[layer] = lm.clone()
            self.keep_cur[layer] = keep
            self.per_layer_kv_full[layer] += n_full
            self.per_layer_kv_pool[layer] += n_pool
            self.per_layer_kv_skip[layer] += (kv - n_any)
            self.per_layer_any_ref[layer] += 1
            self.counts["kv_full"] += n_full
            self.counts["kv_pool"] += n_pool
            self.counts["kv_skip"] += (kv - n_any)
            self.counts["layer_any_refresh"] += 1
            self.counts["disc_opt_tiles"] += units * m0 * ((n_full + n_pool * spec.pool_frac) / kv)
            return keep, True

        # Fixed-period mid-block refresh (r4 / r8 / rinf, optionally with A3 pool!)
        base_call = 2 if (spec.s1_refresh and s0_was_deferred) else 1
        scheduled = (spec.period > 0) and (call > base_call) and ((call - base_call) % spec.period == 0)
        if not scheduled:
            self.per_layer_kv_skip[layer] += kv
            self.counts["kv_skip"] += kv
            self.counts["layer_zero_refresh"] += 1
            return self.keep_cur[layer], False

        if spec.pool_frac > 0 and layer in self.pools:
            act_all = torch.ones((kv,), dtype=torch.int8, device=q.device)
            lm = self.lm_cache[layer].clone()
            lm = discover_pool_fn(self.pools[layer], act_all, lm)
            keep = select_fn(lm)
            self.lm_cache[layer] = lm.clone()
            self.keep_cur[layer] = keep
            self.per_layer_kv_pool[layer] += kv
            self.per_layer_any_ref[layer] += 1
            self.counts["kv_pool"] += kv
            self.counts["layer_any_refresh"] += 1
            self.counts["disc_opt_tiles"] += units * m0 * spec.pool_frac
            return keep, True

        lm = discover_full_fn()
        keep = select_fn(lm)
        self.q_ref[layer] = q.detach().clone()
        self.lm_cache[layer] = lm.clone()
        self.keep_cur[layer] = keep
        self.per_layer_kv_full[layer] += kv
        self.per_layer_any_ref[layer] += 1
        self.counts["kv_full"] += kv
        self.counts["layer_any_refresh"] += 1
        self.counts["disc_opt_tiles"] += units * m0
        return keep, True

    def summary(self):
        lc = max(int(self.counts["layer_calls"]), 1)
        kvt = max(int(self.counts["kv_total"]), 1)
        per_layer_f = {}
        for l in self.layers:
            n_l = max(self.per_layer_calls[l], 1)
            kv_l = n_l * self.kv_heads
            per_layer_f[str(l)] = dict(
                f_layer=round(self.per_layer_any_ref[l] / n_l, 4),
                f_kv_full=round(self.per_layer_kv_full[l] / kv_l, 4),
                f_kv_pool=round(self.per_layer_kv_pool[l] / kv_l, 4),
                f_kv_skip=round(self.per_layer_kv_skip[l] / kv_l, 4),
                f_dense_s0=round(self.per_layer_dense_s0[l] / n_l, 4),
            )
        return dict(
            spec=self.spec.name,
            family=self.spec.family,
            layer_calls=int(self.counts["layer_calls"]),
            layer_any_refresh=int(self.counts["layer_any_refresh"]),
            layer_zero_refresh=int(self.counts["layer_zero_refresh"]),
            dense_s0_layer_calls=int(self.counts["dense_s0_layer_calls"]),
            carry_s0_layer_calls=int(self.counts["carry_s0_layer_calls"]),
            commit_guided_s0_layer_calls=int(self.counts["commit_guided_s0_layer_calls"]),
            f_layer_refresh=self.counts["layer_any_refresh"] / lc,
            f_kv_full=self.counts["kv_full"] / kvt,
            f_kv_pool=self.counts["kv_pool"] / kvt,
            f_kv_skip=self.counts["kv_skip"] / kvt,
            f_kv_eff_disc=(self.counts["kv_full"] + self.counts["kv_pool"] * self.spec.pool_frac) / kvt,
            disc_opt_tiles=float(self.counts["disc_opt_tiles"]),
            eligible_opt_tiles=float(self.counts["eligible_opt_tiles"]),
            per_layer=per_layer_f,
        )
