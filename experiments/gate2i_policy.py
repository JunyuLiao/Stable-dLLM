"""Gate 2I (D-092) refresh policies for the Contribution 3 arms on SDAR, LLaDA (``Controller2I``) and DiffusionGemma
(``make_policy_dg``).

Arms (Gate 2H grammar, ``gate2h_policy.parse_spec``): ``fix@95`` (r = 4), ``a4b:c2:<after>`` (blocks c >= 2: exact
dense Step 0 fused into the previous commit, first sparse discovery at Step 1), ``a2:carry:<after>`` (blocks c >= 2:
the previous block's last map serves Step 0, first discovery at Step 1) with ``<after>`` in ``r4 | rinf |
a1_std_mmean_<tau>`` and ``:cool=2``. Block 1 always discovers at its own Step 0.

What changed against Gate 2H: every mid-block drift refresh runs the exact kernels that Stage 1 / 4 time
(``gate2i_kernels``), and selection reads each KV head's log masses together with the BOS term of the SAME query (its
query at its last rescan). Fixed, ``rinf`` and first-discovery steps are unchanged, so ``fix@95`` / ``r4`` / ``rinf``
arms must reproduce the earlier records bit for bit.
"""
from __future__ import annotations

import math

import torch

from experiments import gate1_10_kernels as k10
from experiments import gate1_13_policy as p13
from experiments import gate2h_policy as gp
from experiments import gate2i_kernels as ki
from experiments import gate3_kernels as k3
from experiments.gate1_bvsa_selectors import prefix_budget

HELD, FULL, DENSE, CARRY = 0, -1, -2, -3                # trace codes; a positive code is the active KV-head bitmask


def parse(name):
    spec = gp.parse_spec(name)
    ok = spec.pool_frac == 0 and spec.tau_hi == 0 and not spec.layer_level and not spec.cross_carry and \
        not spec.force_s1 and spec.min_step_a1 == 1 and not spec.always_mand and \
        spec.s0_mode in ("full", "carry", "dense_c2")
    if not ok or (spec.use_a1_after and (spec.metric, spec.agg) != ("std", "mmean")):
        raise ValueError(f"{name!r} is outside the Gate 2I arm set")
    return spec


def deferred(spec, canvas):
    """Step 0 of this block is dense (``a4b:c2``) or carried (``a2:carry``), so Step 1 is the first discovery."""
    return spec.s0_mode in ("dense_c2", "carry") and canvas >= 2


def action(spec, canvas, call):
    """Pure schedule: ``dense | carry | full | drift | held`` for 1-indexed ``call`` of 1-indexed ``canvas``."""
    d = deferred(spec, canvas)
    if d and call == 1:
        return "dense" if spec.s0_mode == "dense_c2" else "carry"
    base = 2 if d else 1
    if call == base:
        return "full"
    if spec.use_a1_after:
        return "drift"
    return "full" if spec.period > 0 and (call - base) % spec.period == 0 else "held"


def mask_bytes(mask, rows, device):
    """Still-masked row flags as int8 ``[1, rows]``; ``None`` or a wrong length means "all rows"."""
    if mask is None or mask.numel() != rows:
        return torch.ones((1, rows), dtype=torch.uint8, device=device)
    return mask.reshape(1, rows).to(device=device, dtype=torch.uint8)


class Controller2I(gp.DynamicRefreshController):
    """Gate 2H controller with the drift refresh replaced by the Gate 2I kernel chain (SDAR / LLaDA, one request)."""

    def __init__(self, spec, model, layers, kv_heads, head_dim, scale):
        super().__init__(spec, model, layers, kv_heads, head_dim, scale, dg=False)

    def reset_request(self):
        super().reset_request()
        self.drift_state = {}
        self.trace = []                                              # [canvas, call, layer position, code]

    def new_canvas(self):
        super().new_canvas()
        self.drift_state = {}

    def note(self, layer, code):
        self.trace.append((self.canvas, self.call, self.layers.index(layer), int(code)))

    def record_dense_s0_layer(self, layer, m0, tiles, units):
        super().record_dense_s0_layer(layer, m0, tiles, units)
        self.note(layer, DENSE)

    def decide_and_select(self, layer, q, k_src, f8, length, m0, tiles, mandatory, budget, arm, **fns):
        act = action(self.spec, self.canvas, self.call)
        if act != "drift" or m0 <= 0 or layer not in self.keep_cur:
            before = self.per_layer_kv_full[layer]
            keep, did = super().decide_and_select(layer, q, k_src, f8, length, m0, tiles, mandatory, budget, arm, **fns)
            full = self.per_layer_kv_full[layer] > before
            assert m0 <= 0 or full == (act == "full"), (act, self.canvas, self.call)
            self.note(layer, FULL if full else CARRY if act == "carry" else HELD)
            if act == "full" and m0 > 0 and self.spec.use_a1_after:
                self.drift_state[layer] = ki.DriftState(self.kv_heads, self.spec.tau, q.device)
            return keep, did
        return self.drift_refresh(layer, q, k_src, f8, length, m0, tiles, mandatory, budget, arm)

    def drift_refresh(self, layer, q, k, f8, length, m0, tiles, mandatory, budget, arm):
        from experiments import gate2h_kernels as kh
        kv, units = self.kv_heads, q.shape[0]
        st = self.drift_state[layer]
        qc = q if q.is_contiguous() else q.contiguous()
        ki.kv_drift_masked(qc, self.q_ref[layer], self.kstats[layer].std, mask_bytes(self.masked_rows, q.shape[1],
                           q.device), self.scale, st, nkv_per_req=kv, cool=self.spec.cooldown)
        bits = st.active.tolist()                                    # audit read-out (not part of the timed chain)
        n_act = sum(bits)
        self.per_layer_calls[layer] += 1
        self.counts["layer_calls"] += 1
        self.counts["kv_total"] += kv
        self.counts["eligible_opt_tiles"] += units * m0
        self.per_layer_kv_full[layer] += n_act
        self.per_layer_kv_skip[layer] += kv - n_act
        self.counts["kv_full"] += n_act
        self.counts["kv_skip"] += kv - n_act
        self.note(layer, sum(1 << i for i, b in enumerate(bits) if b))
        if n_act == 0:
            self.counts["layer_zero_refresh"] += 1
            return self.keep_cur[layer], False
        quota, cap, floor = p13.plan(arm, budget, m0)
        lm = self.lm_cache[layer]
        kh.fast_lse_predicated(qc, k, f8.buf, f8.chan, st.active, self.scale, m0, length, out=lm,
                               cfg=kh.predicated_lse_launch(kv, tiles))
        work = k10.FloorWorkspace(units, tiles, q.shape[1], cap, tiles, q.device)
        ki.select_principled_predicated(
            lm, mandatory, cap, units * quota, active=st.active, nkv_per_req=kv, form=arm.rank, tiles=tiles,
            mandatory_tiles=mandatory, bos=arm.bos, q=self.q_ref[layer], k=k, scale=self.scale,
            units_per_kv=units // kv, workspace=work, floor=floor)
        self.keep_cur[layer] = work.keep
        self.per_layer_any_ref[layer] += 1
        self.counts["layer_any_refresh"] += 1
        self.counts["disc_opt_tiles"] += units * m0 * (n_act / kv)
        return work.keep, True


# ================================================================================================ DiffusionGemma
def make_policy_dg(base_cls, spec):
    """Gate 3 ``Policy3DG`` (FP8 key state, budget plan) + the Gate 2I schedule on the five GLOBAL layers. ``step``
    leaves the layer's resident FA4 page lists valid for the held consumer. With ``audit=False`` it performs no
    CPU-GPU synchronization at all (live clean timing)."""

    class Policy2IDG(base_cls):
        g2i_spec = spec

        def reset_request(self):
            super().reset_request()
            self.canvas, self.kstd, self.keep2i, self.prev2i = 0, {}, {}, {}
            self.trace, self.disc_opt, self.counts2i = [], 0., dict(full=0, part=0, held=0, carry=0, kv=0)
            if not hasattr(self, "buf2i"):
                self.buf2i, self.work2i, self.st2i = {}, {}, {}

        def new_canvas(self):
            super().new_canvas()
            if self.canvas > 0:
                self.prev2i = dict(self.keep2i)
            self.keep2i = {}
            self.canvas += 1
            self.work2i = {}

        def _buffers(self, layer, units, tiles, n, q):
            b = self.buf2i.get(layer)
            if b is None:
                b = self.buf2i[layer] = (torch.empty(32 * 2049 * 128, device=q.device, dtype=torch.float32),
                                         torch.empty((16, 256, 512), device=q.device, dtype=q.dtype))
                self.st2i[layer] = ki.DriftState(2, spec.tau, q.device)
            return b[0][:units * (tiles + 1) * 128].view(units, tiles + 1, 128), b[1][:, :n], self.st2i[layer]

        def _workspace(self, units, tiles, cap, device):
            key = (units, tiles, cap)
            if key not in self.work2i:
                self.work2i[key] = k10.FloorWorkspace(units, tiles + 1, 128, cap, tiles, device)
            return self.work2i[key]

        def step(self, layer, q, cache, table, length, start, end, call, mask, resident, splits, *, audit):
            """Returns ``(keep, kind)`` with ``kind`` in ``full | part | held | carry`` (``held`` includes a drift check
            that fired nowhere; without audit a drift call always reports ``drift``)."""
            n = q.shape[1]
            tiles, m0 = math.ceil(length / 64), start // 64
            qb = (n + 127) // 128
            units = 16 * qb
            mandatory = range(m0, math.ceil(end / 64))
            assert mandatory.stop == tiles and m0 > 0
            act = action(spec, self.canvas, call)
            if act == "carry" and (layer not in self.prev2i or self.prev2i[layer][0].shape[0] != units):
                act = "full"
            if act not in ("carry",) and layer not in self.keep2i:
                act = "full"
            pos = ki_layers.index(layer)

            def note(code):
                if audit:
                    self.trace.append((self.canvas, call, pos, int(code)))
            if act == "held":
                note(HELD)
                self.counts2i["held"] += 1
                return self.keep2i[layer][0], "held"
            if act == "carry":
                pk, pm0 = self.prev2i[layer]
                keep = gp._adapt_keep(pk, pm0, m0, tiles, keep_new_committed=True)
                resident.refresh(layer, keep, cache, table, length, n, splits, fold=self.arm.needs_tail)
                self.keep2i[layer] = (keep, m0)
                self.counts2i["carry"] += 1
                note(CARRY)
                return keep, "carry"
            f8 = self.fp8_state(layer, cache, table, m0, q.device, False)
            budget = min(int(prefix_budget(tiles, len(mandatory), spec.skip)), tiles - len(mandatory))
            quota, cap, floor = p13.plan(self.arm, budget, m0)
            lm, q_ref, st = self._buffers(layer, units, tiles, n, q)
            work = self._workspace(units, tiles, cap, q.device)
            if spec.use_a1_after:
                ks = self.kstd.get(layer)
                if ks is None:
                    ks = self.kstd[layer] = ki.KeyStd(2, 512, q.device)
                ks.extend(cache, ks.n, 64 * m0, table=table)
            if act == "full":
                keep = torch.empty((units, tiles), dtype=torch.bool, device=q.device)
                dg_anchor(q, cache, table, f8, m0, length, (self.arm, quota, cap, floor), lm, keep, work)
                if spec.use_a1_after:
                    q_ref.copy_(q)
                    st.anchor()
                resident.refresh(layer, keep, cache, table, length, n, splits, fold=self.arm.needs_tail)
                self.keep2i[layer] = (keep, m0)
                self.disc_opt += units * m0
                self.counts2i["full"] += 1
                self.counts2i["kv"] += 2
                note(FULL)
                return keep, "full"
            keep = self.keep2i[layer][0]
            if audit:                                               # earlier audit entries hold a reference to the map
                keep = keep.clone()
            ki.dg_drift_step(q, cache, table, f8, ks.std, mask, m0, length, (self.arm, quota, cap, floor), st, lm,
                             q_ref, keep, work, cool=spec.cooldown)
            ki.dg_page_lists_predicated(resident, layer, keep, st.active, cache, table, length, n, splits,
                                        fold=self.arm.needs_tail)
            self.keep2i[layer] = (keep, m0)
            if not audit:
                return keep, "drift"
            bits = st.active.tolist()
            note(sum(1 << i for i, b in enumerate(bits) if b))
            if not any(bits):
                self.counts2i["held"] += 1
                return keep, "held"
            self.disc_opt += units * m0 * sum(bits) / 2
            self.counts2i["part"] += 1
            self.counts2i["kv"] += sum(bits)
            return keep, "part"

        def summary2i(self):
            total = max(1, sum(self.counts2i[k] for k in ("full", "part", "held", "carry")))
            return dict(layer_calls=total, f_layer_refresh=(self.counts2i["full"] + self.counts2i["part"]) / total,
                        f_kv_full=self.counts2i["kv"] / (2 * total), carry_s0_layer_calls=self.counts2i["carry"],
                        disc_opt_tiles=float(self.disc_opt))

    from experiments.gate2i_common import DG_GLOBAL
    ki_layers = tuple(DG_GLOBAL)
    return Policy2IDG


def dg_anchor(q, cache, table, f8, m0, length, plan, lm, keep, work):
    """Full discovery + selection of one GLOBAL layer: the frozen Gate 3 path (bitwise ``fix@95``)."""
    from experiments import gate1_11_kernels as k11
    from experiments import gate1_13_kernels as k13
    arm, quota, cap, floor = plan
    units, width, _ = lm.shape
    tiles, n = width - 1, q.shape[1]
    k13.dg_fp8_fast_lse_discovery(q, cache, table, f8.buf, f8.chan, m0, length, out=lm, qh=q.stride(0),
                                  qr=q.stride(1))
    k0 = cache.index_select(0, table[:1].long())[0, :, 0, :512].float()
    bos = torch.full((16, units // 16 * 128), -float("inf"), device=q.device)
    bos[:, :n] = torch.einsum("hrd,hd->hr", q.float(), k0.repeat_interleave(8, 0))
    k11.bos_phantom_inplace(lm, tiles, bos.view(units, 128))
    return k3.select_principled_fast(lm, range(m0, tiles + 1), cap, units * quota, form=arm.rank, tiles=tiles,
                                     mandatory_tiles=range(m0, tiles), workspace=ki.with_keep(work, keep), floor=floor)


def compact_trace(trace, layers):
    """``[[canvas, call, code_layer0, ..., code_layerL-1], ...]`` in call order (numeric only)."""
    rows, cur, key = [], None, None
    for cv, call, pos, code in trace:
        if (cv, call) != key:
            key, cur = (cv, call), [0] * layers
            rows.append([cv, call, cur])
        cur[pos] = code
    return [[cv, call, *codes] for cv, call, codes in rows]


def trace_stats(rows, kv_heads):
    """Refresh rates of one compact trace: fraction of layer calls with a rescan and of KV heads rescanned, by step."""
    out = dict(layer_calls=0, dense=0, carry=0, full=0, part=0, held=0, kv=0)
    by = {}
    for cv, call, *codes in rows:
        s = by.setdefault(min(call, 9), [0, 0, 0])
        for code in codes:
            out["layer_calls"] += 1
            name = {FULL: "full", DENSE: "dense", CARRY: "carry", HELD: "held"}.get(code, "part")
            nkv = kv_heads if code == FULL else bin(code).count("1") if code > 0 else 0
            out[name] += 1
            out["kv"] += nkv
            s[0] += 1
            s[1] += int(name in ("full", "part"))
            s[2] += nkv
    out["by_call"] = {str(k): [v[0], round(v[1] / v[0], 4), round(v[2] / (kv_heads * v[0]), 4)]
                      for k, v in sorted(by.items())}
    return out
