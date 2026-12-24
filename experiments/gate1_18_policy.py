"""Gate 1.18 policies: the frozen RCE-Winner arms ``rce:<head|gqa|layer>:<lambda>`` on the frozen Primal
``geo:2:disc=fast`` / Gate 1.17 harness (LLaDA2.2-mini and SDAR-8B-Chat-b32).

Everything except the selector is the Gate 1.16 / 1.17 ``Policy117`` path: refresh at calls 1, 5, 9, ... (r = 4,
inherited from Yuhan's V31 baseline), the inherited consumer with the exact BOS-0 fold, the FP8 key cache. An RCE
refresh runs ``gate1_18_kernels.rce_discovery`` (the frozen fast-lse FP8 discovery extended with ONE contrast
accumulator) on the layer's per-request ``ContrastCache`` (fixed anchor at the request's first refresh, FP16 ``n_j``,
tile value means) and the fused uncapped selector ``rce_select`` (``head`` / ``gqa``) or the torch ``rce_layer``
selector. No cap, no floor, no cummin, no per-benchmark constant: ``lambda`` is the only parameter (frozen by
``lambda_freeze.json``).

The selector needs the layer's values ``V``, the per-head output-projection gains ``omega_h = ||W_O^h||_2`` and the
residual norm ``sigma_i`` at the decoder-layer input, which the inherited ``refresh19(layer, q, k, ...)`` interface
does not pass. ``CTX`` carries them: the runners' route wrappers set ``CTX["v"]`` before every routed layer call, the
``input_layernorm`` pre-hooks store the layer input (a reference only; the norm is computed at refresh) and
``register_wo`` records the projection weights (gains computed once per layer). Hooks are installed only while an
RCE arm is active.
"""
from dataclasses import asdict, dataclass

import torch

from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10
from experiments import gate1_16_policy as p16
from experiments import gate1_17_policy as p17
from experiments import gate1_18_kernels as k18

VARIANTS = ("head", "gqa", "layer")
CTX = dict(v=None, h={}, wo={}, omega={}, heads=None, dim=128, hooks=[], layers=None)


# ----------------------------------------------------------------------------- context plumbing
def register_layers(layers, wo_attr_path):
    """Remember the decoder layers and their output projections (``wo_attr_path`` e.g. ``("attention", "dense")``)."""
    CTX["layers"] = list(layers)
    for i, layer in enumerate(CTX["layers"]):
        mod = layer
        for a in wo_attr_path:
            mod = getattr(mod, a)
        CTX["wo"][i] = mod.weight
    CTX["omega"] = {}


def hooks_on():
    if CTX["hooks"] or CTX["layers"] is None:
        return
    for i, layer in enumerate(CTX["layers"]):
        def hook(module, args, i=i):
            CTX["h"][i] = args[0]
        CTX["hooks"].append(layer.input_layernorm.register_forward_pre_hook(hook))


def hooks_off():
    for h in CTX["hooks"]:
        h.remove()
    CTX["hooks"] = []
    CTX["h"] = {}


def omega_of(layer, heads, dim):
    om = CTX["omega"].get(layer)
    if om is None:
        w = CTX["wo"][layer].detach().float()
        om = torch.linalg.matrix_norm(w.reshape(w.shape[0], heads, dim).permute(1, 0, 2), ord=2).contiguous()
        CTX["omega"][layer] = om
    return om


def sigma_of(layer):
    h = CTX["h"][layer]
    return h.reshape(-1, h.shape[-1]).float().norm(dim=-1)[None].contiguous()          # [1, R]


# ----------------------------------------------------------------------------- arms
@dataclass(frozen=True)
class Arm118(p17.Arm117):
    variant: str = "gqa"

    @property
    def is_rce(self):
        return True

    def describe(self):
        return dict(asdict(self), gate="1.18", selector=f"rce_{self.variant} (gate1_18_kernels."
                    + ("rce_select_layer, torch" if self.variant == "layer" else "rce_select, fused Triton") + ")",
                    cost="c_it = omega_h (w_it + delta_i P_it) sqrt(H) / sigma_i (layer: sum_h, no sqrt(H))",
                    stop="k_u = min{k : max_i sum_{r >= k} c_{i, pi(r)} <= lambda} (uncapped, no floor, no cummin)",
                    discovery="gate1_18_kernels.rce_discovery (frozen fast-lse FP8 + one contrast accumulator)",
                    anchor="per-KV-head mean of the committed prefix at the request's first refresh (fixed)",
                    delta="tile-mean sketch p_bos v_0 + p_M mean(v_M) + sum_t P_t mu_t",
                    refresh="calls 1, 5, 9, ... of each canvas (r = 4)", budget_free=True, cap=None)


def is_rce(name):
    return isinstance(name, str) and name.startswith("rce:")


def parse_arm118(name):
    """``rce:<head|gqa|layer>:<lambda>``."""
    parts = name.split(":")
    if len(parts) != 3 or parts[0] != "rce" or parts[1] not in VARIANTS:
        raise KeyError(f"RCE arm must be rce:<{'|'.join(VARIANTS)}>:<lambda>, got {name}")
    lam = float(parts[2])
    if not (0. <= lam < 100.):
        raise KeyError(f"lambda out of range: {lam}")
    return Arm118(name, select="dual", mode="rel_topp", lam=lam, caplaw="c128", disc="fast", floor="0",
                  variant=parts[1])


def parse_any(name):
    return parse_arm118(name) if is_rce(name) else p17.parse_any(name)


# ----------------------------------------------------------------------------- policy
class Policy118(p17.Policy117):
    """LLaDA2.2-mini / SDAR-8B-Chat-b32 Gate 1.18 policy (H query heads x 32 rows)."""

    def reset_request(self):
        super().reset_request()
        self.cc = {}

    def contrast(self, layer, v, upto):
        cc = getattr(self, "cc", {}).get(layer)
        if cc is None or upto + 64 > cc.n.shape[1]:
            old = cc
            cc = k18.ContrastCache(v.shape[0], v.shape[1] + 2048, v.shape[2], v.device)
            if old is not None and old.built:                  # keep the request's anchor and filled prefix
                cc.anchor.copy_(old.anchor)
                cc.n[:, :old.filled].copy_(old.n[:, :old.filled])
                cc.mu[:, :old.filled // 64].copy_(old.mu[:, :old.filled // 64])
                cc.filled, cc.built = old.filled, True
            if not hasattr(self, "cc"):
                self.cc = {}
            self.cc[layer] = cc
        return cc.extend(v, upto) if cc.built else cc.build(v, upto)

    def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                  instrument=True):
        arm = self.arm
        if not isinstance(arm, Arm118):
            return super().refresh19(layer, q, k, length, mandatory, budget, scale, discover=discover,
                                     pool_discover=pool_discover, instrument=instrument)
        units = q.shape[0]
        tiles = k10.tile_count(length)
        m0 = mandatory.start
        if m0 == 0:
            keep = torch.ones((units, tiles), dtype=torch.bool, device=q.device)
        else:
            v = CTX["v"]
            if v is None or v.shape[1] != k.shape[1]:
                raise RuntimeError("Gate 1.18 RCE refresh without the layer's values (route wrapper missing)")
            f8 = self.fp8keys(layer, k, 64 * m0)
            cc = self.contrast(layer, v, 64 * m0)
            lm = self._work(("rce_lm", units, tiles), lambda: torch.empty((units, tiles, 32), device=q.device))
            lw = self._work(("rce_lw", units, tiles), lambda: torch.empty((units, tiles, 32), device=q.device))
            k18.rce_discovery(q, k, f8.buf, f8.chan, cc.n, scale, m0, length, out=lm, outw=lw)
            omega = omega_of(layer, units, q.shape[-1])
            sigma = sigma_of(layer)
            if arm.variant == "layer":
                keep, _ = k18.rce_select_layer(lm, lw, q, k, v, cc, omega, sigma, scale, m0, length, arm.lam,
                                               heads=units)
            else:
                ws = self._work(("rce_ws", units, tiles), lambda: k18.RCEWorkspace(units, tiles, q.device))
                keep, _ = k18.rce_select(lm, lw, q, k, v, cc, omega, sigma, scale, m0, length, arm.lam,
                                         gqa=arm.variant == "gqa", heads=units, workspace=ws)
            keep = keep.clone()
        p10._record(self, layer, length, m0, budget, m0, keep, "full", units, instrument, 0)
        if instrument:
            p16._instrument(self, layer, m0, m0, keep, units)
        return keep
