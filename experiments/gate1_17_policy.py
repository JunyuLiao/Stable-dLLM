"""Gate 1.17 policies: Conditional Post-Sink Top-p arms (``rel_topp`` / ``rel_damp``) on the frozen ``fast_lse``
discovery, one rule for LLaDA2.2-mini, SDAR-8B-Chat-b32 and DiffusionGemma-26B-A4B.

Arm grammar ``cond:<rel|damp>:<lambda>:<cap law>[:bos=0|1]``:

* ``rel``  -> ``rel_topp``  ``max_i R_{i,r} / max(R_{i,0}, 1e-6) <= lambda``;
* ``damp`` -> ``rel_damp``  ``max_i R_{i,r} / (R_{i,0} + 0.01) <= lambda`` (fixed delta = 0.01);
* ``<cap law>`` in ``c64``, ``c128``, ``sq4``, ``f15`` (``gate1_16_kernels.cap_of``); budget-free.

Everything else is the frozen Primal ``geo:2:disc=fast`` path, exactly as Gate 1.16 ``Policy116`` runs its Dual arms:
all-row native-FP8 ``fast_lse`` discovery, exact ``bos_subtract`` (LLaDA / SDAR) or the bos phantom column (DG),
refresh at calls 1, 5, 9, ... (r = 4, inherited from Yuhan's V31 baseline), the inherited consumer with the exact
BOS-0 fold. Only the selector differs: ``gate1_17_kernels.select_threshold`` (per-unit conditional threshold commit,
zero ``_floor_commit``). Primal / all-kept / EM arms pass through ``Policy116`` unchanged (bit-identical to
``Policy113``). Audit mode logs the Gate 1.16 per-layer / per-call skip, cap-hit and zero-unit profiles.
"""
from dataclasses import dataclass

import torch

from experiments import gate1_10_kernels as k10
from experiments import gate1_10_policy as p10
from experiments import gate1_13_policy as p13
from experiments import gate1_16_policy as p16
from experiments import gate1_17_kernels as k17

CAP_LAWS = k17.CAP_LAWS
MODE_OF = dict(k17.SHORT)


@dataclass(frozen=True)
class Arm117(p16.Arm116):
    mode: str = "rel_topp"

    @property
    def is_cond(self):
        return True

    def describe(self):
        d = super().describe()
        d.update(gate="1.17", selector="gate1_17_kernels.select_threshold (per-unit conditional threshold commit, "
                                       "zero _floor_commit)",
                 score=("max_i R_{i,r} / max(R_{i,0}, 1e-6)" if self.mode == "rel_topp"
                        else "max_i R_{i,r} / (R_{i,0} + 0.01)"),
                 zero_tile_cutoff_r0=(None if self.mode == "rel_topp" else k17.zero_tile_cutoff(self.lam)),
                 extra_constants=0 if self.mode == "rel_topp" else 1)
        return d


def is_cond(name):
    return isinstance(name, str) and name.startswith("cond:")


def parse_arm117(name):
    """``cond:<rel|damp>:<lambda>:<cap law>[:bos=0|1]``."""
    parts = name.split(":")
    if parts[0] != "cond":
        raise KeyError(f"not a Gate 1.17 cond arm: {name}")
    pos = [p for p in parts[1:] if "=" not in p]
    if len(pos) != 3:
        raise KeyError(f"cond arm needs cond:<rel|damp>:<lambda>:<cap law>, got {name}")
    mode, lam, law = pos
    if mode not in MODE_OF:
        raise KeyError(f"Unknown cond mode {mode}; allowed {sorted(MODE_OF)}")
    if law not in CAP_LAWS:
        raise KeyError(f"Unknown cap law {law}; allowed {CAP_LAWS}")
    extra = dict(disc="fast", floor="0")
    for p in parts[1:]:
        if "=" not in p:
            continue
        key, value = p.split("=", 1)
        if key == "bos":
            extra["bos"] = bool(int(value))
        else:
            raise KeyError(f"Unknown Gate 1.17 arm option {key}")
    lam = float(lam)
    if not (0. <= lam < 100.):
        raise KeyError(f"lambda out of range: {lam}")
    return Arm117(name, select="dual", mode=MODE_OF[mode], lam=lam, caplaw=law, **extra)


def parse_any(name):
    """Gate 1.17 cond arms, else Gate 1.16 dual arms, else the Gate 1.13 grammar (``geo:2:disc=fast`` etc.)."""
    return parse_arm117(name) if is_cond(name) else p16.parse_any(name)


class Policy117(p16.Policy116):
    """LLaDA2.2-mini / SDAR-8B-Chat-b32 Gate 1.17 policy (H query heads x 32 rows)."""

    def refresh19(self, layer, q, k, length, mandatory, budget, scale, *, discover, pool_discover=None,
                  instrument=True):
        arm = self.arm
        if not isinstance(arm, Arm117):
            return super().refresh19(layer, q, k, length, mandatory, budget, scale, discover=discover,
                                     pool_discover=pool_discover, instrument=instrument)
        units = q.shape[0]
        tiles = k10.tile_count(length)
        m0 = mandatory.start
        cap = k17.cap_of(arm.caplaw, m0)
        if m0 == 0:
            keep = torch.zeros((units, tiles), dtype=torch.bool, device=q.device)
            keep[:, mandatory.start:mandatory.stop] = True
            cap = 0
        else:
            log_mass = self.principled_discovery(layer, q, k, length, m0, scale)
            work = self._work(("thr", units, tiles), lambda: k17.ThresholdWorkspace(units, tiles, 32, tiles,
                                                                                   q.device))
            keep = k17.select_threshold(log_mass, mandatory, cap, arm.lam, mode=arm.mode, tiles=tiles,
                                        mandatory_tiles=mandatory, bos=arm.bos, q=q, k=k, scale=scale,
                                        units_per_kv=units // k.shape[0], workspace=work).clone()
        p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, 0)
        if instrument:
            p16._instrument(self, layer, m0, cap, keep, units)
        return keep


class Policy117DG(p16.Policy116DG):
    """DiffusionGemma Gate 1.17 policy (units = 16 heads x Q128 blocks, 2 KV heads, bos phantom column)."""

    def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None,
                pool_discover=None, group_discover=None, instrument=True):
        arm = self.arm
        if not isinstance(arm, Arm117):
            return super().refresh(layer, q, length, mandatory, budget, kind=kind, call=call, eps=eps,
                                   discover=discover, pool_discover=pool_discover, group_discover=group_discover,
                                   instrument=instrument)
        self.dual_call = call
        heads, rows = q.shape[:2]
        units = heads * ((rows + 127) // 128)
        tiles = k10.tile_count(length)
        m0 = mandatory.start
        cap = k17.cap_of(arm.caplaw, m0)
        if m0 == 0:
            keep = torch.ones((units, tiles), dtype=torch.bool, device=q.device)
            cap = 0
        else:
            log_mass, cols = self.principled_discovery(layer, q, length, mandatory, discover)
            width = log_mass.shape[1]
            if cols.stop != width:                       # bos=0: identity columns end at the tile count
                log_mass = log_mass[:, :cols.stop].contiguous()
                width = cols.stop
            work = self.work.get(("thr", units, width, tiles))
            if work is None:
                work = self.work[("thr", units, width, tiles)] = k17.ThresholdWorkspace(units, width, 128, tiles,
                                                                                        q.device)
            keep = k17.select_threshold(log_mass, cols, cap, arm.lam, mode=arm.mode, tiles=tiles,
                                        mandatory_tiles=mandatory, workspace=work).clone()
        p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, 0)
        if instrument:
            p16._instrument(self, layer, m0, cap, keep, units)
        return keep


def primal_plan(budget, m0):
    """Primal ``geo:2:disc=fast`` (quota, cap, floor) at ``budget`` (re-export for reports / Stage 3)."""
    return p13.plan(p13.parse_arm113("geo:2:disc=fast"), budget, m0)
