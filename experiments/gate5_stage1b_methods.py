"""Gate 5 Stage 1B (D-108) method wrappers & helpers (CPU-testable, zero edits to Stage 1A frozen code).

Contains:
1. Option A ``k_min`` budget mapping verification & ``StableKMin`` arm (wraps ``gate5_stage1a_engine.Stable`` with
   physical skip accounting).
2. Automatic ``p_bos``-gating helper (``bos_gate_mask``) and ``StableBosVariant`` (``bos_on`` / ``bos_off`` /
   ``pbos_gate``) for SDAR & LLaDA, plus ``DgBosSparseGlobal`` for DiffusionGemma.
3. Live-batch synchronized refresh scheduler ``BatchSyncStable`` (``align_ongoing`` and ``defer_to_phase``) for Check 4.
"""
from __future__ import annotations

import math
from pathlib import Path
import runpy
import numpy as np

from experiments.gate5_stage1a_backbone import BOS, DENSE, SELECT, optional_tiles, tile_budget, tiles_of
from experiments.gate5_stage1a_common import BLOCK
from experiments.gate5_stage1a_dg import CANVAS, DIM, GLOBAL, HEADS, KV, UNITS, Schedule, SparseGlobal, step_row
from experiments.gate5_stage1a_engine import Stable

_REPO = Path(__file__).resolve().parents[1]
_LB_DIR = _REPO / "reference/LongBench/LongBench"
_LB_FIRST_LINE = ("trec", "triviaqa", "samsum")
_LB_METRIC = {
    **dict.fromkeys(("narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", "triviaqa"), "qa_f1_score"),
    **dict.fromkeys(("gov_report", "qmsum", "multi_news", "samsum"), "rouge_score"),
    "trec": "classification_score",
    "passage_retrieval_en": "retrieval_score",
    "passage_count": "count_score",
    "lcc": "code_sim_score",
    "repobench-p": "code_sim_score",
}
_LB_FUNCS = {}


def final_text(model: str, raw: str, thinking: bool = False) -> str:
    """Identical to ``gate5_stage0_score.final_text`` without mutating ``CUDA_VISIBLE_DEVICES``."""
    if model == "dg":
        if "<channel|>" in raw:
            raw = raw.rsplit("<channel|>", 1)[1]
        elif thinking:
            return ""
        for t in ("<turn|>", "<|endoftext|>", "<eos>"):
            raw = raw.split(t, 1)[0]
        return raw.strip()
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip()
    return "" if "<think>" in raw else raw.strip()


def lb_score(task: str, text: str, gold: dict) -> float:
    """Official ``THUDM/LongBench`` scorer (identical to ``gate5_stage0_score.lb_score``, safe inside GPU processes)."""
    if not _LB_FUNCS:
        _LB_FUNCS.update(runpy.run_path(str(_LB_DIR / "metrics.py")))
    if task in _LB_FIRST_LINE:
        text = text.lstrip("\n").split("\n")[0]
    fn = _LB_FUNCS[_LB_METRIC[task]]
    return 100.0 * max(float(fn(text, a, all_classes=gold.get("all_classes"))) for a in gold["answers"])


_RULER_TASK_METRIC = {
    "niah": "string_match_all",
    "variable_tracking": "string_match_all",
    "common_words_extraction": "string_match_all",
    "freq_words_extraction": "string_match_all",
    "qa": "string_match_part",
}


def ruler_score(text: str, gold: dict) -> float:
    """Exact official RULER (c3f5e3b4) per-sample score (0-100): uses ``gate2a2_common.judge`` when
    ``reference/RULER`` is present and falls back to the identical pinned ``postprocess`` +
    ``string_match_all`` / ``string_match_part`` formulas on hosts without the optional checkout."""
    import re
    from experiments import gate2a2_common as g22
    if g22.RULER_METRICS.exists():
        return float(g22.judge(text, gold)["score"])
    task_base = gold["task_base"]
    refs = gold["outputs"]
    metric = _RULER_TASK_METRIC[task_base]
    pred = re.sub(r"[\x00-\x1f]", "\n", text.strip()).strip()
    hits = [1.0 if r.lower() in pred.lower() else 0.0 for r in refs]
    if metric == "string_match_all":
        return float((sum(hits) / len(refs)) * 100.0)
    return float(max(hits) * 100.0)


# ------------------------------------------------------------------------------------------------ 1. Option A k_min
def option_a_tiles(length: int, start: int, skip: float, k_min_tokens: int = 0) -> dict:
    """Exact Option A tile accounting for one denoising step at ``(length, start)``.

    Rule: ``keep = max(1 - skip, k_min_tokens / length)``, mapped into Stage 1A's zero-launch-cost ``tile_budget``
    table entry. Returns optional budget ``b``, mandatory tiles ``mand``, total kept tiles ``kept``, total tiles
    ``tiles``, and realized fractional skip ``1 - kept / tiles``.
    """
    t = tiles_of(length)
    m0 = start // 64
    mand = t - m0
    b = tile_budget(length, m0, skip, k_min_tokens) if m0 >= 1 else 0
    kept = b + mand
    return dict(
        length=length, start=start, tiles=t, m0=m0, mand=mand, budget=b, kept=kept,
        kept_tokens=min(length, 64 * kept),
        skip_requested=skip, k_min_tokens=k_min_tokens,
        realized_skip=1.0 - kept / max(1, t),
    )


class StableTracked(Stable):
    """``Stable`` arm with lightweight host-side step/tile accounting (zero extra GPU launches)."""

    def __init__(self, spec="a4b:c2:r4", skip=0.95, k_min=0, bos_mode="on"):
        super().__init__(spec=spec, skip=skip, k_min=k_min)
        assert bos_mode in ("on", "off")
        self.bos_mode = bos_mode
        if bos_mode != "on":
            self.name = f"{self.name}:bos_{bos_mode}"
        self.reset_stats()

    def reset_stats(self):
        self.stats = dict(
            passes=0, select_passes=0, mixed_passes=0, live_rows=0,
            eligible_tiles=0, kept_tiles=0, dense_steps=0, refresh_steps=0, held_steps=0,
        )

    def _bos_flag(self):
        return BOS if self.bos_mode == "on" else 0

    def _record_row(self, r, flags, budget):
        t = tiles_of(r.start + BLOCK)
        m0 = optional_tiles(r.start)
        mand = t - m0
        self.stats["eligible_tiles"] += t
        if flags & DENSE:
            self.stats["kept_tiles"] += t
            self.stats["dense_steps"] += 1
        else:
            self.stats["kept_tiles"] += min(t, mand + budget)
            if flags & SELECT:
                self.stats["refresh_steps"] += 1
            else:
                self.stats["held_steps"] += 1

    def row(self, i, r):
        if optional_tiles(r.start) < 1:
            self._record_row(r, DENSE, 0)
            return DENSE, 0, ()
        kind = self.action(self.spec, r.block, r.call)
        if kind == "dense":
            self._record_row(r, DENSE, 0)
            return DENSE, 0, ()
        b = self.budget(r)
        bf = self._bos_flag()
        if kind == "held":
            self._record_row(r, bf, b)
            return bf, b, ()
        self.e.key_copy(i, r)
        flags = SELECT | bf
        self._record_row(r, flags, b)
        return flags, b, ()

    def variant(self, rows, mixed):
        v = super().variant(rows, mixed)
        live = sum(x is not None for x in rows)
        if live:
            self.stats["passes"] += 1
            self.stats["live_rows"] += live
            if v[1]:
                self.stats["select_passes"] += 1
            if v[2]:
                self.stats["mixed_passes"] += 1
        return v

    def summary_stats(self):
        s = self.stats
        elig = max(1, s["eligible_tiles"])
        passes = max(1, s["passes"])
        return dict(
            **s,
            physical_skip=1.0 - s["kept_tiles"] / elig,
            select_pass_frac=s["select_passes"] / passes,
            mixed_pass_frac=s["mixed_passes"] / passes,
            mean_active_requests=s["live_rows"] / passes,
        )


# ------------------------------------------------------------------------------------------------ 2. p_bos gating
def bos_gate_mask(p_bos, threshold: float = 0.10):
    """Boolean mask of units/heads whose observed BOS-0 attention mass exceeds ``threshold``.

    ``p_bos`` may be a 1D/ND array of per-unit (or per-row) BOS-0 probabilities in ``[0, 1]``. If ``p_bos`` is 2D
    ``[units, rows]``, the unit-level max over rows is compared against ``threshold`` (consistent with R1-Geo's
    max-over-rows rule). Returns a boolean NumPy array of shape ``[units]`` (or scalar bool for 0D).
    """
    arr = np.asarray(p_bos, dtype=np.float64)
    if arr.ndim == 0:
        return bool(arr > threshold)
    if arr.ndim >= 2:
        arr = np.nanmax(arr, axis=-1)
    return np.asarray(arr > threshold, dtype=bool)


def dg_bos_phantom_check(a1, b1):
    """Exact CPU mirror of ``dg.cu`` ``dg_norm`` phantom-BOS decomposition (used by unit tests to verify that
    passing ``b1 = -inf`` leaves tile 0 untouched and sets phantom weight to 0)."""
    a1 = np.asarray(a1, dtype=np.float64)
    b1 = np.asarray(b1, dtype=np.float64)
    ok = np.isfinite(a1)
    b = np.minimum(b1, a1)
    ratio = np.where(ok, np.exp(b - a1), 0.0)
    ph = np.where(ok, b, a1)
    first = np.where(ok, a1 + np.log1p(-np.minimum(ratio, 1.0 - 9.5367431640625e-07)), a1)
    return first, ph


class DgBosSparseGlobal(SparseGlobal):
    """Subclass of Stage 1A's ``SparseGlobal`` supporting ``bos_mode in ('on', 'off', 'pbos_gate')``.

    * ``on``: exact Stage 1A unconditional zero-copy BOS-0 folding (bit-identical to ``SparseGlobal``).
    * ``off``: passes ``bos = -inf`` to ``g5_dg_select`` (so ``dg_norm`` leaves tile 0 untouched and sets phantom
      weight = 0) and calls ``_dg_out_bos_fold(..., FOLD=False)`` — zero extra launches, captures cleanly in ``FULL``
      CUDA graphs!
    * ``pbos_gate``: eager / PIECEWISE diagnostic mode that computes exact ``p_bos`` per unit at each refresh from
      the FP8 scan log-masses ``lm``, enables BOS-0 separation ONLY for units with ``max_row(p_bos) > threshold``
      (setting ``bos[u] = -inf`` and ``bosk[u] = 1`` for gated-off units), and logs observed ``p_bos`` quantiles.
    """

    def __init__(self, *, ranks=256, cap8=131072, bos_mode="on", pbos_threshold=0.10):
        super().__init__(ranks=ranks, cap8=cap8)
        assert bos_mode in ("on", "off", "pbos_gate")
        self.bos_mode = bos_mode
        self.pbos_threshold = float(pbos_threshold)
        self._neg_inf_bos = None
        self.pbos_records = []

    def attention(self, kind, l, query, cache, table, output):
        if self.bos_mode == "on":
            return super().attention(kind, l, query, cache, table, output)
        import torch
        q = query[:CANVAS]
        self.cache[l] = cache
        if self.table is None or self.table.data_ptr() != table.data_ptr():
            self.table = table
        st = self.fa4.layer(GLOBAL[l], 32)
        if kind == "refresh":
            self.select(l, q, cache, table)
        else:
            self.call("g5_dg_qpack", q, q.stride(0), q.stride(1), table, self.st, self.count[l], st.q_packed,
                      st.pages, st.lengths, st.bosk, st.pages.shape[1])
            if self.bos_mode == "pbos_gate" and hasattr(self, "_unit_gate") and l in self._unit_gate:
                st.bosk.copy_(torch.where(self._unit_gate[l], st.bosk, torch.ones_like(st.bosk)))
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd
        b = self.fa4.bind(cache)
        assert b["single"] and b["subps"] == 32
        (k, v), = b["kv"]
        with self.fa4.pool:
            _flash_attn_fwd(st.q_packed, k, v, cu_seqlens_q=st.cuq, seqused_k=st.lengths, max_seqlen_q=128,
                            max_seqlen_k=131072, page_table=st.pages, softmax_scale=1., causal=True,
                            dynamic_causal=st.flags, return_lse=True, pack_gqa=False, num_splits=2,
                            out=st.out_packed, lse=st.lse.view(1, -1))
        from experiments.gate3_dg_consumer import _dg_out_bos_fold
        o = output if output.dim() == 3 else output.view(output.shape[0], HEADS, DIM)
        fold = (self.bos_mode != "off")
        _dg_out_bos_fold[(HEADS, CANVAS)](
            q, cache, b["value"], table, st.bosk, st.out_packed, st.lse, o, CANVAS, CANVAS, q.stride(1), q.stride(0),
            b["kp"], b["kh"], o.stride(0), o.stride(1), 1., HEADS // KV, DIM, fold, num_warps=4,
        )
        return output

    def select(self, l, q, cache, table, steps=3):
        if self.bos_mode == "on":
            return super().select(l, q, cache, table, steps=steps)
        import torch
        from experiments.gate5_stage1a_backbone import SMS
        from experiments.gate5_stage1a_dg import SCALE2, TCAP
        st = self.fa4.layer(GLOBAL[l], 32)
        if self.bos_mode == "off":
            if self._neg_inf_bos is None:
                self._neg_inf_bos = torch.full((HEADS, CANVAS), float("-inf"), dtype=torch.float32, device=q.device)
            bos = self._neg_inf_bos
            self.call("g5_dg_select", steps, q, q.stride(0), q.stride(1), cache, cache.stride(0), cache.stride(1),
                      cache.stride(2), table, self.k8[l], self.cap8, self.chan[l], bos, self.st, self.lm, self.work,
                      self.row, self.pmax, self.score, self.tile, self.keep[l], st.q_packed, st.pages, self.count[l],
                      st.lengths, st.bosk, SMS, TCAP, self.ranks, st.pages.shape[1], SCALE2)
            return
        # pbos_gate: step 1 = scan into lm; compute observed p_bos = exp(bos - lse_total); gate bos per unit; step 2 = norm+tail+pack
        k0 = cache.index_select(0, table[:1].long())[0, :, 0, :DIM].float()
        bos_exact = torch.einsum("hrd,hd->hr", q.transpose(0, 1).float(), k0.repeat_interleave(HEADS // KV, 0)).contiguous()
        self.call("g5_dg_select", 1, q, q.stride(0), q.stride(1), cache, cache.stride(0), cache.stride(1),
                  cache.stride(2), table, self.k8[l], self.cap8, self.chan[l], bos_exact, self.st, self.lm, self.work,
                  self.row, self.pmax, self.score, self.tile, self.keep[l], st.q_packed, st.pages, self.count[l],
                  st.lengths, st.bosk, SMS, TCAP, self.ranks, st.pages.shape[1], SCALE2)
        length = int(self.st[0, 2].item())
        tiles = tiles_of(length)
        # lm is [UNITS=32, TCAP, 128]; bos_exact is [HEADS=16, CANVAS=256] -> view as [32, 128]
        bos_u = bos_exact.view(UNITS, 128)
        total = torch.logsumexp(self.lm[:, :tiles, :], dim=1)             # [32, 128]
        p_bos = torch.exp((bos_u - total).clamp(max=0.0)).nan_to_num_(0.0)
        p_bos_max = p_bos.amax(dim=-1)                                     # [32]
        gate = p_bos_max > self.pbos_threshold                             # [32] bool
        if not hasattr(self, "_unit_gate"):
            self._unit_gate = {}
        self._unit_gate[l] = gate
        self.pbos_records.append(dict(
            layer=GLOBAL[l], frac_gated_on=float(gate.float().mean().item()),
            p_bos_mean=float(p_bos.mean().item()), p_bos_max_mean=float(p_bos_max.mean().item()),
            p_bos_max_p90=float(torch.quantile(p_bos_max, 0.90).item()),
        ))
        bos_gated = torch.where(gate[:, None], bos_u, torch.full_like(bos_u, float("-inf"))).view(HEADS, CANVAS).contiguous()
        # Re-run step 3 with already-copied FP8 keys (set pad[1] = 64 * m0 so store is skipped) or steps=2?
        # Wait: dg_select_kernel with steps=2 still runs dg_store + dg_scan; safest bit-exact call is steps=3 with bos_gated!
        self.call("g5_dg_select", 3, q, q.stride(0), q.stride(1), cache, cache.stride(0), cache.stride(1),
                  cache.stride(2), table, self.k8[l], self.cap8, self.chan[l], bos_gated, self.st, self.lm, self.work,
                  self.row, self.pmax, self.score, self.tile, self.keep[l], st.q_packed, st.pages, self.count[l],
                  st.lengths, st.bosk, SMS, TCAP, self.ranks, st.pages.shape[1], SCALE2)
        # For units gated OFF, set bosk = 1 so _dg_out_bos_fold does NOT fold token 0!
        st.bosk.copy_(torch.where(gate, st.bosk, torch.ones_like(st.bosk)))


# ------------------------------------------------------------------------------------------------ 3. Batch-sync refresh
class BatchSyncStable(StableTracked):
    """Batch-synchronized refresh variant of ``Stable('a4b:c2:r4')`` (Check 4).

    * ``sync_mode = 'align_ongoing'``: aligns all ongoing held refreshes onto a shared batch phase
      (``pass_idx % period == 0`` with ``age >= min_age``) while still refreshing newly entered blocks immediately
      (``block == 1, call == 1`` or ``block >= 2, call == 2``).
    * ``sync_mode = 'defer_to_phase'``: aligns ongoing refreshes onto ``pass_idx % period == 0`` AND keeps newly
      entered ``block >= 2`` blocks in ``DENSE`` mode for 1–3 steps until the next shared ``pass_idx % period == 0``
      refresh pass, so ``select=True`` never fires off-phase for multi-block decodes!
    """

    def __init__(self, spec="a4b:c2:r4", skip=0.95, k_min=0, *, sync_mode="align_ongoing", period=4, min_age=2):
        super().__init__(spec=spec, skip=skip, k_min=k_min, bos_mode="on")
        assert sync_mode in ("align_ongoing", "defer_to_phase")
        assert period >= 1 and min_age >= 1
        self.sync_mode = sync_mode
        self.period = int(period)
        self.min_age = int(min_age)
        self.name = f"{self.name}:sync_{sync_mode}_p{period}_a{min_age}"
        self.reset_sync()

    def reset_sync(self):
        self.pass_idx = 0
        self._last_ref = {}  # slot i -> (req_id, block_num, pass_idx_of_last_refresh)
        self.reset_stats()

    def bind(self, engine):
        super().bind(engine)
        self.reset_sync()

    def begin_block(self, i, r):
        # Always clear any prior request/block refresh record when a new block begins in slot i
        self._last_ref.pop(i, None)

    def _on_phase(self) -> bool:
        return (self.pass_idx % self.period) == 0

    def row(self, i, r):
        if optional_tiles(r.start) < 1:
            self._record_row(r, DENSE, 0)
            return DENSE, 0, ()
        # Step 1 of block >= 2 is always the fused dense transition [Commit(c-1) || Step 0(c)]
        if r.block >= 2 and self.action(self.spec, r.block, r.call) == "dense":
            self._record_row(r, DENSE, 0)
            return DENSE, 0, ()
        b = self.budget(r)
        bf = self._bos_flag()
        req_id = id(r.req) if hasattr(r, "req") else None
        prev = self._last_ref.get(i)
        has_map = prev is not None and prev[0] == req_id and prev[1] == r.block
        if not has_map:
            # First sparse-eligible step of this block
            if self.sync_mode == "defer_to_phase" and r.block >= 2 and not self._on_phase():
                # Stay DENSE until the shared refresh pass (zero g5_select off-phase!)
                self._record_row(r, DENSE, 0)
                return DENSE, 0, ()
            if self.e is not None:
                self.e.key_copy(i, r)
            self._last_ref[i] = (req_id, r.block, self.pass_idx)
            flags = SELECT | bf
            self._record_row(r, flags, b)
            return flags, b, ()
        # Ongoing step on a block that already has a valid tile map
        age = self.pass_idx - prev[2]
        if self._on_phase() and age >= self.min_age:
            if self.e is not None:
                self.e.key_copy(i, r)
            self._last_ref[i] = (req_id, r.block, self.pass_idx)
            flags = SELECT | bf
            self._record_row(r, flags, b)
            return flags, b, ()
        self._record_row(r, bf, b)
        return bf, b, ()

    def variant(self, rows, mixed):
        v = super().variant(rows, mixed)
        if any(x is not None for x in rows):
            self.pass_idx += 1
        return v
