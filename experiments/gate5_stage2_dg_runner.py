"""Gate 5 Stage 2 — Lease 2 DiffusionGemma-26B-A4B GPU runner (matched vLLM layers across BOTH processes).

* Process 1 (``--mode FULL``, ``layers="vllm"``, ONE engine build):
  1. ``dg_math500`` (500): ``native_dense`` (guardrail: empty < 5%), ``a2:carry:r4@50`` (``k_min=0``).
  2. ``dg_longbench_v1`` (3,750, ``chat_no_prefill``): ``native_dense`` (guardrail: empty < 5% at item 100 & overall),
     ``allkept_fa4`` (guardrail: within +-1.0 pp of dense & empty < 5%), ``a2:carry:r4@95``, ``a2:carry:r4@90``,
     ``a2:carry:r4@85`` (all Track 1 arms use frozen universal ``k_min=1536``, unconditional BOS-0, independent ``r=4``).

* Process 2 (``--mode PIECEWISE``, ``layers="vllm"``, ONE engine build):
  1. 10-item bit-exact parity check on ``dg_math500`` and ``dg_longbench_v1`` confirming
     ``PIECEWISE (vllm) dense == FULL (vllm) dense``, writing ``runs/full_vs_piecewise_parity.json``.
  2. ``dg_math500`` (500) — all 6 published short-context SOTA baselines.
  3. ``dg_longbench_v1`` (3,750, ``chat_no_prefill``) — all 6 published long-context SOTA baselines.

Both builds bind ``FIX_51994=1``, ``FA4_LOCAL_FIX=1``, deterministic ``fix_softmax_blocks``, and identical ``LLM(...)``
arguments (NEVER swapping to ``native`` layers). Atomic resumable per-arm sanitized JSONL written after every arm;
raw completions stay strictly inside ``private/`` (``chmod 700``). Respects ``12.5 h`` soft cutoff (finishes current
arm, writes ``resume_state.json``) and ``13.5 h`` hard cap (``13.30 h`` safety cutoff).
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

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage2_dg_common as c  # noqa: E402
from experiments import gate5_stage2_dg_cohorts as co  # noqa: E402
from experiments import gate5_stage2_dg_score as sc  # noqa: E402


# ------------------------------------------------------------------------------------------------ vLLM build helper
def _patch_native_build(gpu_memory_utilization: float):
    """In-memory override of ``gpu_memory_utilization`` matching Process 1 and Process 2 identically without editing
    frozen ``experiments/diffusiongemma_longbench_20261117/native.py``."""
    from experiments.diffusiongemma_longbench_20261117 import native as dg_native
    from vllm import LLM as _OrigLLM

    def _patched_build(m_mode="PIECEWISE"):
        return _OrigLLM(
            model=dg_native.MODEL,
            tokenizer=dg_native.MODEL,
            dtype="bfloat16",
            max_model_len=c.CONTEXT,
            max_num_seqs=1,
            max_num_batched_tokens=2048,
            gpu_memory_utilization=float(gpu_memory_utilization),
            kv_cache_memory_bytes=6 * 1024 ** 3,
            enable_prefix_caching=False,
            enforce_eager=False,
            compilation_config={
                "mode": 3,
                "cudagraph_mode": m_mode,
                "cudagraph_capture_sizes": [c.CANVAS],
                "backend": "eager",
                "custom_ops": ["all"],
            },
            attention_config={"backend": "FLASH_ATTN", "flash_attn_version": 4},
            diffusion_config={"canvas_length": c.CANVAS, "max_denoising_steps": 48},
            seed=c.SEED,
        )

    dg_native.build = _patched_build


def setup_full_engine(ranks: int = c.DG_RANKS, gpu_memory_utilization: float = c.DG_GPU_MEM_UTIL):
    """Build ONE ``FULL (vllm)`` engine with ``Lease2SparseGlobal`` (``layers='vllm'``, ``backbone=None``)."""
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    import torch
    binding = bind_runtime(c.PRIVATE_CACHE / "fa4_local_fix")
    assert binding["FIX_51994"] == "1" and binding["FA4_LOCAL_FIX"] == "1"
    torch.set_grad_enabled(False)
    _patch_native_build(gpu_memory_utilization)

    from experiments import gate5_stage1a_dg as dg
    from experiments.diffusiongemma_graphwalks_20261121 import runner
    from experiments.diffusiongemma_longbench_20261117 import runtime

    class Lease2SparseGlobal(dg.SparseGlobal):
        """Identical to ``dg.SparseGlobal`` except ``after_forward`` omits cloning the unused GPU ``keep`` tensor
        so 64-canvas MATH-500 requests accumulate zero extra CUDA memory."""

        def after_forward(self):
            if self.audit and self.planned:
                self.log[-1]["optional"] = torch.stack([cnt[:, 0].sum() for cnt in self.count])

    base_rt = runtime.Runtime

    class Lease2FullRuntime(base_rt):
        sota_route = policy = budget_rule = epsilon = None

        def reset(self, prompt_length):
            self.denoise_begin = None
            self.denoise_steps = []
            self.dense_fallback_tiles = 0
            super().reset(prompt_length)

        def before(self, phase, length, query_start, nquery):
            if phase == "denoise":
                if self.denoise_begin is None:
                    self.denoise_begin = time.perf_counter()
                self.denoise_steps.append((int(length), int(query_start), int(nquery)))
            super().before(phase, length, query_start, nquery)

        def attention(self, impl, layer, query, key, value, cache, md, output, *args, **kwargs):
            return None

    runtime.Runtime = Lease2FullRuntime
    sparse = Lease2SparseGlobal(ranks=ranks).install()
    worker = runner.Worker(c.LEASE, "dense_full_fix51994", 0.0, 128)
    sparse.bind(worker.rt, eager=False)
    # Track any denoise step NOT intercepted by sparse.plan (e.g. dense arm or start < 64)
    prev_before = worker.rt.before

    def tracked_before(phase, length, start, n):
        prev_before(phase, length, start, n)
        if phase == "denoise" and sparse.planned is None:
            worker.rt.dense_fallback_tiles += len(c.GLOBAL_LAYERS) * 16 * math.ceil(n / 128) * math.ceil(length / 64)

    worker.rt.before = tracked_before
    assert sparse.backbone is None, "Process 1 MUST stay on layers='vllm' (backbone=None)!"
    meta = {k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX", "flash_fwd_sm90_inside_local_fix")}
    meta.update(mode="FULL", layers="vllm", ranks=int(ranks), gpu_memory_utilization=float(gpu_memory_utilization))
    return worker, sparse, meta


def setup_piecewise_engine(gpu_memory_utilization: float = c.DG_GPU_MEM_UTIL):
    """Build ONE ``PIECEWISE (vllm)`` engine with ``fix_softmax_blocks`` and ``CountedSotaRoute`` GLOBAL hooks."""
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    import torch
    binding = bind_runtime(c.PRIVATE_CACHE / "fa4_local_fix")
    assert binding["FIX_51994"] == "1" and binding["FA4_LOCAL_FIX"] == "1"
    torch.set_grad_enabled(False)
    _patch_native_build(gpu_memory_utilization)

    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from experiments import gate5_stage1a_dg as dg
    from experiments.diffusiongemma_graphwalks_20261121 import runner
    from experiments.diffusiongemma_longbench_20261117 import kernels, runtime

    softmax_done = dg.fix_softmax_blocks(CachingAutotuner)
    base_rt = runtime.Runtime

    class Lease2PiecewiseRuntime(base_rt):
        sota_route = None

        def reset(self, prompt_length):
            self.denoise_begin = None
            self.denoise_steps = []
            self.sota_pending = True
            self.sota_canvas = None
            super().reset(prompt_length)

        def before(self, phase, length, query_start, nquery):
            if phase == "denoise":
                if self.denoise_begin is None:
                    self.denoise_begin = time.perf_counter()
                self.denoise_steps.append((int(length), int(query_start), int(nquery)))
            super().before(phase, length, query_start, nquery)

        def attention(self, impl, layer, query, key, value, cache, md, output, *args, **kwargs):
            if self.phase != "denoise" or self.sota_route is None:
                return None
            index = int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1))
            if index not in c.GLOBAL_LAYERS:
                return None
            n, length = md.num_actual_tokens, self.length
            q = query[:n].transpose(0, 1)
            assert q.shape[0] == 16 and q.shape[-1] == 512 and impl.scale == 1.0
            assert impl.logits_soft_cap in (None, 0.0)
            buf = self.workspace(query, rank=0, with_value=True, allocate_kv=True)["kv"]
            k, v = kernels.gather(cache, md.block_table[0], length, 512, buffers=buf)
            route = self.sota_route
            if self.sota_pending:
                route.new_request(prompt_len=self.prompt_length)
                self.sota_pending = False
            canvas = (self.current_start, self.current_end)
            if canvas != self.sota_canvas:
                self.sota_canvas = canvas
                route.new_canvas(*canvas)
            route.begin_call(self.call)
            out = route(index, q, k.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous())
            output[:n].copy_(out.transpose(0, 1))
            return output

    runtime.Runtime = Lease2PiecewiseRuntime
    worker = runner.Worker(c.LEASE, "dense_piecewise", 0.0, 128)
    meta = {k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX", "flash_fwd_sm90_inside_local_fix")}
    meta.update(mode="PIECEWISE", layers="vllm", gpu_memory_utilization=float(gpu_memory_utilization))
    return worker, softmax_done, meta


# ------------------------------------------------------------------------------------------------ single request helpers
def run_full_request(worker, sparse, row: dict, spec: dict):
    """Execute one request in Process 1 (``FULL vllm``) and return ``(public_record, token_ids, raw_text)``."""
    from experiments import gate5_stage1a_dg as dg
    from experiments.gate5_stage1a_backbone import tiles_of

    kind = spec["kind"]
    dg_arm = None if kind == "dense" else ("allkept_fa4" if kind == "allkept" else spec["schedule"])
    skip = spec["skip"] if kind == "stable_dllm" else None
    k_min = int(spec["k_min"]) if kind == "stable_dllm" else 0
    audit = (kind != "dense")

    rec, ids = dg.request(
        worker, sparse, list(row["ids"]),
        arm=dg_arm, seed=int(row["seed"]), max_tokens=int(row["max_tokens"]),
        skip=skip, k_min=k_min, audit=audit,
    )
    rt = worker.rt
    # Exact tile & EffKV accounting across all denoise steps
    dense_tiles = int(getattr(rt, "dense_fallback_tiles", 0))
    if kind == "dense":
        elig_tiles = float(dense_tiles)
        kept_tiles = float(dense_tiles)
        ref_opt_tiles = 0.0
    else:
        elig_s = kept_s = ref_opt_s = 0
        for e in sparse.log:
            t = tiles_of(e["length"])
            elig_s += len(c.GLOBAL_LAYERS) * c.UNITS * t
            kept_s += int(e["optional"].sum().item()) + len(c.GLOBAL_LAYERS) * c.UNITS * (t - e["base"])
            if e["kind"] == "refresh":
                ref_opt_s += len(c.GLOBAL_LAYERS) * c.UNITS * e["m0"]
        elig_tiles = float(elig_s + dense_tiles)
        kept_tiles = float(kept_s + dense_tiles)
        ref_opt_tiles = float(ref_opt_s) if kind == "stable_dllm" else 0.0

    realized_skip = (1.0 - kept_tiles / elig_tiles) if elig_tiles > 0 else 0.0
    eff_call = c.effkv_from_counts(kind, eligible_tiles=elig_tiles, kept_tiles=kept_tiles,
                                   refresh_opt_tiles=ref_opt_tiles)
    n_over_c = float(rec["N"]) / max(1, int(rec["C"]))

    tok = worker.model.get_tokenizer()
    raw = tok.decode(ids, skip_special_tokens=False)
    thinking = (row["panel"] == "dg_math500")
    ft = sc.final_text_dg(raw, thinking=thinking)

    pub = dict(
        idx=int(row["idx"]),
        item_key=row["item_key"],
        panel=row["panel"],
        arm=spec["arm"],
        mode="FULL",
        task=row["task"],
        level=row.get("level"),
        category=row.get("category"),
        prompt_len=int(row["prompt_len"]),
        score=None,
        N=int(rec["N"]),
        C=int(rec["C"]),
        N_over_C=round(n_over_c, 4),
        T=int(rec["T"]),
        eligible_tiles=round(elig_tiles, 1),
        kept_tiles=round(kept_tiles, 1),
        refresh_opt_tiles=round(ref_opt_tiles, 1),
        realized_skip=round(realized_skip, 5),
        eff_kv_per_call=round(eff_call, 5),
        eff_kv_per_canvas=round(n_over_c * eff_call, 4),
        empty=not bool(ft.strip()),
        hit_cap=(rec["finish_reason"] == "length"),
        finish_reason=rec["finish_reason"],
        wall_s=round(float(rec["W_seconds"]), 4),
        S_seconds=round(float(rec["S_seconds"]), 4),
        S_over_N_ms=round(float(rec["S_over_N_ms"]), 3),
        output_sha256=rec["output_sha256"],
        captures_inside=int(rec["captures_inside"]),
        compiles_inside=int(rec["compiles_inside"]),
        allocation_retries=int(rec["allocation_retries"]),
        nonfinite_layer_calls=0,
        utc=c.utc(),
        lease_hours=round(c.lease_hours(), 4),
        hostname=c.HOSTNAME,
        gpu_uuid=c.GPU_UUID,
    )
    return pub, ids, raw, ft


def run_piecewise_request(worker, route, row: dict, arm_name: str, kind: str):
    """Execute one request in Process 2 (``PIECEWISE vllm``) for either ``native_dense`` (``route=None``)
    or a SOTA baseline (``route=CountedSotaRoute``)."""
    import torch
    from torch._dynamo.utils import counters
    from vllm import SamplingParams
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes
    from experiments.diffusiongemma_graphwalks_20261121.runner import DisabledStore
    from experiments import gate2s1_common as g2s1

    seed = int(row["seed"])
    tokens = list(row["ids"])
    max_tokens = int(row["max_tokens"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    rt = worker.rt
    rt.sota_route = route
    rt.audit = False  # fast runtime; CountedSotaRoute holds its own exact SOTA audit stats
    rt.reset(len(tokens))
    rt.timing_spans = []
    worker.native.STATE.update(active=True, calls=DisabledStore())

    stat = lambda: (
        worker.capture_count, worker.jit_count,
        sum(counters["stats"].values()),
        torch.cuda.memory_stats()["num_alloc_retries"],
    )
    before = stat()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        out = worker.model.generate(
            [{"prompt_token_ids": tokens}],
            SamplingParams(max_tokens=max_tokens, temperature=1.0, skip_special_tokens=False),
            use_tqdm=False,
        )[0].outputs[0]
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    finally:
        worker.native.STATE["active"] = False
        rt.sota_route = None

    after = stat()
    ids = list(out.token_ids)
    counts = rt.finish()["counts"]
    N = int(counts["N"])
    C = int(counts["C"])
    n_over_c = N / max(1, C)
    W = t1 - t0
    S = (t1 - rt.denoise_begin) if rt.denoise_begin is not None else W

    tok = worker.model.get_tokenizer()
    raw = tok.decode(ids, skip_special_tokens=False)
    thinking = (row["panel"] == "dg_math500")
    ft = sc.final_text_dg(raw, thinking=thinking)

    if route is None:
        elig_tiles = float(sum(len(c.GLOBAL_LAYERS) * 16 * math.ceil(nq / 128) * math.ceil(L / 64)
                               for L, _st, nq in rt.denoise_steps))
        kept_tiles = elig_tiles
        realized_skip = 0.0
        eff_call = 1.0
        extra = dict(nonfinite_layer_calls=0)
    else:
        acc = g2s1.sota_accounting(route)
        s_raw = route.summary()
        elig_tiles = float(acc.get("eligible_tiles", 0.0))
        kept_tiles = float(acc.get("kept_tiles", 0.0))
        elig_rows = float(acc.get("eligible_rows", 0.0))
        read_k_rows = float(acc.get("read_k_rows", 0.0))
        read_v_rows = float(acc.get("read_v_rows", 0.0))
        pv_tiles = float(s_raw.get("pv_tiles", kept_tiles))
        realized_skip = (1.0 - kept_tiles / elig_tiles) if elig_tiles > 0 else 0.0
        eff_call = c.effkv_from_counts("sota", eligible_rows=elig_rows,
                                       read_k_rows=read_k_rows, read_v_rows=read_v_rows)
        extra = dict(
            eligible_rows=round(elig_rows, 1),
            read_k_rows=round(read_k_rows, 1),
            read_v_rows=round(read_v_rows, 1),
            pv_tiles=round(pv_tiles, 1),
            native_v_row_skip=round(1.0 - read_v_rows / max(1.0, elig_rows), 5),
            native_k_row_skip=round(1.0 - read_k_rows / max(1.0, elig_rows), 5),
            dense_layer_calls=int(acc.get("dense_layer_calls", 0)),
            denoise_layer_calls=int(acc.get("denoise_layer_calls", 0)),
            nonfinite_layer_calls=int(s_raw.get("nonfinite_layer_calls", 0)),
            sota_emulation_allocation_retries=int(after[3] - before[3]),
        )

    pub = dict(
        idx=int(row["idx"]),
        item_key=row["item_key"],
        panel=row["panel"],
        arm=arm_name,
        mode="PIECEWISE",
        task=row["task"],
        level=row.get("level"),
        category=row.get("category"),
        prompt_len=int(row["prompt_len"]),
        score=None,
        N=N,
        C=C,
        N_over_C=round(n_over_c, 4),
        T=len(ids),
        eligible_tiles=round(elig_tiles, 1),
        kept_tiles=round(kept_tiles, 1),
        realized_skip=round(realized_skip, 5),
        eff_kv_per_call=round(eff_call, 5),
        eff_kv_per_canvas=round(n_over_c * eff_call, 4),
        empty=not bool(ft.strip()),
        hit_cap=(out.finish_reason == "length"),
        finish_reason=out.finish_reason,
        wall_s=round(W, 4),
        S_seconds=round(S, 4),
        S_over_N_ms=round(1000.0 * S / max(1, N), 3),
        output_sha256=digest(json_bytes(ids)),
        captures_inside=int(after[0] - before[0]),
        compiles_inside=int(after[1] - before[1]),
        allocation_retries=0 if route is not None else int(after[3] - before[3]),
        utc=c.utc(),
        lease_hours=round(c.lease_hours(), 4),
        hostname=c.HOSTNAME,
        gpu_uuid=c.GPU_UUID,
        **extra,
    )
    return pub, ids, raw, ft


# ------------------------------------------------------------------------------------------------ arm execution loop
def _log_fn(tag: str):
    log_dir = c.private_dir(c.PRIVATE / "logs")
    log_path = log_dir / f"{tag}.log"

    def log(msg: str):
        line = f"[{c.utc()} {c.lease_hours():.3f}h] {msg}"
        print(line, flush=True)
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a") as f:
            f.write(line + "\n")

    return log


def arm_is_complete(panel: str, arm: str, expected_n: int) -> bool:
    ad = c.arm_dir(arm)
    sum_path = c.RUNS / panel / ad / "arm_summary.json"
    rec_path = c.RUNS / panel / ad / "records.jsonl"
    if not (sum_path.exists() and rec_path.exists()):
        return False
    s = c.read(sum_path)
    return int(s.get("n", 0)) == expected_n


def run_one_arm(mode: str, worker, sparse_or_routes, panel: str, arm: str, rows: list[dict], gold: dict, log,
                *, dense_ref_summary: dict | None = None):
    """Run one complete arm with atomic resumability, inline LongBench scoring, spawn-pool MATH scoring, and
    mandatory guardrails."""
    import torch
    c.sealed_guard(panel, arm)
    ad = c.arm_dir(arm)
    pub_dir = c.RUNS / panel / ad
    pub_dir.mkdir(parents=True, exist_ok=True)
    pub_path = pub_dir / "records.jsonl"
    sum_path = pub_dir / "arm_summary.json"
    priv_path = c.PRIVATE / "outputs" / panel / f"{ad}.jsonl"
    c.private_dir(priv_path.parent)

    spec = c.arm_spec(panel, arm)
    expected_n = len(rows)

    # Resume check: recover any items already written to BOTH pub and priv
    done_pub = {r["item_key"]: r for r in c.load_jsonl(pub_path)} if pub_path.exists() else {}
    done_priv = {r["item_key"] for r in c.load_jsonl(priv_path)} if priv_path.exists() else set()
    done_keys = set(done_pub) & done_priv
    if len(done_keys) == expected_n and sum_path.exists():
        s = c.read(sum_path)
        if int(s.get("n", 0)) == expected_n:
            log(f"[skip-complete] {panel} {arm}: n={expected_n} headline={s.get('headline_score')}")
            return s

    log(f"[start-arm] mode={mode} panel={panel} arm={arm} n={expected_n} resume_done={len(done_keys)}")
    t_arm = time.time()
    route = None
    if mode == "PIECEWISE" and spec["kind"] == "sota":
        if arm not in sparse_or_routes:
            sparse_or_routes[arm] = c.make_sota_route(panel, arm, audit=True)
        route = sparse_or_routes[arm]

    empty_seen = sum(bool(done_pub[k].get("empty")) for k in done_keys)
    initial_done = len(done_keys)
    processed = initial_done
    checked_100 = (processed >= 100)

    for row in rows:
        ik = row["item_key"]
        if ik in done_keys:
            continue
        c.hard_cap_checkpoint()
        if mode == "FULL":
            pub, ids, raw, ft = run_full_request(worker, sparse_or_routes, row, spec)
        else:
            pub, ids, raw, ft = run_piecewise_request(worker, route, row, arm, spec["kind"])

        # Inline scoring for LongBench-v1 (fast pure Python, no SIGALRM); MATH-500 scored at arm end via spawn pool
        if panel == "dg_longbench_v1":
            pub["score"] = round(float(sc.lb_score_one(row["task"], ft, gold[row["id"]])), 4)

        # Verify SOTA nonfinite == 0 and dense_layer 5 for *_d5
        if spec["kind"] == "sota":
            if pub.get("nonfinite_layer_calls", 0) > 0:
                raise RuntimeError(f"Nonfinite layer calls detected on {panel} {arm} idx={row['idx']}")
            if spec.get("dense_layers") and pub.get("dense_layer_calls", 0) < pub["N"]:
                raise RuntimeError(f"dense_layers={spec['dense_layers']} verification failed on {panel} {arm} idx={row['idx']}")

        c.append_private_jsonl(priv_path, dict(item_key=ik, idx=int(row["idx"]), id=row["id"],
                                               token_ids=[int(x) for x in ids], raw=raw))
        c.append_public(pub_path, c.scrub_paths(pub))
        done_keys.add(ik)
        processed += 1
        if pub["empty"]:
            empty_seen += 1

        # Periodic VRAM/GC hygiene without slowing down short items
        if mode == "PIECEWISE":
            if row["prompt_len"] >= 16384 or pub["T"] >= 2048 or (processed % 32 == 0):
                torch.cuda.empty_cache()
            if processed % 64 == 0:
                gc.collect()
        elif processed % 128 == 0:
            gc.collect()

        # Progress log
        if processed in (1, 10, 50, 100) or (processed % 100 == 0) or (processed == expected_n):
            elapsed = time.time() - t_arm
            rate = (processed - initial_done) / max(1e-6, elapsed)
            rem_s = (expected_n - processed) / max(1e-6, rate) if rate > 0 else 0.0
            log(f"  {panel} {arm}: {processed}/{expected_n} empty={empty_seen}/{processed} "
                f"({100*empty_seen/processed:.2f}%) last_T={pub['T']} last_N={pub['N']} "
                f"skip={100*pub['realized_skip']:.1f}% effkv={pub['eff_kv_per_call']:.3f} "
                f"W={pub['wall_s']:.2f}s eta={rem_s/60:.1f}m")

        # Immediate guardrail on LongBench-v1 native_dense at item 100
        if panel == "dg_longbench_v1" and arm == "native_dense" and not checked_100 and processed >= 100:
            checked_100 = True
            er100 = empty_seen / processed
            log(f"[guardrail-100] dg_longbench_v1 native_dense empty_rate={100*er100:.2f}% ({empty_seen}/{processed})")
            if er100 >= 0.05:
                raise RuntimeError(f"GUARDRAIL FAILED: dg_longbench_v1 native_dense empty rate {100*er100:.2f}% >= 5% at item 100!")

    # Clean up between arms
    gc.collect()
    torch.cuda.empty_cache()

    # Final atomic deduplication & scoring
    if panel == "dg_math500":
        log(f"[score-math] scoring {panel} {arm} via CPU spawn pool (math_verify)...")
        summary = sc.score_math_arm_subprocess(panel, arm, workers=8)
    else:
        # Deduplicate & write atomic final records.jsonl + arm_summary.json
        recs = list({r["item_key"]: r for r in c.load_jsonl(pub_path)}.values())
        recs.sort(key=lambda r: int(r["idx"]))
        assert len(recs) == expected_n, (len(recs), expected_n)
        c.atomic_write_jsonl(pub_path, recs, private=False)
        summary = sc.summarize_arm_records(panel, arm, recs)
        c.write_public(sum_path, c.scrub_paths(summary), exist_ok=True)

    log(f"[done-arm] {panel} {arm}: headline={summary['headline_score']:.2f} "
        f"item_mean={summary['score_item_mean']:.2f} skip={100*summary['realized_skip']:.2f}% "
        f"effkv={summary['eff_kv_per_call']:.4f} N/C={summary['N_over_C']:.2f} T={summary['T_mean']:.1f} "
        f"empty={summary['empty_count']}/{summary['n']} ({100*summary['empty_rate']:.2f}%) "
        f"hit_cap={summary['hit_cap_count']} capt={summary['captures_inside']} wall={summary['wall_s_total']/60:.1f}m")

    # Mandatory guardrails
    if panel == "dg_math500" and arm == "native_dense":
        if summary["empty_rate"] >= 0.05:
            raise RuntimeError(f"GUARDRAIL FAILED: dg_math500 native_dense empty_rate={100*summary['empty_rate']:.2f}% >= 5%!")
        log(f"[guardrail-pass] dg_math500 native_dense acc={summary['headline_score']:.2f}% empty={100*summary['empty_rate']:.2f}%")
    if panel == "dg_longbench_v1" and arm == "native_dense":
        if summary["empty_rate"] >= 0.05:
            raise RuntimeError(f"GUARDRAIL FAILED: dg_longbench_v1 native_dense empty_rate={100*summary['empty_rate']:.2f}% >= 5%!")
        log(f"[guardrail-pass] dg_longbench_v1 native_dense macro16={summary['headline_score']:.2f} empty={100*summary['empty_rate']:.2f}%")
    if panel == "dg_longbench_v1" and arm == "allkept_fa4" and dense_ref_summary is not None:
        diff_pp = abs(summary["headline_score"] - dense_ref_summary["headline_score"])
        log(f"[guardrail-check] dg_longbench_v1 allkept_fa4 vs native_dense delta={summary['headline_score'] - dense_ref_summary['headline_score']:+.4f} pp "
            f"empty={100*summary['empty_rate']:.2f}%")
        if summary["empty_rate"] >= 0.05:
            raise RuntimeError(f"GUARDRAIL FAILED: dg_longbench_v1 allkept_fa4 empty_rate={100*summary['empty_rate']:.2f}% >= 5%!")
        if diff_pp > 1.0:
            raise RuntimeError(f"GUARDRAIL FAILED: allkept_fa4 differs from native_dense by {diff_pp:.4f} pp (> 1.0 pp)!")

    return summary


# ------------------------------------------------------------------------------------------------ parity check (Process 2)
def run_parity_check(worker, math_rows, math_gold, lb_rows, lb_gold, log) -> dict:
    """Run 10-item bit-exact parity check on ``dg_math500`` and ``dg_longbench_v1`` comparing Process 2
    ``PIECEWISE (vllm) dense`` against Process 1 ``FULL (vllm) dense``."""
    out_path = c.RUNS / "full_vs_piecewise_parity.json"
    if out_path.exists():
        prev = c.read(out_path)
        if prev.get("passed"):
            log("[parity] reusing verified full_vs_piecewise_parity.json (passed=True)")
            return prev

    parity = dict(
        gate=c.GATE, decisions=list(c.DECISIONS), utc=c.utc(),
        hostname=c.HOSTNAME, gpu_uuid=c.GPU_UUID,
        process1="FULL (vllm)", process2="PIECEWISE (vllm)",
        panels={}, passed=True,
    )
    for panel, rows, gold in (("dg_math500", math_rows[:10], math_gold), ("dg_longbench_v1", lb_rows[:10], lb_gold)):
        full_recs = {r["item_key"]: r for r in c.load_jsonl(c.RUNS / panel / c.arm_dir("native_dense") / "records.jsonl")}
        items = []
        hash_matches = score_matches = 0
        math_jobs = []
        pw_pubs = []
        for row in rows:
            pub, ids, raw, ft = run_piecewise_request(worker, None, row, "native_dense_piecewise", "dense")
            if panel == "dg_longbench_v1":
                pub["score"] = round(float(sc.lb_score_one(row["task"], ft, gold[row["id"]])), 4)
            else:
                math_jobs.append((gold[row["id"]]["answer"], ft))
            pw_pubs.append(pub)
        if panel == "dg_math500":
            res = sc.score_math_batch_isolated(math_jobs, workers=4)
            for pub, (ok, _) in zip(pw_pubs, res):
                pub["score"] = 100.0 if ok else 0.0

        for row, pub in zip(rows, pw_pubs):
            frec = full_recs[row["item_key"]]
            hm = (pub["output_sha256"] == frec["output_sha256"])
            sm = (abs(float(pub["score"]) - float(frec["score"])) < 1e-6)
            hash_matches += int(hm)
            score_matches += int(sm)
            items.append(dict(
                idx=int(row["idx"]), item_key=row["item_key"], task=row["task"],
                full_sha256=frec["output_sha256"], piecewise_sha256=pub["output_sha256"],
                hash_identical=hm,
                full_score=float(frec["score"]), piecewise_score=float(pub["score"]),
                score_identical=sm,
                full_N=int(frec["N"]), piecewise_N=int(pub["N"]),
                full_T=int(frec["T"]), piecewise_T=int(pub["T"]),
            ))
        panel_ok = (hash_matches == len(rows) and score_matches == len(rows))
        parity["panels"][panel] = dict(
            n=len(rows), identical_hashes=hash_matches, identical_scores=score_matches,
            max_abs_score_diff=max(abs(x["full_score"] - x["piecewise_score"]) for x in items),
            passed=panel_ok, items=items,
        )
        parity["passed"] = parity["passed"] and panel_ok
        log(f"[parity] {panel}: hashes={hash_matches}/{len(rows)} scores={score_matches}/{len(rows)} passed={panel_ok}")

    c.write_public(out_path, c.scrub_paths(parity), exist_ok=True)
    if not parity["passed"]:
        raise RuntimeError(f"PARITY CHECK FAILED: PIECEWISE (vllm) dense != FULL (vllm) dense! See {out_path}")
    return parity


# ------------------------------------------------------------------------------------------------ resume state
def write_resume_state(completed: list[tuple[str, str]], remaining: list[tuple[str, str]], reason: str):
    doc = dict(
        gate=c.GATE, utc=c.utc(), hostname=c.HOSTNAME, gpu_uuid=c.GPU_UUID,
        lease_hours=round(c.lease_hours(), 4),
        soft_cutoff_hours=c.SOFT_CUTOFF_HOURS,
        hard_cap_hours=c.HARD_CAP_HOURS,
        reason=reason,
        completed=[dict(panel=p, arm=a) for p, a in completed],
        remaining=[dict(panel=p, arm=a) for p, a in remaining],
    )
    c.write_public(c.RUNS / "resume_state.json", c.scrub_paths(doc), exist_ok=True)


# ------------------------------------------------------------------------------------------------ main entry
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("FULL", "PIECEWISE"), required=True)
    ap.add_argument("--ranks", type=int, default=c.DG_RANKS)
    ap.add_argument("--gpu-memory-utilization", type=float, default=c.DG_GPU_MEM_UTIL)
    ap.add_argument("--limit-math", type=int, default=0, help="Debug limit only (0 = full 500)")
    ap.add_argument("--limit-lbv1", type=int, default=0, help="Debug limit only (0 = full 3750)")
    ap.add_argument("--only-arms", nargs="*", default=None, help="Optional subset filter of arms (in order)")
    ap.add_argument("--skip-parity", action="store_true", help="Skip 10-item parity check (only if already passed)")
    a = ap.parse_args(argv)

    os.umask(0o077)
    c.bind_study()
    c.frozen_protocol()
    c.lease_env()
    c.hard_cap_checkpoint()

    import torch
    from experiments import gate5_stage1a_dg as dg
    from scripts.llada_value_compile_gate import Gate

    tag = f"lease2_{a.mode.lower()}_{int(time.time())}"
    log = _log_fn(tag)
    math_rows, math_gold = co.load_cohort("dg_math500")
    lb_rows, lb_gold = co.load_cohort("dg_longbench_v1")
    if a.limit_math:
        math_rows = math_rows[:a.limit_math]
    if a.limit_lbv1:
        lb_rows = lb_rows[:a.limit_lbv1]

    if a.mode == "FULL":
        plan = [("dg_math500", arm) for arm in c.MATH_FULL_ARMS] + [("dg_longbench_v1", arm) for arm in c.LBV1_FULL_ARMS]
    else:
        plan = [("dg_math500", arm) for arm in c.MATH_SOTA_ARMS] + [("dg_longbench_v1", arm) for arm in c.LBV1_SOTA_ARMS]
    if a.only_arms:
        wanted = set(a.only_arms)
        plan = [(p, arm) for p, arm in plan if arm in wanted]

    t0 = time.time()
    completed = []
    status = "complete"
    receipt = dict(
        gate=c.GATE, decisions=list(c.DECISIONS), tag=tag, mode=a.mode, layers="vllm",
        started_utc=c.utc(), lease_hours_start=round(c.lease_hours(), 4),
        protocol_sha256=c.file_sha256(c.PROTOCOL),
        cohort_manifest_sha256=c.file_sha256(co.MANIFEST),
        plan=[dict(panel=p, arm=arm) for p, arm in plan],
        summaries={},
        **c.host_identity(), **c.git_identity(),
    )

    with torch.inference_mode(), Gate() as gate:
        if a.mode == "FULL":
            worker, sparse, meta = setup_full_engine(ranks=a.ranks, gpu_memory_utilization=a.gpu_memory_utilization)
            receipt["binding"] = meta
            log(f"Built FULL (vllm) engine in {time.time() - t0:.1f}s meta={meta}")
            # Warmup (discarded) to trigger all Triton/Inductor/FA4 compiles before timed/tracked items
            warm_ids = list(math_rows[0]["ids"])
            for w_arm in (None, "allkept_fa4", "a2:carry:r4"):
                dg.request(worker, sparse, warm_ids, arm=w_arm, seed=1, max_tokens=256,
                           skip=0.50 if w_arm == "a2:carry:r4" else None, k_min=0, audit=False)
            assert set(sparse.softmax) == set(dg.SOFTMAX), f"softmax block pin incomplete: {sparse.softmax}"
            receipt["softmax_pinned"] = sorted(set(sparse.softmax))
            receipt["captures_after_warmup"] = int(worker.capture_count)
            log(f"Warmup complete: softmax_pinned={receipt['softmax_pinned']} captures={worker.capture_count}")

            dense_summaries = {}
            try:
                for idx_p, (panel, arm) in enumerate(plan):
                    if c.soft_cutoff_reached():
                        rem = plan[idx_p:]
                        status = "soft_cutoff"
                        log(f"[soft-cutoff] reached {c.lease_hours():.3f}h >= {c.SOFT_CUTOFF_HOURS}h; stopping cleanly before {panel} {arm}")
                        write_resume_state(completed, rem, f"soft_cutoff_{c.SOFT_CUTOFF_HOURS}h")
                        break
                    rows = math_rows if panel == "dg_math500" else lb_rows
                    gold = math_gold if panel == "dg_math500" else lb_gold
                    s = run_one_arm("FULL", worker, sparse, panel, arm, rows, gold, log,
                                    dense_ref_summary=dense_summaries.get(panel))
                    if arm == "native_dense":
                        dense_summaries[panel] = s
                    completed.append((panel, arm))
                    receipt["summaries"][f"{panel}::{arm}"] = dict(
                        headline_score=s["headline_score"], score_item_mean=s["score_item_mean"],
                        realized_skip=s["realized_skip"], eff_kv_per_call=s["eff_kv_per_call"],
                        empty_rate=s["empty_rate"], wall_s_total=s["wall_s_total"],
                    )
            except TimeoutError as exc:
                status = f"hard_safety_cutoff: {exc}"
                log(status)
                rem = [(p, arm) for p, arm in plan if (p, arm) not in completed]
                write_resume_state(completed, rem, status)
        else:
            worker, softmax_done, meta = setup_piecewise_engine(gpu_memory_utilization=a.gpu_memory_utilization)
            receipt["binding"] = meta
            log(f"Built PIECEWISE (vllm) engine in {time.time() - t0:.1f}s meta={meta}")
            # Warmup (discarded)
            warm_ids = list(math_rows[0]["ids"])
            run_piecewise_request(worker, None, dict(math_rows[0], max_tokens=256, seed=1), "warmup_dense", "dense")
            assert set(softmax_done) == set(dg.SOFTMAX), f"softmax block pin incomplete in PIECEWISE: {softmax_done}"
            receipt["softmax_pinned"] = sorted(set(softmax_done))
            receipt["captures_after_warmup"] = int(worker.capture_count)
            log(f"Warmup complete: softmax_pinned={receipt['softmax_pinned']} captures={worker.capture_count}")

            if not a.skip_parity:
                parity = run_parity_check(worker, math_rows, math_gold, lb_rows, lb_gold, log)
                receipt["parity_passed"] = parity["passed"]

            routes = {}
            try:
                for idx_p, (panel, arm) in enumerate(plan):
                    if c.soft_cutoff_reached():
                        rem = plan[idx_p:]
                        status = "soft_cutoff"
                        log(f"[soft-cutoff] reached {c.lease_hours():.3f}h >= {c.SOFT_CUTOFF_HOURS}h; stopping cleanly before {panel} {arm}")
                        write_resume_state(completed, rem, f"soft_cutoff_{c.SOFT_CUTOFF_HOURS}h")
                        break
                    rows = math_rows if panel == "dg_math500" else lb_rows
                    gold = math_gold if panel == "dg_math500" else lb_gold
                    s = run_one_arm("PIECEWISE", worker, routes, panel, arm, rows, gold, log)
                    completed.append((panel, arm))
                    receipt["summaries"][f"{panel}::{arm}"] = dict(
                        headline_score=s["headline_score"], score_item_mean=s["score_item_mean"],
                        realized_skip=s["realized_skip"], eff_kv_per_call=s["eff_kv_per_call"],
                        empty_rate=s["empty_rate"], wall_s_total=s["wall_s_total"],
                    )
            except TimeoutError as exc:
                status = f"hard_safety_cutoff: {exc}"
                log(status)
                rem = [(p, arm) for p, arm in plan if (p, arm) not in completed]
                write_resume_state(completed, rem, status)

        receipt["gate_final"] = gate.snapshot()

    receipt.update(
        status=status,
        completed_arms=len(completed),
        planned_arms=len(plan),
        finished_utc=c.utc(),
        lease_hours_end=round(c.lease_hours(), 4),
        elapsed_seconds=round(time.time() - t0, 1),
    )
    if status == "complete" and (c.RUNS / "resume_state.json").exists():
        (c.RUNS / "resume_state.json").unlink(missing_ok=True)
    c.write_public(c.RECEIPTS / f"{tag}_receipt.json", c.scrub_paths(receipt), exist_ok=True)
    log(f"Finished {a.mode} status={status} completed={len(completed)}/{len(plan)} elapsed={(time.time()-t0)/3600:.3f}h")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
