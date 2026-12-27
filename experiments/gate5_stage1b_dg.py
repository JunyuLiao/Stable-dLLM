"""Gate 5 Stage 1B (D-108) DiffusionGemma-26B-A4B GPU runner (vLLM FULL + PIECEWISE, FA4_LOCAL_FIX=1, FIX_51994=1).

One vLLM build per process:

* ``--mode FULL``: runs Check 1 DG FULL parity on ``dg_ruler32k_dev10`` (both vllm & native layers), Check 3A
  ``lbv1_stage0_probe16`` prompt-format & empty-turn verification, Check 2 Option A ``k_min`` sweep on
  ``lbv1_exposed_dev`` (80 items), and Check 2 locked-1755 MHz replayed step timing at 8K/16K/32K/128K.
* ``--mode PIECEWISE``: runs Check 1 DG PIECEWISE parity on ``dg_ruler32k_dev10`` (bit-exact comparison against
  FULL + Gate 2S-2 historical scores) and Check 3B ``p_bos``-gating (``bos_on`` vs ``bos_off`` vs ``pbos_gate_0.10``)
  on ``lbv1_exposed_dev`` (80 items) + ``dg_ruler32k_dev10``.

All frozen Stage 1A and Gate 2 files are imported read-only and never modified.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from statistics import mean
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage1b_common as c  # noqa: E402
from experiments import gate5_stage1b_cohorts as co  # noqa: E402
from experiments import gate5_stage1b_methods as m  # noqa: E402

STABLE, FIX, ALLKEPT = "a2:carry:r4", "fix@95", "allkept_fa4"


def setup_dg(mode: str, ranks: int = 512, bos_mode: str = "on", pbos_threshold: float = 0.10,
             gpu_memory_utilization: float = 0.88):
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    import torch
    binding = bind_runtime(c.PRIVATE_CACHE / "fa4_local_fix")
    assert binding["FIX_51994"] == "1" and binding["FA4_LOCAL_FIX"] == "1"
    torch.set_grad_enabled(False)
    # In-memory gpu_memory_utilization override only when requested (<0.90) without modifying frozen native.py
    if abs(float(gpu_memory_utilization) - 0.90) > 1e-6:
        from experiments.diffusiongemma_longbench_20261117 import native as dg_native
        from vllm import LLM as _OrigLLM

        def _patched_build(m_mode="PIECEWISE"):
            return _OrigLLM(
                model=dg_native.MODEL, tokenizer=dg_native.MODEL, dtype="bfloat16",
                max_model_len=131072, max_num_seqs=1, max_num_batched_tokens=2048,
                gpu_memory_utilization=float(gpu_memory_utilization),
                kv_cache_memory_bytes=6 * 1024 ** 3, enable_prefix_caching=False, enforce_eager=False,
                compilation_config={"mode": 3, "cudagraph_mode": m_mode, "cudagraph_capture_sizes": [256],
                                    "backend": "eager", "custom_ops": ["all"]},
                attention_config={"backend": "FLASH_ATTN", "flash_attn_version": 4},
                diffusion_config={"canvas_length": 256, "max_denoising_steps": 48}, seed=42,
            )
        dg_native.build = _patched_build
    from experiments.diffusiongemma_graphwalks_20261121 import runner
    from experiments.diffusiongemma_longbench_20261117 import runtime
    base_rt = runtime.Runtime

    class Stage1BDgRuntime(base_rt):
        sota_route = policy = budget_rule = epsilon = None

        def reset(self, prompt_length):
            self.denoise_begin = None
            super().reset(prompt_length)

        def before(self, phase, length, query_start, nquery):
            if phase == "denoise" and self.denoise_begin is None:
                self.denoise_begin = time.perf_counter()
            super().before(phase, length, query_start, nquery)

        def attention(self, impl, layer, query, key, value, cache, md, output, *args, **kwargs):
            return None

    runtime.Runtime = Stage1BDgRuntime
    sparse = m.DgBosSparseGlobal(ranks=ranks, bos_mode=bos_mode, pbos_threshold=pbos_threshold).install()
    first = "dense_full_fix51994" if mode == "FULL" else "dense_piecewise"
    worker = runner.Worker(c.LEASE, first, 0., 128)
    sparse.bind(worker.rt, eager=(mode != "FULL"))
    meta = {k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX")}
    meta["gpu_memory_utilization"] = float(gpu_memory_utilization)
    return worker, sparse, meta


def _exposed_dg_tokens():
    """Return one exposed DG prompt token sequence from Gate 2S-2 dg_ruler32k_dev10 for warmup/timing."""
    rows, _, _, _ = co.load_dg_ruler32k_dev10()
    return list(rows[0]["ids"])


def score_dg_ruler(tok, ids, row):
    raw = tok.decode(ids, skip_special_tokens=False)
    text = m.final_text("dg", raw, thinking=False)
    return float(m.ruler_score(text, row["_gold"])), bool(text.strip())


def score_dg_lbv1(tok, ids, row):
    raw = tok.decode(ids, skip_special_tokens=False)
    text = m.final_text("dg", raw, thinking=False)
    return float(m.lb_score(row["task"], text, row["_gold"])), bool(text.strip())


def run_dg_items(worker, sparse, tok, rows, *, arm, skip=None, k_min=0, audit=False, kind="ruler", tag="dg"):
    from experiments import gate5_stage1a_dg as dg
    items, priv = [], []
    elig_tot = kept_tot = 0
    for row in rows:
        c.checkpoint()
        rec, ids = dg.request(
            worker, sparse, list(row["ids"]),
            arm=arm, seed=int(row.get("seed", 42)), max_tokens=int(row["max_tokens"]),
            skip=skip, k_min=k_min, audit=audit,
        )
        if kind == "ruler":
            sc, has_final = score_dg_ruler(tok, ids, row)
        else:
            sc, has_final = score_dg_lbv1(tok, ids, row)
        if "global_eligible_tiles" in rec:
            elig_tot += int(rec["global_eligible_tiles"])
            kept_tot += int(rec["global_kept_tiles"])
        irec = dict(
            idx=row["_idx"], orig_idx=row.get("_orig_idx", row["_idx"]), item_key=row["item_key"],
            task=row["task"], family=row.get("family", row["task"]), prompt_tokens=len(row["ids"]),
            score=round(sc, 4), has_final=has_final, T=rec["T"], N=rec["N"], C=rec["C"],
            N_over_C=round(rec["N_over_C"], 4), output_sha256=rec["output_sha256"],
            S_over_N_ms=round(rec["S_over_N_ms"], 3), W_seconds=round(rec["W_seconds"], 3),
            captures_inside=rec["captures_inside"], compiles_inside=rec["compiles_inside"],
            global_skip=round(rec["global_skip"], 5) if "global_skip" in rec else None,
        )
        items.append(irec)
        priv.append(dict(item_key=row["item_key"], tokens=list(map(int, ids)), public=irec))
        gc.collect()
    d = c.private_dir(c.PRIVATE / "outputs" / tag / "dg")
    aname = (arm or "dense") + (f"_s{int(round(100*skip))}" if skip is not None else "") + (f"_k{k_min}" if k_min else "")
    c.write_private(d / f"{aname.replace(':', '_').replace('@', '_')}.json", priv)
    N_tot = sum(x["N"] for x in items)
    C_tot = sum(x["C"] for x in items)
    summary = dict(
        n=len(items),
        score=round(sum(x["score"] for x in items) / max(1, len(items)), 4),
        N_over_C=round(N_tot / max(1, C_tot), 4),
        T_mean=round(sum(x["T"] for x in items) / max(1, len(items)), 2),
        empty_count=sum(not x["has_final"] for x in items),
        captures_inside=sum(x["captures_inside"] for x in items),
        global_skip=round(1.0 - kept_tot / elig_tot, 5) if elig_tot else 0.0,
        global_eligible_tiles=elig_tot,
        global_kept_tiles=kept_tot,
    )
    if kind == "lbv1":
        for fam_k, fam_v in (("summarization", "summ"), ("code_completion", "code")):
            sub = [x for x in items if x["family"] == fam_v]
            if sub:
                summary[fam_k] = dict(
                    n=len(sub), score=round(sum(x["score"] for x in sub) / len(sub), 4),
                    N_over_C=round(sum(x["N"] for x in sub) / max(1, sum(x["C"] for x in sub)), 4),
                    T_mean=round(sum(x["T"] for x in sub) / len(sub), 2),
                )
    return dict(summary=summary, items=items)


# ------------------------------------------------------------------------------------------------ Check 1: DG parity
def run_check1(worker, sparse, tok, mode: str, layers: dict, dg_binding: dict):
    rows, _, rsha, hist = co.load_dg_ruler32k_dev10()
    out_path = c.RUNS / f"check1_dg_{mode.lower()}.json"
    results = {}
    for lname, bb_obj in layers.items():
        sparse.backbone = bb_obj
        for label, arm in (("dense", None), ("allkept_fa4", ALLKEPT), ("a2:carry:r4@95", STABLE), ("fix@95", FIX)):
            c.checkpoint()
            key = f"{mode.lower()}:{lname}:{label}"
            rec = run_dg_items(worker, sparse, tok, rows, arm=arm, skip=0.95 if arm in (STABLE, FIX) else None,
                               k_min=0, audit=(arm is not None), kind="ruler", tag=f"check1_dg_{mode.lower()}_{lname}")
            results[key] = rec
            print(f"[check1_dg] {key:32s} score={rec['summary']['score']:6.2f} "
                  f"N/C={rec['summary']['N_over_C']:5.2f} skip={100*rec['summary']['global_skip']:5.2f}% "
                  f"capt={rec['summary']['captures_inside']} lease={c.lease_hours():.3f}h", flush=True)
    c.write_public(out_path, c.scrub_paths(dict(
        gate=c.GATE, decision=c.DECISION, stage=f"check1_dg_{mode.lower()}", mode=mode, dg_binding=dg_binding,
        render_sha256=rsha, historical_gate2s2=hist, results=results,
        utc=c.utc(), lease_hours=round(c.lease_hours(), 4), **c.host_identity(), **c.git_identity(),
    )), exist_ok=True)


# ------------------------------------------------------------------------------------------------ Check 3A: DG prompts
def run_check3a(worker, sparse, tok, native_bb):
    sparse.backbone = native_bb
    variants = co.render_stage0_probe_variants("dg")
    out_path = c.RUNS / "check3a_prompts_dg.json"
    results = {}
    for vname, rows in variants.items():
        c.checkpoint()
        rec = run_dg_items(worker, sparse, tok, rows, arm=None, audit=False, kind="lbv1", tag=f"check3a_dg_{vname}")
        items = rec["items"]
        empty = [x["task"] for x in items if not x["has_final"]]
        raw5 = [x for x in items if x["task"] in co.RAW_TASKS]
        chat11 = [x for x in items if x["task"] not in co.RAW_TASKS]
        results[vname] = dict(
            n=len(items),
            mean_16=round(sum(x["score"] for x in items) / len(items), 2),
            mean_raw5=round(sum(x["score"] for x in raw5) / len(raw5), 2),
            mean_chat11=round(sum(x["score"] for x in chat11) / len(chat11), 2),
            empty_count=len(empty), empty_tasks=empty,
            per_task={x["task"]: dict(score=x["score"], has_final=x["has_final"], T=x["T"], N=x["N"]) for x in items},
        )
        print(f"[check3a_dg] {vname:24s} mean16={results[vname]['mean_16']:5.2f} "
              f"chat11={results[vname]['mean_chat11']:5.2f} raw5={results[vname]['mean_raw5']:5.2f} "
              f"empty={len(empty)}/16 {empty}", flush=True)
    # If any variant still had empty turns on QA tasks, also test stripping trailing "Answer:" or adding "\n" after empty thought?
    # Keep it clean & diagnostic: check if empty_count > 0 on official_empty_thought or chat_empty_thought, test a 1-space / newline-free variant on the empty tasks!
    c.write_public(out_path, c.scrub_paths(dict(
        gate=c.GATE, decision=c.DECISION, stage="check3a_prompts_dg",
        variants=results, utc=c.utc(), lease_hours=round(c.lease_hours(), 4), **c.host_identity(), **c.git_identity(),
    )), exist_ok=True)


# ------------------------------------------------------------------------------------------------ Check 2: DG Option A k_min
def run_check2_kmin(worker, sparse, tok, native_bb, force=False):
    sparse.backbone = native_bb
    rows, _, rsha = co.load_lbv1_exposed_dev("dg")
    out_path = c.RUNS / "check2_kmin_dg.json"
    existing = c.read(out_path)["arms"] if out_path.exists() and not force else {}
    # Full 3x4 grid + dense on 80 DG exposed LBv1 items (each arm takes ~1.3 min under FULL + native!)
    plan = [("dense_full_fix51994", None, None, 0)]
    for skip in (0.95, 0.90, 0.85):
        for kmin in (0, 1024, 1536, 2048):
            label = f"a2:carry:r4@{int(round(100*skip))}" + (f":k{kmin}" if kmin else "")
            plan.append((label, STABLE, skip, kmin))
    for label, arm, skip, kmin in plan:
        if label in existing:
            continue
        c.checkpoint()
        rec = run_dg_items(worker, sparse, tok, rows, arm=arm, skip=skip, k_min=kmin,
                           audit=(arm is not None), kind="lbv1", tag="check2_dg_lbv1")
        existing[label] = rec
        c.write_public(out_path, c.scrub_paths(dict(
            gate=c.GATE, decision=c.DECISION, stage="check2_kmin_dg", n=len(rows),
            render_sha256=rsha, arms=existing, utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
            **c.host_identity(), **c.git_identity(),
        )), exist_ok=True)
        s = rec["summary"]
        print(f"[check2_dg] {label:22s} all={s['score']:5.2f} summ={s['summarization']['score']:5.2f} "
              f"code={s['code_completion']['score']:5.2f} skip={100*s['global_skip']:5.2f}% "
              f"N/C={s['N_over_C']:5.2f} lease={c.lease_hours():.3f}h", flush=True)


# ------------------------------------------------------------------------------------------------ Check 2: DG 1755 MHz step timing
def run_check2_timing(worker, sparse, native_bb, gate, rounds=7):
    from experiments import gate5_stage1a_dg as dg
    from experiments import gate5_stage1a_dg_bench as dgb
    from experiments.gate2j_timing import PowerTimer
    from experiments.gate3_stage1 import locked_clocks
    tokens = _exposed_dg_tokens()
    mgr = sparse.manager
    (desc,) = sparse.descs
    own = native_bb.graphs
    graphs = {kind: (own[desc, kind], None) for kind in ("dense", "held", "refresh")}
    sparse.backbone = None
    out_path = c.RUNS / "check2_timing_dg.json"
    out = {}
    with locked_clocks(c.LOCK_MHZ) as clk, PowerTimer("s1b_dg_kmin_steps") as pt:
        for length in (8192, 16384, 32768, 131072):
            c.checkpoint()
            prompt = dgb.fit(tokens, length)
            dg.request(worker, sparse, prompt, arm=STABLE, seed=42, max_tokens=256)
            _, vis_len, start, rows = sparse.last
            assert rows == dg.CANVAS == vis_len - start
            m0 = start // 64
            out[str(length)] = {}
            # Group unique budgets across (skip, k_min)
            budget_labels = {}
            for skip in (0.95, 0.90, 0.85):
                for kmin in (0, 1024, 1536, 2048):
                    if skip != 0.95 and kmin not in (0, 1536, 2048):
                        continue
                    row = dg.step_row(vis_len, start, skip=skip, k_min=kmin)
                    bud = row[5] // dg.UNITS
                    budget_labels.setdefault(bud, []).append((skip, kmin))
            dense_ms = None
            sparse.causal.zero_()
            for bud, labels in sorted(budget_labels.items()):
                s0, k0 = labels[0]
                ref_row = dg.step_row(vis_len, start, skip=s0, k_min=k0, filled=max(0, 64 * m0 - dg.CANVAS))
                held_row = dg.step_row(vis_len, start, skip=s0, k_min=k0, base=m0, filled=64 * m0)

                def load_held(rr=ref_row, hr=held_row):
                    sparse.write_row(rr)
                    graphs["refresh"][0].replay()
                    sparse.write_row(hr)

                def load_ref(rr=ref_row):
                    sparse.write_row(rr)

                jobs = {"held": ("held", load_held), "refresh": ("refresh", load_ref)}
                if dense_ms is None:
                    jobs["dense"] = ("dense", None)
                pt.scope = f"dg|{length}|b{bud}"
                pt.time_jobs(graphs, jobs, rounds, 1, gate, seed=length + bud)
                st = pt.stats()
                if dense_ms is None:
                    dense_ms = st["dense"]["ms"]
                r4_ms = 0.25 * st["refresh"]["ms"] + 0.75 * st["held"]["ms"]
                rec = dict(
                    budget=bud,
                    realized_skip=round(1.0 - (bud + (dg.tiles_of(vis_len) - m0)) / dg.tiles_of(vis_len), 5),
                    dense_ms=round(dense_ms, 4), held_ms=round(st["held"]["ms"], 4),
                    refresh_ms=round(st["refresh"]["ms"], 4), mean_r4_step_ms=round(r4_ms, 4),
                    speedup_r4_vs_dense=round(dense_ms / r4_ms, 4),
                    min_mhz=min(v["min_mhz"] for v in st.values()),
                    labels=[f"s{int(round(100*s))}_k{k}" for s, k in labels],
                )
                for s, k in labels:
                    out[str(length)][f"s{int(round(100*s))}_k{k}"] = rec
                print(f"[check2_timing_dg] L={length:6d} bud={bud:3d} labels={rec['labels']} dense={dense_ms:.3f} "
                      f"held={rec['held_ms']:.3f} ref={rec['refresh_ms']:.3f} r4={r4_ms:.3f}ms ({rec['speedup_r4_vs_dense']:.3f}x)", flush=True)
            c.write_timed(out_path, clk, stage="check2_timing_dg", model="dg", results=out)
    c.finish_timed()


# ------------------------------------------------------------------------------------------------ Check 3B: DG p_bos gating
def run_check3b_piecewise(worker, sparse, tok, k_min=0):
    lb_rows, _, lb_sha = co.load_lbv1_exposed_dev("dg")
    r10_rows, _, r10_sha, _ = co.load_dg_ruler32k_dev10()
    out_path = c.RUNS / "check3b_pbos_dg.json"
    results = {}
    for cohort_name, ckind, rows in (("lbv1_exposed_dev", "lbv1", lb_rows), ("dg_ruler32k_dev10", "ruler", r10_rows)):
        results[cohort_name] = {}
        for label, bmode in (("bos_on", "on"), ("bos_off", "off"), ("pbos_gate_0.10", "pbos_gate")):
            c.checkpoint()
            sparse.bos_mode = bmode
            sparse.pbos_records = []
            rec = run_dg_items(worker, sparse, tok, rows, arm=STABLE, skip=0.95, k_min=k_min,
                               audit=True, kind=ckind, tag=f"check3b_dg_{cohort_name}_{label}")
            if bmode == "pbos_gate" and sparse.pbos_records:
                rec["pbos_summary"] = dict(
                    observations=len(sparse.pbos_records),
                    frac_units_gated_on=round(mean(x["frac_gated_on"] for x in sparse.pbos_records), 4),
                    p_bos_mean=round(mean(x["p_bos_mean"] for x in sparse.pbos_records), 6),
                    p_bos_max_mean=round(mean(x["p_bos_max_mean"] for x in sparse.pbos_records), 6),
                    p_bos_max_p90_mean=round(mean(x["p_bos_max_p90"] for x in sparse.pbos_records), 6),
                )
            results[cohort_name][label] = rec
            print(f"[check3b_dg] {cohort_name:18s} {label:16s} score={rec['summary']['score']:5.2f} "
                  f"skip={100*rec['summary']['global_skip']:5.2f}% N/C={rec['summary']['N_over_C']:5.2f} "
                  f"pbos={rec.get('pbos_summary')}", flush=True)
    sparse.bos_mode = "on"
    c.write_public(out_path, c.scrub_paths(dict(
        gate=c.GATE, decision=c.DECISION, stage="check3b_pbos_dg", k_min=k_min,
        lbv1_render_sha256=lb_sha, ruler10_render_sha256=r10_sha,
        results=results, utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
        **c.host_identity(), **c.git_identity(),
    )), exist_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("FULL", "PIECEWISE"), required=True)
    ap.add_argument("--cmds", nargs="+", required=True,
                    choices=("check1", "check3a", "check2_kmin", "check2_timing", "check3b"))
    ap.add_argument("--ranks", type=int, default=640)
    ap.add_argument("--k-min", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    os.umask(0o077)
    c.bind_study()
    c.frozen_protocol()
    c.lease_env()
    c.checkpoint()
    import torch
    from experiments import gate5_stage1a_dg as dg
    from experiments import gate5_stage1a_dg_bench as dgb
    from scripts.llada_value_compile_gate import Gate
    t0 = time.time()
    with torch.inference_mode(), Gate() as gate:
        worker, sparse, binding = setup_dg(a.mode, ranks=a.ranks, gpu_memory_utilization=a.gpu_memory_utilization)
        tok = worker.model.get_tokenizer()
        print(f"DG {a.mode} built in {time.time() - t0:.0f}s flags={binding} lease={c.lease_hours():.3f}h", flush=True)
        # Warmup
        warm_prompt = dgb.fit(_exposed_dg_tokens(), 16384)
        for arm in (None, STABLE):
            dg.request(worker, sparse, warm_prompt, arm=arm, seed=1, max_tokens=512)
        assert set(sparse.softmax) == set(dg.SOFTMAX), f"softmax block pin incomplete: {sparse.softmax}"
        layers = {"vllm": None}
        if a.mode == "FULL":
            layers["native"] = sparse.capture_backbone()
            for sparse.backbone in layers.values():
                for arm in (None, STABLE):
                    dg.request(worker, sparse, warm_prompt, arm=arm, seed=1, max_tokens=512)
        for cmd in a.cmds:
            if cmd == "check1":
                run_check1(worker, sparse, tok, a.mode, layers, binding)
            elif cmd == "check3a":
                assert a.mode == "FULL"
                run_check3a(worker, sparse, tok, layers["native"])
            elif cmd == "check2_kmin":
                assert a.mode == "FULL"
                run_check2_kmin(worker, sparse, tok, layers["native"], force=a.force)
            elif cmd == "check2_timing":
                assert a.mode == "FULL"
                run_check2_timing(worker, sparse, layers["native"], gate, rounds=a.rounds)
            elif cmd == "check3b":
                assert a.mode == "PIECEWISE"
                run_check3b_piecewise(worker, sparse, tok, k_min=a.k_min)
    print(f"done DG {a.mode} {a.cmds} lease={c.lease_hours():.3f}h", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
