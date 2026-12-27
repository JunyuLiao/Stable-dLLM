"""Gate 5 Stage 1B (D-108) GPU runner for SDAR-8B-Chat-b32 and LLaDA2.2-mini.

Subcommands (each resumable and writing sanitized public JSON/JSONL records + mode-0700 private outputs):

    check1_engine   Stage 1A compiled B=8 engine on exposed ``ruler32k_dev26`` across native_dense, a4b:c2:r4@95,
                    fix@95, and all 6 SOTA arms (@paper_* plus supported @nom95 arms).
    check1_audited  Audited 1-request reference runner (shared prefill) on ``ruler32k_dev26`` for native_dense,
                    a4b:c2:r4@95, and the 6 @paper_* SOTA arms (direct parity baseline for Stage 1A).
    check2_kmin     Option A k_min sweep (k_min in {0, 1024, 1536, 2048} x s in {85%, 90%, 95%} + native_dense)
                    on exposed ``lbv1_exposed_dev`` (150 items) and ``ruler32k_dev26`` (26 items).
    check2_timing   Locked-1755 MHz step time (0 timed captures) at 8K/16K/32K (SDAR) and 8K/16K/32K/128K (LLaDA)
                    for k_min in {0, 1024, 1536, 2048}.
    check3a_prompts Stage 0 ``lbv1_stage0_probe16`` dense comparison: all-chat vs official THUDM/LongBench split.
    check3b_pbos    BOS-0 folding check (bos_on vs bos_off vs pbos_gate_0.10) on ``ruler32k_dev26`` (26 items).
    check4_sync     Batch-synchronized refresh accuracy on ``ruler32k_dev26`` (B=8) AND locked-1755 MHz live 8x32K
                    decode speed on exposed ``live32k`` prompts (0 timed captures, paced + continuous).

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

PAPER_SOTA = (
    "sota:mage@paper_k1024_d2",
    "sota:sparse_d@paper_r30",
    "sota:step_dllm@paper_d4",
    "sota:flashblock@tau2",
    "sota:risa@paper_def",
    "sota:blasst@paper_cal70",
)
NOM95_SOTA = (
    "sota:sparse_d@nom95",
    "sota:step_dllm@nom95",
    "sota:blasst@cal95",
)
CHECK1_ENGINE_ARMS = ("native_dense", "a4b:c2:r4@95", "fix@95") + PAPER_SOTA + NOM95_SOTA
CHECK1_AUDITED_ARMS = ("native_dense", "a4b:c2:r4@95", "fix@95") + PAPER_SOTA


# ------------------------------------------------------------------------------------------------ helpers
def load_tokenizer(model: str):
    from transformers import AutoTokenizer
    from experiments import gate2a1_common as a1
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_MODULES_CACHE=str(c.PRIVATE_CACHE / "hf_modules"))
    path = a1.SDAR_DIR if model == "sdar" else a1.LLADA_DIR
    return AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)


def decode_text(tok, tokens):
    return tok.decode(list(map(int, tokens)), skip_special_tokens=True)


def score_ruler_item(tok, tokens, row):
    text = decode_text(tok, tokens)
    return float(m.ruler_score(text, row["_gold"])), bool(text.strip())


def score_lbv1_item(tok, model, tokens, row):
    raw = decode_text(tok, tokens)
    text = m.final_text(model, raw, thinking=False)
    return float(m.lb_score(row["task"], text, row["_gold"])), bool(text.strip())


def make_engine_arm(name: str, model: str):
    from experiments import gate5_stage1a_sota as sota
    from experiments.gate5_stage1a_engine import Dense
    if name == "native_dense":
        return Dense()
    if name.startswith("sota:"):
        return sota.build(name, model)
    # Parse stable arms: e.g. "a4b:c2:r4@95", "fix@95", "a4b:c2:r4@95:k1536", "a4b:c2:r4@95:bos_off"
    k_min, bos_mode = 0, "on"
    core = name
    if ":bos_off" in core:
        bos_mode = "off"
        core = core.replace(":bos_off", "")
    if ":k" in core:
        core, ks = core.rsplit(":k", 1)
        k_min = int(ks)
    spec_part, skip_s = core.split("@")
    spec = core if spec_part == "fix" else spec_part
    arm = m.StableTracked(spec=spec, skip=int(skip_s) / 100.0, k_min=k_min, bos_mode=bos_mode)
    arm.name = name
    return arm


def save_private_tokens(tag: str, model: str, arm: str, items_out: list):
    d = c.private_dir(c.PRIVATE / "outputs" / tag / model)
    p = d / f"{arm.replace(':', '_').replace('@', '_')}.json"
    c.write_private(p, items_out)


def aggregate_ruler(per_item: list) -> dict:
    by_task = {}
    for x in per_item:
        by_task.setdefault(x["task"], []).append(x["score"])
    task_means = {t: sum(v) / len(v) for t, v in sorted(by_task.items())}
    item_mean = sum(x["score"] for x in per_item) / max(1, len(per_item))
    equal_task = sum(task_means.values()) / max(1, len(task_means))
    N_tot = sum(x["N"] for x in per_item)
    C_tot = sum(x["C"] for x in per_item)
    return dict(
        n=len(per_item), accuracy=round(equal_task, 4), accuracy_item_mean=round(item_mean, 4),
        N_total=N_tot, C_total=C_tot, N_over_C=round(N_tot / max(1, C_tot), 4),
        T_mean=round(sum(x["T"] for x in per_item) / max(1, len(per_item)), 2),
        task_means={t: round(v, 2) for t, v in task_means.items()},
    )


def aggregate_lbv1(per_item: list) -> dict:
    def sub(rows):
        if not rows:
            return None
        by_t = {}
        for x in rows:
            by_t.setdefault(x["task"], []).append(x["score"])
        N_tot = sum(x["N"] for x in rows)
        C_tot = sum(x["C"] for x in rows)
        return dict(
            n=len(rows),
            score=round(sum(x["score"] for x in rows) / len(rows), 4),
            task_mean=round(sum(sum(v) / len(v) for v in by_t.values()) / len(by_t), 4),
            N_over_C=round(N_tot / max(1, C_tot), 4),
            T_mean=round(sum(x["T"] for x in rows) / len(rows), 2),
            per_task={t: round(sum(v) / len(v), 2) for t, v in sorted(by_t.items())},
        )
    return dict(
        all=sub(per_item),
        summarization=sub([x for x in per_item if x["family"] == "summ"]),
        code_completion=sub([x for x in per_item if x["family"] == "code"]),
    )


def load_weights(model: str):
    from experiments import gate5_stage1a_bench as b
    old = b.engine(model)
    w = b.weights(model, old)
    del old
    b.free()
    return w


def run_engine_cohort(e, tok, model: str, rows: list, arm, cohort_kind: str, tag: str):
    from experiments.gate5_stage1a_engine import Request
    e.use(arm)
    active_arm = e.arm
    if hasattr(active_arm, "reset_sync"):
        active_arm.reset_sync()
    elif hasattr(active_arm, "reset_stats"):
        active_arm.reset_stats()
    reqs = [Request(r["item_key"], r["ids"], r["budget"], seed=r.get("seed", 42)) for r in rows]
    got = e.run(reqs)
    per_item, priv = [], []
    for r, q in zip(rows, reqs):
        if cohort_kind == "ruler":
            sc, has_final = score_ruler_item(tok, q.tokens, r)
        else:
            sc, has_final = score_lbv1_item(tok, model, q.tokens, r)
        rec = dict(
            idx=r["_idx"], item_key=r["item_key"], task=r["task"],
            family=r.get("family", r["task"]), prompt_tokens=len(r["ids"]),
            score=round(sc, 4), has_final=has_final,
            N=sum(q.calls), C=len(q.calls), T=len(q.tokens), eos=bool(q.finished),
        )
        per_item.append(rec)
        priv.append(dict(item_key=r["item_key"], tokens=list(map(int, q.tokens)), public=rec))
    save_private_tokens(tag, model, active_arm.name, priv)
    agg = aggregate_ruler(per_item) if cohort_kind == "ruler" else aggregate_lbv1(per_item)
    stats = active_arm.summary_stats() if hasattr(active_arm, "summary_stats") else None
    return dict(
        arm=active_arm.name, seconds=round(got["seconds"], 3), prefill_seconds=round(got["prefill_seconds"], 3),
        passes=got["passes"], summary=agg, stats=stats, items=per_item,
    )


# ------------------------------------------------------------------------------------------------ Check 1: Engine
def cmd_check1_engine(a):
    import torch
    torch.set_grad_enabled(False)
    from experiments.gate5_stage1a_engine import Engine
    c.frozen_protocol()
    c.lease_env()
    c.checkpoint()
    model = a.model
    suffix = f"_slots{a.slots}" if a.slots != 8 else ""
    out_path = c.RUNS / f"check1_engine{suffix}_{model}.json"
    existing = c.read(out_path)["records"] if out_path.exists() and not a.force else {}
    rows, _, rsha = co.load_ruler32k_dev26(model)
    tok = load_tokenizer(model)
    w = load_weights(model)
    need = max(len(r["ids"]) + r["budget"] for r in rows)
    e = Engine(w, a.slots, cap=-(-need // 32) * 32 + 32, masks=True, keep=1.0)
    arms_list = [x for x in CHECK1_ENGINE_ARMS if (not a.arms or any(f in x for f in a.arms))]
    with torch.inference_mode():
        for name in arms_list:
            if name in existing:
                print(f"[skip] check1_engine {model} {name} acc={existing[name]['summary']['accuracy']}", flush=True)
                continue
            c.checkpoint()
            arm = make_engine_arm(name, model)
            rec = run_engine_cohort(e, tok, model, rows, arm, "ruler", "check1_engine")
            existing[name] = rec
            c.write_public(out_path, c.scrub_paths(dict(
                gate=c.GATE, decision=c.DECISION, stage="check1_engine", model=model, slots=a.slots,
                render_sha256=rsha, records=existing, utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
                **c.host_identity(), **c.git_identity(),
            )), exist_ok=True)
            print(f"[check1_engine] {model} {name:28s} acc={rec['summary']['accuracy']:6.2f} "
                  f"N/C={rec['summary']['N_over_C']:5.2f} T={rec['summary']['T_mean']:5.1f} "
                  f"s={rec['seconds']:.1f}s lease={c.lease_hours():.3f}h", flush=True)


# ------------------------------------------------------------------------------------------------ Check 1: Audited Ref
def cmd_check1_audited(a):
    import torch
    torch.set_grad_enabled(False)
    from experiments import gate2i_common as g2i
    from experiments import gate2i_runner as r2i
    from experiments import gate2s1_common as g1
    from experiments import gate2j_policy, gate1_15_sota, gate1_bvsa_selectors, gate2a2_common  # noqa: F401
    c.frozen_protocol()
    c.lease_env()
    c.checkpoint()
    gate2j_policy.install()
    g2i.rebind_gate2e(c.sealed_guard)
    from experiments import gate2e_runner as r2e
    _, r21, r22 = r2e.bind()
    model = a.model
    r21.STATE["model"] = model
    if not g1._COUNTED:
        g1._COUNTED.append(g1._counted_cls())

    out_path = c.RUNS / f"check1_audited_{model}.json"
    existing = c.read(out_path)["records"] if out_path.exists() and not a.force else {}
    rows, _, rsha = co.load_ruler32k_dev26(model)
    tok = load_tokenizer(model)
    arms_list = [x for x in CHECK1_AUDITED_ARMS if (not a.arms or any(f in x for f in a.arms)) and x not in existing]
    if not arms_list:
        print(f"[skip] check1_audited {model} already complete", flush=True)
        return

    h = r22.make_harness(r21, model, rows, c.STUDY)
    mask_ref = [None]
    r2i.install_mask_hooks(h, mask_ref)

    def run_dense(row):
        if model == "llada":
            return h.generate(row, None, mode="clean")
        return h.generate(row, r22.make_route(h, r21, r22.Arm("native_dense", model), audit=False))

    def run_sota(row, name):
        arm = g1.Arm(name, model)
        if model == "sdar":
            return h.generate(row, r21.SdarSota(g1.make_sota_route(arm, h.rt.SCALE, audit=True)))
        sa = h.r15.SotaArm(arm.name)
        sa.factory = lambda: g1.make_sota_route(arm, 128 ** -0.5, audit=True)
        return h.generate(row, r21.LladaSota(h, sa, arm.skip))

    # Warm-up
    warm = dict(rows[0], budget=64)
    h.prefill(warm)
    run_dense(warm)

    per_arm_items = {name: [] for name in arms_list}
    per_arm_priv = {name: [] for name in arms_list}
    t0_all = time.perf_counter()
    # Item-major loop with shared prefill across all arms
    for row in rows:
        c.checkpoint()
        pre = h.prefill(row)
        for name in arms_list:
            if name == "native_dense":
                res = run_dense(row)
                tokens = res["tokens"]
                N, C, eos, secs = int(res["N"]), int(res["C"]), bool(res["finished"]), float(res["seconds"])
            elif name.startswith("sota:"):
                res = run_sota(row, name)
                tokens = res["tokens"]
                N, C, eos, secs = int(res["N"]), int(res["C"]), bool(res["finished"]), float(res["seconds"])
            else:
                spec_key = name.split("@")[0] if name != "fix@95" else "fix@95"
                r, shard = r2i.run_arm(h, r21, r22, row, spec_key, lambda *_: (0., None), pre, "ruler32k", mask_ref)
                tokens = shard["tokens"]
                N, C, eos, secs = int(r["N"]), int(r["C"]), bool(r["eos"]), float(r["S_audit_seconds"])
            sc, has_final = score_ruler_item(tok, tokens, row)
            irec = dict(
                idx=row["_idx"], item_key=row["item_key"], task=row["task"],
                prompt_tokens=len(row["ids"]), score=round(sc, 4), has_final=has_final,
                N=N, C=C, T=len(tokens), eos=eos, seconds=round(secs, 4),
            )
            per_arm_items[name].append(irec)
            per_arm_priv[name].append(dict(item_key=row["item_key"], tokens=list(map(int, tokens)), public=irec))
            gc.collect()
            torch.cuda.empty_cache()
        if (row["_idx"] + 1) % 5 == 0 or row["_idx"] == len(rows) - 1:
            print(f"[check1_audited] {model} item {row['_idx'] + 1}/{len(rows)} elapsed={time.perf_counter() - t0_all:.0f}s "
                  f"lease={c.lease_hours():.3f}h", flush=True)

    for name in arms_list:
        save_private_tokens("check1_audited", model, name, per_arm_priv[name])
        agg = aggregate_ruler(per_arm_items[name])
        existing[name] = dict(
            arm=name, seconds=round(sum(x["seconds"] for x in per_arm_items[name]), 3),
            summary=agg, items=per_arm_items[name],
        )
        print(f"[check1_audited] {model} {name:28s} acc={agg['accuracy']:6.2f} N/C={agg['N_over_C']:5.2f} T={agg['T_mean']:5.1f}", flush=True)
    c.write_public(out_path, c.scrub_paths(dict(
        gate=c.GATE, decision=c.DECISION, stage="check1_audited", model=model, render_sha256=rsha,
        records=existing, utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
        **c.host_identity(), **c.git_identity(),
    )), exist_ok=True)


# ------------------------------------------------------------------------------------------------ Check 2: Option A k_min
def check2_arm_list():
    arms = ["native_dense"]
    for skip in (95, 90, 85):
        for kmin in (0, 1024, 1536, 2048):
            arms.append(f"a4b:c2:r4@{skip}" + (f":k{kmin}" if kmin else ""))
    return arms


def cmd_check2_kmin(a):
    import torch
    torch.set_grad_enabled(False)
    from experiments.gate5_stage1a_engine import Engine
    c.frozen_protocol()
    c.lease_env()
    c.checkpoint()
    model = a.model
    out_path = c.RUNS / f"check2_kmin_{model}.json"
    existing = c.read(out_path)["cohorts"] if out_path.exists() and not a.force else {}
    tok = load_tokenizer(model)
    w = load_weights(model)

    lb_rows, _, lb_sha = co.load_lbv1_exposed_dev(model)
    r_rows, _, r_sha = co.load_ruler32k_dev26(model)
    need = max(max(len(r["ids"]) + r["budget"] for r in lb_rows), max(len(r["ids"]) + r["budget"] for r in r_rows))
    e = Engine(w, a.slots, cap=-(-need // 32) * 32 + 32, masks=False, keep=1.0)
    arms_list = [x for x in check2_arm_list() if (not a.arms or any(f in x for f in a.arms))]

    with torch.inference_mode():
        for cname, ckind, rows, rsha in (("lbv1_exposed_dev", "lbv1", lb_rows, lb_sha),
                                         ("ruler32k_dev26", "ruler", r_rows, r_sha)):
            c_rec = existing.setdefault(cname, dict(render_sha256=rsha, n=len(rows), arms={}))
            for name in arms_list:
                if name in c_rec["arms"]:
                    continue
                c.checkpoint()
                arm = make_engine_arm(name, model)
                rec = run_engine_cohort(e, tok, model, rows, arm, ckind, f"check2_{cname}")
                # Store compact item metrics (no raw text)
                c_rec["arms"][name] = rec
                c.write_public(out_path, c.scrub_paths(dict(
                    gate=c.GATE, decision=c.DECISION, stage="check2_kmin", model=model, slots=a.slots,
                    cohorts=existing, utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
                    **c.host_identity(), **c.git_identity(),
                )), exist_ok=True)
                pskip = rec["stats"]["physical_skip"] if rec["stats"] else 0.0
                if ckind == "lbv1":
                    sa, ss, sc_ = rec["summary"]["all"]["score"], rec["summary"]["summarization"]["score"], rec["summary"]["code_completion"]["score"]
                    print(f"[check2] {model} {cname:16s} {name:20s} all={sa:5.2f} summ={ss:5.2f} code={sc_:5.2f} "
                          f"skip={100*pskip:5.2f}% N/C={rec['summary']['all']['N_over_C']:5.2f} s={rec['seconds']:.1f}s "
                          f"lease={c.lease_hours():.3f}h", flush=True)
                else:
                    print(f"[check2] {model} {cname:16s} {name:20s} acc={rec['summary']['accuracy']:6.2f} "
                          f"skip={100*pskip:5.2f}% N/C={rec['summary']['N_over_C']:5.2f} s={rec['seconds']:.1f}s "
                          f"lease={c.lease_hours():.3f}h", flush=True)


# ------------------------------------------------------------------------------------------------ Check 2: 1755 MHz step timing
def cmd_check2_timing(a):
    """Locked-1755 MHz step timing (0 timed captures) across L in {8K, 16K, 32K[, 128K]} and k_min in {0, 1024, 1536, 2048}."""
    import torch
    from experiments import gate5_stage1a_backbone as bb
    from experiments import gate5_stage1a_bench as b
    model = a.model
    geoms = [(8, 8192), (8, 16384), (8, 32768)] if model == "sdar" else [(8, 8192), (8, 16384), (8, 32768), (4, 131072)]
    out_path = c.RUNS / f"check2_timing_{model}.json"
    out = {}
    with b.session(f"s1b_kmin_{model}") as (gate, clk, pt):
        w = load_weights(model)
        for batch, length in geoms:
            c.checkpoint()
            geom_key = f"{model}_{batch}x{length}"
            out[geom_key] = {}
            # Build Native with enough keep headroom for 85% skip + k_min=2048 at 8K (keep <= 0.28)
            max_keep = max(0.20, 2048 / length + 0.05)
            # Measure dense once + each (skip, k_min) unique tile budget!
            m0 = bb.optional_tiles(length - 32)
            # Map unique budgets -> list of (skip, k_min) labels
            budget_labels = {}
            for skip in (0.95, 0.90, 0.85):
                for kmin in (0, 1024, 1536, 2048):
                    if skip != 0.95 and kmin not in (0, 1536, 2048):
                        continue
                    bud = bb.tile_budget(length, m0, skip, kmin)
                    budget_labels.setdefault(bud, []).append((skip, kmin))
            # Time dense and each distinct budget cleanly at 1755 MHz
            dense_ms = None
            for bud, labels in sorted(budget_labels.items()):
                t_tot = bb.tiles_of(length)
                mand = t_tot - m0
                eff_skip = max(0.0, 1.0 - (bud + mand - 0.25) / t_tot)
                nat = b.Native(w, model, batch, length, skip=eff_skip, components=False)
                assert nat.budget == bud, f"budget mismatch: got {nat.budget}, want {bud} (eff_skip={eff_skip})"
                keep_names = ("dense", "fused", "held", "refresh") if dense_ms is None else ("held", "refresh")
                graphs, jobs = nat.graphs(keep_names)
                pt.scope = f"{geom_key}|b{bud}"
                pt.time_jobs(graphs, jobs, a.rounds, 4, gate, seed=length + batch + bud)
                st = pt.stats()
                if dense_ms is None:
                    dense_ms = st["dense"]["ms"]
                    fused_ms = st["fused"]["ms"]
                rec = dict(
                    budget=bud,
                    realized_skip=round(1.0 - (bud + (bb.tiles_of(length) - m0)) / bb.tiles_of(length), 5),
                    dense_ms=round(dense_ms, 4), fused_ms=round(fused_ms, 4),
                    held_ms=round(st["held"]["ms"], 4), refresh_ms=round(st["refresh"]["ms"], 4),
                    # Equal-step composed estimate for r=4 (1 refresh + 3 held per 4 steps)
                    mean_r4_step_ms=round(0.25 * st["refresh"]["ms"] + 0.75 * st["held"]["ms"], 4),
                    speedup_r4_vs_dense=round(dense_ms / (0.25 * st["refresh"]["ms"] + 0.75 * st["held"]["ms"]), 4),
                    min_mhz=min(v["min_mhz"] for v in st.values()),
                    labels=[f"s{int(round(100*s))}_k{k}" for s, k in labels],
                )
                for s, k in labels:
                    out[geom_key][f"s{int(round(100*s))}_k{k}"] = rec
                print(f"[check2_timing] {geom_key} bud={bud:3d} labels={rec['labels']} dense={dense_ms:.3f} "
                      f"held={rec['held_ms']:.3f} ref={rec['refresh_ms']:.3f} r4={rec['mean_r4_step_ms']:.3f}ms "
                      f"({rec['speedup_r4_vs_dense']:.3f}x) min_mhz={rec['min_mhz']}", flush=True)
                del nat, graphs, jobs
                b.free()
            c.write_timed(out_path, clk, stage="check2_timing", model=model, results=out)
    c.finish_timed()


# ------------------------------------------------------------------------------------------------ Check 3A: Prompts
def cmd_check3a_prompts(a):
    import torch
    torch.set_grad_enabled(False)
    from experiments.gate5_stage1a_engine import Dense, Engine
    c.frozen_protocol()
    c.lease_env()
    c.checkpoint()
    model = a.model
    out_path = c.RUNS / f"check3a_prompts_{model}.json"
    tok = load_tokenizer(model)
    w = load_weights(model)
    variants = co.render_stage0_probe_variants(model)
    need = max(len(r["ids"]) + r["budget"] for rows in variants.values() for r in rows)
    e = Engine(w, min(a.slots, 8), cap=-(-need // 32) * 32 + 32, masks=False, keep=1.0)
    results = {}
    with torch.inference_mode():
        for vname, rows in variants.items():
            c.checkpoint()
            rec = run_engine_cohort(e, tok, model, rows, Dense(), "lbv1", f"check3a_{vname}")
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
            print(f"[check3a] {model} {vname:14s} mean16={results[vname]['mean_16']:5.2f} "
                  f"raw5={results[vname]['mean_raw5']:5.2f} empty={len(empty)}/16 {empty}", flush=True)
    c.write_public(out_path, c.scrub_paths(dict(
        gate=c.GATE, decision=c.DECISION, stage="check3a_prompts", model=model,
        variants=results, utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
        **c.host_identity(), **c.git_identity(),
    )), exist_ok=True)


# ------------------------------------------------------------------------------------------------ Check 3B: p_bos gating
class PBosLayerGatedStable(m.StableTracked):
    """Per-layer ``p_bos > threshold`` gated BOS-0 separation on SDAR/LLaDA (slots=1 diagnostic on Stage 1A Stack).

    At each refresh step of layer ``l``, computes exact observed ``p_bos`` per head from ``st.q[l]``, ``st.K[l][:, 0]``,
    and the FP8 scan log-masses ``st.lm``, sets ``RB_BOS`` for layer ``l`` iff ``max_head_row(p_bos) > threshold``, and
    records exact observed ``p_bos`` statistics. On held steps, ``table_of[l]`` preserves each layer's gated fold mask.
    """
    own_graphs = True

    def __init__(self, spec="a4b:c2:r4", skip=0.95, k_min=0, threshold=0.10):
        super().__init__(spec=spec, skip=skip, k_min=k_min, bos_mode="on")
        self.threshold = float(threshold)
        self.name = f"{spec}@{round(100*skip)}" + (f":k{k_min}" if k_min else "") + f":pbos_{threshold:.2f}"
        self.pbos_log = []

    def graphs(self):
        return []  # eager per-layer hook (slots=1, fast on 26 RULER items)

    def attention(self, mode, select, mixed):
        if mode == 0:
            return None
        import torch
        from experiments.gate5_stage1a_backbone import BOS, SCALE, SELECT, tiles_of
        st = self.e.stack

        def layer(l, nb):
            assert nb == 1 or not select, "PBosLayerGatedStable expects slots=1"
            if select:
                # 1) Run scan-only to populate st.lm [NH, tcap, 32]
                st.select(l, nb, scan_only=True)
                # 2) Compute exact p_bos = exp(q @ k0 * SCALE - logsumexp(lm))
                length = int(st.rb[0, 2].item())
                tiles = tiles_of(length)
                # st.q[l] is [groups, 128, 128] -> [NKV, 4, 32, 128] -> [NH, 32, 128]
                q_h = st.q[l][:st.NKV].view(st.NH, 32, 128).float()
                k0 = st.K[l][:st.NKV, 0, :].float().repeat_interleave(4, dim=0)  # [NH, 128]
                bos_logit = torch.einsum("hrd,hd->hr", q_h, k0) * SCALE          # [NH, 32]
                lm_h = st.lm[:st.NH, :tiles, :]                                   # [NH, tiles, 32]
                total = torch.logsumexp(lm_h, dim=1)                              # [NH, 32]
                p_bos = torch.exp((bos_logit - total).clamp(max=0.0)).nan_to_num_(0.0)
                head_max = p_bos.amax(dim=-1)                                     # [NH]
                layer_max = float(head_max.max().item())
                gate_on = layer_max > self.threshold
                self.pbos_log.append(dict(
                    layer=l, layer_max=layer_max,
                    frac_heads_above=float((head_max > self.threshold).float().mean().item()),
                    mean_pbos=float(p_bos.mean().item()), gate_on=gate_on,
                ))
                orig_flags = int(st.rb[0, 3].item())
                new_flags = (orig_flags | BOS) if gate_on else (orig_flags & ~BOS)
                st.rb[0, 3] = new_flags
                st.select(l, nb, scan_only=False)
                st.rb[0, 3] = orig_flags
            st.attend(l, nb, st.table_of[l], mode, early=False)
        return layer


def cmd_check3b_pbos(a):
    import torch
    torch.set_grad_enabled(False)
    from experiments.gate5_stage1a_engine import Engine
    c.frozen_protocol()
    c.lease_env()
    c.checkpoint()
    model = a.model
    out_path = c.RUNS / f"check3b_pbos_{model}.json"
    rows, _, rsha = co.load_ruler32k_dev26(model)
    tok = load_tokenizer(model)
    w = load_weights(model)
    need = max(len(r["ids"]) + r["budget"] for r in rows)
    e1 = Engine(w, 1, cap=-(-need // 32) * 32 + 32, masks=False, keep=1.0)
    results = {}
    with torch.inference_mode():
        for label, arm in (
            ("bos_on", m.StableTracked("a4b:c2:r4", 0.95, k_min=a.k_min, bos_mode="on")),
            ("bos_off", m.StableTracked("a4b:c2:r4", 0.95, k_min=a.k_min, bos_mode="off")),
            ("pbos_gate_0.10", PBosLayerGatedStable("a4b:c2:r4", 0.95, k_min=a.k_min, threshold=0.10)),
        ):
            c.checkpoint()
            arm.name = f"check3b_{label}"
            rec = run_engine_cohort(e1, tok, model, rows, arm, "ruler", f"check3b_{label}")
            if isinstance(arm, PBosLayerGatedStable) and arm.pbos_log:
                rec["pbos_summary"] = dict(
                    observations=len(arm.pbos_log),
                    frac_layers_gated_on=round(mean(x["gate_on"] for x in arm.pbos_log), 4),
                    frac_heads_above_010=round(mean(x["frac_heads_above"] for x in arm.pbos_log), 4),
                    mean_pbos=round(mean(x["mean_pbos"] for x in arm.pbos_log), 6),
                    max_pbos=round(max(x["layer_max"] for x in arm.pbos_log), 6),
                )
            results[label] = rec
            print(f"[check3b] {model} {label:16s} acc={rec['summary']['accuracy']:6.2f} "
                  f"N/C={rec['summary']['N_over_C']:5.2f} pbos={rec.get('pbos_summary')}", flush=True)
    c.write_public(out_path, c.scrub_paths(dict(
        gate=c.GATE, decision=c.DECISION, stage="check3b_pbos", model=model, k_min=a.k_min,
        render_sha256=rsha, results=results, utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
        **c.host_identity(), **c.git_identity(),
    )), exist_ok=True)


# ------------------------------------------------------------------------------------------------ Check 4: Batch-sync refresh
def cmd_check4_sync(a):
    """Compare unsync vs sync_align_ongoing vs sync_defer_to_phase on:
    (1) ruler32k_dev26 accuracy (B=8 slots)
    (2) locked-1755 MHz live 8x32K decode speed (0 timed captures, paced + continuous, identical to Stage 1A cmd_live)."""
    import torch
    from experiments import gate5_stage1a_bench as b
    from experiments import gate5_stage1a_engine as en
    model = a.model
    c.frozen_protocol()
    c.lease_env()
    c.checkpoint()
    out_path = c.RUNS / f"check4_sync_{model}.json"
    tok = load_tokenizer(model)
    rows, _, rsha = co.load_ruler32k_dev26(model)
    prompts, psha = co.load_live32k(model)

    class TimedEngine(en.Engine):
        gpu, kinds, paced, busy, rested = 0., None, False, 0., 0.

        def execute(self, variant, n):
            if self.paced and self.busy > b.BURST:
                t0 = time.perf_counter()
                time.sleep(b.GAP)
                self.rested, self.busy = self.rested + time.perf_counter() - t0, 0.
            graph = self.cache[self.graph_key(variant, n)]
            ev0, ev1 = self.events
            ev0.record()
            graph.replay()
            ev1.record()
            torch.cuda.synchronize()
            ms = ev0.elapsed_time(ev1)
            self.gpu, self.busy = self.gpu + ms, self.busy + ms
            key = (*variant, n)
            k = self.kinds.setdefault(key, [0, 0.])
            k[0], k[1] = k[0] + 1, k[1] + ms

    c.frozen_protocol()
    c.lease_env()
    c.checkpoint()
    w = load_weights(model)
    # Part 1: RULER-32K dev26 accuracy (B=8 slots, untimed)
    need = max(len(r["ids"]) + r["budget"] for r in rows)
    e_acc = en.Engine(w, 8, cap=-(-need // 32) * 32 + 32, masks=False, keep=0.1)
    sync_arms = [
        ("native_dense", en.Dense()),
        ("unsync_r4", m.StableTracked("a4b:c2:r4", 0.95, k_min=a.k_min)),
        ("sync_align_a2", m.BatchSyncStable("a4b:c2:r4", 0.95, k_min=a.k_min, sync_mode="align_ongoing", period=4, min_age=2)),
        ("sync_align_a1", m.BatchSyncStable("a4b:c2:r4", 0.95, k_min=a.k_min, sync_mode="align_ongoing", period=4, min_age=1)),
        ("sync_defer_a2", m.BatchSyncStable("a4b:c2:r4", 0.95, k_min=a.k_min, sync_mode="defer_to_phase", period=4, min_age=2)),
    ]
    acc_results = {}
    with torch.inference_mode():
        for label, arm in sync_arms:
            c.checkpoint()
            arm.name = label
            rec = run_engine_cohort(e_acc, tok, model, rows, arm, "ruler", f"check4_acc_{label}")
            acc_results[label] = rec
            sel_f = rec["stats"]["select_pass_frac"] if rec["stats"] else 0.0
            print(f"[check4_acc] {model} {label:16s} acc={rec['summary']['accuracy']:6.2f} "
                  f"N/C={rec['summary']['N_over_C']:5.2f} sel_pass={100*sel_f:5.1f}%", flush=True)
    for _, _a in sync_arms:
        _a.e = None
    e_acc.arms.clear()
    e_acc.arm = None
    del arm, _a, e_acc, sync_arms
    b.free()

    # Part 2: Locked-1755 MHz live 8x32K decode timing (0 timed captures, paced + continuous)
    with b.session(f"s1b_sync_{model}") as (gate, clk, pt):
        batch, length, tokens = 8, 32768, a.tokens
        e = TimedEngine(w, batch, length + tokens, keep=0.1)
        e.events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        groups = [prompts[i:i + batch] for i in range(0, min(len(prompts), a.groups * batch) // batch * batch, batch)]
        live_arms = [
            en.Dense(),
            m.StableTracked("a4b:c2:r4", 0.95, k_min=a.k_min),
            m.BatchSyncStable("a4b:c2:r4", 0.95, k_min=a.k_min, sync_mode="align_ongoing", period=4, min_age=2),
            m.BatchSyncStable("a4b:c2:r4", 0.95, k_min=a.k_min, sync_mode="align_ongoing", period=4, min_age=1),
            m.BatchSyncStable("a4b:c2:r4", 0.95, k_min=a.k_min, sync_mode="defer_to_phase", period=4, min_age=2),
        ]
        live_arms[0].name = "native_dense"
        live_arms[1].name = "unsync_r4"
        live_arms[2].name = "sync_align_a2"
        live_arms[3].name = "sync_align_a1"
        live_arms[4].name = "sync_defer_a2"
        for arm in live_arms:
            e.use(arm)
        runs = []
        for gi, group in enumerate(groups):
            reqs = [en.Request(f"{gi}:{i}", p[-length:], tokens) for i, p in enumerate(group)]
            for rep in range(a.repeats + 1):
                for arm in live_arms if rep % 2 else live_arms[::-1]:
                    c.checkpoint()
                    if hasattr(arm, "reset_sync"):
                        arm.reset_sync()
                    elif hasattr(arm, "reset_stats"):
                        arm.reset_stats()
                    e.gpu, e.kinds, e.paced, e.busy, e.rested = 0., {}, bool(rep % 2), 0., 0.
                    if e.paced:
                        time.sleep(1.0)
                    for q in reqs:
                        q.reset()
                    before, w0 = gate.snapshot(), time.monotonic()
                    r = e.run(reqs, arm)
                    clkw = pt.clock_window(w0, time.monotonic())
                    assert gate.snapshot() == before, "graph capture inside timed live decode"
                    steps, wall = sum(sum(q.calls) for q in reqs), 1e3 * (r["seconds"] - e.rested)
                    if rep:
                        st = arm.summary_stats() if hasattr(arm, "summary_stats") else None
                        runs.append(dict(
                            arm=arm.name, group=gi, paced=e.paced, wall_ms=round(wall, 3), gpu_ms=round(e.gpu, 3),
                            live_over_gpu=round(wall / e.gpu, 4), passes=r["passes"], steps=steps,
                            blocks=sum(len(q.calls) for q in reqs), new_tokens=sum(len(q.tokens) for q in reqs),
                            select_pass_frac=round(st["select_pass_frac"], 4) if st else 0.0,
                            mean_active_requests=round(st["mean_active_requests"], 3) if st else None,
                            physical_skip=round(st["physical_skip"], 5) if st else 0.0,
                            min_mhz=int(clkw[:, 1].min()), max_power_w=round(float(clkw[:, 3].max() / 1e3), 1),
                        ))
        live_sum = b.live_summary(runs)
        for aname, info in live_sum.items():
            arm_runs = [r for r in runs if r["arm"] == aname and r["paced"]]
            info["select_pass_frac"] = round(mean(r["select_pass_frac"] for r in arm_runs), 4)
            info["mean_active_requests"] = round(mean(r["mean_active_requests"] for r in arm_runs if r["mean_active_requests"] is not None), 3) if any(r["mean_active_requests"] is not None for r in arm_runs) else None
            info["physical_skip"] = round(mean(r["physical_skip"] for r in arm_runs), 5)
            print(f"[check4_live] {model} {aname:16s} ms/req_step={info['ms_per_request_step']:.4f} "
                  f"eq_speedup={info['speedup_per_step']:.3f}x whole={info['speedup_wall']:.3f}x "
                  f"sel_pass={100*info['select_pass_frac']:5.1f}% min_mhz={info['min_mhz']}", flush=True)
        c.write_timed(out_path, clk, stage="check4_sync", model=model, k_min=a.k_min,
                      dev26_render_sha256=rsha, live32k_sha256=psha,
                      dev26_accuracy=acc_results, live_8x32k=dict(runs=runs, summary=live_sum))
        del e, live_arms
        b.free()
    c.finish_timed()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("check1_engine", "check1_audited", "check2_kmin", "check2_timing",
                                    "check3a_prompts", "check3b_pbos", "check4_sync"))
    ap.add_argument("--model", choices=("sdar", "llada"), required=True)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--arms", nargs="+", default=[])
    ap.add_argument("--k-min", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--groups", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    os.umask(0o077)
    c.bind_study()
    fn = dict(
        check1_engine=cmd_check1_engine, check1_audited=cmd_check1_audited,
        check2_kmin=cmd_check2_kmin, check2_timing=cmd_check2_timing,
        check3a_prompts=cmd_check3a_prompts, check3b_pbos=cmd_check3b_pbos,
        check4_sync=cmd_check4_sync,
    )[a.cmd]
    fn(a)
    print(f"done {a.cmd} {a.model} lease={c.lease_hours():.3f}h", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
