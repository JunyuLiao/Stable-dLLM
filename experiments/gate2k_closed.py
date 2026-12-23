"""Gate 2K (D-099) closed-loop accuracy runs on SDAR-8B-Chat-b32 and LLaDA2.2-mini (previously examined items only).

``ruler``  selection variants of ``gate2k_arms`` at 95% prefix skip on RULER-32K, dev26 or the 130-item cohort of Gate 2A-2
           (C6b Ada-KV-style ranking, C3a exact BF16 keys, C5b masked-rows-only pooling and r = 1).
``code``   the locked method at 90% and 85% skip on the 65 LongBench v1 code items of SDAR (C5a).
``mage``   MAGE with a sparse first step on LLaDA HumanEval, reading as many K / V rows as the recorded dense-first-step arm
           ``sota:mage@nom50_d2`` (C6b).

Every run first reproduces recorded outputs of an earlier gate bit for bit (production arm on the first items) and stops if
it cannot. Outputs and gold stay in ``private/``. One GPU worker, resumable per (arm, item).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
import re
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2k_common as c  # noqa: E402

c.bind()
from experiments import gate2m_runner as gr  # noqa: E402

SKIP = .95
REF_DEV = c.REPO / "results/gate2m_motivation_ablation_20261217/stage4_m4/attempt001"
REF_130 = {"sdar": "stage1_sdar_32k", "llada": "stage2_llada_32k"}
MAGE_REF = c.REPO / "results/gate2s3_humaneval164_20261216/stage2_llada/attempt001/llada_humaneval/merged164"
MAGE_CALLS = 5085 / 1458                         # denoising calls per block of the recorded dense-first-step arm
LEVEL = re.compile(r"^(a4b:c2:r4|fix)@(\d\d)$")


def matched_tokens(start, k0, calls=MAGE_CALLS):
    """Prefix tokens per call so that ``calls`` sparse calls read what one dense call plus ``calls - 1`` calls of ``k0``
    tokens read."""
    k0 = min(k0, start)
    return min(start, int(round((start + (calls - 1) * k0) / calls)))


def parse_locked(name):
    """``a4b:c2:r4`` / ``fix`` at any two-digit skip level (the Gate 2J parser lists only its own levels)."""
    from experiments import gate2h_policy as gp
    m = LEVEL.match(name)
    if not m:
        raise ValueError(name)
    if m[1] == "fix":
        return gp.parse_spec(name)
    return dataclasses.replace(gp.parse_spec("a4b:c2:r4"), name=name, skip=int(m[2]) / 100)


def write_item(out, root, arm, idx, rec, shard):
    d = re.sub(r"[^A-Za-z0-9_.-]+", "_", arm)
    c.write_private(c.private_dir(root / d) / f"item_{idx:03d}.json", dict(shard, public=rec))
    c.append_public(out / d / "records.jsonl", rec)


def have(root, arm, idx):
    return (root / re.sub(r"[^A-Za-z0-9_.-]+", "_", arm) / f"item_{idx:03d}.json").exists()


# ================================================================================================ RULER variants
def run_variant(h, row, name, gold):
    """One native generation of a ``gate2k_arms`` variant (or ``native_dense`` / ``allkept_fa4``)."""
    from experiments import gate2k_arms as ka
    if name in ("native_dense", "allkept_fa4"):
        rec, res = gr.run_closed(h, row, name, gold)
        return rec, res
    route, arm = ka.build_route(h, name, SKIP)
    if h.model == "sdar":
        probe = gr.SdarProbe(route, None, prompt_len=len(row["ids"]))
        route.policy.mask_fn = lambda: probe.cur_ids == c.MASK_ID["sdar"]
        res = h.generate(row, probe)
    else:
        res = h.generate(row, route)
    acc, N, C = dict(res["accounting"]), res["N"], res["C"]
    elig = acc.get("eligible_tiles") or 0.
    rec = dict(item_key=c.g2m.item_key(h.model, row["id"]), idx=row["_idx"], task=row["task"], model=h.model, arm=name,
               score=gr.judge(res["text"], gold), T=len(res["tokens"]), N=N, C=C, N_over_C=N / max(C, 1),
               output_sha256=c.g2m.sha_text(json.dumps(res["tokens"])), skip_total=1 - acc["kept_tiles"] / elig if elig else None,
               optional_tiles=float(route.g22_opt), refresh_opt_tiles=float(route.g22_refresh_opt), eos=bool(res["finished"]),
               S_audit_seconds=res["seconds"], variant=arm.describe())
    return rec, res


def ruler_rows(model, cohort):
    if cohort == "dev26":
        rows, gold, sha = gr.dev26(model)
        ref = {r["item_key"]: r["output_sha256"] for r in c.load_jsonl(REF_DEV / model / "records.jsonl") if r["arm"] == "geo_full"}
        return rows, gold, sha, {c.g2m.item_key(model, r["id"]): ref.get(c.g2m.item_key(model, r["id"])) for r in rows}
    from experiments import gate2c_cap_ablation as g2c
    c.sealed_guard(g2c.COHORT, model)
    rows, sha = g2c.load_rows(model)
    rows = [dict(r, _idx=i, task=r.get("task") or r.get("task_base")) for i, r in enumerate(rows)]
    from experiments.gate2a1_common import read
    path = g2c.GATE2A2_COHORTS / f"{g2c.COHORT}.gold.json"
    ref = g2c.gate2a2_records(model, "geo:2:disc=fast@95")
    return rows, read(path), sha, {c.g2m.item_key(model, r["id"]): ref[i]["output_sha256"] for i, r in enumerate(rows)}


def cmd_ruler(args, log):
    import torch
    _, r21, _ = gr.bind()
    from experiments import gate2k_arms  # noqa: F401
    from experiments import gate2h_policy, gate2c_cap_ablation  # noqa: F401
    r21.STATE["model"] = args.model
    rows, gold, sha, ref = ruler_rows(args.model, args.cohort)
    h = gr.make_harness(args.model, rows)
    out, root = args.out / args.model, c.private_dir(c.PRIVATE / "shards" / c.run_key(args.out) / args.model)
    parity = []
    for row in rows[:args.limit] if args.limit else rows:
        idx, key = row["_idx"], c.g2m.item_key(args.model, row["id"])
        arms = (["geo_fp8"] if idx < args.parity and "geo_fp8" not in args.arms else []) + args.arms
        todo = [a for a in arms if not have(root, a, idx)]
        if not todo:
            continue
        c.checkpoint(args.stop_hours)
        pre, t0, line = h.prefill(row), time.perf_counter(), {}
        for a in todo:
            rec, res = run_variant(h, row, a, gold[row["id"]])
            rec.update(gate="2K", cohort=args.cohort, prefill_seconds=pre, lease_hours=round(c.lease_hours(), 4), item_key=key)
            if a == "geo_fp8" and ref.get(key):
                rec["bit_exact_vs_reference"] = rec["output_sha256"] == ref[key]
                parity.append(rec["bit_exact_vs_reference"])
            write_item(out, root, a, idx, rec, dict(item=row["id"], tokens=res["tokens"], text=res["text"]))
            line[a] = (round(rec["score"], 1), rec["N"], rec.get("bit_exact_vs_reference"))
            gr.release_gpu()
        log(f"{args.cohort} {args.model} #{idx} {row['task']} pre={pre:.1f}s arms={time.perf_counter() - t0:.1f}s "
            f"lease={c.lease_hours():.3f}h " + json.dumps(line))
        if len(parity) >= args.parity > 0 and not all(parity):
            raise SystemExit(f"production arm is not bit-exact against the earlier records: {parity}")
    return dict(render_sha256=sha, parity=parity, rmsnorm_pin=h.pin_receipt() if args.model == "sdar" else None)


# ================================================================================================ SDAR code
def cmd_code(args, log):
    import gc
    import torch
    assert args.model == "sdar"
    from experiments import gate2i_common as g2i
    from experiments import gate2i_runner as r2i
    from experiments import gate2j_cohorts as co
    from experiments import gate2j_runner as r2j                      # installs the Gate 2J parser; replaced below
    from experiments import gate2i_policy as gp
    base_parse = gp.parse
    gp.parse = lambda name: parse_locked(name) if LEVEL.match(name) else base_parse(name)
    rows = [r for r in co.load_lbv1("sdar") if r["task"] in ("lcc", "repobench-p")]
    assert len(rows) == 65
    refs = {}
    for a in ("a4b:c2:r4", "fix@95"):
        p = c.REPO / f"results/gate2j_fusion_opt_confirm_20261222/stage2_confirm/attempt001/sdar_lbv1_unseen/{r2j.arm_dir(a)}/records.jsonl"
        refs[a] = {r["idx"]: r["output_sha256"] for r in c.load_jsonl(p)}
    g2i.rebind_gate2e(c.sealed_guard)
    from experiments import gate2e_runner as r2e
    _, r21, r22 = r2e.bind()
    r21.STATE["model"] = "sdar"
    h = r22.make_harness(r21, "sdar", rows, c.STUDY)
    mask_ref = [None]
    r2i.install_mask_hooks(h, mask_ref)
    judge = lambda row, text: (co.lbv1_score(row["task"], text, row["_gold"]), None)
    out, root, parity = args.out / "sdar", c.private_dir(c.PRIVATE / "shards" / c.run_key(args.out) / "sdar"), []
    for pos, row in enumerate(rows[:args.limit] if args.limit else rows):
        arms = (["a4b:c2:r4"] if pos < args.parity else []) + args.arms
        todo = [a for a in arms if not have(root, a, row["_idx"])]
        if not todo:
            continue
        c.checkpoint(args.stop_hours)
        pre, line = h.prefill(row), {}
        for a in todo:
            rec, shard = r2i.run_arm(h, r21, r22, row, a, judge, pre, "sdar_lbv1_code", mask_ref)
            rec.update(gate="2K", prompt_tokens=len(row["ids"]))
            if a in refs and row["_idx"] in refs[a]:
                rec["bit_exact_vs_reference"] = rec["output_sha256"] == refs[a][row["_idx"]]
                parity.append(rec["bit_exact_vs_reference"])
            write_item(out, root, a, row["_idx"], rec, {k: v for k, v in shard.items() if k != "public"})
            line[a] = (round(rec["score"], 1), rec["N"], rec["C"], rec["T"], rec.get("bit_exact_vs_reference"))
            gc.collect()
            torch.cuda.empty_cache()
        log(f"code #{row['_idx']} {row['task']} P={len(row['ids'])} lease={c.lease_hours():.3f}h " + json.dumps(line))
        if parity and not all(parity):
            raise SystemExit(f"locked arm is not bit-exact against the Gate 2J records: {parity}")
    return dict(parity=parity, rmsnorm_pin=h.pin_receipt())


# ================================================================================================ MAGE first step
def sparse_first_mage(k0_tiles):
    """MAGE whose first call is already sparse, with the row budget of ``matched_tokens`` on every call."""
    from experiments import gate1_15_sota as S

    class MageSparseFirst(S.Mage):
        name = "mage"

        def call(self, ctx):
            if ctx.call == 1:
                self.k_tokens = matched_tokens(ctx.start, ctx.budget_tiles * S.TILE)
                self.masks[ctx.layer] = self.select(ctx).repeat_interleave(ctx.G, 0)[:, None, :]
            mask = self.masks[ctx.layer]
            out, lse, _ = S.exact_attention(ctx.q, ctx.k, ctx.v, ctx.scale, keep=mask, qblock=ctx.R)
            return out, lse, "sparse", mask, mask
    return MageSparseFirst()


def cmd_mage(args, log):
    import gc
    import torch
    assert args.model == "llada"
    from experiments import gate2s1_common as g1
    from experiments import gate2s3_runner as r3
    from experiments import gate2s3_common as c3
    for k in ("STUDY", "LEASE", "PRIVATE", "PRIVATE_CACHE"):
        setattr(c3, k, getattr(c, k))
    c3.lease_hours, c3.checkpoint, c3.lease_env, c3.bind_caches = c.lease_hours, c.checkpoint, c.lease_env, c.bind_caches
    c3.sealed_guard, c3.read_only_clean = c.sealed_guard, c.read_only_clean
    from experiments import gate1_15_sota, gate1_bvsa_selectors, gate2a2_ruler_runner, gate2a2_common  # noqa: F401
    make0, flag = g1.make_method, dict(on=False)
    g1.make_method = lambda arm: g1.DensePrefixLayers(sparse_first_mage(None), (0, 1)) if flag["on"] else make0(arm)
    out, root = args.out / "llada", c.private_dir(c.PRIVATE / "shards" / c.run_key(args.out) / "llada")
    r, ns, r21, h, rows = r3.setup("llada", out)
    ref = {x["idx"]: x for x in c.load_jsonl(MAGE_REF / "sota_mage-nom50_d2/records.jsonl")}
    names, parity = {"mage_dense_first": "sota:mage@nom50_d2", "mage_sparse_first_matched": "sota:mage@nom50_d2"}, []
    for row in rows[:args.limit] if args.limit else rows:
        idx = row["_idx"]
        arms = (["mage_dense_first"] if idx < args.parity else []) + ["mage_sparse_first_matched"]
        todo = [a for a in arms if not have(root, a, idx)]
        if not todo:
            continue
        c.checkpoint(args.stop_hours)
        pre, line = h.prefill(row), {}
        for a in todo:
            flag["on"] = a == "mage_sparse_first_matched"
            arm = ns.Arm(names[a], "llada")
            route = r.make_route(h, r21, arm, audit=True)
            res = h.generate(row, route)
            acc = r.accounting(h, arm, route, res)
            rec = dict(item_key=ref[idx]["item_key"], idx=idx, arm=a, model="llada", gate="2K", N=res["N"], C=res["C"], T=len(res["tokens"]),
                       output_sha256=c.g2m.sha_text(json.dumps(res["tokens"])), accounting=acc, S_audit_seconds=res["seconds"],
                       row_skip=1 - acc["read_v_rows"] / acc["eligible_rows"], lease_hours=round(c.lease_hours(), 4))
            if a == "mage_dense_first":
                rec["bit_exact_vs_reference"] = rec["output_sha256"] == ref[idx]["output_sha256"]
                parity.append(rec["bit_exact_vs_reference"])
            write_item(out, root, a, idx, rec, dict(item=row["id"], tokens=res["tokens"], text=res["text"]))
            line[a] = (rec["N"], rec["C"], rec["T"], round(rec["row_skip"], 3), rec.get("bit_exact_vs_reference"))
            gc.collect()
            torch.cuda.empty_cache()
        if idx % 8 == 0 or idx < 3:
            log(f"mage #{idx} lease={c.lease_hours():.3f}h " + json.dumps(line))
        if parity and not all(parity):
            raise SystemExit(f"recorded MAGE arm is not reproduced: {parity}")
    return dict(parity=parity, matched_calls_per_block=MAGE_CALLS)


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("ruler", "code", "mage"))
    ap.add_argument("--model", choices=("sdar", "llada"), required=True)
    ap.add_argument("--cohort", choices=("dev26", "n130"), default="dev26")
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--out", required=True, help="directory under the study, e.g. stage1/adakv_fm_dev26")
    ap.add_argument("--parity", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    args = ap.parse_args(argv)
    os.umask(0o077)
    args.out = (c.STUDY / args.out).resolve()
    assert args.out.is_relative_to(c.STUDY)
    c.frozen_protocol()
    c.sealed_guard(args.out.relative_to(c.STUDY), args.cohort, *args.arms)
    c.checkpoint(args.stop_hours)
    c.lease_env()
    import torch
    torch.set_grad_enabled(False)
    from scripts.llada_value_compile_gate import Gate

    def log(msg):
        print(f"[{c.utc()}] {msg}", flush=True)
    status, info, snap, t0 = "complete", {}, None, time.time()
    try:
        with Gate() as gate:
            info = dict(ruler=cmd_ruler, code=cmd_code, mage=cmd_mage)[args.cmd](args, log)
            snap = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
    c.write_public(c.RECEIPTS / f"closed_{args.cmd}_{args.model}_{int(time.time())}.json", c.scrub_paths(dict(
        gate="2K", command=args.cmd, model=args.model, cohort=args.cohort, arms=args.arms, out=c.rel(args.out), status=status,
        seconds=round(time.time() - t0, 1), utc=c.utc(), lease_hours=round(c.lease_hours(), 4), gate_cumulative=snap,
        read_only=c.read_only_clean(), **info, **c.git_identity())))
    log(f"done {args.cmd} {args.model} {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


if __name__ == "__main__":
    main()
