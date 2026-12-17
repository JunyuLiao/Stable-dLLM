"""Gate 2S-3 (D-068) DiffusionGemma-26B-A4B-it HumanEval 164/164 live runner (Stage 0C smoke, Stage 3).

The Gate 2S-2 live runtime is reused UNCHANGED (``gate2s2_dg_runner.setup`` / ``install_runtime`` / ``build_worker``
/ ``set_arm`` / ``request`` / ``accounting``): pinned interpreter + overlay, ``FA4_LOCAL_FIX=1`` / ``FIX_51994=1``
bound before the vLLM import (asserted), native sampler and stopping, canvas 256, <= 48 calls per canvas, Gate 3
``ResidentPagedFA4`` consumer for the in-house arms (``fast_policy_class`` = Policy113DG + ``select_principled_fast``
for ``geo``, Exact Mass ``uniformx:{1,2}`` for ``em``), and the SOTA path in which the 5 GLOBAL layers gather the
paged K / V into ``CountedSotaRoute`` (exact FP32 consumer, ``layer0 = 5``; untimed algorithmic emulation,
``sota_emulation_allocation_retries`` recorded; ``torch.cuda.empty_cache()`` after every SOTA request). ``bound()``
re-points the module-level ``c`` of ``gate2s2_dg_runner`` at a namespace copy of ``gate2s2_common`` whose paths,
lease clock, guards and arm resolution (``gate2s3_common.DGArm`` / ``make_sota_route``: the 17 HumanEval arms) are
this study's; no file of Gate 2S-2 is modified.

One vLLM build per process: ``FULL`` for ``dense_full_fix51994`` (Process 3A) and ONE ``PIECEWISE`` process for the
other 16 arms (Process 3B), item-major, resumable per (arm, item). Request: the frozen archive prompt tokens
(``enable_thinking=True``), ``max_tokens = 8192``, seed = the Gate 1.13 law (``GATE0_SEED_CONTEXT = "humaneval"``,
seed 42). Instrumented audit pass (not a clean-timing claim). Records: public
``stage3_dg/attempt001/dg_humaneval/<arm>/records.jsonl`` (no prompts / token IDs / text); private output ids
``private/shards/dg_humaneval/<arm>/<item_key>.json``.

Subcommands: ``smoke <FULL|PIECEWISE>`` (Stage 0C, item 0, pre-freeze) | ``run <FULL|PIECEWISE>``.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import types

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s3_common as c  # noqa: E402
from experiments import gate2s3_cohorts as co  # noqa: E402

PANEL = "dg_humaneval"
OUT = c.S3 / PANEL
SHARDS = c.PRIVATE / "shards" / PANEL


def bound_namespace():
    from experiments import gate2s2_common as g
    ns = types.ModuleType("gate2s3_bound_gate2s2_common")
    ns.__dict__.update({k: v for k, v in vars(g).items() if not k.startswith("__")})
    ns.__dict__.update(
        STUDY=c.STUDY, LEASE=c.LEASE, PRIVATE=c.PRIVATE, PRIVATE_CACHE=c.PRIVATE_CACHE, PROTOCOL=c.PROTOCOL,
        COHORTS=c.COHORTS, RENDERED=c.RENDERED, SHARDS=c.PRIVATE / "shards", S0=c.S0, S1=c.S1, S2=c.S2, S3=c.S3,
        S4=c.S3, S5=c.S3, FINAL=c.FINAL, QUEUE=c.QUEUE, TARGET_HOURS=c.TARGET_HOURS,
        WORKER_CUTOFF_HOURS=c.WORKER_CUTOFF_HOURS, HARD_CAP_HOURS=c.HARD_CAP_HOURS, sealed_guard=c.sealed_guard,
        checkpoint=c.checkpoint, lease_hours=c.lease_hours, bind_caches=lambda: c.bind_caches("dg_"),
        read_only_clean=c.read_only_clean, assert_read_only=c.assert_read_only, git_identity=c.git_identity,
        Arm=c.DGArm, make_sota_route=c.make_sota_route, setting_class=c.dg_setting_class,
        method_class=c.dg_method_class, G3_SELECTOR_ADOPTION=c.G3_SELECTOR_ADOPTION, DENSE_FULL=c.DENSE_FULL,
        DENSE_PW=c.DENSE_PW, PANELS=(PANEL,), gate2s3=True)
    return ns


def bound():
    from experiments import gate2s2_dg_runner as r
    if not getattr(r.c, "gate2s3", False):
        r.c = bound_namespace()
    os.environ["GATE0_SEED_CONTEXT"] = c.DG_SEED_CONTEXT
    return r, r.c


# ================================================================================================ guard
class ItemGuard:
    """Pre-registered monotone item-boundary guard (``gate2s1_runner.ItemGuard`` semantics): item i starts only while
    ``lease_now + c_item <= deadline_h`` (``c_item`` = running mean of the measured per-item wall seconds over every
    pending arm of the process; seeded with ``init_s``); once refused the process stops (prefix). Public
    ``item_guard_<mode>.json``."""

    def __init__(self, path, *, deadline_h, init_s):
        self.path = Path(path)
        st = c.read(self.path) if self.path.exists() else {}
        self.stopped_at, self.decisions = st.get("stopped_at"), st.get("decisions", [])
        self.deadline_h = st.get("deadline_h", deadline_h)
        self.c_item, self.n = st.get("c_item_s", init_s), st.get("n", 0)

    def allow(self, idx):
        if self.stopped_at is not None:
            return False
        now = c.lease_hours()
        proj = now + self.c_item / 3600
        ok = proj <= self.deadline_h and now < self.deadline_h
        self.decisions.append(dict(idx=idx, run=ok, projected_item_end_h=round(proj, 4), lease_h=round(now, 4)))
        if not ok:
            self.stopped_at = idx
        self.save()
        return ok

    def observe(self, seconds):
        self.c_item = (self.c_item * self.n + seconds) / (self.n + 1) if self.n else seconds
        self.n += 1
        self.save()

    def save(self):
        c.write_public(self.path, dict(stopped_at=self.stopped_at, decisions=self.decisions, c_item_s=self.c_item,
                                       n=self.n, deadline_h=self.deadline_h,
                                       rule=ItemGuard.__doc__.replace("\n", " ")), exist_ok=True)


# ================================================================================================ records
def public_record(arm, row, rec):
    acc = rec.get("accounting") or {}
    eff = c.effkv_per_call("dg", arm.name, acc) if acc else None
    out = dict(item_key=row["item_key"], idx=row["_idx"], panel=PANEL, cohort_label=c.LABEL, arm=arm.name,
               setting=c.dg_setting_class(arm.name), effkv_class=c.dg_method_class(arm.name), mode=arm.mode,
               input_sha256=row["input_sha256"], cap=row["budget"], utc=c.utc(),
               lease_hours=round(c.lease_hours(), 4), **{k: v for k, v in rec.items() if k != "canvas_calls"})
    out.update(canvas_calls=rec.get("canvas_calls"), N_over_C=rec["N"] / max(rec["C"], 1),
               eos=rec["finish_reason"] == "stop", at_cap=rec["finish_reason"] == "length",
               effkv_per_call=eff, effkv_per_canvas=None if eff is None else rec["N"] / max(rec["C"], 1) * eff,
               dense_equivalent=c.dense_equivalent("dg", arm.name, acc) if acc else None,
               S_over_N_ms=1000 * (rec["S_seconds"] or 0.) / max(rec["N"], 1),
               timing="instrumented audit pass (rt.audit = True); not a clean-timing claim")
    if arm.kind == "sota":
        e = acc.get("eligible_rows") or 0.
        out["native_v_row_skip"] = 1 - acc["read_v_rows"] / e if e else 0.
        out["native_k_row_skip"] = 1 - acc["read_k_rows"] / e if e else 0.
        if arm.method == "blasst":
            out["blasst_lambda"] = c.blasst_lambda(arm.blasst_c, rec["prompt_tokens"] + rec["T"])
    elif acc.get("eligible_tiles"):
        out["fa4_tile64_skip"] = 1 - acc["kept_tiles"] / acc["eligible_tiles"]
    return out


def done_keys(arm):
    return {r["item_key"] for r in c.load_jsonl(OUT / c.arm_dir(arm) / "records.jsonl")}


# ================================================================================================ run
def run_items(r, worker, gate, arms, rows, log, guard, stop_hours):
    import torch
    done = {a: done_keys(a) for a in arms}
    info = dict(started_utc=c.utc(), lease_hours_start=round(c.lease_hours(), 4), requests=0, skipped_done=0,
                guard_stop=None)
    for row in rows:
        work = [a for a in arms if row["item_key"] not in done[a]]
        info["skipped_done"] += len(arms) - len(work)
        if not work:
            continue
        c.checkpoint(stop_hours)
        if guard is not None and not guard.allow(row["_idx"]):
            info["guard_stop"] = dict(at_idx=row["_idx"], lease_hours=round(c.lease_hours(), 4))
            log(f"guard stop at item {row['_idx']}")
            break
        t_item = time.perf_counter()
        tokens = co.tokens_of(row)
        assert len(tokens) == row["prompt_tokens"] and len(tokens) + row["budget"] + 512 <= 131072
        for a in work:
            arm = r.set_arm(worker, a)
            before = gate.snapshot()
            rec, output, _ = r.request(worker, row, tokens, clean=False, arm=arm, max_tokens=row["budget"],
                                       seed=row["rng_seed"], record_maps=False)
            after = gate.snapshot()
            rec["gate_delta"] = {k: after[k] - before[k] for k in before}
            c.write_private(SHARDS / c.arm_dir(a) / f"{row['item_key']}.json",
                            dict(output_ids=output, item_key=row["item_key"], arm=a))
            c.append_public(OUT / c.arm_dir(a) / "records.jsonl", public_record(arm, row, rec))
            done[a].add(row["item_key"])
            info["requests"] += 1
            log(f"{a} #{row['_idx']} N {rec['N']} C {rec['C']} T {rec['T']} {rec['finish_reason']} "
                f"W {rec['W_seconds']:.2f} nf {rec.get('nonfinite_layer_calls')} "
                + (f"retry {rec.get('sota_emulation_allocation_retries', 0)}" if arm.kind == "sota" else
                   f"alloc_retry {rec['allocation_retries']}"))
            if arm.kind == "sota":
                gc.collect()
                torch.cuda.empty_cache()
        if guard is not None:
            guard.observe(time.perf_counter() - t_item)
    info.update(finished_utc=c.utc(), lease_hours_end=round(c.lease_hours(), 4),
                complete={a: len(done[a] & {x["item_key"] for x in rows}) for a in arms}, planned=len(rows))
    return info


def make_logger(tag):
    logd = c.PRIVATE / "logs"
    logd.mkdir(parents=True, exist_ok=True, mode=0o700)
    logp = logd / f"{tag}.log"

    def log(msg):
        line = f"[{c.utc()} {c.lease_hours():.3f}h] {msg}"
        print(line, flush=True)
        with logp.open("a") as f:
            f.write(line + "\n")
    return log


def cmd_run(args):
    os.umask(0o077)
    protocol = c.read(c.PROTOCOL)
    assert protocol["status"] == "frozen", "run before the Gate 2S-3 protocol freeze"
    planned = protocol["arms"]["dg"]
    assert tuple(planned) == c.DG_ARMS17
    arms = [a for a in planned if c.DGArm(a).mode == args.mode]
    if args.arms:
        assert set(args.arms) <= set(arms), args.arms
        arms = [a for a in arms if a in args.arms]
    c.sealed_guard(PANEL, *arms)
    rows = co.load_dg()
    if args.limit:
        rows = rows[:args.limit]
    r, ns = bound()
    binding = r.setup()
    import torch
    from scripts.llada_value_compile_gate import Gate
    tag = args.tag or f"stage3_{args.mode.lower()}"
    rdir = c.RECEIPTS / tag
    rdir.mkdir(parents=True, exist_ok=False)
    log = make_logger(tag)
    t0 = time.time()
    rec = dict(gate="2S-3", stage="3_dg", tag=tag, mode=args.mode, **c.git_identity(), started_utc=c.utc(),
               lease_hours_start=round(c.lease_hours(), 4), protocol_sha256=c.sha(c.PROTOCOL),
               fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX", "flash_fwd_sm90_inside_local_fix")},
               arms=arms, arm_specs={a: c.DGArm(a).describe() for a in arms}, items=len(rows),
               seed_context=os.environ.get("GATE0_SEED_CONTEXT"), read_only=c.read_only_clean()["unchanged"])
    guard = ItemGuard(OUT / f"item_guard_{args.mode.lower()}.json", deadline_h=protocol["execution"]["guards"]["dg"],
                      init_s=protocol["execution"]["guard_init_s"]["dg"] if args.mode == "PIECEWISE" else 3.0)
    status = "complete"
    with torch.inference_mode(), Gate() as gate:
        worker, runner, gqa = r.build_worker(args.mode)
        rec.update(build=dict(captures_after_build=worker.capture_count, seconds=round(time.time() - t0, 1),
                              receipt={k: v for k, v in worker.receipt.items() if k not in ("timing",)}),
                   gate_after_build=gate.snapshot())
        log(f"built {args.mode} in {time.time() - t0:.0f}s captures {worker.capture_count}")
        try:
            rec["job_info"] = run_items(r, worker, gate, arms, rows, log, guard, args.stop_hours)
        except TimeoutError as e:
            status = f"cutoff: {e}"
            log(status)
        rec["gate_final"] = gate.snapshot()
    if guard.stopped_at is not None:
        status = "guard_stop"
    rec.update(status=status, finished_utc=c.utc(), lease_hours_end=round(c.lease_hours(), 4),
               seconds=round(time.time() - t0, 1), sota_routes=sorted(r.STATE.get("routes", {})))
    c.write_public(rdir / "receipt.json", rec)
    for a in arms:
        have = done_keys(a) & {x["item_key"] for x in rows}
        done = len(have) == len(rows)
        c.write_public(OUT / c.arm_dir(a) / ("final_complete.json" if done else "partial.json"),
                       dict(gate="2S-3", panel=PANEL, arm=a, mode=args.mode, items_complete=len(have),
                            items_planned=len(rows), status="complete" if done else "partial", run_status=status,
                            utc=c.utc(), **c.git_identity()), exist_ok=True)
    log(f"process {tag} {status}")
    sys.stdout.flush()
    os._exit(0)


# ================================================================================================ smoke (Stage 0C)
def cmd_smoke(args):
    """Pre-freeze item-0 smoke (previously examined HumanEval item; output digests only, never scored): 0 nonfinite
    layer calls, 0 retries, ``dense_layers=(5,)`` executed on every denoising call of the ``*_d5`` arms (GLOBAL layer 5
    dense-layer events >= N), FA4_LOCAL_FIX=1 / FIX_51994=1 bound."""
    os.umask(0o077)
    arms = [a for a in (args.arms or c.DG_SMOKE) if c.DGArm(a).mode == args.mode]
    rows = co.load_dg()
    row = rows[0]
    r, ns = bound()
    binding = r.setup()
    import torch
    from scripts.llada_value_compile_gate import Gate
    out = c.S0 / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = dict(gate="2S-3", stage="0C_dg_smoke", mode=args.mode, **c.git_identity(), started_utc=c.utc(),
               lease_hours_start=round(c.lease_hours(), 4), item_key=row["item_key"], item_index=0,
               prompt_tokens=row["prompt_tokens"], max_tokens=row["budget"], rng_seed=row["rng_seed"],
               seed_context=os.environ.get("GATE0_SEED_CONTEXT"),
               fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX", "flash_fwd_sm90_inside_local_fix")},
               label="previously examined HumanEval item 0; output digests only (not scored)", cases=[])
    with torch.inference_mode(), Gate() as gate:
        worker, runner, gqa = r.build_worker(args.mode)
        res["build"] = dict(seconds=round(time.time() - t0, 1), captures_after_build=worker.capture_count)
        print("built", res["build"], flush=True)
        tokens = co.tokens_of(row)
        for a in arms:
            arm = r.set_arm(worker, a)
            t = time.time()
            try:
                rec, output, _ = r.request(worker, row, tokens, clean=False, arm=arm, max_tokens=row["budget"],
                                           seed=row["rng_seed"], record_maps=False)
                acc = rec.get("accounting", {})
                case = dict(arm=a, ok=True, seconds=round(time.time() - t, 2),
                            **{k: rec[k] for k in ("N", "C", "T", "finish_reason", "output_sha256", "W_seconds",
                                                   "S_seconds", "peak_allocated_gb", "allocation_retries",
                                                   "captures_inside", "compiles_inside", "prompt_tokens")},
                            sota_emulation_allocation_retries=rec.get("sota_emulation_allocation_retries"),
                            nonfinite_layer_calls=rec.get("nonfinite_layer_calls"),
                            effkv_per_call=c.effkv_per_call("dg", a, acc) if acc else None,
                            dense_equivalent=c.dense_equivalent("dg", a, acc) if acc else None)
                if arm.kind == "sota":
                    case.update(dense_layer_calls=acc.get("dense_layer_calls"),
                                denoise_layer_calls=acc.get("denoise_layer_calls"),
                                last_layer_dense_calls=acc.get("last_layer_dense_calls"),
                                dense_layers=list(arm.dense_layers))
                    if arm.dense_layers:
                        case["dense_layer5_verified"] = acc.get("dense_layer_calls", 0) >= rec["N"]
                    if arm.method == "blasst":
                        case["blasst_lambda"] = c.blasst_lambda(arm.blasst_c, rec["prompt_tokens"] + rec["T"])
                elif acc.get("eligible_tiles"):
                    case.update(kept_over_eligible=acc["kept_tiles"] / acc["eligible_tiles"],
                                refresh_opt_tiles=acc.get("refresh_opt_tiles"))
            except Exception as e:                                # noqa: BLE001 (recorded)
                import traceback
                traceback.print_exc()
                case = dict(arm=a, ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            res["cases"].append(case)
            print(json.dumps(case), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        res["gate_final"] = gate.snapshot()
    cases = res["cases"]
    res["checks"] = dict(
        all_ok=all(x["ok"] for x in cases),
        zero_nonfinite=all(x.get("nonfinite_layer_calls", 0) in (0, None) for x in cases if x["ok"]),
        zero_retries=all(not x.get("allocation_retries") and not x.get("sota_emulation_allocation_retries")
                         for x in cases if x["ok"]),
        dense_layers5_verified=all(x.get("dense_layer5_verified", True) for x in cases if x["ok"]),
        fa4_local_fix=binding["FA4_LOCAL_FIX"] == "1" and binding["FIX_51994"] == "1")
    res.update(finished_utc=c.utc(), seconds=round(time.time() - t0, 1), lease_hours_end=round(c.lease_hours(), 4),
               passed=all(res["checks"].values()))
    c.write_public(out / f"dg_smoke_{args.mode.lower()}.json", res, exist_ok=True)
    print("smoke passed", res["passed"], json.dumps(res["checks"]), flush=True)
    sys.stdout.flush()
    os._exit(0 if res["passed"] else 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("mode", choices=("FULL", "PIECEWISE"))
    s.add_argument("--arms", nargs="*", default=None)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--tag", default="")
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    s = sub.add_parser("smoke")
    s.add_argument("mode", choices=("FULL", "PIECEWISE"))
    s.add_argument("--arms", nargs="*", default=None)
    args = ap.parse_args(argv)
    {"run": cmd_run, "smoke": cmd_smoke}[args.cmd](args)


if __name__ == "__main__":
    main()
