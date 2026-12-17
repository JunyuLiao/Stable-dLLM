"""Gate 2S-4 (D-070) DiffusionGemma-26B-A4B LongBench-v2 ``dg_lbv2_strat60`` live runner (Stage 0C smoke + Stages
1 / 2A / 2B / 3).

The Gate 2S-2 live runtime is reused UNCHANGED (``gate2s2_dg_runner.setup`` / ``install_runtime`` / ``build_worker`` /
``set_arm`` / ``request`` / ``public_record`` / ``warmup_row``). It provides the pinned interpreter + overlay,
``FA4_LOCAL_FIX=1`` / ``FIX_51994=1`` bound before the vLLM import (asserted), the native sampler and stopping,
canvas 256 and <= 48 calls per canvas. In-house arms use the Gate 3 ``ResidentPagedFA4`` consumer (``geo``: Policy113DG
+ ``select_principled_fast``; ``em:2``: Exact Mass ``uniformx:2``; ``prefix_budget(T, mandatory, S)``). SOTA arms use
``CountedSotaRoute``: an exact FP32 consumer over the 5 GLOBAL layers' gathered paged K / V with ``layer0 = 5``. This
is untimed algorithmic emulation; ``sota_emulation_allocation_retries`` is recorded and ``torch.cuda.empty_cache()``
runs after every SOTA request. ``gate2s4_common.bound_namespace`` re-points the runner's module-level ``c`` at this
study's paths / lease / cutoff; no Gate 2S-2 file is modified. Seed = the frozen historical LongBench-v2 503 law
(``rng_seed`` of the Gate 2S-2 row).

Stages (one vLLM build per process):

* ``smoke`` (Stage 0C, PIECEWISE, pre-freeze): item 0 ``allkept_fa4`` + ``geo@95`` must be bit-exact (output digest,
  N, C, T, per-canvas calls, finish) vs Gate 2S-2 Stage 5A item 0; then ``sota:flashblock@tau2`` (``qblock = R``) and
  ``sota:mage@paper_k1024_d5`` (``dense_layers=(5,)``: GLOBAL layer 5 dense on every call) on item 0 with 0 OOM, 0
  nonfinite and 0 retries;
* ``stage1`` (PIECEWISE): audit ``allkept_fa4`` / ``em:2`` / ``geo@90`` / ``geo@95`` on items 41..59, item-major;
* ``stage2a`` (FULL): locked 1755 MHz clean (``audit=False``) ``dense_full_fix51994`` on items 0..29 after the exposed
  ``gw-639`` warm-up (1024 tokens, discarded);
* ``stage2b`` (PIECEWISE): locked 1755 MHz clean ``dense_piecewise`` / ``em:2`` / ``geo@90`` / ``geo@95`` on items
  0..29, arm order counterbalanced per item (the Gate 2S-2 rule ``Random(1000003 (idx + 1) + len(panel))``), each arm
  warmed up on ``gw-639`` first. A clean request that captured / compiled / retried is discarded and replayed (<= 2
  replays, counted);
* ``stage3`` (PIECEWISE): audit of the 9 ``LB_SOTA9`` arms on items 0..59, item-major, monotone item-boundary guard
  at 9.25 h.

Records: public ``<stage dir>/dg_lbv2_strat60/<phase>/<arm>/records.jsonl`` (no prompts / gold / token IDs / text).
Private output ids go to ``private/shards/dg_lbv2_strat60/<phase>/<arm>/<item_key>.json``.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s4_common as c  # noqa: E402
from experiments import gate2s4_cohorts as co  # noqa: E402

STAGES = {
    "stage1": dict(mode="PIECEWISE", phase="audit", arms=c.STAGE1_ARMS, items=c.STAGE1_ITEMS, clean=False),
    "stage2a": dict(mode="FULL", phase="clean", arms=(c.DENSE_FULL,), items=c.CLEAN_ITEMS, clean=True),
    "stage2b": dict(mode="PIECEWISE", phase="clean", arms=c.STAGE2B_ARMS, items=c.CLEAN_ITEMS, clean=True),
    "stage3": dict(mode="PIECEWISE", phase="audit", arms=c.LB_SOTA9, items=c.STAGE3_ITEMS, clean=False),
}


def bound():
    from experiments import gate2s2_dg_runner as r
    if not getattr(r.c, "gate2s4", False):
        r.c = c.bound_namespace()
    return r


def counterbalanced(arms, idx):
    """Gate 2S-2 clean-order rule (``gate2s2_dg_runner.run_job``): per-item seeded shuffle."""
    order = list(arms)
    random.Random(1000003 * (idx + 1) + len(c.PANEL)).shuffle(order)
    return order


# ================================================================================================ guard
class ItemGuard:
    """Pre-registered monotone item-boundary guard: item i starts only while ``lease_now + c_item <= deadline_h``
    (``c_item`` = running mean of the measured per-item wall seconds over every pending arm of the process, seeded with
    ``init_s``); once refused the process stops, leaving a prefix. Public ``item_guard_<stage>.json``."""

    def __init__(self, path, *, deadline_h, init_s, clock=None):
        self.path = Path(path)
        self.clock = clock or c.lease_hours
        st = c.read(self.path) if self.path.exists() else {}
        self.stopped_at, self.decisions = st.get("stopped_at"), st.get("decisions", [])
        self.deadline_h = st.get("deadline_h", deadline_h)
        self.c_item, self.n = st.get("c_item_s", init_s), st.get("n", 0)

    def allow(self, idx):
        if self.stopped_at is not None:
            return False
        now = self.clock()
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
                                       rule=" ".join(ItemGuard.__doc__.split())), exist_ok=True)


# ================================================================================================ records
def public_record(r, stage, phase, arm, row, rec):
    out = r.public_record(c.PANEL, phase, arm.name, row, rec)
    acc = rec.get("accounting") or {}
    out.update(gate="2S-4", stage=stage, cohort_label=c.LABEL, mode=arm.mode, N_over_C=rec["N"] / max(rec["C"], 1),
               S_over_N_ms=1000 * (rec["S_seconds"] or 0.) / max(rec["N"], 1),
               timing="clean locked-clock pass (rt.audit = False)" if phase == "clean" else
               "instrumented audit pass (rt.audit = True); not a clean-timing claim")
    if acc:
        num, den = c.g2s2.effkv_parts(arm.name, acc)
        out["effkv_per_call"] = num / den if den else None
        if arm.kind == "sota":
            e = acc.get("eligible_rows") or 0.
            out["native_v_row_skip"] = 1 - acc["read_v_rows"] / e if e else 0.
            out["native_k_row_skip"] = 1 - acc["read_k_rows"] / e if e else 0.
        elif acc.get("eligible_tiles"):
            out["fa4_tile64_skip"] = 1 - acc["kept_tiles"] / acc["eligible_tiles"]
    return out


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


def one_request(r, worker, gate, row, tokens, arm, *, clean, log):
    """One native request; a clean request that captured / compiled / retried is discarded and replayed (<= 2)."""
    for attempt in range(3):
        before = gate.snapshot()
        rec, output, _ = r.request(worker, row, tokens, clean=clean, arm=arm, max_tokens=row["budget"],
                                   seed=int(row["rng_seed"]), record_maps=False)
        after = gate.snapshot()
        bad = before != after or any(rec[k] for k in ("captures_inside", "compiles_inside", "dynamo_stat_delta",
                                                       "allocation_retries"))
        if not clean or not bad:
            break
        log(f"clean replay discarded ({attempt}) {arm.name} #{row['_idx']}")
    else:
        raise ValueError("clean request repeatedly captured / compiled / retried")
    rec.update(gate_delta={k: after[k] - before[k] for k in before}, discarded_replays=attempt if clean else 0)
    if arm.kind == "sota" and arm.method == "blasst":
        rec["blasst_lambda"] = c.g2s2.blasst_lambda(arm.blasst_c, len(tokens) + rec["T"])
    return rec, output


# ================================================================================================ stage run
def run_stage(r, worker, gate, stage, rows, log, guard, stop_hours, lock):
    import torch
    from experiments.gate3_stage1 import locked_clocks
    spec = STAGES[stage]
    phase, arms = spec["phase"], list(spec["arms"])
    rows = [x for x in rows if x["_idx"] in spec["items"]]
    done = {a: set(c.own_records(stage, phase, a)) for a in arms}
    info = dict(stage=stage, phase=phase, arms=arms, started_utc=c.utc(), lease_hours_start=round(c.lease_hours(), 4),
                requests=0, skipped_done=0, guard_stop=None, warmup=[], items=[x["_idx"] for x in rows])
    with locked_clocks(lock if spec["clean"] else 0) as clk:
        info["clock"] = clk
        if spec["clean"]:
            wrow, wtok = r.warmup_row()
            for a in arms:
                c.checkpoint(stop_hours)
                arm = r.set_arm(worker, a)
                rec, _, _ = r.request(worker, wrow, wtok, clean=True, arm=arm, max_tokens=c.g2s2.WARM_TOKENS,
                                      seed=r.seed_of("dg_gw90k", wrow))
                info["warmup"].append(dict(arm=a, W_seconds=rec["W_seconds"], N=rec["N"], T=rec["T"],
                                           captures_inside=rec["captures_inside"],
                                           compiles_inside=rec["compiles_inside"], discarded=True))
                log(f"warmup gw-639 {a} W {rec['W_seconds']:.2f} N {rec['N']} T {rec['T']}")
        for row in rows:
            work = [a for a in arms if row["item_key"] not in done[a]]
            info["skipped_done"] += len(arms) - len(work)
            if not work:
                continue
            c.checkpoint(stop_hours)
            if guard is not None and not guard.allow(row["_idx"]):
                info["guard_stop"] = dict(at_idx=row["_idx"], lease_hours=round(c.lease_hours(), 4))
                log(f"guard stop {stage} at item {row['_idx']}")
                break
            t_item = time.perf_counter()
            tokens = co.tokens_of(row)
            assert len(tokens) == row["prompt_tokens"] and len(tokens) + row["budget"] + 512 <= 131072
            order = counterbalanced(work, row["_idx"]) if spec["clean"] else work
            for a in order:
                arm = r.set_arm(worker, a)
                rec, output = one_request(r, worker, gate, row, tokens, arm, clean=spec["clean"], log=log)
                rec["clean_order"] = order.index(a) if spec["clean"] else None
                c.write_private(c.shard_path(phase, a, row["item_key"]),
                                dict(output_ids=output, item_key=row["item_key"], arm=a, phase=phase))
                c.append_public(c.leaf(stage, phase, a) / "records.jsonl",
                                public_record(r, stage, phase, arm, row, rec))
                done[a].add(row["item_key"])
                info["requests"] += 1
                log(f"{stage} {a} #{row['_idx']} {row['length']} N {rec['N']} C {rec['C']} T {rec['T']} "
                    f"{rec['finish_reason']} W {rec['W_seconds']:.2f} S {rec['S_seconds'] or 0:.2f} "
                    f"nf {rec.get('nonfinite_layer_calls')} pk {rec['peak_allocated_gb']:.1f}G "
                    + (f"retry {rec.get('sota_emulation_allocation_retries', 0)}" if arm.kind == "sota" else
                       f"alloc_retry {rec['allocation_retries']} cap {rec['captures_inside']} "
                       f"cmp {rec['compiles_inside']}"))
                if arm.kind == "sota":
                    gc.collect()
                    torch.cuda.empty_cache()
            if guard is not None:
                guard.observe(time.perf_counter() - t_item)
    keys = {x["item_key"] for x in rows}
    info.update(finished_utc=c.utc(), lease_hours_end=round(c.lease_hours(), 4),
                complete={a: len(done[a] & keys) for a in arms}, planned=len(rows))
    return info


def cmd_run(args):
    os.umask(0o077)
    spec = STAGES[args.stage]
    protocol = c.read(c.PROTOCOL)
    assert protocol["status"] == "frozen", "run before the Gate 2S-4 protocol freeze"
    assert tuple(protocol["stages"][args.stage]["arms"]) == tuple(spec["arms"])
    c.sealed_guard(c.PANEL, *spec["arms"])
    rows = co.load()
    if args.limit:
        rows = rows[:args.limit]
    r = bound()
    binding = r.setup()
    import torch
    from scripts.llada_value_compile_gate import Gate
    tag = args.tag or args.stage
    n = 1
    while (c.RECEIPTS / tag).exists():                # a resumed / retried process keeps every earlier receipt
        n += 1
        tag = f"{args.tag or args.stage}_attempt{n:03d}"
    rdir = c.RECEIPTS / tag
    rdir.mkdir(parents=True, exist_ok=False)
    log = make_logger(tag)
    t0 = time.time()
    rec = dict(gate="2S-4", stage=args.stage, tag=tag, mode=spec["mode"], **c.git_identity(), started_utc=c.utc(),
               lease_hours_start=round(c.lease_hours(), 4), protocol_sha256=c.sha(c.PROTOCOL),
               fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX", "flash_fwd_sm90_inside_local_fix")},
               arms=list(spec["arms"]), arm_specs={a: c.Arm(a).describe() for a in spec["arms"]},
               items=[min(spec["items"]), max(spec["items"])], read_only=c.read_only_clean()["unchanged"])
    g = protocol["execution"]["guards"]
    guard = ItemGuard(c.stage_dir(args.stage) / f"item_guard_{args.stage}.json", deadline_h=g[args.stage],
                      init_s=protocol["execution"]["guard_init_s"][args.stage])
    status = "complete"
    with torch.inference_mode(), Gate() as gate:
        worker, runner, gqa = r.build_worker(spec["mode"])
        rec.update(build=dict(captures_after_build=worker.capture_count, seconds=round(time.time() - t0, 1),
                              receipt={k: v for k, v in worker.receipt.items() if k not in ("timing",)}),
                   gate_after_build=gate.snapshot())
        log(f"built {spec['mode']} in {time.time() - t0:.0f}s captures {worker.capture_count}")
        try:
            rec["job_info"] = run_stage(r, worker, gate, args.stage, rows, log, guard, args.stop_hours, args.lock)
        except TimeoutError as e:
            status = f"cutoff: {e}"
            log(status)
        rec["gate_final"] = gate.snapshot()
    if guard.stopped_at is not None:
        status = "guard_stop"
    rec.update(status=status, finished_utc=c.utc(), lease_hours_end=round(c.lease_hours(), 4),
               seconds=round(time.time() - t0, 1), sota_routes=sorted(r.STATE.get("routes", {})))
    c.write_public(rdir / "receipt.json", rec)
    keys = {x["item_key"] for x in rows if x["_idx"] in spec["items"]}
    for a in spec["arms"]:
        have = set(c.own_records(args.stage, spec["phase"], a)) & keys
        done = len(have) == len(keys)
        c.write_public(c.leaf(args.stage, spec["phase"], a) / ("final_complete.json" if done else "partial.json"),
                       dict(gate="2S-4", stage=args.stage, panel=c.PANEL, phase=spec["phase"], arm=a,
                            mode=spec["mode"], items_complete=len(have), items_planned=len(keys),
                            status="complete" if done else "partial", run_status=status, utc=c.utc(),
                            **c.git_identity()), exist_ok=True)
    log(f"process {tag} {status}")
    sys.stdout.flush()
    os._exit(0 if status in ("complete", "guard_stop") else 4)


# ================================================================================================ smoke (Stage 0C)
def cmd_smoke(args):
    """Pre-freeze item-0 smoke: bit-exact parity of ``allkept_fa4`` / ``geo@95`` vs Gate 2S-2 Stage 5A item 0, then
    the two SOTA shape / dense-layer checks (0 OOM, 0 nonfinite, 0 retries). Output digests only (never scored)."""
    os.umask(0o077)
    rows = co.load()
    row = rows[0]
    r = bound()
    binding = r.setup()
    import torch
    from scripts.llada_value_compile_gate import Gate
    out = c.S0 / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = dict(gate="2S-4", stage="0C_smoke", mode="PIECEWISE", **c.git_identity(), started_utc=c.utc(),
               lease_hours_start=round(c.lease_hours(), 4), item_key=row["item_key"], item_index=0,
               length=row["length"], prompt_tokens=row["prompt_tokens"], max_tokens=row["budget"],
               fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX", "flash_fwd_sm90_inside_local_fix")},
               label="previously examined LongBench-v2 strat60 item 0; output digests only (not scored)", cases=[])
    log = make_logger("s0_smoke")
    with torch.inference_mode(), Gate() as gate:
        worker, runner, gqa = r.build_worker("PIECEWISE")
        res["build"] = dict(seconds=round(time.time() - t0, 1), captures_after_build=worker.capture_count)
        log(f"built {res['build']}")
        tokens = co.tokens_of(row)
        for a in c.PARITY_ARMS + c.SMOKE_SOTA:
            arm = r.set_arm(worker, a)
            t = time.time()
            try:
                rec, output = one_request(r, worker, gate, row, tokens, arm, clean=False, log=log)
                acc = rec.get("accounting", {})
                case = dict(arm=a, ok=True, seconds=round(time.time() - t, 2),
                            **{k: rec[k] for k in ("N", "C", "T", "canvas_calls", "finish_reason", "output_sha256",
                                                   "W_seconds", "S_seconds", "peak_allocated_gb",
                                                   "allocation_retries", "captures_inside", "compiles_inside",
                                                   "prompt_tokens")},
                            sota_emulation_allocation_retries=rec.get("sota_emulation_allocation_retries"),
                            nonfinite_layer_calls=rec.get("nonfinite_layer_calls"))
                if a in c.PARITY_ARMS:
                    ref = c.g2s2_records("audit", a)[row["item_key"]]
                    case["parity_vs_gate2s2"] = dict(
                        fields=list(c.PARITY_FIELDS), bit_exact=c.same_trajectory(rec, ref),
                        mismatched=[f for f in c.PARITY_FIELDS if rec.get(f) != ref.get(f)],
                        accounting_equal={k: acc.get(k) == ref["accounting"].get(k)
                                          for k in ("kept_tiles", "eligible_tiles", "refresh_opt_tiles",
                                                    "refresh_layer_calls")})
                else:
                    case.update(dense_layer_calls=acc.get("dense_layer_calls"),
                                denoise_layer_calls=acc.get("denoise_layer_calls"),
                                last_layer_dense_calls=acc.get("last_layer_dense_calls"),
                                dense_layers=list(arm.dense_layers), describe=arm.describe())
                    if arm.dense_layers:
                        case["dense_layer5_verified"] = acc.get("dense_layer_calls", 0) >= rec["N"]
            except torch.cuda.OutOfMemoryError as e:
                case = dict(arm=a, ok=False, oom=True, error=str(e)[:200])
            except Exception as e:                                # noqa: BLE001 (recorded)
                import traceback
                traceback.print_exc()
                case = dict(arm=a, ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            res["cases"].append(case)
            log(json.dumps({k: v for k, v in case.items() if k not in ("describe", "canvas_calls")}))
            gc.collect()
            torch.cuda.empty_cache()
        res["gate_final"] = gate.snapshot()
    cases = {x["arm"]: x for x in res["cases"]}
    res["checks"] = dict(
        all_ok=all(x["ok"] for x in cases.values()),
        parity_allkept_fa4=bool(cases["allkept_fa4"].get("parity_vs_gate2s2", {}).get("bit_exact")),
        parity_geo95=bool(cases[c.GEO95].get("parity_vs_gate2s2", {}).get("bit_exact")),
        zero_nonfinite=all(x.get("nonfinite_layer_calls", 0) in (0, None) for x in cases.values() if x["ok"]),
        zero_oom=not any(x.get("oom") for x in cases.values()),
        zero_retries=all(not x.get("allocation_retries") and not x.get("sota_emulation_allocation_retries")
                         for x in cases.values() if x["ok"]),
        dense_layers5_verified=bool(cases["sota:mage@paper_k1024_d5"].get("dense_layer5_verified")),
        flashblock_qblock_r=bool(cases["sota:flashblock@tau2"].get("ok")) and "qblock = R" in
        json.dumps(cases["sota:flashblock@tau2"].get("describe", {})),
        fa4_local_fix=binding["FA4_LOCAL_FIX"] == "1" and binding["FIX_51994"] == "1")
    res.update(finished_utc=c.utc(), seconds=round(time.time() - t0, 1), lease_hours_end=round(c.lease_hours(), 4),
               passed=all(res["checks"].values()))
    c.write_public(out / "dg_smoke_piecewise.json", res, exist_ok=True)
    log(f"smoke passed {res['passed']} {json.dumps(res['checks'])}")
    sys.stdout.flush()
    os._exit(0 if res["passed"] else 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("stage", choices=tuple(STAGES))
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--tag", default="")
    s.add_argument("--lock", type=int, default=c.LOCK_MHZ)
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    sub.add_parser("smoke")
    args = ap.parse_args(argv)
    {"run": cmd_run, "smoke": cmd_smoke}[args.cmd](args)


if __name__ == "__main__":
    main()
