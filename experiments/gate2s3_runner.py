"""Gate 2S-3 (D-068) SDAR / LLaDA HumanEval completion runner (Stages 0C parity, 1, 2) and read-only merge.

The Gate 2S-1 item-major shared-prefill machinery is reused UNCHANGED: ``gate2s1_runner`` (``run_items``,
``make_harness``, ``make_route``, ``accounting``, ``public_record``, ``finalize``, ``ItemGuard``) and, through its
``bind``, the Gate 2A-1 harness classes (SDAR under the Gate 1.16 flash_attn Triton RMSNorm ``num_warps`` pin; LLaDA
after ``preimport_all()``). ``bound()`` re-points the module-level ``c`` of ``gate2s1_runner`` (and therefore of
``gate2a1_longbench_runner``) at a namespace copy of ``gate2s1_common`` whose study paths, lease clock, cutoffs,
read-only and sealed guards are this study's (runtime attribute binding only; no file is modified). Arm resolution,
SOTA constructors, ``CountedSotaRoute``, BLASST constants and the public item keys stay the frozen Gate 2S-1 ones, so
every new record pairs with the frozen Gate 2S-1 records by key. Harness capacity = the full 164-item cohort (the
Gate 2S-1 reference capacity), required for bit-exact cross-session parity.

Subcommands:

* ``parity <model>`` (Stage 0C, pre-freeze): item 0 x (``native_dense``, ``geo:2:disc=fast@50``,
  ``sota:allkept_exact``) vs the frozen Gate 2S-1 output digest / N / C / T;
* ``run <model>`` (Stages 1 / 2, frozen protocol): in-process parity re-check, then items ``prefix..163`` x 16 arms
  with resumable shards ``<out>/private/shards/<arm>/item_<idx>.json`` and sanitized ``<out>/<arm>/records.jsonl``;
  pre-registered ``ItemGuard``;
* ``merge <model>`` (CPU): Gate 2S-1 records ``0..prefix-1`` (read-only) + Gate 2S-3 records ``prefix..163`` ->
  ``<out>/merged164/<arm>/records.jsonl`` (exact 164 keys = the cohort manifest order, 0 missing, 0 duplicates).
"""
import argparse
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

PANEL = {"sdar": "sdar_humaneval", "llada": "llada_humaneval"}
OUT = {"sdar": c.S1 / "sdar_humaneval", "llada": c.S2 / "llada_humaneval"}
OVERRIDES = ("STUDY", "LEASE", "PRIVATE", "PRIVATE_CACHE", "PROTOCOL_DIR", "PROTOCOL", "S0", "FINAL", "QUEUE",
             "WORKER_CUTOFF_HOURS", "HARD_CAP_HOURS", "TARGET_HOURS", "lease_hours", "checkpoint", "bind_caches",
             "lease_env", "sealed_guard", "read_only_clean", "assert_read_only", "git_identity")


def bound_namespace():
    """Namespace copy of ``gate2s1_common`` with this study's paths / clock / guards (``COHORTS`` and ``RENDERED``
    keep pointing at the frozen Gate 2S-1 renders, read by ``gate2s1_runner.humaneval_rows`` read-only)."""
    from experiments import gate2s1_common as g
    ns = types.ModuleType("gate2s3_bound_gate2s1_common")
    ns.__dict__.update({k: v for k, v in vars(g).items() if not k.startswith("__")})
    for k in OVERRIDES:
        setattr(ns, k, getattr(c, k))
    ns.S1, ns.S2, ns.S3 = c.S1, c.S2, c.S3
    ns.PANEL_OUT = dict(g.PANEL_OUT, sdar_humaneval=OUT["sdar"], llada_humaneval=OUT["llada"])
    ns.gate2s3 = True
    return ns


def bound():
    from experiments import gate2s1_runner as r
    if not getattr(r.c, "gate2s3", False):
        r.c = bound_namespace()
    return r, r.c


# ================================================================================================ parity
def parity(h, r21, r, model, row, out_path):
    """Item-0 bit-exact parity vs the frozen Gate 2S-1 records (output token digest, N, C, T)."""
    recs = {}
    h.prefill(row)
    for name in c.PARITY_ARMS:
        arm = r.c.Arm(name, h.model)
        route = r.make_route(h, r21, arm, audit=True)
        res = h.generate(row, route)
        ref = co.gate2s1_records(model, name).get(row["_idx"])
        got = c.sha_text(json.dumps(res["tokens"]))
        recs[name] = dict(output_sha256=got, reference_sha256=ref and ref["output_sha256"], N=res["N"], C=res["C"],
                          T=len(res["tokens"]), reference_N=ref and ref["N"], reference_C=ref and ref["C"],
                          reference_T=ref and ref["T"], reference_found=ref is not None,
                          bit_exact=bool(ref and ref["output_sha256"] == got and ref["N"] == res["N"] and
                                         ref["C"] == res["C"] and ref["T"] == len(res["tokens"])))
    rec = dict(gate="2S-3", stage="0C_parity", panel=PANEL[model], model=model, item_key=c.item_key(row["id"]),
               item_index=row["_idx"], utc=c.utc(), lease_hours=round(c.lease_hours(), 4), **c.git_identity(),
               reference="frozen Gate 2S-1 stage3_humaneval records (read-only)", arms=recs,
               capacity_rows=c.N_ITEMS, passed=all(v["bit_exact"] for v in recs.values()))
    if model == "sdar":
        rec["rmsnorm_pin"] = h.pin_receipt()
        rec["rmsnorm_pin_active"] = bool(rec["rmsnorm_pin"].get("active"))
        rec["passed"] = rec["passed"] and rec["rmsnorm_pin_active"]
    c.write_public(out_path, rec, exist_ok=True)
    print("parity", model, json.dumps({k: v["bit_exact"] for k, v in recs.items()}), flush=True)
    return rec


def setup(model, out):
    os.umask(0o077)
    c.sealed_guard(PANEL[model], out)
    r, ns = bound()
    ns.lease_env()
    import torch
    torch.set_grad_enabled(False)
    r21 = r.bind()
    assert r21.c is ns, "Gate 2A-1 harness not bound to the Gate 2S-3 namespace"
    r21.STATE["model"] = model
    cap_rows = co.gate2s1_rows(model)                                   # the Gate 2S-1 reference capacity
    out.mkdir(parents=True, exist_ok=True)
    c.private_dir(out / "private")
    h = r.make_harness(r21, model, cap_rows, out)
    return r, ns, r21, h, cap_rows


def cmd_parity(args):
    model = args.model
    out = c.S0 / "parity"
    r, ns, r21, h, rows = setup(model, out)
    from scripts.llada_value_compile_gate import Gate
    with Gate() as gate:
        rec = parity(h, r21, r, model, rows[0], out / f"parity_{model}_humaneval.json")
        snap = gate.snapshot()
    rec["gate_cumulative"] = snap
    c.write_public(out / f"parity_{model}_humaneval.json", rec, exist_ok=True)
    if not rec["passed"]:
        raise SystemExit(f"parity FAILED for {model}")


# ================================================================================================ run
def cmd_run(args):
    model = args.model
    out = Path(args.out).resolve() if args.out else OUT[model]
    assert out.is_relative_to(c.STUDY)
    protocol = c.read(c.PROTOCOL)
    assert protocol.get("status") == "frozen", "Gate 2S-3 runs require the frozen protocol"
    names = list(protocol["arms"][model])
    assert tuple(names) == c.SDAR_LLADA_ARMS
    c.checkpoint(args.stop_hours)
    r, ns, r21, h, cap_rows = setup(model, out)
    prefix = c.GATE2S1_PREFIX[model]
    rows = [row for row in cap_rows if row["_idx"] >= prefix]
    assert [row["_idx"] for row in rows] == list(range(prefix, c.N_ITEMS))
    if args.limit:
        rows = rows[:args.limit]
    bl = {m: {k: protocol["blasst"][m][k] for k in ("c95", "c90", "c70", "c50")} for m in ("sdar", "llada")}
    arms = [ns.Arm(a, model, bl) for a in names]
    from scripts.llada_value_compile_gate import Gate
    meta = dict(gate="2S-3", panel=PANEL[model], model=model, cohort_label=c.LABEL,
                protocol_sha256=c.sha(c.PROTOCOL), gate3=h.gate3,
                rmsnorm_pin=h.pin_receipt() if model == "sdar" else None,
                read_only=c.read_only_clean()["unchanged"], arms={a.name: a.describe() for a in arms},
                capacity_rows=len(cap_rows), items_planned=[prefix, c.N_ITEMS - 1],
                merge_source=f"Gate 2S-1 indices 0..{prefix - 1} (read-only)")
    c.write_public(out / f"binding_{int(time.time())}.json", dict(meta, rows=len(rows), started_utc=c.utc(),
                                                                  lease_hours=round(c.lease_hours(), 4)))
    pr = parity(h, r21, r, model, cap_rows[0], out / "parity_in_process.json")
    if not pr["passed"]:
        raise SystemExit(f"in-process parity FAILED for {model}: {json.dumps(pr['arms'])}")
    guard = r.ItemGuard(out, deadline_h=protocol["execution"]["guards"][model],
                        init_s=protocol["execution"]["guard_init_s"][model])
    status = "complete"
    try:
        with Gate() as gate:
            r.run_items(h, r21, rows, arms, out, PANEL[model], stop_hours=args.stop_hours, judge=None, guard=guard,
                        label=PANEL[model])
            meta["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
    if guard.stopped_at is not None:
        status = "guard_stop"
    if model == "sdar":
        meta["rmsnorm_pin"] = h.pin_receipt()
    st = r.finalize(out, arms, rows, dict(meta, run_status=status))
    print("run", model, status, json.dumps({k: v["items"] for k, v in st.items()}), flush=True)


# ================================================================================================ merge (CPU)
def merge(model, out=None):
    out = Path(out or OUT[model])
    prefix = c.GATE2S1_PREFIX[model]
    keys = c.read(c.COHORTS / "cohort_manifest.json")["cohorts"][f"humaneval.{model}"]["order_item_keys"]
    assert len(keys) == c.N_ITEMS == len(set(keys))
    summary = {}
    for arm in c.SDAR_LLADA_ARMS:
        old = co.gate2s1_records(model, arm)
        new = {}
        for rec in c.load_jsonl(out / c.arm_dir(arm) / "records.jsonl"):
            assert rec["idx"] not in new, (model, arm, "duplicate new record", rec["idx"])
            new[rec["idx"]] = rec
        assert set(old) == set(range(prefix)), (model, arm, "Gate 2S-1 prefix")
        assert not set(new) & set(old), (model, arm, "overlap")
        merged = []
        for i in range(c.N_ITEMS):
            rec = old.get(i) or new.get(i)
            if rec is None:
                continue
            assert rec["item_key"] == keys[i] and rec["arm"] == arm, (model, arm, i)
            merged.append(dict(rec, idx=i, source_gate="2S-1" if i < prefix else "2S-3"))
        missing = c.N_ITEMS - len(merged)
        path = out / "merged164" / c.arm_dir(arm) / "records.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x, sort_keys=True, allow_nan=False) + "\n" for x in merged))
        summary[arm] = dict(gate2s1=len(old), gate2s3=len(new), merged=len(merged), missing=missing,
                            duplicates=0, keys_match_manifest=[x["item_key"] for x in merged] == keys[:len(merged)])
    rec = dict(gate="2S-3", stage="merge", model=model, utc=c.utc(), **c.git_identity(), prefix=prefix,
               arms=summary, complete=all(v["merged"] == c.N_ITEMS and v["keys_match_manifest"]
                                          for v in summary.values()),
               rule="Gate 2S-1 records 0..prefix-1 (read-only) + Gate 2S-3 records prefix..163; key = sha256('gate2s1:'"
                    " + id)[:16]; order = the cohort manifest order")
    c.write_public(out / "merged164" / "merge_receipt.json", rec, exist_ok=True)
    return rec


def cmd_merge(args):
    rec = merge(args.model)
    print(json.dumps({k: (v["merged"], v["missing"]) for k, v in rec["arms"].items()}), "complete", rec["complete"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("parity")
    s.add_argument("model", choices=("sdar", "llada"))
    s = sub.add_parser("run")
    s.add_argument("model", choices=("sdar", "llada"))
    s.add_argument("--out", default="")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    s = sub.add_parser("merge")
    s.add_argument("model", choices=("sdar", "llada"))
    args = ap.parse_args(argv)
    {"parity": cmd_parity, "run": cmd_run, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
