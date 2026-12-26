"""Gate 5 Stage 1A (D-106): Stage 0 probe items on the compiled engine, next to the audited one-request runner.

    audited   Stable-dLLM and the six published methods on a few probe items with the runner of the earlier gates (dense
              outputs of that runner exist since Stage 0)
    engine    the same arms on the batched engine: the same few items, then every probe item for the time per step
    compare   how far the token sequences agree, per arm, and the time per step of both runners

Items are the Stage 0 probe items, already generated on and never scored here. Tokens stay in the private folder; public files
hold counts and times only. No method setting is changed or chosen here.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time

from experiments import gate5_stage1a_common as c

STAGE0 = c.REPO / "results/gate5_stage0_feasibility_20261224"
LONG, SHORT = ("lbv1", "lbv1_raw"), ("math", "lcb", "aime")
CAPS = dict(sdar=4096, llada=8192)                          # Stage 2 limits of the thinking panels
SETTINGS = dict(long=("mage@paper_k1024_d2", "sparse_d@paper_r30", "step_dllm@paper_d4", "flashblock@tau2", "risa@paper_def", "blasst@paper_cal70"),
                short=("mage@paper_k512_d2", "sparse_d@paper_short", "step_dllm@paper_short", "flashblock@tau2", "risa@paper_def", "blasst@paper_cal50"))
NOTE = "Stage 0 probe items; outputs are not scored"
PARITY_CAP = 256                                            # new tokens per item in the comparison with the audited runner


def arms_of(panel, skip=None):
    """Arms of a panel: dense, Stable-dLLM (95% skip on long prompts, 50% on short ones), the published methods."""
    long = panel in LONG
    return ["native_dense", f"a4b:c2:r4@{skip or (95 if long else 50)}"] + [f"sota:{s}" for s in SETTINGS["long" if long else "short"]]


def cohort(panel, model):
    """Private rows of a Stage 0 probe panel, checked against the public manifest."""
    c.sealed_guard(panel)
    path = STAGE0 / f"private/cohorts/{panel}.{model}.json"
    want = c.read(STAGE0 / "cohorts/probe_manifest.json")["panels"][panel][model]["file_sha256"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == want, "render drifted from its manifest"
    return c.read(path)


def subset(panel, model):
    """The items compared with the audited runner: one per MATH level, four LongBench tasks, one per LiveCodeBench level."""
    first, rows = {}, cohort(panel, model)
    for r in rows:
        first.setdefault(r["stratum"], r)
    return list(first.values())[:dict(math=5, lbv1=4, lcb=3)[panel]]


def store(model, source, arm):
    return c.private_dir(c.private_dir(c.private_dir(c.PRIVATE / "runs") / f"{source}_{model}") / arm.replace(":", "_").replace("@", "_"))


def keep(model, source, arm, row, tokens, **rec):
    rec = dict(item_key=row["item_key"], idx=row["_idx"], panel=row["panel"], arm=arm, source=source, prompt_tokens=len(row["ids"]), T=len(tokens), **rec)
    path = store(model, source, arm) / f"{row['panel']}_{row['_idx']:03d}.json"
    path.unlink(missing_ok=True)
    c.write_private(path, dict(tokens=list(map(int, tokens)), public=rec))
    return rec


# ------------------------------------------------------------------------------------------------ audited runner
def cmd_audited(a):
    import torch
    torch.set_grad_enabled(False)
    from experiments import gate2i_common as g2i
    from experiments import gate2i_runner as r2i
    from experiments import gate2s1_common as g1                      # before the LLaDA harness swaps the ``experiments`` package
    from experiments import gate2j_policy, gate1_15_sota, gate1_bvsa_selectors, gate2a2_common  # noqa: F401
    gate2j_policy.install()
    g2i.rebind_gate2e(c.sealed_guard)
    from experiments import gate2e_runner as r2e
    _, r21, r22 = r2e.bind()
    r21.STATE["model"] = model = a.model
    if not g1._COUNTED:
        g1._COUNTED.append(g1._counted_cls())
    rows = [dict(r, budget=min(r["budget"], a.cap)) for p in a.panels for r in subset(p, model)[:a.limit or None]]
    h = r22.make_harness(r21, model, rows, c.STUDY)
    mask_ref = [None]
    r2i.install_mask_hooks(h, mask_ref)

    def dense(row):
        if model == "llada":
            return h.generate(row, None, mode="clean")
        return h.generate(row, r22.make_route(h, r21, r22.Arm("native_dense", model), audit=False))

    def sota(row, name):
        arm = g1.Arm(name, model)
        if model == "sdar":
            return h.generate(row, r21.SdarSota(g1.make_sota_route(arm, h.rt.SCALE, audit=True)))
        sa = h.r15.SotaArm(arm.name)
        sa.factory = lambda: g1.make_sota_route(arm, 128 ** -.5, audit=True)
        return h.generate(row, r21.LladaSota(h, sa, arm.skip))

    warm, out = dict(rows[0], budget=64), []
    h.prefill(warm)
    dense(warm)
    for row in rows:
        c.checkpoint()
        pre = h.prefill(row)
        for arm in arms_of(row["panel"], 95):                          # the audited arm name fixes 95%
            if a.arms and not any(x in arm for x in a.arms):
                continue
            if arm == "native_dense":
                res = dense(row)
            elif arm.startswith("sota:"):
                res = sota(row, arm)
            else:
                r, shard = r2i.run_arm(h, r21, r22, row, arm.split("@")[0], lambda *_: (0., None), pre, row["panel"], mask_ref)
                res = dict(tokens=shard["tokens"], N=r["N"], C=r["C"], finished=r["eos"], seconds=r["S_audit_seconds"])
            out.append(keep(model, "audited", arm, row, res["tokens"], N=res["N"], C=res["C"], eos=bool(res["finished"]), S_seconds=res["seconds"]))
            print(f"{row['panel']} #{row['_idx']} {arm} T={len(res['tokens'])} N={res['N']} {1e3 * res['seconds'] / max(1, res['N']):.0f} ms/step "
                  f"lease={c.lease_hours():.3f}h", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    write(a, dict(records=out))


# ------------------------------------------------------------------------------------------------ compiled engine
def engine_source(slots):
    """Folder of the engine's outputs; a run with another number of slots only serves as the rounding control of ``compare``."""
    return "engine" if slots == 8 else f"engine_slots{slots}"


def make_arm(name, model):
    from experiments import gate5_stage1a_sota as sota
    from experiments.gate5_stage1a_engine import Dense, Stable
    if name == "native_dense":
        return Dense()
    if name.startswith("sota:"):
        return sota.build(name, model)
    spec, skip = name.split("@")
    return Stable(spec, int(skip) / 100)


def cmd_engine(a):
    import torch
    torch.set_grad_enabled(False)
    from experiments import gate5_stage1a_bench as b
    from experiments.gate5_stage1a_engine import Engine, Request
    out, model = [], a.model
    with b.session(f"run_{model}") as (gate, clk, pt), torch.inference_mode():
        old = b.engine(model)
        w = b.weights(model, old)
        del old
        b.free()
        groups = [("parity", p, [dict(r, budget=min(r["budget"], a.cap)) for r in subset(p, model)]) for p in a.panels if p in ("math", "lbv1", "lcb")]
        if not a.parity_only:
            groups += [("speed", p, [dict(r, budget=min(r["budget"], CAPS[model])) for r in cohort(p, model)]) for p in a.panels]
        need = max(len(r["ids"]) + r["budget"] for *_, rows in groups for r in rows)
        e = Engine(w, a.slots, cap=-(-need // 32) * 32 + 32, masks=True)
        arms = {}
        for kind, panel, rows in groups:
            rows = rows[:a.limit or None]
            for name in arms_of(panel, 95 if kind == "parity" else None):
                if a.arms and not any(x in name for x in a.arms):
                    continue
                c.checkpoint()
                arm = arms[name] = arms.get(name) or make_arm(name, model)
                e.use(arm)
                before = gate.snapshot()
                reqs = [Request(r["item_key"], r["ids"], r["budget"]) for r in rows]
                got = e.run(reqs)
                assert kind == "parity" or arm.name.startswith("sota:risa") or before == gate.snapshot(), "a kernel was compiled or a graph captured while timed"
                N = sum(sum(q.calls) for q in reqs)
                full = sorted(dt for n, _, dt, _ in e.trace if n == a.slots)
                rec = dict(kind=kind, panel=panel, arm=name, items=len(rows), slots=a.slots, steps=N, blocks=sum(len(q.calls) for q in reqs),
                           new_tokens=sum(len(q.tokens) for q in reqs), finished=sum(q.finished for q in reqs), seconds=got["seconds"],
                           prefill_seconds=got["prefill_seconds"], passes=got["passes"], full_passes=len(full),
                           full_pass_ms=1e3 * full[len(full) // 2] if full else None, full_pass_mean_ms=1e3 * sum(full) / len(full) if full else None,
                           ms_per_step=1e3 * (got["seconds"] - got["prefill_seconds"]) / max(1, N), mean_live=sum(n for n, *_ in e.trace) / max(1, len(e.trace)),
                           prompts=[[n, round(t, 5)] for n, t in e.fills])
                out.append(rec)
                for r, q in zip(rows, reqs):
                    keep(model, engine_source(a.slots) if kind == "parity" else "engine_full", name, r, q.tokens, N=sum(q.calls), C=len(q.calls), eos=q.finished)
                print(f"{kind} {panel} {name} items={len(rows)} steps={N} {rec['ms_per_step']:.2f} ms/step passes={got['passes']} "
                      f"full-pass {rec['full_pass_mean_ms'] or 0:.2f} ms prefill {got['prefill_seconds']:.1f}s lease={c.lease_hours():.3f}h", flush=True)
                c.write_timed(c.STUDY / "runs" / f"engine_{model}_{a.tag}.json", clk, stage="run_engine", model=model, records=out, note=NOTE)
    c.finish_timed()


# ------------------------------------------------------------------------------------------------ comparison
def agreement(new, old, cap):
    """Shared prefix of two token sequences that were both allowed ``cap`` tokens."""
    a, b = new[:cap], old[:cap]
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return dict(identical=a == b, shared_prefix=n, longest=max(len(a), len(b)))


def cmd_compare(a):
    """Engine against the audited runner. Control: the engine against itself with one request at a time, i.e. the same decisions on
    matrices of another shape, which round differently."""
    out = []
    for panel in [p for p in a.panels if p in ("math", "lbv1", "lcb")]:
        for row in subset(panel, a.model):
            for arm in arms_of(panel, 95):
                name = f"{panel}_{row['_idx']:03d}.json"
                new, old = store(a.model, "engine", arm) / name, store(a.model, "audited", arm) / name
                if arm == "native_dense":                              # the Stage 0 outputs, made by the same audited runner
                    old = STAGE0 / f"private/shards/dense/{panel}/{a.model}/item_{row['_idx']:03d}.json"
                if not new.exists() or not old.exists():
                    continue
                x, y = c.read(new), c.read(old)
                cap = min(row["budget"], a.cap)
                rec = dict(panel=panel, idx=row["_idx"], arm=arm, **agreement(x["tokens"], y["tokens"], cap), steps_engine=x["public"]["N"])
                if arm != "native_dense":
                    rec["steps_audited"] = y["public"]["N"]
                other = store(a.model, engine_source(1), arm) / name
                if other.exists():
                    rec["control"] = agreement(x["tokens"], c.read(other)["tokens"], cap)
                out.append(rec)
    by = {}
    for r in out:
        s = by.setdefault(r["arm"].split("@")[0], dict(items=0, identical=0, prefix=0, longest=0))
        s["items"] += 1
        s["identical"] += r["identical"]
        s["prefix"] += r["shared_prefix"]
        s["longest"] += r["longest"]
        if "control" in r:
            for k, v in (("items", 1), ("identical", r["control"]["identical"]), ("prefix", r["control"]["shared_prefix"]), ("longest", r["control"]["longest"])):
                s.setdefault("control", dict(items=0, identical=0, prefix=0, longest=0))[k] += v
    for s in [*by.values(), *(s["control"] for s in by.values() if "control" in s)]:
        s["shared_prefix_share"] = s.pop("prefix") / max(1, s.pop("longest"))
    write(a, dict(records=out, by_arm=by), "complete")
    print(json.dumps(by, indent=1))


def write(a, body, status="partial"):
    path = c.STUDY / "runs" / f"{a.cmd}_{a.model}_{a.tag}.json"
    c.write_public(path, c.scrub_paths(dict(gate=c.GATE, stage=f"run_{a.cmd}", model=a.model, status=status, note=NOTE,
                                            utc=c.utc(), lease_hours=round(c.lease_hours(), 4), **body, **c.git_identity())), exist_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("audited", "engine", "compare"))
    ap.add_argument("--model", choices=("sdar", "llada"), required=True)
    ap.add_argument("--panels", nargs="+", default=["math", "lbv1", "lcb"], choices=LONG + SHORT)
    ap.add_argument("--arms", nargs="+", default=[], help="keep the arms whose name contains one of these")
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--cap", type=int, default=PARITY_CAP)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--tag", default="r0")
    a = ap.parse_args(argv)
    os.umask(0o077)
    if a.cmd == "audited":
        c.frozen_protocol()
        c.bind()
        c.checkpoint()
        c.lease_env()
    dict(audited=cmd_audited, engine=cmd_engine, compare=cmd_compare)[a.cmd](a)
    sys.stdout.flush()
    if a.cmd != "compare":
        os._exit(0)


if __name__ == "__main__":
    main()
