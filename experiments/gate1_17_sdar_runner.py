"""Gate 1.17 SDAR-8B-Chat-b32 worker: the Gate 1.16 item-major runner (shared prefill per prompt, native
low_confidence_dynamic 0.9 sampler, official scorer; ``gate1_16_sdar_runner`` / ``gate1_14_sdar_runner`` helpers
imported read-only) with the Gate 1.17 cond arms and the MANDATORY Gate 1.16 flash_attn Triton RMSNorm ``num_warps``
determinism pin (``gate1_16_sdar_runner.pin_rmsnorm``, installed after the model load and before the first forward;
its per-key receipt is asserted in every arm's ``final_complete.json``).

``run <ruler32k|ruler4k|humaneval> <target> <output> --arms A [B ...] [--mode audit|full] [--record-masks N]``
    Item-major: each prompt is prefilled once and every arm decodes it back-to-back in the same process. Sparse arms:
    ``geo:2:disc=fast`` (frozen Primal, ``Policy117`` -> bit-identical ``Policy113`` selection; budget from the
    panel target), ``cond:<rel|damp>:<lambda>:<cap>`` (``gate1_17_kernels.select_threshold``); control
    ``allkept_fa4``. ``--record-masks N`` saves the first N refresh maps of every request per sparse arm to
    ``<arm>/private/masks_<i>.pt`` (Stage 3).
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
CONTROL_ARMS = ("allkept_fa4",)
INHOUSE = ("geo:2:disc=fast",)
SOURCES = ("experiments/gate1_17_sdar_runner.py", "experiments/gate1_17_policy.py", "experiments/gate1_17_kernels.py",
           "experiments/gate1_17_common.py", "experiments/gate1_16_sdar_runner.py", "experiments/gate1_16_policy.py",
           "experiments/gate1_16_kernels.py", "experiments/gate1_16_common.py", "experiments/gate1_14_sdar_runner.py",
           "experiments/gate1_14_sdar_runtime.py", "experiments/gate1_14_policy.py", "experiments/gate1_14_common.py",
           "experiments/gate1_13_kernels.py", "experiments/gate1_13_policy.py", "experiments/gate1_11_kernels.py",
           "experiments/gate1_10_kernels.py", "experiments/gate1_9_kernels.py", "experiments/gate1_8_kernels.py")


def allowed(name):
    from experiments import gate1_17_policy as p17
    if name in CONTROL_ARMS or name in INHOUSE:
        return True
    if p17.is_cond(name):
        p17.parse_arm117(name)
        return True
    return False


def parse_sdar(name):
    from experiments import gate1_17_policy as p17
    return p17.parse_any(name)


def configure():
    """Gate 1.16 SDAR configuration (Gate 1.14 harness re-pointed at the Gate 1.17 lease / caches / cutoff) with the
    cond grammar and ``Policy117`` installed in the read-only Gate 1.16 route factory (runtime binding only)."""
    from experiments import gate1_17_common as g17
    g17.install()
    from experiments import gate1_16_sdar_runner as s16
    from experiments import gate1_17_policy as p17
    s16.POLICY_CLASS = p17.Policy117
    s16.parse_sdar = parse_sdar
    s16.allowed = allowed
    s16.SOURCES = tuple(dict.fromkeys(SOURCES + tuple(s16.SOURCES)))
    return s16.configure()


def run(args):
    from experiments import gate1_14_sdar_runner as r14
    from experiments import gate1_16_sdar_runner as s16
    from experiments import gate1_17_common as g17
    g17.sealed_guard(args.panel, args.output, *args.arms)
    if (args.panel, args.target) not in s16.SKIP:
        raise SystemExit(f"Gate 1.17 SDAR panels are {sorted(s16.SKIP)}")
    if not str(Path(args.output).resolve()).startswith(str(g17.STUDY)):
        raise SystemExit(f"Gate 1.17 outputs must live under {g17.STUDY}")
    bad = [a for a in args.arms if not allowed(a)]
    if bad:
        raise SystemExit(f"Gate 1.17 SDAR worker refused arms {bad}")
    configure()
    g = g17.install()
    os.umask(0o077)
    args.output = args.output.resolve()
    g17.checkpoint(args.stop_hours)
    g.lease_env()
    g.preimport()
    import experiments.gate1_17_kernels  # noqa: F401
    import experiments.gate1_17_policy  # noqa: F401
    import torch
    torch.set_grad_enabled(False)
    from experiments import gate1_14_common as g14
    from experiments import gate1_14_sdar_runtime as rt
    from scripts.llada_value_compile_gate import Gate
    rows, input_sha = r14.load_rows(args.panel)
    skip = s16.SKIP[(args.panel, args.target)]
    scorer = r14.Scorer(args.panel)
    args.output.mkdir(parents=True, exist_ok=False)
    g17.private_dir(args.output / "private")
    model, tok = rt.load_model(str(g14.SDAR_DIR))
    pin = s16.pin_rmsnorm()
    capacity = max(((len(r["ids"]) + r["budget"] + rt.BLOCK - 1) // rt.BLOCK) * rt.BLOCK for r in rows)
    engine = rt.Engine(model, capacity)
    common = dict(rmsnorm_pin=dict(pin, description=s16.RMSNORM_PIN, mandatory=True), gate="1.17", panel=args.panel,
                  target=args.target, budget_skip=skip, skip_source=s16.SKIP_SOURCE, mode=args.mode,
                  clean_limit=args.clean_limit, requests=len(rows), input_sha256=input_sha,
                  sampler=g14.read(g14.S1 / "sampler_protocol.json"),
                  model_identity_sha256=g14.sha(g14.S1 / "model_identity.json"),
                  source_sha256=g17.source_hashes(SOURCES), frozen_kernels=g17.assert_frozen(),
                  lease_sha256=g17.sha(g17.LEASE / "lease.json"),
                  runtime="direct HF submodules + static K/V; MPS lease; item-major same-process arms",
                  scorer=getattr(scorer, "identity", "scripts/v27_humaneval sandbox (score_humaneval)"))
    arms = {}
    for name in args.arms:
        d = args.output / name.replace(":", "_").replace("=", "-")
        d.mkdir()
        g17.private_dir(d / "private")
        desc = s16.describe(name, skip)
        if name not in CONTROL_ARMS:
            desc["policy"] = "Policy117"
        g17.write_public(d / "binding.json", dict(common, arm=desc))
        rec_masks = args.record_masks if name not in CONTROL_ARMS else 0
        arms[name] = dict(dir=d, audit=s16.make_route(name, skip, audit=True, record_masks=rec_masks),
                          clean=s16.make_route(name, skip, audit=False) if args.mode == "full" else None,
                          pub=(d / "records.jsonl").open("x"), priv=(d / "private/predictions.jsonl").open("x"),
                          preds=[], started=time.time(), masks=rec_masks)
    with Gate() as gate:
        for index, row in enumerate(rows):
            g17.checkpoint(args.stop_hours)
            ids = torch.tensor(row["ids"], device="cuda")
            first = ids.shape[0] // rt.BLOCK
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if first:
                engine.prefill(ids, first * rt.BLOCK)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - t0
            for name, a in arms.items():
                route = a["audit"]
                route.new_request()
                res, wall = rt.timed(engine.generate, ids, row["budget"], route, prefilled=True)
                acc = route.acc.summary()
                text = tok.decode(res["tokens"], skip_special_tokens=True)
                sc = scorer.sample(row, text)
                a["preds"].append(sc)
                rec = dict(id=row["id"], task=row["task"], arm=name, seed=row["seed"], cap=row["budget"],
                           prompt_tokens=res["prompt_tokens"], T=len(res["tokens"]), N=res["N"], C=res["C"],
                           N_over_C=res["N"] / max(res["C"], 1), block_calls=res["block_calls"],
                           finished=res["finished"], early_eos=bool(res["finished"] and len(res["tokens"]) <= 32),
                           at_cap=len(res["tokens"]) >= row["budget"] and not res["finished"],
                           output_sha256=r14.digest(res["tokens"]), accounting=acc,
                           policy=route.policy_summary() if hasattr(route, "policy_summary") else {},
                           audit_seconds=wall, prefill_seconds=prefill_s,
                           **{k: v for k, v in sc.items() if not k.startswith("_")})
                if a["clean"] is not None and (not args.clean_limit or index < args.clean_limit):
                    for attempt in range(3):
                        before = gate.snapshot()
                        a["clean"].new_request()
                        cres, span = rt.timed(engine.generate, ids, row["budget"], a["clean"], prefilled=True)
                        after = gate.snapshot()
                        rec.setdefault("clean_token_match", []).append(cres["tokens"] == res["tokens"])
                        if before == after:
                            break
                    else:
                        raise RuntimeError("repeated compile or capture during clean replay")
                    rec.update(clean_S_seconds=span, clean_W_seconds=prefill_s + span,
                               S_over_N_ms=1000 * span / max(cres["N"], 1),
                               timed_compile_capture={k: after[k] - before[k] for k in after},
                               discarded_compiling_replays=attempt)
                if a["masks"] and getattr(route, "policy", None) is not None and route.policy.masks:
                    torch.save(route.policy.masks, a["dir"] / "private" / f"masks_{index:03d}.pt")
                a["priv"].write(json.dumps(dict(id=row["id"], tokens=res["tokens"], text=text)) + "\n")
                a["pub"].write(json.dumps(rec) + "\n")
                a["pub"].flush()
                a["priv"].flush()
            print(index, row["id"], {n: round(a["preds"][-1]["score"], 1) for n, a in arms.items()},
                  "prefill", round(prefill_s, 2), flush=True)
        pins = s16.pin_receipt()
        for name, a in arms.items():
            a["pub"].close()
            a["priv"].close()
            score = scorer.aggregate(rows, a["preds"])
            g17.write_public(a["dir"] / "score.json", score)
            files = ("binding.json", "records.jsonl", "score.json", "private/predictions.jsonl")
            g17.write(a["dir"] / "final_complete.json", dict(status="complete", gate="1.17", requests=len(rows),
                                                             mode=args.mode, seconds=time.time() - a["started"],
                                                             gate_cumulative=gate.snapshot(), rmsnorm_configs=pins,
                                                             rmsnorm_pin_active=True,
                                                             files={f: g17.sha(a["dir"] / f) for f in files}))
            print(name, args.panel, args.target, "accuracy", round(score["accuracy"], 2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("panel", choices=("ruler32k", "ruler4k", "humaneval"))
    s.add_argument("target", type=int)
    s.add_argument("output", type=Path)
    s.add_argument("--arms", nargs="+", required=True)
    s.add_argument("--mode", choices=("audit", "full"), default="audit")
    s.add_argument("--clean-limit", type=int, default=0)
    s.add_argument("--record-masks", type=int, default=0)
    s.add_argument("--stop-hours", type=float, default=5.5)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
