"""Gate 2K (D-099) DiffusionGemma-26B-A4B runner (vLLM PIECEWISE, exact mask fix, native sampler, five GLOBAL layers).

``c2``      forced same-state replay: the dense run records every sampler state; each sparse arm repeats the request with the
            state overwritten after every step, so each forward sees the dense canvas. Logits are compared per position.
            Contexts: GraphWalks 45K dev15 and the exposed GraphWalks 90K pilot. Arms: six skip levels with maps refreshed every
            four calls, and two levels with maps from the first call only (``stale``).
``closed``  free-running accuracy on GraphWalks 45K dev15 at the fixed budget of 64 tiles: production, exact BF16 keys, beta = 0.
``factor``  LongBench-v2 short items: (uniform | cross-head) x (BF16 | FP8 keys) x (no BOS rule | BOS rule) at one tile budget.
``obs``     value norms by prefix mass and the drift of the omitted log-odds on the dense trajectory.

All items were examined by earlier gates. Prompts, gold and outputs stay in ``private/``. One GPU worker, resumable.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import types

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2k_common as c  # noqa: E402

c.bind()
from experiments import gate2m_dg as g  # noqa: E402
from experiments import gate2k_replay as rp  # noqa: E402

SKIPS = (50, 75, 85, 90, 95, 97)
C2_ARMS = ("allkept_fa4",) + tuple(f"geo@{s}" for s in SKIPS) + ("geo@90:stale", "geo@95:stale")
C2_BLOCKS, C2_CALLS, C2_TOKENS = (1, 2, 3), tuple(range(1, 9)), 768
CLOSED = ("b64:geo", "b64:geo_bf16", "b64:raw")
FACTOR = tuple(f"fac:{a}:{k}:{b}" for a in ("uni", "x") for k in ("bf16", "fp8") for b in ("nobos", "bos"))
GLOBAL = (5, 11, 17, 23, 29)


# ================================================================================================ arms
def dg_arm(name):
    """(``Arm2K``, budget rule) of a DiffusionGemma arm name."""
    from experiments import gate2k_arms as ka
    from experiments.gate1_bvsa_selectors import prefix_budget
    parts = name.split(":")
    if parts[0] == "b64":
        arm, rule = ka.make_arm({"geo": "geo_fp8", "geo_bf16": "geo_bf16", "raw": "raw_fp8"}[parts[1]]), lambda t, m: min(64, t - m)
    elif parts[0] == "fac":
        _, alloc, keys, bos, *own = parts
        arm = replace(ka.make_arm("geo_fp8"), alloc="uniform" if alloc == "uni" else "geo", keys=keys, bos=bos == "bos", fold=bos == "bos")
        rule = lambda t, m: prefix_budget(t, m, .90)
        if own:                                                      # ``em:2`` keeps twice the 95% budget: m fewer tiles than B90
            assert own == ["em2budget"], name
            rule = lambda t, m: min(t - m, math.ceil(2 * prefix_budget(t, m, .95) - 1e-9))
    else:
        skip = int(parts[0].split("@")[1]) / 100
        arm, rule = ka.make_arm("geo_fp8"), lambda t, m, s=skip: prefix_budget(t, m, s)
        if parts[1:] == ["stale"]:
            arm = replace(arm, refresh_r=0)
    return replace(arm, label=name, name=name), rule


def policy_class():
    """The production DiffusionGemma policy with the key type, priority and allocation taken from the arm. Also counts the
    128-row units that hold prefix mass above 5% but receive no optional tile (``starved``)."""
    import math
    import torch
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_10_policy as p10
    from experiments import gate1_11_kernels as k11
    from experiments import gate2m_ablation as ab
    from experiments import gate3_dg_e2e as e3

    class Policy2KDG(e3.fast_policy_class()):
        def reset_request(self):
            super().reset_request()
            self.starve = None

        def masses(self, layer, q, length, mandatory, discover):
            if self.arm.keys == "fp8":
                return self.principled_discovery(layer, q, length, mandatory, discover)
            lm = discover()
            if not self.arm.bos:
                return lm, mandatory
            ext = torch.empty((lm.shape[0], lm.shape[1] + 1, lm.shape[2]), device=lm.device)
            ext[:, :-1] = lm
            k11.bos_phantom_inplace(ext, lm.shape[1], self.bos_logits(q, discover))
            return ext, range(mandatory.start, lm.shape[1] + 1)

        def refresh(self, layer, q, length, mandatory, budget, *, kind, call=1, eps=None, discover=None, pool_discover=None,
                    group_discover=None, instrument=True):
            arm, (heads, rows) = self.arm, q.shape[:2]
            units, tiles, m0 = heads * ((rows + 127) // 128), k10.tile_count(length), mandatory.start
            quota, cap, floor = ab.plan(arm, budget, m0)
            if m0 == 0:
                keep, cap = torch.ones((units, tiles), dtype=torch.bool, device=q.device), 0
            else:
                lm, cols = self.masses(layer, q, length, mandatory, discover)
                work = k10.FloorWorkspace(units, lm.shape[1], 128, cap, tiles, q.device)
                if arm.alloc == "uniform":
                    keep = k11.select_floored_fast(lm, cols, cap, 0, floor=0, tiles=tiles, mandatory_tiles=mandatory, fixed=quota,
                                                   rank="residual", workspace=work).clone()
                else:
                    keep = ab.select_beta(lm, cols, cap, units * quota, beta=arm.beta, tiles=tiles, mandatory_tiles=mandatory, bos=False,
                                          q=None, k=None, scale=1., units_per_kv=8, workspace=work, floor=floor).clone()
                if instrument:
                    total = lm.logsumexp(1)
                    r0 = 1 - (lm[:, cols.start:].logsumexp(1) - total).exp()
                    r0 = torch.where(torch.isfinite(total), r0, torch.zeros_like(r0)).amax(1)
                    zero, live = keep[:, :m0].sum(1) == 0, r0 > .05
                    s = torch.stack([(zero & live).sum(), live.sum(), zero.sum(), torch.tensor(units, device=q.device)])
                    self.starve = s if self.starve is None else self.starve + s
            p10._record(self, layer, length, m0, budget, cap, keep, "full", units, instrument, floor)
            return keep
    return Policy2KDG


def set_arm(worker, name):
    if name in ("dense_piecewise", "allkept_fa4", "em:2", "geo_full") or name.startswith("geo:2:"):
        return g.set_arm(worker, name)
    rt, (arm, rule) = worker.rt, dg_arm(name)
    cls = g.STATE.get("g2k_policy") or g.STATE.setdefault("g2k_policy", policy_class())
    rt.sota_route, rt.epsilon = None, None
    rt.policy, rt.budget_rule, rt.mass_optional_budget = cls(arm, kv_heads=2, fused=True), rule, 64
    worker.arm = name
    return types.SimpleNamespace(name=name, kind="geo", fold=arm.fold, refresh_r=arm.refresh_r)


# ================================================================================================ items
def gw45k(n):
    base, prep, _ = g.items()
    return prep, [dict(r, cohort="gw45k_dev15") for r in g.full_dev15(prep, base)][:n]


def gw90k(n):
    """The exposed 90K pilot items (each one already has a published result record)."""
    from experiments import gate3_common as g3
    from experiments import gate3_dg_e2e as e3
    from experiments.diffusiongemma_graphwalks_20261121.runner import request_seed
    keep, e3.GW90K_IDS = e3.GW90K_IDS, tuple(g3.gw90k_pilot_ids()[:n])
    try:
        prep, rows, _ = e3.gw90k_items()
    finally:
        e3.GW90K_IDS = keep
    os.environ["GATE0_SEED_CONTEXT"] = "GraphWalks"
    return prep, [dict(r, _idx=i, item_key=c.g2m.item_key("dg90", q), seed=request_seed(q, 42), cohort="gw90k_pilot")
                  for i, (q, r) in enumerate(rows.items())]


def lbv2_short():
    from experiments import gate2s2_cohorts as co
    rows = [r for r in co.load("dg_lbv2_strat60", gold=True) if r["length"] == "short"]
    assert len(rows) == 20
    return [dict(r, seed=int(r["rng_seed"]), cohort="lbv2_short") for r in rows]


def lbv2_score(tok, ids, gold):
    from experiments.gate2s2_report import dg_final_response
    from scripts.v31_official import lb_extract_answer
    text = dg_final_response(tok.decode(ids, skip_special_tokens=False), True)
    pred = lb_extract_answer(text)
    return dict(score=100. * (pred == gold), parsed=pred is not None, has_final=text != "")


# ================================================================================================ stages
def flush():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def stage_c2(worker, args, log):
    import numpy as np
    import torch
    from experiments import gate2k_stats as s
    out, pub = c.private_dir(c.PRIVATE / "replay_c2/dg"), c.S1 / "replay_c2_dg_items.jsonl"
    rt, STEP = worker.rt, g.STEP
    for loader, n in ((gw45k, args.n45), (gw90k, args.n90)):
        prep, rows = loader(n) if n else (None, [])
        for row in rows:
            path = out / f"{row['cohort']}_{row['item_key']}.npz"
            if path.exists():
                continue
            c.checkpoint(args.stop_hours)
            toks, t0 = g.tokens_of(prep, row), time.perf_counter()
            snaps, order, dense = [], [], {}

            def record(a, kw, slot, entry, where, result):
                snaps.append(g.snapshot(a, kw, slot))
                order.append((where, entry))
                if not entry and where[0] in C2_BLOCKS and where[1] in C2_CALLS and STEP["obs"] is not None:
                    vl = int(g._arg(a, kw, "valid_canvas_len")[0])
                    dense[where] = (result.reshape(-1, result.shape[-1])[:vl].float().cpu(), STEP["obs"][0].reshape(-1)[:vl].bool().cpu())
            arm = set_arm(worker, "dense_piecewise")
            STEP.update(mode="record", handler=record)
            try:
                rec_d, _ = g.request(worker, row, toks, arm, max_tokens=C2_TOKENS)
            finally:
                STEP["mode"] = None
            pos, steps = [], []
            for name in C2_ARMS:
                arm = set_arm(worker, name)
                at, om = dict(i=0), []

                def replay(a, kw, slot, entry, where, result, arm=arm, name=name):
                    i = at["i"]
                    if i >= len(snaps) or order[i] != (where, entry):
                        raise RuntimeError(f"forced replay lost alignment at step {i}")
                    if not entry and where in dense:
                        zd, acc_d = dense[where]
                        zs, acc_s = result.reshape(-1, result.shape[-1])[:zd.shape[0]].float(), STEP["obs"][0].reshape(-1)[:zd.shape[0]].bool().cpu()
                        parts = [s.position_stats(zd[j:j + 32].to(zs.device), zs[j:j + 32]) for j in range(0, zd.shape[0], 32)]
                        st = {k: torch.cat([p[k] for p in parts]).double().cpu().numpy() for k in parts[0]}
                        st.update(acc_d=acc_d.double().numpy(), acc_s=acc_s.double().numpy())
                        pos.append(dict(arm=name, block=where[0], call=where[1], n=zd.shape[0], **st))
                        rm = torch.stack([o.amax(1) for o in om]) if om else torch.zeros(1, 1)
                        steps.append(dict(arm=name, block=where[0], call=where[1], rmax=float(rm.max()), rmax_head_mean=float(rm.mean()),
                                          H_mean_d=float(st["H_d"].mean()), H_mean_s=float(st["H_s"].mean()),
                                          accepts_d=int(acc_d.sum()), accepts_s=int(acc_s.sum())))
                    om.clear()
                    g.force(a, kw, slot, snaps[i])
                    at["i"] = i + 1

                def hook(rt_, index, q, k, v, n_, length, arm=arm):
                    if (rt_.canvas, rt_.call) in dense and rt_.call in (1, 2, 4, 8):
                        om.append(g.omitted_of(rt_, arm, index, q, k, n_, length))
                STEP.update(mode="replay", handler=replay)
                rt.g2m_hook = hook
                try:
                    rec, _ = g.request(worker, row, toks, arm, max_tokens=C2_TOKENS)
                finally:
                    STEP["mode"], rt.g2m_hook = None, None
                if rec["output_sha256"] != rec_d["output_sha256"] or at["i"] != len(snaps):
                    raise RuntimeError(f"forced replay of {name} did not reproduce the dense trajectory")
            names = [k for k in pos[0] if k not in ("arm", "block", "call", "n")]
            arrays = {k: np.concatenate([p[k] for p in pos]) for k in names}
            arrays.update({k: np.concatenate([np.full(p["n"], p[k]) for p in pos]) for k in ("block", "call")})
            arrays["arm"] = np.concatenate([np.full(p["n"], C2_ARMS.index(p["arm"])) for p in pos])
            np.savez_compressed(path, **arrays, steps=np.array(json.dumps(steps)), arms=np.array(json.dumps(C2_ARMS)))
            c.append_public(pub, dict(item_key=row["item_key"], cohort=row["cohort"], idx=row["_idx"], prompt_tokens=len(toks), states=len(dense),
                                      N=rec_d["N"], C=rec_d["C"], replays_reproduce_dense=True, seconds=time.perf_counter() - t0,
                                      lease_hours=round(c.lease_hours(), 4)))
            log(f"c2 {row['cohort']} #{row['_idx']} P={len(toks)} states={len(dense)} {time.perf_counter() - t0:.0f}s lease={c.lease_hours():.3f}h")
            del snaps, dense
            flush()


def check_parity(worker, row, toks, pairs, out, log, max_tokens):
    """Arms of this module that restate a frozen arm must generate the same tokens as the frozen arm in this process."""
    if (out / "parity.json").exists():
        return
    res = {}
    for ours, frozen in pairs.items():
        sha = []
        for name in (ours, frozen):
            rec, _ = g.request(worker, row, toks, set_arm(worker, name), max_tokens=max_tokens)
            sha.append(rec["output_sha256"])
        res[f"{ours} == {frozen}"] = sha[0] == sha[1]
    c.write_public(out / "parity.json", dict(item_key=row["item_key"], identical_output=res, utc=c.utc()))
    log(f"parity {res}")
    if not all(res.values()):
        raise SystemExit(f"restated arm differs from the frozen arm: {res}")


def run_free(worker, args, rows, tokens, score, arms, out, log, *, max_tokens=None, seeds=1, parity=None):
    """Free-running requests, item-major; resumable per (arm, item, seed)."""
    check_parity(worker, rows[0], tokens(rows[0]), parity or {}, out, log, max_tokens or rows[0]["budget"])
    done = {(r["item_key"], r["arm"], r["seed_index"]) for r in c.load_jsonl(out / "records.jsonl")}
    priv = c.private_dir(c.PRIVATE / "shards" / c.run_key(out))
    for sd in range(seeds):
        for row in rows:
            toks = None
            for name in arms:
                if (row["item_key"], name, sd) in done:
                    continue
                c.checkpoint(args.stop_hours)
                toks = toks or tokens(row)
                arm = set_arm(worker, name)
                rec, output = g.request(worker, dict(row, seed=row["seed"] + 1_000_003 * sd), toks, arm, max_tokens=max_tokens or row["budget"])
                sc, acc = score(row, output), rec.pop("accounting")
                elig, st = acc.get("eligible_tiles") or 0, getattr(worker.rt.policy, "starve", None)
                pub = dict(item_key=row["item_key"], idx=row["_idx"], cohort=row["cohort"], model="dg", arm=name, seed_index=sd, **rec, **sc,
                           skip_total=1 - acc["kept_tiles"] / elig if elig else None, kept_optional_tiles=acc.get("kept_optional_tiles"),
                           optional_tiles=acc.get("optional_tiles"), lease_hours=round(c.lease_hours(), 4))
                if st is not None:
                    pub.update(dict(zip(("starved_units", "live_units", "zero_units", "units"), (int(x) for x in st))))
                c.write_private(priv / f"{row['item_key']}_{sd}_{name.replace(':', '_')}.json", dict(output_ids=output))
                c.append_public(out / "records.jsonl", pub)
                log(f"{row['cohort']} {name} #{row['_idx']} s{sd} score={sc['score']:.0f} N={rec['N']} C={rec['C']} T={rec['T']} "
                    f"{rec['W_audit_seconds']:.0f}s lease={c.lease_hours():.3f}h")
                flush()


def stage_closed(worker, args, log):
    prep, rows = gw45k(args.n45)
    scorer = g.Scorer(prep)
    out = c.STUDY / "stage2/dg_gw45k_closed"
    run_free(worker, args, rows, lambda r: g.tokens_of(prep, r), lambda r, ids: scorer(r["id"], ids), tuple(args.arms or CLOSED), out, log,
             max_tokens=32768, seeds=args.seeds, parity={"b64:geo": "geo_full"})


def stage_factor(worker, args, log):
    from transformers import AutoTokenizer
    from experiments import gate2s2_cohorts as co
    tok, rows = AutoTokenizer.from_pretrained(g.STATE["ns"].MODEL, local_files_only=True), lbv2_short()
    run_free(worker, args, rows[:args.limit or 20], co.tokens_of, lambda r, ids: lbv2_score(tok, ids, r["gold"]), tuple(args.arms or FACTOR + ("em:2",)),
             c.STUDY / "stage2/dg_lbv2_factorial", log, parity={"fac:uni:bf16:nobos:em2budget": "em:2", "fac:x:fp8:bos": "geo:2:disc=fast@90"})


def stage_obs(worker, args, log):
    import torch
    out = c.private_dir(c.PRIVATE / "replay_obs/dg")
    for loader, n in ((gw45k, args.n45), (gw90k, args.n90)):
        prep, rows = loader(n) if n else (None, [])
        for row in rows:
            path = out / f"{row['cohort']}_{row['item_key']}.npz"
            if path.exists():
                continue
            c.checkpoint(args.stop_hours)
            obs = rp.Obs("dg", row["item_key"], "m1", GLOBAL, parts=("norm", "drift"))
            obs.budget, obs.stride, prev = (lambda t, m: min(64, t - m)), 4, dict(at=None)

            def handler(a, kw, slot, entry, where, result):
                if not entry and g.STEP["obs"] is not None:
                    prev.update(at=where, acc=g.STEP["obs"][0].reshape(-1).bool().cpu())

            def hook(rt_, index, q, k, v, n_, length):
                block, call = rt_.canvas, rt_.call
                if block not in obs.blocks or call > 9 or n_ < 128:
                    return
                if index == GLOBAL[0]:
                    known = prev["acc"][:128] if prev["at"] == (block, call - 1) else torch.zeros(128, dtype=torch.bool)
                    obs.begin_call(block, call, ~known)
                obs.layer(index, q[:, :128], k, v, rt_.current_start, 1.)
            arm, t0 = set_arm(worker, "dense_piecewise"), time.perf_counter()
            g.STEP.update(mode="observe", handler=handler)
            worker.rt.g2m_hook = hook
            try:
                g.request(worker, row, g.tokens_of(prep, row), arm, max_tokens=512)
            finally:
                g.STEP["mode"], worker.rt.g2m_hook = None, None
            rp.save_obs(obs, path)
            log(f"obs {row['cohort']} #{row['_idx']} norm={len(obs.norm)} drift={len(obs.drifts)} {time.perf_counter() - t0:.0f}s lease={c.lease_hours():.3f}h")
            flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stages", nargs="+", choices=("c2", "closed", "factor", "obs"))
    ap.add_argument("--n45", type=int, default=8)
    ap.add_argument("--n90", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    args = ap.parse_args(argv)
    os.umask(0o077)
    c.frozen_protocol()
    c.checkpoint(args.stop_hours)
    _, r = g.bound()
    binding = r.setup()
    import torch
    from scripts.llada_value_compile_gate import Gate

    def log(msg):
        print(f"[{c.utc()}] {msg}", flush=True)
    status, t0 = "complete", time.time()
    with torch.inference_mode(), Gate() as gate:
        worker, _, _ = g.build_worker()
        log(f"built in {time.time() - t0:.0f}s lease={c.lease_hours():.3f}h")
        try:
            for st in args.stages:
                dict(c2=stage_c2, closed=stage_closed, factor=stage_factor, obs=stage_obs)[st](worker, args, log)
        except TimeoutError as e:
            status = "cutoff"
            log(str(e))
        snap = gate.snapshot()
    c.write_public(c.RECEIPTS / f"dg_{'_'.join(args.stages)}_{int(time.time())}.json", c.scrub_paths(dict(
        gate="2K", model="dg", stages=args.stages, status=status, seconds=round(time.time() - t0, 1), utc=c.utc(),
        lease_hours=round(c.lease_hours(), 4), fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX") if k in binding},
        mode="PIECEWISE", global_layers=GLOBAL, sampler_observer=g.STATE.get("sampler_receipt"), gate_cumulative=snap,
        read_only=c.read_only_clean(), **c.git_identity())))
    log(f"done {args.stages} {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


if __name__ == "__main__":
    main()
