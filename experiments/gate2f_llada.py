"""Gate 2F (D-085) LLaDA2.2-mini Workstream 1 / 2 runner (exposed Gate 2E dev cohorts only).

LLaDA's native sampler lives in the inherited harness, so no shadow forward is inserted here. The Gate 2E harness
(re-bound to this study; no file modified) runs every arm item-major on a shared prefill; an observer on the harness
forward (``gate2d_runner.install_step_hook``) records per-row arrays after every denoising call (mask, top-1
probability, second probability, top-2 logit margin, argmax, native-threshold acceptance, and a hash of the input
block for exact divergence detection between two trajectories).

* ``allkept_fa4`` -- reference trajectory; its Canvas 1 Call 1 log-probabilities are kept as the KL reference.
* ``fix@95`` -- instrumented at every (layer, call): relative error of the attention output vs dense attention on the
  same q/k/v (per head), exact optional attention mass the current map leaves out (per head-row) and the policy's
  FP8 estimate.
* ``native_dense`` / ``pert@<e>:s<k>`` -- WS1 bifurcation arms (publisher SDPA; all-kept FA4 + seeded isotropic noise
  of relative RMS ``e`` per head-row of every denoising attention output).
* ``c1@<arm>`` -- WS2 Canvas 1 Call 1 only (the state is identical across arms): the observer records the first call
  and aborts the request (the adapter resets every per-request counter at the start of the next ``generate``;
  checked bit for bit by the smoke).

Public ``<out>/llada_<cohort>/<arm_dir>/records.jsonl`` (scores, counts, numeric aggregates). Private shards hold the
tokens, text and per-step arrays.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import zlib

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from experiments import gate1_10_kernels as k10  # noqa: E402,F401
from experiments import gate1_10_policy as p10  # noqa: E402,F401
from experiments import gate1_12_kernels as k12  # noqa: E402,F401
from experiments import gate1_13_kernels as k13  # noqa: E402,F401
from experiments import gate1_13_policy as p13  # noqa: E402,F401
from experiments import gate3_kernels as k3  # noqa: E402,F401
from experiments import gate2f_common as c  # noqa: E402
from experiments import gate2f_control as fc  # noqa: E402,F401  (pre-import: harness swaps packages)
from experiments import gate2f_policy as fp  # noqa: E402,F401
from experiments import gate2f_fused as fz  # noqa: E402,F401
from experiments import gate2e_policy as gp  # noqa: E402,F401
from experiments import gate2d_runner as r2d_  # noqa: E402,F401

STATE = {}
LAYERS = 20
TAU = 0.5
MASK = 156895


class StopC1T1(Exception):
    pass


def arm_dir(name):
    from experiments.gate2d_runner import arm_dir as ad
    return ad(name)


def bind():
    c.rebind_gate2e()
    from experiments import gate2e_runner as r2e
    from experiments import gate2d_runner as r2d
    nsa, r21, r22 = r2e.bind()
    STATE.update(r2e=r2e, r2d=r2d, r21=r21, r22=r22)
    return r2e, r2d, r21, r22


def _r(v, n=5):
    return [round(float(x), n) for x in v]


def _hash(ids):
    return c.sha_text(",".join(str(int(v)) for v in ids))[:16]


class Obs:
    """Per-row arrays after every denoising call (+ C1T1 KL reference / stop / layer instrumentation)."""

    def __init__(self, *, want_ref=False, stop=False, inst=None):
        self.want_ref, self.stop, self.inst = want_ref, stop, inst
        self.steps, self.canvas_start, self.canvas, self.call = [], None, 0, 0

    def step(self, ids, start, logits):
        if start != self.canvas_start:
            self.canvas_start, self.canvas, self.call = start, self.canvas + 1, 0
        self.call += 1
        masked = ids == MASK
        lf = logits.float()
        logp = lf.log_softmax(-1)
        top = lf.topk(2, dim=-1)
        x0 = top.indices[:, 0]
        conf = logp.gather(-1, x0[:, None])[:, 0].exp()
        p2 = (top.values[:, 1] - lf.logsumexp(-1)).exp()
        acc = masked & (conf > TAU)
        host = torch.stack([conf, p2, top.values[:, 0] - top.values[:, 1], masked.float(), acc.float(),
                            x0.float()]).cpu().tolist()
        rec = dict(c=self.canvas, t=self.call, conf=_r(host[0]), p2=_r(host[1]), lmargin=_r(host[2], 4),
                   masked=[bool(v) for v in host[3]], acc=[bool(v) for v in host[4]], x0=[int(v) for v in host[5]],
                   in_hash=_hash(ids.tolist()))
        if self.canvas == 1 and self.call == 1:
            if self.want_ref:
                STATE["ref"] = logp.clone()
            elif STATE.get("ref") is not None and STATE["ref"].shape == logp.shape:
                pr = STATE["ref"].exp()
                rec["kl"] = _r((pr * (STATE["ref"] - logp)).sum(-1).tolist(), 6)
        if self.inst is not None:
            rec["layers"] = self.inst.take()
        self.steps.append(rec)
        if self.stop:
            raise StopC1T1()


class Inst:
    """Instance-level wrap of a Gate 1.13-family LLaDA route's ``route`` (WS1 per-layer instrumentation)."""

    def __init__(self, route, rt):
        self.route, self.rt, self.rows = route, rt, {}
        orig = route.route

        def wrapped(q, k, v, layer, scale, instrument):
            out, kind, keep = orig(q, k, v, layer, scale, instrument)
            self.measure(q[0], k[0], v[0], out, keep, layer, scale)
            return out, kind, keep
        route.route = wrapped

    def measure(self, qh, kh, vh, out, keep, layer, scale):
        H, R, D = qh.shape
        KV, L = kh.shape[0], kh.shape[1]
        g = H // KV
        dense = F.scaled_dot_product_attention(qh[None], kh[None], vh[None], scale=scale, enable_gqa=True)[0]
        o = out[0].transpose(0, 1).float()
        df = dense.float()
        err = (o - df).flatten(1).norm(dim=1) / df.flatten(1).norm(dim=1).clamp_min(1e-12)
        s = torch.einsum("kgrd,kld->kgrl", qh.float().view(KV, g, R, D), kh.float()).reshape(H, R, L) * scale
        p = torch.softmax(s, -1)
        T = (L + 63) // 64
        p = F.pad(p, (0, T * 64 - L)).view(H, R, T, 64).sum(-1)
        m0 = self.rt.block_start // 64
        cap = (getattr(self.route.policy, "capture", None) or {}).get(layer)
        kp = (cap["keep"] if cap else keep).reshape((cap["keep"] if cap else keep).shape[0], -1)[:, :T].bool()
        if kp.shape[0] != H:
            kp = kp.repeat_interleave(H // kp.shape[0], 0)
        miss = (p[:, :, :m0] * (~kp[:, :m0])[:, None, :]).sum(-1)
        est = [cap["est_max"].float(), cap["est_mean"].float()] if cap else [miss.new_tensor(float("nan"))] * 2
        self.rows[layer] = torch.stack([err.amax(), err.mean(), miss.amax(), miss.mean(), est[0], est[1],
                                        err.argmax().float(), miss.amax(1).argmax().float()])
        del s, p

    def take(self):
        if not self.rows:
            return None
        nan = torch.full((8,), float("nan"), device="cuda")
        mat = torch.stack([self.rows.get(l, nan) for l in range(LAYERS)]).cpu().tolist()
        self.rows = {}
        return mat


def pert(route, rt, eps, seed):
    orig = route.route

    def wrapped(q, k, v, layer, scale, instrument):
        out, kind, keep = orig(q, k, v, layer, scale, instrument)
        g = torch.Generator(device=out.device)
        g.manual_seed(zlib.crc32(f"{seed}:{rt.block_start}:{rt.call_in_block}:{layer}".encode()))
        z = torch.randn(out.shape, generator=g, device=out.device, dtype=torch.float32)
        of = out.float()
        rms = of.pow(2).mean(-1, keepdim=True).sqrt()
        return (of + eps * rms * z).to(out.dtype), kind, keep
    route.route = wrapped
    return route


def make(h, name, *, capture=False):
    from experiments import gate2f_control as fc
    from experiments import gate2f_policy as fp
    r22, r21 = STATE["r22"], STATE["r21"]
    base = name[3:] if name.startswith("c1@") else name
    if base in ("allkept_fa4", "native_dense"):
        return r22.make_route(h, r21, r22.Arm(base, "llada"), audit=True)
    if base.startswith("pert@"):
        eps, seed = base[5:].split(":s")
        r = r22.make_route(h, r21, r22.Arm("allkept_fa4", "llada"), audit=True)
        return pert(r, h.a.rt, float(eps), int(seed))
    if base.startswith("fix@"):
        tier = int(base[4:]) / 100
        ctrl = fc.build(base, "llada", tuple(range(LAYERS)))
        pol = fp.make_policy(h.Policy3, ctrl, tuple(range(LAYERS)))
        r = r22.make_route(h, r21, r22.Arm(f"geo:2:disc=fast@{int(round(tier * 100))}", "llada"), audit=True,
                           policy_cls=pol)
        assert type(r.policy).__name__ == pol.__name__
        if capture:
            r.policy.capture = {}
        return r
    raise KeyError(name)


def run_arm(h, row, name, prefill_s, cname):
    r2e, r2d = STATE["r2e"], STATE["r2d"]
    stop = name.startswith("c1@")
    instrument = name == "fix@95"
    route = make(h, name, capture=instrument)
    inst = Inst(route, h.a.rt) if instrument else None
    obs = Obs(want_ref=name in ("allkept_fa4", "c1@allkept_fa4"), stop=stop, inst=inst)
    r2d.STATE["obs"] = obs
    t0 = time.perf_counter()
    res = None
    try:
        res = h.generate(row, route)
    except StopC1T1:
        pass
    finally:
        r2d.STATE["obs"] = None
    sec = time.perf_counter() - t0
    pub = dict(item_key=row["item_key"], idx=row["_idx"], arm=name, gate="2F", model="llada", cohort=cname,
               task=row.get("task"), stratum=row.get("stratum"), prompt_tokens=len(row["ids"]), seconds=sec,
               prefill_seconds=prefill_s, steps=len(obs.steps))
    shard = dict(item=row["id"], idx=row["_idx"], public=pub, steps=obs.steps)
    if res is not None:
        score, parsed = r2e.judge(row, res["text"])
        pub.update(T=len(res["tokens"]), N=res["N"], C=res["C"], N_over_C=res["N"] / max(res["C"], 1),
                   eos=bool(res["finished"]), score=score, parsed=parsed,
                   output_sha256=c.sha_text(json.dumps(res["tokens"])))
        shard.update(tokens=res["tokens"], text=res["text"])
    del route, inst
    return pub, shard


def cmd_run(args):
    os.umask(0o077)
    c.sealed_guard(args.out, *args.cohorts)
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY), out
    assert c.read(c.PROTOCOL).get("status") == "frozen", "Gate 2F runs require the frozen protocol"
    if not args.no_lease:
        c.checkpoint()
        c.lease_env()
    torch.set_grad_enabled(False)
    r2e, r2d, r21, r22 = bind()
    r21.STATE["model"] = "llada"
    from scripts.llada_value_compile_gate import Gate
    cohorts = {name: r2e.load_cohort(name, "llada", 8) for name in args.cohorts}
    all_rows = [r for rows, _ in cohorts.values() for r in rows]
    logf = c.private_dir(c.PRIVATE / "logs") / f"{out.parent.name}_{out.name}_llada_{int(time.time())}.log"

    def log(msg):
        line = f"[{c.utc()}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as f:
            f.write(line + "\n")
    lease_h = (lambda: round(c.lease_hours(), 4)) if not args.no_lease else (lambda: None)
    t0 = time.perf_counter()
    h = r22.make_harness(r21, "llada", all_rows, c.STUDY)
    r2d.install_step_hook(h)
    log(f"harness llada built in {time.perf_counter() - t0:.1f}s lease {lease_h()}")
    binding = dict(gate="2F", ws="1/2", model="llada", out=c.rel(out), utc=c.utc(), lease_hours=lease_h(),
                   **c.git_identity(), gate3=h.gate3, cohorts={k: dict(n=len(v[0]), render_sha256=v[1])
                                                               for k, v in cohorts.items()},
                   arms=list(args.arms), read_only=c.read_only_clean(), harness_build_seconds=time.perf_counter() - t0)
    c.write_public(c.RECEIPTS / f"binding_{out.parent.name}_{out.name}_llada_{int(time.time())}.json",
                   c.scrub_paths(binding))
    status = "complete"
    try:
        with Gate() as gate:
            for cname, (rows, _) in cohorts.items():
                sub = f"llada_{cname}"
                rows = [r for r in rows if r["_idx"] in set(args.items)] if args.items else rows
                rows = rows[:args.limit] if args.limit else rows
                shard_root = c.private_dir(c.PRIVATE / "shards" / c.run_key(out) / sub)
                arms = list(args.arms)
                if "allkept_fa4" in arms:                                   # KL reference first
                    arms.remove("allkept_fa4")
                    arms.insert(0, "allkept_fa4")
                for row in rows:
                    idx = row["_idx"]
                    pending = [a for a in arms if not (shard_root / arm_dir(a) / f"item_{idx:03d}.json").exists()]
                    if not pending:
                        continue
                    if not args.no_lease:
                        c.checkpoint(args.stop_hours)
                    STATE["ref"] = None
                    prefill_s = h.prefill(row)
                    t_item = time.perf_counter()
                    line = {}
                    if any(a != "allkept_fa4" for a in pending) and "allkept_fa4" not in pending and \
                            "allkept_fa4" in arms:                          # resumed item: rebuild the KL reference
                        run_arm(h, row, "c1@allkept_fa4", prefill_s, cname)
                    for a in pending:
                        if a == "c1@allkept_fa4":
                            continue
                        pub, shard = run_arm(h, row, a, prefill_s, cname)
                        pub["lease_hours"] = lease_h()
                        c.write_private(shard_root / arm_dir(a) / f"item_{idx:03d}.json", shard)
                        c.append_public(out / sub / arm_dir(a) / "records.jsonl", pub)
                        line[a] = (round(pub["score"], 1), pub["N"], pub["C"]) if "score" in pub else pub["steps"]
                        gc.collect()
                        torch.cuda.empty_cache()
                    STATE["ref"] = None
                    log(f"{sub} #{idx} {row.get('stratum')} P={len(row['ids'])} prefill={prefill_s:.1f}s "
                        f"arms={time.perf_counter() - t_item:.1f}s lease={lease_h()} " + json.dumps(line))
            binding["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
        log("soft cutoff reached")
    fin = dict(gate="2F", model="llada", out=c.rel(out), status=status, utc=c.utc(), lease_hours=lease_h(),
               gate_cumulative=binding.get("gate_cumulative"), **c.git_identity())
    c.write_public(out / f"run_llada_{status}_{int(time.time())}.json", c.scrub_paths(fin))
    log(f"run llada {status}")
    sys.stdout.flush()
    os._exit(0 if status == "complete" else 4)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cohorts", nargs="+", default=["ruler8k"], choices=("ruler8k", "ruler16k", "lbv1", "ruler32k"))
    r.add_argument("--arms", nargs="+", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--items", type=int, nargs="*", default=None)
    r.add_argument("--stop-hours", type=float, default=c.SOFT_CUTOFF_HOURS)
    r.add_argument("--no-lease", action="store_true")
    args = p.parse_args(argv)
    {"run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
