"""Gate 1.16 SDAR-8B-Chat-b32 worker: the Gate 1.14 item-major runner (shared prefill per prompt, native
low_confidence_dynamic 0.9 sampler, official scorer; ``gate1_14_sdar_runner`` helpers imported read-only) with the
Gate 1.16 Dual arms, real-mask recording for Stage 3 and the Stage 0B determinism diagnostic.

``run <ruler32k|ruler4k|humaneval> <target> <output> --arms A [B ...] [--mode audit|full] [--record-masks N]``
    Item-major: each prompt is prefilled once and every arm decodes it back-to-back in the same process (paired
    comparisons are same-process by construction). Sparse arms: ``geo:2:disc=fast`` (frozen Primal, through
    ``Policy116`` = bit-identical ``Policy113`` selection), ``dual:<mode>:<lambda>:<cap>`` (``select_threshold``),
    ``em:1`` / ``em:2`` (Gate 1.9 Exact Mass); controls ``allkept_fa4`` / ``native_dense``. ``--record-masks N``
    saves the first N refresh maps of every request per sparse arm to ``<arm>/private/masks_<i>.pt`` (Stage 3).
``determinism <output> [--items 4] [--arms geo:2:disc=fast em:1] [--runs 2]``
    Stage 0B: on exposed RULER 32K items 0..items-1, decodes every arm ``runs`` times back-to-back after one shared
    prefill and logs bit-exact checksums of every intermediate (layer input Q, canvas K, discovery log masses, FP8
    key copy, keep map, FA4 block lists / output / lse, merged output, logits) per (canvas, call, layer).
``compare <log> [<log> ...] --out <json>``
    First diverging tensor between runs (within a process) and between processes (same item / arm / run index).
"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
SKIP = {("ruler32k", 90): 0.90, ("ruler32k", 95): 0.95, ("ruler32k", 97): 0.97, ("ruler4k", 95): 0.95892,
        ("ruler4k", 97): 0.9805, ("humaneval", 50): 0.50, ("humaneval", 35): 0.35}
SKIP_SOURCE = ("ruler: B_ref_skip of results/gate1_6_wave_jdtc_20261203/stage2_calibration/attempt002/"
               "frozen_wave_jdtc_spec.json (llada_ruler32k 90/95/97, llada_ruler4k 95/97); humaneval: target / 100; "
               "Dual arms are budget-free (the budget is ignored)")
CONTROL_ARMS = ("native_dense", "allkept_fa4")
INHOUSE = ("geo:2:disc=fast", "em:1", "em:2", "fsem:1")
SOURCES = ("experiments/gate1_16_sdar_runner.py", "experiments/gate1_16_policy.py", "experiments/gate1_16_kernels.py",
           "experiments/gate1_16_common.py", "experiments/gate1_14_sdar_runner.py",
           "experiments/gate1_14_sdar_runtime.py", "experiments/gate1_14_policy.py", "experiments/gate1_14_common.py",
           "experiments/gate1_13_kernels.py", "experiments/gate1_13_policy.py", "experiments/gate1_11_kernels.py",
           "experiments/gate1_10_kernels.py", "experiments/gate1_9_kernels.py", "experiments/gate1_9_policy.py",
           "experiments/gate1_8_kernels.py")
POLICY_CLASS = None                 # Stage 0C capture installs a recording subclass of Policy116
DIAG = None                         # Stage 0B checksum logger


def allowed(name):
    from experiments import gate1_16_policy as p16
    if name in CONTROL_ARMS or name in INHOUSE:
        return True
    if p16.is_dual(name):
        p16.parse_arm116(name)
        return True
    return False


def parse_sdar(name):
    from experiments import gate1_9_policy as p19
    from experiments import gate1_16_policy as p16
    if p19.is_gate19(name):
        return p19.parse_arm19(name)
    return p16.parse_any(name)


def configure():
    """Re-point the Gate 1.14 SDAR harness globals at Gate 1.16 (lease, caches, cutoff; rendered cohorts and model
    pin stay the read-only Gate 1.14 artifacts) and install the frozen fast-lse adoption."""
    from experiments import gate1_14_common as g14
    from experiments import gate1_16_common as g
    g14.configure()
    g14.LEASE = g.LEASE
    g14.PRIVATE_CACHE = g.PRIVATE_CACHE
    g14.WORKER_CUTOFF_HOURS, g14.HARD_CAP_HOURS = g.WORKER_CUTOFF_HOURS, g.HARD_CAP_HOURS
    g.repoint_g111()
    return g14


RMSNORM_PIN = ("Stage 0B fix: the publisher's flash_attn Triton RMSNorm (_layer_norm_fwd_1pass_kernel; input / post-"
               "attention / q / k norms) is @triton.autotune'd over num_warps {1,2,4,8,16,32} by per-process timing, so "
               "different processes pick different reduction trees (the observed cross-session prefill-K divergence). "
               "Gate 1.16 prunes the autotuner to the legacy flash-attn heuristic num_warps = min(max(next_pow2(N) // "
               "256, 1), 8) (N = 4096 -> 8, N = 128 -> 1): one config per key, deterministic across processes. Every "
               "Gate 1.16 SDAR arm (Primal, Dual, EM, all-kept, dense) runs under it.")


def pin_rmsnorm():
    """Install the deterministic RMSNorm warp pin (after ``load_model``; before the first forward)."""
    import triton
    mod = sys.modules.get("flash_attn.ops.triton.layer_norm")
    assert mod is not None, "publisher RMSNorm module not loaded"
    kern = mod._layer_norm_fwd_1pass_kernel
    assert not kern.cache, "RMSNorm autotuner already ran in this process"

    def prune(configs, nargs, **kwargs):
        n = int(nargs["N"] if "N" in nargs else kwargs["N"])
        w = min(max(triton.next_power_of_2(n) // 256, 1), 8)
        chosen = [c for c in configs if c.num_warps == w]
        assert len(chosen) == 1, (n, w, [c.num_warps for c in configs])
        return chosen
    kern.early_config_prune = prune
    kern.gate116_pinned = True
    return dict(kernel="flash_attn.ops.triton.layer_norm._layer_norm_fwd_1pass_kernel",
                rule="num_warps = min(max(next_pow2(N) // 256, 1), 8)", n4096=8, n128=1)


def pin_receipt():
    """Chosen configs after the first forward (asserts the pin held for every key)."""
    mod = sys.modules["flash_attn.ops.triton.layer_norm"]
    kern = mod._layer_norm_fwd_1pass_kernel
    out = {str(k): int(c.num_warps) for k, c in kern.cache.items()}
    assert getattr(kern, "gate116_pinned", False) and out
    return out


# ------------------------------------------------------------------------------------------------ checksums (Stage 0B)
class Diag:
    """Bit-exact integer checksums of device tensors (position-weighted int64 sums: order-independent reduction)."""

    def __init__(self):
        self.ctx = dict(item=-1, arm="", run=-1, canvas=0, call=0, layer=-1)
        self.records = []
        self.weights = None

    def ck(self, t):
        import torch
        x = t.detach().contiguous().view(-1)
        nbytes = x.numel() * x.element_size()
        x = x.view(torch.int32) if nbytes % 4 == 0 else x.view(torch.uint8)
        n = x.numel()
        if self.weights is None or self.weights.numel() < n:
            self.weights = (torch.arange(max(n, 1 << 20), device=x.device, dtype=torch.int64) % 1000003) + 1
        return int((x.to(torch.int64) * self.weights[:n]).sum())

    def log(self, tag, t, layer=None):
        c = dict(self.ctx)
        if layer is not None:
            c["layer"] = layer
        self.records.append((c["item"], c["arm"], c["run"], c["canvas"], c["call"], c["layer"], tag,
                             self.ck(t) if t is not None else 0))


def _route_class():
    import torch
    from experiments import gate1_14_policy as p14
    from experiments import gate1_9_policy as p19
    from experiments import gate1_16_policy as p16
    from experiments.gate1_14_sdar_runtime import HKV, HQ, SCALE
    from experiments.gate1_8_kernels import FoldedSparse, fused_split_merge

    class DiagFolded(FoldedSparse):
        def pack(self, keep):
            r = super().pack(keep)
            DIAG.log("fold_cnt", self.lists.cnt)
            DIAG.log("fold_idx", self.lists.idx)
            return r

        def __call__(self, q, k, v):
            s = self.splits
            qb = q.transpose(0, 1)[None].expand(s, -1, -1, -1)
            kb = k.transpose(0, 1)[None].expand(s, -1, -1, -1)
            vb = v.transpose(0, 1)[None].expand(s, -1, -1, -1)
            out, lse, *_ = self.fwd(qb, kb, vb, softmax_scale=self.scale, causal=False,
                                    block_sparse_tensors=self.lists.lists, tile_mn=(128, 64), return_lse=True)
            DIAG.log("fa4_out", out)
            DIAG.log("fa4_lse", lse)
            y = fused_split_merge(out, lse, batch=1, splits=s, heads=self.units, rows=self.rows, y=self.y,
                                  out_strides=(out.stride(0), out.stride(1), out.stride(2)),
                                  lse_strides=(lse.stride(0), lse.stride(1), lse.stride(2)),
                                  y_strides=(0, self.y.stride(0), self.y.stride(1)),
                                  q=q, k=k, v=v, keep=self.keep, scale=self.scale, bos=self.bos)
            DIAG.log("merged", y)
            return y

    class Route116(p14.SparseRoute):
        """``p14.SparseRoute`` with the Gate 1.16 arm set (dual / geo through ``Policy116``, em through ``Policy19``)."""

        def __init__(self, name, skip, *, audit=True, record_masks=0, splits=1):
            from experiments.gate1_8_kernels import discovery_launch, llada_gqa_exact_discovery
            from experiments.gate1_bvsa_selectors import prefix_budget
            self.name, self.skip, self.audit, self.splits = name, skip, audit, splits
            self.discovery, self.prefix_budget = llada_gqa_exact_discovery, prefix_budget
            self.table = p14.disc_table()
            self.launch = lambda tiles: discovery_launch(self.table, tiles)
            self.allkept = name == "allkept_fa4"
            self.policy = None
            if not self.allkept:
                arm = parse_sdar(name)
                cls = p19.Policy19 if isinstance(arm, p19.Arm19) else (POLICY_CLASS or p16.Policy116)
                self.policy = cls(arm, kv_heads=HKV, record_masks=record_masks)
                self.arm = arm
            self.acc = p14.Accounting()
            self.consumers, self.kcount, self.kopt = {}, {}, {}
            self.buffers = {}
            self.refresh_kinds = {}

        def _consumer(self, keep, tiles, device):
            cls = DiagFolded if DIAG is not None else FoldedSparse
            c = cls(HQ, tiles, self.splits, SCALE, device)
            c.pack(keep.contiguous())
            return c

        def __call__(self, layer, q, k, v):
            if DIAG is None:
                return super().__call__(layer, q, k, v)
            DIAG.ctx["layer"] = layer
            DIAG.log("q", q)
            DIAG.log("k_canvas", k[:, self.start:self.end])
            DIAG.log("v_canvas", v[:, self.start:self.end])
            before = dict(self.consumers)
            out = super().__call__(layer, q, k, v)
            if self.consumers.get(layer) is not before.get(layer) and not self.allkept:
                DIAG.log("keep", self.consumers[layer].keep)
                if "lm" in self.buffers:
                    DIAG.log("lm_exact_buffer", self.buffers["lm"])
                pol = self.policy
                f8 = getattr(pol, "f8", {}).get(layer)
                if f8 is not None:
                    DIAG.log("fp8_keys", f8.buf[:, :f8.filled])
                    DIAG.log("fp8_chan", f8.chan)
                tiles = (k.shape[1] + 63) // 64
                lm = getattr(pol, "work", {}).get(("afp8_lm", q.shape[0], tiles))
                if lm is not None:
                    DIAG.log("lm_fast", lm)
            DIAG.log("out", out)
            return out

    return Route116


def make_route(name, skip, *, audit=True, record_masks=0):
    from experiments import gate1_14_policy as p14
    if name == "native_dense":
        return p14.DenseSDPA(audit=audit)
    return _route_class()(name, skip, audit=audit, record_masks=record_masks)


def describe(name, skip):
    from dataclasses import asdict
    from experiments.gate1_14_sdar_runtime import HKV, HQ
    if name in CONTROL_ARMS:
        return dict(name=name, control=True,
                    consumer="torch SDPA enable_gqa" if name == "native_dense" else "FoldedSparse all-kept (FA4)")
    arm = parse_sdar(name)
    d = arm.describe() if hasattr(arm, "describe") else asdict(arm)
    d.update(refresh="calls 1, 5, 9, ... of each canvas (r = 4)", kv_heads=HKV, units_per_kv=HQ // HKV,
             budget_skip=skip, policy="Policy19" if name.startswith("em:") else "Policy116")
    return d


# ------------------------------------------------------------------------------------------------ run
def run(args):
    from experiments import gate1_14_sdar_runner as r14
    from experiments import gate1_16_common as g
    g.sealed_guard(args.panel, args.output, *args.arms)
    if (args.panel, args.target) not in SKIP:
        raise SystemExit(f"Gate 1.16 SDAR panels are {sorted(SKIP)}")
    bad = [a for a in args.arms if not allowed(a)]
    if bad:
        raise SystemExit(f"Gate 1.16 SDAR worker refused arms {bad}")
    configure()
    os.umask(0o077)
    args.output = args.output.resolve()
    g.checkpoint(args.stop_hours)
    g.lease_env()
    g.preimport()
    import torch
    torch.set_grad_enabled(False)
    from experiments import gate1_14_common as g14
    from experiments import gate1_14_sdar_runtime as rt
    from scripts.llada_value_compile_gate import Gate
    rows, input_sha = r14.load_rows(args.panel)
    if args.limit:                                  # diagnostics / capture only (not a scored panel claim)
        rows = rows[:args.limit]
    skip = SKIP[(args.panel, args.target)]
    scorer = r14.Scorer(args.panel)
    args.output.mkdir(parents=True, exist_ok=False)
    g.private_dir(args.output / "private")
    model, tok = rt.load_model(str(g14.SDAR_DIR))
    pin = pin_rmsnorm()
    capacity = max(((len(r["ids"]) + r["budget"] + rt.BLOCK - 1) // rt.BLOCK) * rt.BLOCK for r in rows)
    engine = rt.Engine(model, capacity)
    common = dict(rmsnorm_pin=dict(pin, description=RMSNORM_PIN), gate="1.16", panel=args.panel, target=args.target, budget_skip=skip, skip_source=SKIP_SOURCE,
                  mode=args.mode, clean_limit=args.clean_limit, requests=len(rows), limit=args.limit,
                  input_sha256=input_sha, sampler=g14.read(g14.S1 / "sampler_protocol.json"),
                  model_identity_sha256=g14.sha(g14.S1 / "model_identity.json"), source_sha256=g.source_hashes(SOURCES),
                  frozen_kernels=g.assert_frozen(), lease_sha256=g.sha(g.LEASE / "lease.json"),
                  runtime="direct HF submodules + static K/V; MPS lease; item-major same-process arms",
                  scorer=getattr(scorer, "identity", "scripts/v27_humaneval sandbox (score_humaneval)"))
    arms = {}
    for name in args.arms:
        d = args.output / name.replace(":", "_").replace("=", "-")
        d.mkdir()
        g.private_dir(d / "private")
        g.write_public(d / "binding.json", dict(common, arm=describe(name, skip)))
        rec_masks = args.record_masks if name not in CONTROL_ARMS else 0
        arms[name] = dict(dir=d, audit=make_route(name, skip, audit=True, record_masks=rec_masks),
                          clean=make_route(name, skip, audit=False) if args.mode == "full" else None,
                          pub=(d / "records.jsonl").open("x"), priv=(d / "private/predictions.jsonl").open("x"),
                          preds=[], started=time.time(), masks=rec_masks)
    with Gate() as gate:
        for index, row in enumerate(rows):
            g.checkpoint(args.stop_hours)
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
        for name, a in arms.items():
            a["pub"].close()
            a["priv"].close()
            score = scorer.aggregate(rows, a["preds"])
            g.write_public(a["dir"] / "score.json", score)
            files = ("binding.json", "records.jsonl", "score.json", "private/predictions.jsonl")
            g.write(a["dir"] / "final_complete.json", dict(status="complete", requests=len(rows), mode=args.mode,
                                                           seconds=time.time() - a["started"],
                                                           gate_cumulative=gate.snapshot(),
                                                           rmsnorm_configs=pin_receipt(),
                                                           files={f: g.sha(a["dir"] / f) for f in files}))
            print(name, args.panel, args.target, "accuracy", round(score["accuracy"], 2), flush=True)


# ------------------------------------------------------------------------------------------------ Stage 0B
def determinism(args):
    global DIAG
    from experiments import gate1_14_sdar_runner as r14
    from experiments import gate1_16_common as g
    configure()
    os.umask(0o077)
    out = args.output.resolve()
    g.checkpoint()
    g.lease_env()
    g.preimport()
    import torch
    torch.set_grad_enabled(False)
    from experiments import gate1_14_common as g14
    from experiments import gate1_14_sdar_runtime as rt
    rows, input_sha = r14.load_rows("ruler32k")
    rows = rows[:args.items]
    out.mkdir(parents=True, exist_ok=False)
    model, _ = rt.load_model(str(g14.SDAR_DIR))
    pin = pin_rmsnorm() if args.pin else None
    capacity = max(((len(r["ids"]) + r["budget"] + rt.BLOCK - 1) // rt.BLOCK) * rt.BLOCK for r in rows)
    engine = rt.Engine(model, capacity)
    DIAG = Diag()
    fwd = engine.forward

    def forward(ids, start, phase, route=None, logits=True):
        r = fwd(ids, start, phase, route, logits)
        if phase == "denoise" and r is not None and DIAG is not None:
            DIAG.log("logits", r, layer=99)
        return r
    engine.forward = forward
    summary = []
    for index, row in enumerate(rows):
        ids = torch.tensor(row["ids"], device="cuda")
        first = ids.shape[0] // rt.BLOCK
        engine.prefill(ids, first * rt.BLOCK)
        DIAG.ctx.update(item=index, arm="prefill", run=0, canvas=0, call=0)
        for layer in (0, 17, 35):
            DIAG.log("prefill_k", engine.kv.k[layer, :, :first * rt.BLOCK], layer=layer)
        for name in args.arms:
            saved, DIAG = DIAG, None                  # plain (uninstrumented, no extra syncs) back-to-back runs
            for run_i in range(args.runs):
                route = make_route(name, 0.95, audit=True)
                route.new_request()
                res = engine.generate(ids, row["budget"], route, prefilled=True)
                summary.append(dict(item=index, arm=name, run=run_i, instrumented=False, N=res["N"], C=res["C"],
                                    T=len(res["tokens"]), output_sha256=r14.digest(res["tokens"])))
                print(index, name, "plain", run_i, summary[-1]["output_sha256"][:12], "N", res["N"], flush=True)
            DIAG = saved
            for run_i in range(args.runs):
                route = make_route(name, 0.95, audit=True)
                route.new_request()
                DIAG.ctx.update(item=index, arm=name, run=run_i, canvas=0, call=0)
                nc, bc = route.new_canvas, route.begin_call

                def new_canvas(s, e, nc=nc):
                    DIAG.ctx.update(canvas=DIAG.ctx["canvas"] + 1, call=0)
                    return nc(s, e)

                def begin_call(c, bc=bc):
                    DIAG.ctx.update(call=c)
                    return bc(c)
                route.new_canvas, route.begin_call = new_canvas, begin_call
                res = engine.generate(ids, row["budget"], route, prefilled=True)
                summary.append(dict(item=index, arm=name, run=run_i, instrumented=True, N=res["N"], C=res["C"],
                                    T=len(res["tokens"]), output_sha256=r14.digest(res["tokens"])))
                print(index, name, run_i, summary[-1]["output_sha256"][:12], "N", res["N"], flush=True)
    g.private_dir(out / "private")
    torch.save(DIAG.records, out / "private" / "checksums.pt")
    g.write(out / "runs.json", dict(gate="1.16", stage="0B", items=args.items, arms=args.arms, runs=args.runs,
                                    rmsnorm_pin=pin, rmsnorm_configs=pin_receipt() if pin else None,
                                    input_sha256=input_sha, records=len(DIAG.records), summary=summary,
                                    frozen_kernels=g.assert_frozen(), source_sha256=g.source_hashes(SOURCES)))


def first_divergence(a, b):
    """First (canvas, call, layer, tag) where two checksum streams differ (``None`` if identical)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x[3:7] != y[3:7]:
            return dict(index=i, kind="schedule", a=list(x[3:7]), b=list(y[3:7]))
        if x[7] != y[7]:
            return dict(index=i, kind="value", canvas=x[3], call=x[4], layer=x[5], tag=x[6])
    if len(a) != len(b):
        return dict(index=min(len(a), len(b)), kind="length", a=len(a), b=len(b))
    return None


def compare(args):
    import torch
    from experiments import gate1_16_common as g
    logs = [torch.load(Path(p) / "private" / "checksums.pt") for p in args.logs]
    streams = []
    for recs in logs:
        s = defaultdict(list)
        for r in recs:
            s[(r[0], r[1], r[2])].append(r)
        streams.append(s)
    out = dict(within_process=[], across_process=[])
    for pi, s in enumerate(streams):
        for (item, arm, run_i), recs in sorted(s.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
            if run_i == 0 or arm == "prefill":
                continue
            d = first_divergence(s[(item, arm, 0)], recs)
            out["within_process"].append(dict(process=pi, item=item, arm=arm, run=run_i, identical=d is None,
                                              first_divergence=d))
    for pi in range(1, len(streams)):
        for key in sorted(streams[0]):
            if key in streams[pi]:
                d = first_divergence(streams[0][key], streams[pi][key])
                out["across_process"].append(dict(processes=[0, pi], item=key[0], arm=key[1], run=key[2],
                                                  identical=d is None, first_divergence=d))
    tags = defaultdict(int)
    for rec in out["within_process"] + out["across_process"]:
        if rec["first_divergence"] and rec["first_divergence"].get("tag"):
            tags[rec["first_divergence"]["tag"]] += 1
    out["first_divergence_tags"] = dict(tags)
    out["logs"] = [str(Path(p)) for p in args.logs]
    g.write(args.out, out, exist_ok=True)
    print(json.dumps(dict(tags=out["first_divergence_tags"],
                          within_identical=sum(r["identical"] for r in out["within_process"]),
                          within_total=len(out["within_process"]),
                          across_identical=sum(r["identical"] for r in out["across_process"]),
                          across_total=len(out["across_process"])), indent=1))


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
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--stop-hours", type=float, default=11.5)
    s = sub.add_parser("determinism")
    s.add_argument("output", type=Path)
    s.add_argument("--items", type=int, default=4)
    s.add_argument("--arms", nargs="+", default=["geo:2:disc=fast", "em:1"])
    s.add_argument("--runs", type=int, default=2)
    s.add_argument("--pin", type=int, default=1, help="1 = deterministic RMSNorm pin (the Stage 0B fix)")
    s = sub.add_parser("compare")
    s.add_argument("logs", nargs="+")
    s.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    {"run": run, "determinism": determinism, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
