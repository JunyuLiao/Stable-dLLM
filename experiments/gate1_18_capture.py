"""Gate 1.18 Stage 0B capture: real multi-step ``(Q, K, V, W_O, sigma, exact o, BOS / M / optional, masked flags)``
forensics on the dense / all-kept native trajectory, the selector screen against the exact projected error
(``gate1_18_screen``) and teacher-forced all-layers-sparse probes, on LLaDA2.2-mini and SDAR-8B-Chat-b32.

``python -m experiments.gate1_18_capture <llada|sdar> <panel> <out> [--items N] [--probe-canvases 1 2]``

Panels: ``ruler32k_cal`` (fresh Gate 1.18 calibration cohort, both models), ``humaneval`` (first ``--items`` problems,
exposed), ``ruler4k`` (SDAR, the exposed Gate 1.14 V19 4K cohort). Driver arm: ``allkept_fa4`` (every KV64 tile kept;
the matched all-kept control of the sparse arms), native sampler unchanged. At canvases ``CANVASES`` the recorder
runs, side-effect free, on every GLOBAL layer of calls 1..8 (refresh ``t = 0`` at calls 1 / 5, held ``t = 1..3``):

* ``Forensics.event``: exact FP64 masses / outputs / per-tile centered value contributions, physics, every screen map
  and its true projected error (held maps re-evaluated at ``t = 1..3`` with the call's own exact state);
* probes (``--probe-canvases``, call 1): extra forwards of the same canvas (LLaDA: ``model.model`` + ``lm_head`` with
  ``store_cache = False``, no runtime counters; SDAR: ``Engine.forward`` whose block K/V writes are overwritten by
  the next real call) with every layer sparse under one probe config (live selection from that forward's own q / k
  / v), against the all-kept reference of the same PyTorch attention path -> masked-row KL and native accept-set
  agreement.

``sigma``: the residual-stream norm at the decoder-layer input (pre-hook on ``input_layernorm``; both models are
pre-norm, no ``v_norm``, no QKV / O bias: ``arch_audit``). Records are numbers only, in mode-0700
``<out>/snapshots/private`` (purged at closeout with SHA-256 receipts); the public receipt lists files and hashes.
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
from experiments import gate1_18_common as g18  # noqa: E402

DRIVER = "allkept_fa4"
CANVASES = {("llada", "ruler32k_cal"): (1, 2), ("llada", "humaneval"): (1, 8, 16),
            ("sdar", "ruler32k_cal"): (1, 2), ("sdar", "ruler4k"): (1, 3), ("sdar", "humaneval"): (1, 8, 16)}
SKIP = {"ruler32k_cal": 0.95, "ruler4k": 0.95892, "humaneval": 0.50}   # ruler4k: inherited Gate 1.16 B_ref
THRESHOLD = {"llada": 0.5, "sdar": 0.9}
SOURCES = ("experiments/gate1_18_capture.py", "experiments/gate1_18_screen.py", "experiments/gate1_18_kernels.py",
           "experiments/gate1_18_common.py")


# ----------------------------------------------------------------------------- shared recorder plumbing
class Capture:
    """Model-independent capture state around ``gate1_18_screen.Forensics``."""

    def __init__(self, model, panel, out, *, heads, kv, dim, probe_canvases, primal, sc):
        self.sc = sc
        self.model, self.panel = model, panel
        self.fx = sc.Forensics(model, panel, heads=heads, kv=kv, dim=dim, budget_skip=SKIP[panel], primal=primal)
        self.snap = g18.private_dir(Path(out) / "snapshots" / "private")
        self.canvases = CANVASES[(model, panel)]
        self.probe_canvases = tuple(c for c in probe_canvases if c in self.canvases)
        self.sigma, self.wo = {}, {}
        self.masked = None
        self.canvas = 0
        self.call = 0
        self.probing = None
        self.probe_kept, self.probe_optional_total = [], 0
        self.index = -1
        self.probes = []
        self.files = []
        self.seconds = dict(events=0., probes=0.)
        self.counts = dict(events=0, probe_points=0, probe_forwards=0)

    def begin_request(self, item, task):
        self.index += 1
        self.fx.begin_request(item, task)
        self.probes, self.canvas, self.call = [], 0, 0

    def new_canvas(self):
        self.canvas += 1
        self.call = 0
        self.fx.begin_canvas(self.canvas)

    def active(self):
        from experiments.gate1_18_screen import CALLS
        return self.probing is None and self.canvas in self.canvases and 1 <= self.call <= CALLS

    def event(self, layer, q, k, v, scale):
        import torch
        t0 = time.perf_counter()
        self.fx.event(layer, self.call, q, k, v, self.wo[layer], self.sigma[layer], self.masked, scale)
        torch.cuda.synchronize()
        self.seconds["events"] += time.perf_counter() - t0
        self.counts["events"] += 1

    def want_probe(self):
        return self.probing is None and self.canvas in self.probe_canvases and self.call == 1

    def run_probes(self, forward, ref_masked):
        """``forward(cfg) -> logits [R, V]`` runs one probe forward (the caller sets ``self.probing = cfg``)."""
        import torch
        t0 = time.perf_counter()
        res = dict(item=self.fx.item, task=self.fx.task, canvas=self.canvas, call=self.call,
                   masked=int(ref_masked.sum()), configs={})
        logits, kept = {}, {}
        for cfg in self.fx.probe_configs():
            self.probing, self.probe_kept = cfg, []
            logits[cfg] = forward(cfg)
            kept[cfg] = (sum(self.probe_kept), len(self.probe_kept))
            self.probing = None
            self.counts["probe_forwards"] += 1
        ref = logits[("allkept_ref", None)]
        for cfg, lg in logits.items():
            m = self.sc.probe_metrics(ref, lg, ref_masked, THRESHOLD[self.model])
            m.update(kept_optional=kept[cfg][0], layers=kept[cfg][1])
            res["configs"][f"{cfg[0]}@{cfg[1]}"] = m
        res["optional_total"] = self.probe_optional_total
        self.probes.append(res)
        torch.cuda.synchronize()
        self.seconds["probes"] += time.perf_counter() - t0
        self.counts["probe_points"] += 1

    def probe_attention(self, layer, q, k, v, scale):
        o, kept = self.fx.probe_attention(self.probing, layer, q, k, v, self.wo[layer], self.sigma[layer], scale)
        self.probe_kept.append(kept)
        return o

    def flush(self):
        import torch
        if self.fx.item is None:
            return
        path = self.snap / f"ev_{self.model}_{self.panel}_{self.index:03d}.pt"
        torch.save(dict(records=self.fx.records, probes=self.probes, item=self.fx.item, task=self.fx.task), path)
        self.files.append(path)
        self.fx.records, self.probes = [], []


def sigma_hooks(cap, layers):
    """Pre-hooks on every decoder layer's ``input_layernorm`` storing the per-row residual norm (FP32)."""
    def make(i):
        def hook(module, args):
            h = args[0]
            cap.sigma[i] = h.reshape(-1, h.shape[-1]).float().norm(dim=-1)
        return hook
    return [layer.input_layernorm.register_forward_pre_hook(make(i)) for i, layer in enumerate(layers)]


def arch_audit(model_key, layers, attn_attr, wo_attr):
    """Loaded-module architecture facts (pre-norm vs sandwich norm, v_norm, QKV / O biases)."""
    layer = layers[0]
    attn = getattr(layer, attn_attr)
    names = {n for n, _ in attn.named_modules()}
    params = {n for n, _ in attn.named_parameters()}
    return dict(model=model_key, decoder_layer=type(layer).__name__, attention=type(attn).__name__,
                layers=len(layers), attention_children=sorted(names - {""}),
                has_v_norm=any("v_norm" in n for n in names), qkv_or_v_bias=any(n.endswith("bias") and "dense" not in n
                                                                               and "o_proj" not in n for n in params),
                o_bias=getattr(getattr(attn, wo_attr), "bias", None) is not None,
                layer_norms=sorted(n for n, m in layer.named_children() if "norm" in n),
                residual_norm_site="input_layernorm pre-hook (pre-norm block: h + attn(norm(h)), "
                                   "post_attention_layernorm = pre-MLP norm)",
                wo_shape=list(getattr(attn, wo_attr).weight.shape))


def dg_static_audit():
    """DiffusionGemma (vLLM Gemma4 backbone) architecture facts from the pinned overlay source (no GPU)."""
    path = Path(g18.PIN_OVERLAY) / "vllm/model_executor/models/gemma4.py"
    text = path.read_text()
    return dict(model="dg", source=str(path.relative_to(Path(g18.PIN_OVERLAY))), source_sha256=g18.sha(path),
                has_v_norm="self.v_norm = RMSNorm(" in text and "v = self.v_norm(v)" in text,
                v_norm_has_weight="has_weight=False" in text.split("self.v_norm = RMSNorm(", 1)[1][:200],
                sandwich_norm="hidden_states = self.post_attention_layernorm(hidden_states)\n        hidden_states = "
                              "hidden_states + residual" in text,
                attention_bias="bias=config.attention_bias" in text,
                sigma_site="attention-output norm before post_attention_layernorm (sandwich norm: the residual "
                           "receives post_norm(o_proj(attn)), so the attention error is relative to ||o_proj(attn)||)",
                consequence="v_norm (no scale) makes every ||v_j|| = sqrt(D): value contrast is purely directional; "
                            "nu_0 cannot be ~0 on DG")


def receipt(cap, out, extra):
    files = {f.name: dict(sha256=g18.sha(f), bytes=f.stat().st_size) for f in sorted(cap.snap.glob("ev_*.pt"))}
    rec = dict(gate="1.18", stage="stage0b_capture", status="complete", model=cap.model, panel=cap.panel,
               driver_arm=DRIVER, canvases=list(cap.canvases), probe_canvases=list(cap.probe_canvases),
               screen_sha256=cap.sc.SCREEN_SHA, screen=json.loads(json.dumps(cap.sc.SCREEN)), files=files,
               snapshot_dir=str(cap.snap.relative_to(REPO)), counts=cap.counts,
               seconds={k: round(v, 2) for k, v in cap.seconds.items()},
               contents="per layer event: FP64 physics and screen-map kept counts / proxies / true projected errors; "
                        "per probe point: masked-row KL and accept-set agreement (numbers only: no values, prompts, "
                        "token ids or text)",
               frozen=g18.assert_frozen(), source_sha256=g18.source_hashes(SOURCES), utc=g18.utc(),
               lease_hours=round(g18.lease_hours(), 4), **extra)
    g18.write_public(Path(out) / "capture_receipt.json", rec)
    return rec


def setup(args):
    g = g18.install()
    g18.assert_frozen()
    g18.sealed_guard(args.panel, args.out)
    g18.checkpoint(args.stop_hours)
    os.umask(0o077)
    if (args.model, args.panel) not in CANVASES:
        raise SystemExit(f"no Gate 1.18 capture plan for {args.model} {args.panel}")
    args.out = args.out.resolve()
    if not args.out.is_relative_to(g18.S0F):
        raise SystemExit(f"Stage 0B capture outputs must be under {g18.S0F}")
    args.out.mkdir(parents=True, exist_ok=False)
    g.lease_env()
    g.preimport()
    return g


# ----------------------------------------------------------------------------- SDAR
def capture_sdar(args):
    setup(args)
    import torch
    torch.set_grad_enabled(False)
    from experiments import gate1_14_common as g14
    from experiments import gate1_14_sdar_runner as r14
    from experiments import gate1_14_sdar_runtime as rt
    from experiments import gate1_16_sdar_runner as s16
    from experiments import gate1_18_screen as sc
    s16.configure()
    if args.panel == "ruler32k_cal":
        rows = json.loads(g18.cohort_path("ruler32k_cal", "sdar").read_text())
        input_sha = g18.sha(g18.cohort_path("ruler32k_cal", "sdar"))
    else:
        rows, input_sha = r14.load_rows(args.panel)
    if args.items:
        rows = rows[:args.items]
    model, tok = rt.load_model(str(g14.SDAR_DIR))
    pin = s16.pin_rmsnorm()
    capacity = max(((len(r["ids"]) + r["budget"] + rt.BLOCK - 1) // rt.BLOCK) * rt.BLOCK for r in rows)
    engine = rt.Engine(model, capacity)
    cap = Capture("sdar", args.panel, args.out, heads=rt.HQ, kv=rt.HKV, dim=rt.HEAD_DIM,
                  probe_canvases=args.probe_canvases, primal=sc.ProductionPrimal(), sc=sc)
    for i, layer in enumerate(engine.layers):
        cap.wo[i] = layer.self_attn.o_proj.weight
    hooks = sigma_hooks(cap, engine.layers)
    audit = arch_audit("sdar", engine.layers, "self_attn", "o_proj")
    inner = s16.make_route(DRIVER, SKIP[args.panel], audit=False)

    class Route:
        def new_request(self):
            return inner.new_request()

        def new_canvas(self, s, e):
            cap.new_canvas()
            return inner.new_canvas(s, e)

        def begin_call(self, c):
            cap.call = c
            return inner.begin_call(c)

        def __call__(self, layer, q, k, v):
            if cap.probing is not None:
                o = cap.probe_attention(layer, q, k, v, rt.SCALE)
                if layer == 0:
                    cap.probe_optional_total = 0
                cap.probe_optional_total += q.shape[0] * max((k.shape[1] + 63) // 64 - 1, 0)
                return o.transpose(0, 1).to(q.dtype).contiguous()
            out = inner(layer, q, k, v)
            if cap.active():
                cap.event(layer, q, k, v, rt.SCALE)
            return out
    route = Route()
    original = engine.forward

    def forward(ids, start, phase, route_=None, logits=True):
        if phase == "denoise" and cap.probing is None:
            cap.masked = ids == rt.MASK_ID
        out = original(ids, start, phase, route_, logits)
        if phase == "denoise" and cap.want_probe():
            masked = cap.masked.clone()

            def probe(cfg):
                return original(ids, start, "denoise", route, True)
            cap.run_probes(probe, masked)
            cap.masked = masked
        return out
    engine.forward = forward
    started = time.time()
    for index, row in enumerate(rows):
        g18.checkpoint(args.stop_hours)
        ids = torch.tensor(row["ids"], device="cuda")
        first = ids.shape[0] // rt.BLOCK
        if first:
            engine.prefill(ids, first * rt.BLOCK)
        cap.begin_request(row["id"], row.get("task", args.panel))
        route.new_request()
        res = engine.generate(ids, row["budget"], route, prefilled=True)
        cap.flush()
        print(index, row["id"], "N", res["N"], "C", res["C"], "events", cap.counts["events"], "probes",
              cap.counts["probe_points"], "s", round(time.time() - started), flush=True)
    for h in hooks:
        h.remove()
    receipt(cap, args.out, dict(items=len(rows), input_sha256=input_sha, rmsnorm_pin=dict(pin, configs=s16.pin_receipt()),
                                arch_audit=audit, seconds_total=round(time.time() - started, 1)))
    sys.stdout.flush()
    os._exit(0)


# ----------------------------------------------------------------------------- LLaDA
def capture_llada(args):
    g = setup(args)
    import torch
    torch.set_grad_enabled(False)
    from experiments import gate1_16_llada_runner as r16
    from experiments import gate1_18_screen as sc
    r8 = r16.configure()
    from scripts.ruler import llada4k as base
    state = dict(cap=None, adapter=None, hooks=None, audit=None, he_index=-1)
    MASK = 156895

    def make_cap():
        if state["cap"] is None:
            state["cap"] = Capture("llada", args.panel, args.out, heads=16, kv=4, dim=128,
                                   probe_canvases=args.probe_canvases, primal=sc.ProductionPrimal(), sc=sc)
        return state["cap"]

    def hook_harness(harness, runtime):
        if state["hooks"] is not None:
            return
        cap = make_cap()
        layers = list(harness.model.model.layers)
        for i, layer in enumerate(layers):
            cap.wo[i] = layer.attention.dense.weight
        state["hooks"] = sigma_hooks(cap, layers)
        state["audit"] = arch_audit("llada", layers, "attention", "dense")
        fwd = harness._llada_forward

        def forward(input_ids=None, attention_mask=None, position_ids=None, **kw):
            denoise = bool(harness.in_joint) and cap.probing is None
            if denoise:
                if input_ids is None:
                    input_ids = kw.pop("inputs", None)
                s, e = runtime.block_start, runtime.block_end
                if s != state.get("block"):
                    state["block"] = s
                    cap.new_canvas()
                cap.masked = (input_ids[0, s:e] == MASK)
            out = fwd(input_ids, attention_mask, position_ids, **kw)
            if denoise:
                cap.call = int(runtime.call_in_block)
            if denoise and cap.want_probe():
                masked = cap.masked.clone()
                ids = input_ids[:, s:e]
                pos = torch.arange(s, e, device=ids.device)[None]
                adapter = state["adapter"]
                saved = (getattr(adapter, "audit", None), getattr(adapter, "profile", None),
                         getattr(runtime, "external_audit", None))

                def probe(cfg):
                    r = harness.model.model(input_ids=ids, position_ids=pos, attention_mask=None, use_cache=False,
                                            return_dict=True, output_router_logits=False)
                    return harness.model.lm_head(r.last_hidden_state).float()[0]
                if adapter is not None:
                    adapter.audit, adapter.profile = False, False
                runtime.external_audit = False
                try:
                    cap.run_probes(probe, masked)
                finally:
                    if adapter is not None:
                        adapter.audit, adapter.profile = saved[0], saved[1]
                    runtime.external_audit = saved[2]
                cap.masked = masked
            return out
        harness._llada_forward = forward

    route_factory = r8.Route

    def capture_route(harness, runtime, arm, *a, **kw):
        route = route_factory(harness, runtime, arm, *a, **kw)
        hook_harness(harness, runtime)
        cap = make_cap()
        inner = route.route

        def route_fn(q, k, v, layer, scale, instrument):
            qh, kh, vh = q[0], k[0], v[0]
            if cap.probing is not None:
                o = cap.probe_attention(layer, qh, kh, vh, scale)
                if layer == 0:
                    cap.probe_optional_total = 0
                cap.probe_optional_total += qh.shape[0] * max((kh.shape[1] + 63) // 64 - 1, 0)
                return o.transpose(0, 1).to(q.dtype)[None], None, None
            out = inner(q, k, v, layer, scale, instrument)
            cap.call = int(runtime.call_in_block)
            if cap.active():
                cap.event(layer, qh, kh, vh, scale)
            return out
        route.route = route_fn
        return route
    r8.Route = capture_route
    request = base.request

    def capture_request(h, a, row, mode):
        state["adapter"] = a
        cap = make_cap()
        state["block"] = None
        cap.begin_request(row["id"], row["task"])
        res = request(h, a, row, mode)
        cap.flush()
        print(cap.index, row["id"], "events", cap.counts["events"], "probes", cap.counts["probe_points"], flush=True)
        return res
    base.request = capture_request
    if args.panel == "humaneval":
        he_request = r8.HumanEvalHarness.request

        def request_he(self, prompt, audit):
            cap = make_cap()
            state["he_index"] += 1
            state["block"] = None
            cap.begin_request(f"humaneval/{state['he_index']:03d}", "humaneval")
            res = he_request(self, prompt, audit)
            cap.flush()
            print(cap.index, "events", cap.counts["events"], "probes", cap.counts["probe_points"], flush=True)
            return res
        r8.HumanEvalHarness.request = request_he
        input_sha = None
    else:
        path = g18.cohort_path("ruler32k_cal", "llada")
        input_sha = g18.sha(path)

        def rows_cal(panel):
            import llada  # noqa: F401  (bind the inherited harness before it swaps ``experiments``, as r8.ruler_rows)
            rows = json.loads(path.read_text())
            if args.items:
                rows = rows[:args.items]
            capacity = max(-(-(len(r["ids"]) + r["budget"] + 32) // 64) * 64 for r in rows)
            return rows, {r["id"]: r for r in rows}, capacity, input_sha, len(rows)
        r8.ruler_rows = rows_cal
    ns = argparse.Namespace(panel="humaneval" if args.panel == "humaneval" else "ruler32k", target=50 if
                            args.panel == "humaneval" else 95, output=args.out / "driver", arms=[DRIVER],
                            mode="screen", record_masks=0, stop_hours=args.stop_hours,
                            limit=args.items if args.panel == "humaneval" else 0)
    started = time.time()
    r16.run(ns)
    cap = state["cap"]
    receipt(cap, args.out, dict(items=cap.index + 1, input_sha256=input_sha, arch_audit=state["audit"],
                                seconds_total=round(time.time() - started, 1)))
    del g
    sys.stdout.flush()
    os._exit(0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=("llada", "sdar"))
    ap.add_argument("panel", choices=("ruler32k_cal", "humaneval", "ruler4k"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--items", type=int, default=0)
    ap.add_argument("--probe-canvases", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--stop-hours", type=float, default=g18.WORKER_CUTOFF_HOURS)
    args = ap.parse_args(argv)
    (capture_llada if args.model == "llada" else capture_sdar)(args)


if __name__ == "__main__":
    main()
