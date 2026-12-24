"""Gate 2S-2 (D-066) DiffusionGemma live runner: one vLLM build per process (``FULL`` for ``dense_full_fix51994``,
``PIECEWISE`` for every other arm), item-major resumable jobs over the frozen Gate 2S-2 cohorts.

Runtime (pinned interpreter + overlay; FA4_LOCAL_FIX=1 / FIX_51994=1 bound before vLLM import by
``gate0_diffusiongemma_runner.bind_runtime``; native sampler, native stopping, canvas 256, <= 48 calls / canvas):

* native dense arms (``dense_full_fix51994`` FULL / ``dense_piecewise`` PIECEWISE): the native vLLM FA4 path;
* in-house sparse arms: the frozen Gate 3 ``install_g3_runtime`` GLOBAL hook (``ResidentPagedFA4`` consumer,
  ``fast_policy_class`` = Policy113DG + ``gate3_kernels.select_principled_fast``, Exact Mass ``select_fused``,
  r = 4 refresh at calls 1, 5, 9, ...) with a per-arm optional-tile budget rule: fixed B (GW-90K ``primal_b64`` /
  ``primal_b128`` / ``em2b_b128``) or ``prefix_budget(T, mandatory, S)`` (``geo@90`` / ``geo@95`` / ``em:2`` = 2B);
* ``sota:*`` arms: the five GLOBAL layers gather the paged K / V and run ``gate2s2_common.make_sota_route``
  (``CountedSotaRoute`` exact FP32 consumer over each frozen method's read set, ``layer0 = 5``); LOCAL layers,
  prefill and commit stay native. Untimed algorithmic emulation: an allocator retry is recorded as
  ``sota_emulation_allocation_retries``; ``torch.cuda.empty_cache()`` after every SOTA request.

Request seeds: RULER 42 (DG RULER protocol), GW-90K the GraphWalks law, LongBench-v2 the historical 503 law.
Records: public ``<stage>/<panel>/<phase>/<arm>/records.jsonl`` (no prompts / gold / token IDs / text); private
output ids ``private/shards/<panel>/<phase>/<arm>/<item_key>.json``; first-call 5-layer keep maps of the map arms
(first 16 items) ``private/real_maps/<panel>/<arm>/private/masks_<item_key>.pt``.

Subcommands: ``smoke`` (pre-freeze, exposed / synthetic inputs only) | ``run``.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s2_common as c  # noqa: E402

STATE = {}


# ================================================================================================ setup
def repoint_g3():
    from experiments import gate3_common as g3
    g3.STUDY, g3.LEASE, g3.PRIVATE, g3.PRIVATE_CACHE = c.STUDY, c.LEASE, c.PRIVATE, c.PRIVATE_CACHE
    g3.S1, g3.S2, g3.S3, g3.FINAL, g3.QUEUE = c.S0, c.S3, c.S4, c.FINAL, c.QUEUE
    g3.TARGET_HOURS, g3.WORKER_CUTOFF_HOURS, g3.HARD_CAP_HOURS = c.TARGET_HOURS, c.WORKER_CUTOFF_HOURS, \
        c.HARD_CAP_HOURS
    g3.sealed_guard = c.sealed_guard
    g3.checkpoint = lambda stop_hours=c.WORKER_CUTOFF_HOURS: c.checkpoint(stop_hours)
    g3.lease_hours = lambda: c.lease_hours()
    return g3


def setup():
    g3 = repoint_g3()
    g3.setup_worker()
    import torch
    from experiments import gate1_13_kernels as k13
    from experiments.gate3_kernels import install_selector_adoption
    from experiments import gate3_dg_e2e as e3
    k13.require_adoption()
    install_selector_adoption(c.G3_SELECTOR_ADOPTION)
    e3._paths()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(c.LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    c.bind_caches()
    from experiments.gate0_diffusiongemma_runner import bind_runtime
    binding = bind_runtime(c.PRIVATE_CACHE / "fa4_local_fix")
    assert binding["FIX_51994"] == "1" and binding["FA4_LOCAL_FIX"] == "1"
    torch.set_grad_enabled(False)
    return binding


def install_runtime():
    """``runtime.Runtime`` = Gate 3 ``G3Runtime`` subclass with per-arm budget rules, in-house accounting, first-call
    keep-map recording and the SOTA route path. Returns the inherited GraphWalks runner module (``Worker``)."""
    import torch
    from experiments.diffusiongemma_longbench_20261117 import kernels, runtime
    from experiments.gate1_8_latency import OPERATOR
    from experiments import gate3_dg_e2e as e3
    gqa = json.loads((OPERATOR / "gqa_binding.json").read_text())["config"]
    runner = e3.install_g3_runtime(gqa)
    base = runtime.Runtime

    class G2S2Runtime(base):
        budget_rule = None
        sota_route = None
        record = None                        # list collecting first-call keep maps (audit) or None

        def reset(self, prompt_length):
            super().reset(prompt_length)
            self.sota_pending, self.sota_canvas = True, None
            self.nonfinite_dev = None

        def attention(self, impl, layer, query, key, value, cache, md, output, *args, **kwargs):
            if self.phase != "denoise":
                return super().attention(impl, layer, query, key, value, cache, md, output, *args, **kwargs)
            import re
            index = int(re.search(r"layers\.(\d+)\.", layer.layer_name).group(1))
            if index not in runtime.GLOBAL:
                return None
            if self.sota_route is not None:
                return self.sota_attention(impl, index, query, cache, md, output)
            if self.policy is not None and self.budget_rule is not None:
                tiles = math.ceil(self.length / 64)
                mand = math.ceil(self.current_end / 64) - self.current_start // 64
                self.mass_optional_budget = self.budget_rule(tiles, mand)
            out = super().attention(impl, layer, query, key, value, cache, md, output, *args, **kwargs)
            if self.policy is not None and self.audit:
                if self.record is not None and self.canvas == 1 and self.call == 1 and len(self.record) < 5:
                    n = md.num_actual_tokens
                    sig = (index, self.length, n, self.current_start, self.current_end)
                    self.record.append(dict(layer=index, length=self.length, m0=self.current_start // 64,
                                            budget=int(self.mass_optional_budget),
                                            keep=self.maps[sig]["keep"].detach().cpu().clone()))
                n = md.num_actual_tokens
                bad = (~torch.isfinite(output[:n])).any().to(torch.int64)
                self.nonfinite_dev = bad if self.nonfinite_dev is None else self.nonfinite_dev + bad
            return out

        def sota_attention(self, impl, index, query, cache, md, output):
            n, length = md.num_actual_tokens, self.length
            q = query[:n].transpose(0, 1)
            assert q.shape[0] == 16 and q.shape[-1] == 512 and impl.scale == 1.
            assert impl.logits_soft_cap in (None, 0.)
            buf = self.workspace(query, rank=0, with_value=True, allocate_kv=True)["kv"]
            k, v = kernels.gather(cache, md.block_table[0], length, 512, buffers=buf)
            route = self.sota_route
            if self.sota_pending:
                route.new_request(prompt_len=self.prompt_length)
                self.sota_pending = False
            canvas = (self.current_start, self.current_end)
            if canvas != self.sota_canvas:
                self.sota_canvas = canvas
                route.new_canvas(*canvas)
            route.begin_call(self.call)
            out = route(index, q, k.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous())
            if self.audit:
                self.counts["refresh_layer_calls"] += 1
                self.counts["consumer_paged_calls"] += 1
                self.counts["sota_exact_consumer_calls"] += 1
            output[:n].copy_(out.transpose(0, 1))
            return output

    runtime.Runtime = G2S2Runtime
    return runner, gqa


# ================================================================================================ arms
def set_arm(worker, name):
    """Bind one arm to the live runtime (policy objects are rebuilt per arm switch; SOTA routes cached)."""
    from experiments import gate3_dg_e2e as e3
    arm = c.Arm(name)
    rt = worker.rt
    worker.arm = name
    rt.sota_route, rt.policy, rt.budget_rule, rt.epsilon = None, None, None, None
    if arm.kind == "sota":
        routes = STATE.setdefault("routes", {})
        if name not in routes:
            routes[name] = c.make_sota_route(arm)
        rt.sota_route = routes[name]
    elif arm.kind != "dense":
        rt.policy = e3.make_policy(arm.policy_spec())
        rt.budget_rule = arm.budget_rule()
        rt.mass_optional_budget = 128
    return arm


def expected_refresh(arm, calls):
    if arm.kind == "sota":
        return 5 * sum(calls)
    return 5 * sum((n + 3) // 4 for n in calls)


# ================================================================================================ request
def request(worker, row, tokens, *, clean, arm, max_tokens, seed, record_maps=False):
    """One native request (the inherited ``Worker.request`` contract with a per-item ``max_tokens`` and seed)."""
    import numpy as np
    import torch
    from torch._dynamo.utils import counters
    from vllm import SamplingParams
    from experiments.diffusiongemma_graphwalks_20261121.runner import DisabledStore
    from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, json_bytes
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    params = SamplingParams(max_tokens=max_tokens, temperature=1.0, skip_special_tokens=False)
    rt = worker.rt
    rt.audit = not clean
    rt.reset(len(tokens))
    rt.timing_spans = []
    rt.record = [] if (record_maps and not clean and rt.policy is not None) else None
    worker.native.STATE.update(active=True, calls=DisabledStore())
    stats0 = torch.cuda.memory_stats()
    initial = (worker.capture_count, worker.jit_count, sum(counters["stats"].values()), stats0["num_alloc_retries"])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        result = worker.model.generate([{"prompt_token_ids": tokens}], params, use_tqdm=False)[0].outputs[0]
        torch.cuda.synchronize()
        end_t = time.perf_counter()
    finally:
        worker.native.STATE["active"] = False
    W = end_t - start
    S = end_t - rt.denoise_begin if rt.denoise_begin is not None else None
    end = (worker.capture_count, worker.jit_count, sum(counters["stats"].values()),
           torch.cuda.memory_stats()["num_alloc_retries"])
    output = list(result.token_ids)
    metrics = rt.finish()
    if not clean:
        metrics.update(worker.timing.finish(rt))
    calls = rt.canvas_calls + ([rt.call] if rt.call else [])
    counts = metrics["counts"]
    if not calls or not all(1 <= n <= 48 for n in calls) or sum(calls) != counts["N"] or len(calls) != counts["C"]:
        raise ValueError("Invalid native trajectory accounting")
    if not clean:
        if counts["local_kept"] != counts["local_eligible"]:
            raise ValueError("Unexpected LOCAL sparsity")
        if arm.kind != "dense":
            if counts["consumer_paged_calls"] != 5 * counts["N"] or \
                    counts["refresh_layer_calls"] != expected_refresh(arm, calls):
                raise ValueError(f"Unexpected support dispatch {counts['consumer_paged_calls']} "
                                 f"{counts['refresh_layer_calls']} {expected_refresh(arm, calls)}")
    if result.finish_reason not in ("stop", "length") or len(output) > max_tokens:
        raise ValueError("Unexpected native finish")
    rec = dict(T=len(output), finish_reason=result.finish_reason, canvas_calls=calls, N=counts["N"], C=counts["C"],
               output_sha256=digest(json_bytes(output)), rng_seed=seed, max_tokens=max_tokens,
               prompt_tokens=len(tokens), W_seconds=W, S_seconds=S, prefill_seconds=None if S is None else W - S,
               captures_inside=end[0] - initial[0], compiles_inside=end[1] - initial[1],
               dynamo_stat_delta=end[2] - initial[2], allocation_retries=end[3] - initial[3],
               peak_allocated_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    if not clean:
        rec["audit_S_cuda_seconds"] = metrics.get("S_seconds")
        rec["accounting"] = accounting(arm, rt, counts)
        rec["nonfinite_layer_calls"] = rec["accounting"].get("nonfinite_layer_calls", 0)
    if arm.kind == "sota":
        rec["sota_emulation_allocation_retries"] = rec["allocation_retries"]
        rec["allocation_retries"] = 0
    maps = rt.record
    rt.record = None
    return rec, output, maps


def accounting(arm, rt, counts):
    """GLOBAL-scope accounting: in-house from the audited refresh entries (D-062 field names); SOTA from the route."""
    if arm.kind == "sota":
        acc = c.sota_accounting(rt.sota_route)
        acc["denoise_layer_calls"] = 5 * counts["N"]
        return acc
    ref_opt = 0
    for e in rt.entries:
        ref_opt += 16 * math.ceil(e["nquery"] / 128) * (e["current_start"] // 64) * (e["first"] + e["history"])
    acc = dict(eligible_tiles=counts.get("global_eligible", 0), kept_tiles=counts.get("global_kept", 0),
               optional_tiles=counts.get("global_optional_eligible", 0),
               kept_optional_tiles=counts.get("global_optional_kept", 0),
               mandatory_tiles=counts.get("global_mandatory", 0),
               refresh_layer_calls=counts.get("refresh_layer_calls", 0) if arm.kind != "dense" else 0,
               held_layer_calls=counts.get("held_layer_calls", 0), denoise_layer_calls=5 * counts["N"],
               refresh_opt_tiles=ref_opt if arm.kind != "dense" else 0,
               nonfinite_layer_calls=0 if rt.nonfinite_dev is None else int(rt.nonfinite_dev),
               local_eligible=counts.get("local_eligible", 0), local_kept=counts.get("local_kept", 0),
               local_skip=1 - counts.get("local_kept", 0) / max(1, counts.get("local_eligible", 0)),
               global_eligible_pairs=counts.get("global_eligible_pairs", 0),
               global_kept_pairs=counts.get("global_kept_pairs", 0))
    if rt.policy is not None and hasattr(rt.policy, "stats"):
        try:
            acc["policy_events"] = dict(rt.policy.stats.summary().get("events", {}))
        except Exception:                                        # noqa: BLE001 (descriptive only)
            pass
    return acc


# ================================================================================================ jobs
def stage_of(panel):
    return c.PANEL_STAGE[panel]


def leaf(panel, phase, arm):
    return stage_of(panel) / panel / phase / c.arm_dir(arm)


def shard_dir(panel, phase, arm):
    return c.SHARDS / panel / phase / c.arm_dir(arm)


def done_keys(panel, phase, arm):
    return {r["item_key"] for r in c.load_jsonl(leaf(panel, phase, arm) / "records.jsonl")}


def panel_meta(panel):
    if panel in ("dg_ruler32k", "dg_ruler128k"):
        return dict(seed_context=None)
    if panel == "dg_gw90k":
        return dict(seed_context="GraphWalks")
    return dict(seed_context="lbv2")


def seed_of(panel, row):
    if panel in ("dg_ruler32k", "dg_ruler128k", "dg_lbv2_strat60"):
        return int(row["rng_seed"])
    from experiments.diffusiongemma_graphwalks_20261121.runner import request_seed
    os.environ["GATE0_SEED_CONTEXT"] = "GraphWalks"
    return request_seed(row["id"], int(row.get("seed", 42)))


def public_record(panel, phase, arm, row, rec):
    out = dict(item_key=row["item_key"], idx=row["_idx"], panel=panel, phase=phase, arm=arm,
               setting=c.setting_class(arm), effkv_class=c.method_class(arm), input_sha256=row["input_sha256"],
               utc=c.utc(), lease_hours=round(c.lease_hours(), 4), **rec)
    for k in ("task", "task_base", "length", "difficulty", "truncated", "bin", "problem_type"):
        if k in row:
            out[k] = row[k]
    return out


def warmup_row():
    """Exposed GW-45K dev15 ``gw-639`` (Gate 3 warm-up item; discarded)."""
    from experiments import gate3_dg_e2e as e3
    _, prep, rows = e3.gw45k_items()
    row = dict(rows[c.GW_WARM])
    toks = e3.load_tokens(prep, row)
    return row, toks


def run_job(worker, gate, job, args, log):
    """One job = (panel, [(phase, arms), ...]): item-major over the panel's items (per item every audit arm, then every
    clean arm in a counterbalanced order); resumable per (phase, arm, item); optional monotone item-boundary guard."""
    import torch
    from experiments import gate2s2_cohorts as co
    from experiments.gate3_stage1 import locked_clocks
    panel, phases = job["panel"], job["phases"]
    arms_all = [a for _, arms in phases for a in arms]
    c.sealed_guard(panel, *arms_all)
    rows = co.load(panel)
    if job.get("subset") == "clean30":
        rows = [r for r in rows if r.get("clean_subset")]
    if args.limit:
        rows = rows[:args.limit]
    any_clean = any(ph == "clean" for ph, _ in phases)
    map_arms = set(c.RECORD_MAP_ARMS.get(panel, ()))
    done = {(ph, a): done_keys(panel, ph, a) for ph, arms in phases for a in arms}
    guard = job.get("guard_hours")
    info = dict(job=job, started_utc=c.utc(), lease_hours_start=round(c.lease_hours(), 4), requests=0,
                skipped_done=0, guard_stop=None, warmup=[])
    with locked_clocks(args.lock if any_clean else 0) as clk:
        info["clock"] = clk
        if any_clean:
            wrow, wtok = warmup_row()
            for a in dict.fromkeys(a for ph, arms in phases if ph == "clean" for a in arms):
                c.checkpoint(args.stop_hours)
                arm = set_arm(worker, a)
                rec, _, _ = request(worker, wrow, wtok, clean=True, arm=arm, max_tokens=c.WARM_TOKENS,
                                    seed=seed_of("dg_gw90k", wrow))
                info["warmup"].append(dict(arm=a, W_seconds=rec["W_seconds"], N=rec["N"], T=rec["T"],
                                           compiles_inside=rec["compiles_inside"]))
                log(f"warmup {panel} {a} W {rec['W_seconds']:.2f} N {rec['N']} T {rec['T']}")
        for row in rows:
            if guard is not None and c.lease_hours() >= guard:
                info["guard_stop"] = dict(at_idx=row["_idx"], lease_hours=round(c.lease_hours(), 4),
                                          rule=f"pre-registered monotone guard {guard} h at an item boundary")
                log(f"guard stop {panel} at item {row['_idx']}")
                break
            work = [(ph, a) for ph, arms in phases for a in arms if row["item_key"] not in done[(ph, a)]]
            info["skipped_done"] += sum(len(arms) for _, arms in phases) - len(work)
            if not work:
                continue
            c.checkpoint(args.stop_hours)
            tokens = co.tokens_of(row)
            assert len(tokens) + row["budget"] + c.RESERVE <= c.CONTEXT
            seed = seed_of(panel, row)
            audit = [w for w in work if w[0] == "audit"]
            clean = [w for w in work if w[0] == "clean"]
            random.Random(1000003 * (row["_idx"] + 1) + len(panel)).shuffle(clean)
            for ph, a in audit + clean:
                is_clean = ph == "clean"
                arm = set_arm(worker, a)
                rec_maps = (not is_clean) and a in map_arms and row["_idx"] < c.REAL_MAP_ITEMS
                for attempt in range(3):
                    before = gate.snapshot()
                    rec, output, maps = request(worker, row, tokens, clean=is_clean, arm=arm,
                                                max_tokens=row["budget"], seed=seed, record_maps=rec_maps)
                    after = gate.snapshot()
                    bad = before != after or any(rec[k] for k in ("captures_inside", "compiles_inside",
                                                                   "dynamo_stat_delta", "allocation_retries"))
                    if not is_clean or not bad:
                        break
                    log(f"clean replay discarded ({attempt}) {panel} {a} #{row['_idx']}")
                else:
                    raise ValueError("clean request repeatedly captured / compiled / retried")
                rec.update(gate_delta={k: after[k] - before[k] for k in before},
                           discarded_replays=attempt if is_clean else 0)
                if arm.kind == "sota" and arm.method == "blasst":
                    rec["blasst_lambda"] = c.blasst_lambda(arm.blasst_c, len(tokens) + rec["T"])
                if not is_clean:
                    c.write_private(shard_dir(panel, ph, a) / f"{row['item_key']}.json",
                                    dict(output_ids=output, item_key=row["item_key"], arm=a))
                if maps:
                    d = c.REAL_MAPS / panel / c.arm_dir(a) / "private"
                    d.mkdir(parents=True, exist_ok=True, mode=0o700)
                    torch.save(maps, d / f"masks_{row['item_key']}.pt")
                    rec["maps_recorded"] = len(maps)
                rec["clean_order"] = [x[1] for x in clean].index(a) if is_clean else None
                c.append_public(leaf(panel, ph, a) / "records.jsonl", public_record(panel, ph, a, row, rec))
                done[(ph, a)].add(row["item_key"])
                info["requests"] += 1
                log(f"{panel} {ph} {a} #{row['_idx']} N {rec['N']} C {rec['C']} T {rec['T']} "
                    f"W {rec['W_seconds']:.2f} S {rec['S_seconds'] or 0:.2f} pk {rec['peak_allocated_gb']:.1f}G"
                    + (f" retry {rec.get('sota_emulation_allocation_retries', 0)}" if arm.kind == "sota" else ""))
                if arm.kind == "sota":
                    gc.collect()
                    torch.cuda.empty_cache()
    info.update(finished_utc=c.utc(), lease_hours_end=round(c.lease_hours(), 4),
                complete={f"{ph}|{a}": len(v) for (ph, a), v in done.items()}, planned=len(rows))
    return info


def parse_job(spec):
    """``panel:audit=a1,a2;clean=a3,a4[|guard=5.9][|subset=clean30]`` (arm names never contain ``,;|``)."""
    panel, rest = spec.split(":", 1)
    segs = rest.split("|")
    phases = []
    for part in segs[0].split(";"):
        ph, arms = part.split("=", 1)
        assert ph in ("audit", "clean"), spec
        arms = [a for a in arms.split(",") if a]
        for a in arms:
            c.Arm(a)
        phases.append((ph, arms))
    opts = {}
    for o in segs[1:]:
        k, v = o.split("=", 1)
        if k == "guard":
            opts["guard_hours"] = float(v)
        elif k == "subset":
            assert v == "clean30", spec
            opts["subset"] = v
        else:
            raise KeyError(o)
    assert panel in c.PANELS, spec
    return dict(panel=panel, phases=phases, **opts)


def build_worker(mode):
    runner, gqa = install_runtime()
    from experiments.gate3_dg_consumer import ResidentPagedFA4
    first = c.DENSE_FULL if mode == "FULL" else c.DENSE_PW
    worker = runner.Worker(c.LEASE, first, 0., 128)
    worker.rt.resident = ResidentPagedFA4()
    worker.rt.parity = []
    worker.rt.hook_calls = None
    return worker, runner, gqa


def cmd_run(args):
    os.umask(0o077)
    jobs = [parse_job(j) for j in args.job]
    assert c.read(c.PROTOCOL)["status"] == "frozen", "run before the Gate 2S-2 protocol freeze"
    modes = {c.Arm(a).mode for j in jobs for _, arms in j["phases"] for a in arms}
    assert modes == {args.mode}, f"one vLLM build mode per process: {modes}"
    binding = setup()
    import torch
    from scripts.llada_value_compile_gate import Gate
    tag = args.tag or f"{args.mode.lower()}_{c.utc().replace(':', '').replace('-', '')[:15]}"
    rdir = c.STUDY / "receipts" / tag
    rdir.mkdir(parents=True, exist_ok=False)
    logf = (c.PRIVATE / "logs").resolve()
    logf.mkdir(parents=True, exist_ok=True, mode=0o700)
    logp = logf / f"{tag}.log"

    def log(msg):
        line = f"[{c.utc()} {c.lease_hours():.3f}h] {msg}"
        print(line, flush=True)
        with logp.open("a") as f:
            f.write(line + "\n")
    t0 = time.time()
    rec = dict(gate="2S-2", tag=tag, mode=args.mode, **c.git_identity(), started_utc=c.utc(),
               lease_hours_start=round(c.lease_hours(), 4), protocol_sha256=c.sha(c.PROTOCOL),
               fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX", "flash_fwd_sm90_inside_local_fix")},
               jobs=jobs, arm_specs={a: c.Arm(a).describe() for j in jobs for _, arms in j["phases"] for a in arms},
               job_info=[])
    status = "complete"
    with torch.inference_mode(), Gate() as gate:
        worker, runner, gqa = build_worker(args.mode)
        rec.update(build=dict(captures_after_build=worker.capture_count, seconds=round(time.time() - t0, 1),
                              receipt={k: v for k, v in worker.receipt.items() if k not in ("timing",)}),
                   gate_after_build=gate.snapshot())
        log(f"built {args.mode} in {time.time() - t0:.0f}s captures {worker.capture_count}")
        try:
            for job in jobs:
                info = run_job(worker, gate, job, args, log)
                rec["job_info"].append(info)
                c.write_public(rdir / "receipt.partial.json", rec, exist_ok=True)
        except TimeoutError as e:
            status = f"cutoff: {e}"
            log(status)
        rec["gate_final"] = gate.snapshot()
    rec.update(status=status, finished_utc=c.utc(), lease_hours_end=round(c.lease_hours(), 4),
               seconds=round(time.time() - t0, 1), sota_routes=sorted(STATE.get("routes", {})))
    c.write_public(rdir / "receipt.json", rec)
    log(f"process {tag} {status}")
    os._exit(0)


# ================================================================================================ smoke
def cmd_smoke(args):
    """Pre-freeze smoke (exposed gw-639 + a synthetic 129,001-token prompt built from the exposed gw-639 tokens):
    in-house ResidentPagedFA4 arms (0 nonfinite, 0 retries, live resident-vs-legacy parity on geo@95), the heavy
    SOTA arms at the 128K length (VRAM headroom / OOM / retries) and the ``dense_layers=(5,)`` execution receipt."""
    os.umask(0o077)
    binding = setup()
    import torch
    from scripts.llada_value_compile_gate import Gate
    out = c.S0 / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = dict(gate="2S-2", stage="0C_smoke", **c.git_identity(), started_utc=c.utc(),
               lease_hours_start=round(c.lease_hours(), 4),
               fa4_binding={k: binding[k] for k in ("FIX_51994", "FA4_LOCAL_FIX", "flash_fwd_sm90_inside_local_fix")},
               smoke_sources="exposed GW-45K dev15 gw-639 (Gate 3 warm-up item) and a synthetic 129,001-token prompt (gw-639 "
                      "token ids tiled); no unseen item is touched", cases=[])
    with torch.inference_mode(), Gate() as gate:
        worker, runner, gqa = build_worker("PIECEWISE")
        res["build"] = dict(seconds=round(time.time() - t0, 1), captures_after_build=worker.capture_count)
        print("built", res["build"], flush=True)
        wrow, wtok = warmup_row()
        wrow = dict(wrow, item_key="smoke_gw639", _idx=0)
        long_tok = (wtok * 3)[:args.synth_len]
        seed = seed_of("dg_gw90k", wrow)
        cases = [("gw639", a, wtok, args.gw_tokens) for a in args.inhouse] + \
                [(f"synth{args.synth_len // 1000}k", a, long_tok, 128) for a in args.long_arms]
        for inp, a, toks, mt in cases:
            arm = set_arm(worker, a)
            if a == c.GEO95 and inp == "gw639":
                worker.rt.parity_left, worker.rt.parity = 100000, []
            t = time.time()
            try:
                rec, output, maps = request(worker, wrow, toks, clean=False, arm=arm, max_tokens=mt, seed=seed,
                                            record_maps=True)
                rec.pop("canvas_calls", None)
                case = dict(case_input=inp, arm=a, ok=True, seconds=round(time.time() - t, 2), maps_recorded=len(maps or []),
                            **{k: rec[k] for k in ("N", "C", "T", "W_seconds", "S_seconds", "prefill_seconds",
                                                   "peak_allocated_gb", "allocation_retries", "captures_inside",
                                                   "compiles_inside", "prompt_tokens")},
                            sota_emulation_allocation_retries=rec.get("sota_emulation_allocation_retries"),
                            nonfinite_layer_calls=rec.get("nonfinite_layer_calls"))
                acc = rec.get("accounting", {})
                if arm.kind == "sota":
                    case.update(dense_layer_calls=acc.get("dense_layer_calls"),
                                denoise_layer_calls=acc.get("denoise_layer_calls"),
                                last_layer_dense_calls=acc.get("last_layer_dense_calls"),
                                dense_layers=list(arm.dense_layers))
                    if arm.dense_layers:
                        case["dense_layer5_verified"] = acc.get("dense_layer_calls", 0) >= rec["N"]
                else:
                    case.update(kept_over_eligible=acc.get("kept_tiles", 0) / max(1, acc.get("eligible_tiles", 1)),
                                refresh_opt_tiles=acc.get("refresh_opt_tiles"))
                if a == c.GEO95 and inp == "gw639":
                    par = [tuple(float(x) if torch.is_tensor(x) else x for x in p) for p in worker.rt.parity]
                    case["live_parity"] = dict(calls=len(par), bitwise_equal=sum(bool(p[2]) for p in par),
                                               max_abs_diff=max((p[0] for p in par), default=None),
                                               min_cosine=min((p[1] for p in par), default=None),
                                               all_finite=all(bool(p[4]) for p in par))
                    worker.rt.parity_left = 0
            except torch.cuda.OutOfMemoryError as e:
                case = dict(case_input=inp, arm=a, ok=False, oom=True, error=str(e)[:200])
            except Exception as e:                                # noqa: BLE001 (recorded)
                import traceback
                traceback.print_exc()
                case = dict(case_input=inp, arm=a, ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
            res["cases"].append(case)
            print(json.dumps(case), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        res["gate_final"] = gate.snapshot()
    res.update(finished_utc=c.utc(), seconds=round(time.time() - t0, 1), lease_hours_end=round(c.lease_hours(), 4),
               all_ok=all(x["ok"] for x in res["cases"]))
    c.write_public(out / f"smoke_{args.tag or c.utc().replace(':', '')[:15]}.json", res)
    print("smoke all_ok", res["all_ok"], flush=True)
    os._exit(0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("mode", choices=("FULL", "PIECEWISE"))
    s.add_argument("--job", action="append", required=True)
    s.add_argument("--lock", type=int, default=c.LOCK_MHZ)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--tag", default="")
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    s = sub.add_parser("smoke")
    s.add_argument("--inhouse", nargs="*", default=["allkept_fa4", c.GEO90, c.GEO95, "em:2", "primal_b64",
                                                     "primal_b128", "em2b_b128"])
    s.add_argument("--long-arms", nargs="*", default=[c.DENSE_PW, c.GEO95, "sota:allkept_exact", "sota:sparse_d@nom95",
                                                      "sota:flashblock_sparsed@nom95", "sota:step_dllm@paper_d4",
                                                      "sota:risa@paper_def", "sota:mage@paper_k1024_d5",
                                                      "sota:blasst@cal95"])
    s.add_argument("--gw-tokens", type=int, default=512)
    s.add_argument("--synth-len", type=int, default=129001)
    s.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    {"run": cmd_run, "smoke": cmd_smoke}[args.cmd](args)


if __name__ == "__main__":
    main()
