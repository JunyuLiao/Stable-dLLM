"""Gate 2S-1 (D-064) item-major shared-prefill runner: paper-best SOTA arms on the frozen Gate 2A-2 unseen RULER
32K / 128K cohorts (Stage 1), the frozen Gate 2A-1 LongBench-v2 cohorts (Stage 2: SDAR unseen <= 32K and the LLaDA
pre-registered ``stretch_c1_slice`` previously examined stratified 100) and HumanEval n = 164 on both models
(Stage 3, previously examined short-context stress test).

Every prompt is prefilled ONCE (the committed prefix ``[0, floor(P / 32) * 32)``) and every arm then decodes it
back-to-back from that shared prefix (Gate 2A-1 harness classes, imported read-only and re-pointed at this study by
``bind``). Each panel's first process verifies 1-item bit-exact parity against the frozen Gate 2A-2 / 2A-1 output
digests (``--parity``) before any arm runs; the harness capacity equals the reference run's capacity.

* In-house arms: the Gate 2A-1 routes (``geo`` = Policy113 with the frozen Gate 3 kernels; SDAR under the Gate 1.16
  RMSNorm pin, receipt per process) with the Gate 2A-2 exact ``optional_tiles`` / ``refresh_opt_tiles`` counters.
* SOTA arms: ``gate2s1_common.CountedSotaRoute`` (= ``gate1_15_sota.SotaRoute`` + host-side dense-call row counts;
  exact FP32 consumer; algorithms untouched; paper-best settings through constructors and the external
  ``DensePrefixLayers`` wrapper only). Exact native ``read_k_rows`` / ``read_v_rows`` / ``eligible_rows`` on every run.

Subcommands: ``render-humaneval`` (CPU) | ``smoke`` (pre-freeze exposed-dev arm smoke) | ``run`` | ``score-humaneval``
(CPU, post hoc, official sandbox). Shards: ``<out>/private/shards/<arm>/item_<idx>.json``; sanitized
``<out>/<arm>/records.jsonl``.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s1_common as c  # noqa: E402

STATE = {}


def hsh(text):
    return hashlib.sha256(text.encode()).hexdigest()


# ================================================================================================ cohorts
def ruler_rows(panel, *, gold):
    """Frozen Gate 2A-2 render of a RULER panel (read-only; ``gate2a2_ruler_runner.load_panel`` asserts the render
    and gold file digests against the Gate 2A-2 manifest and the frozen Gate 2A-2 protocol)."""
    from experiments import gate2a2_ruler_runner as r22
    return r22.load_panel(panel, gold=gold)


def lbv2_rows(name, *, gold):
    """Frozen Gate 2A-1 private cohort in its pre-registered order (read-only; digest asserted against the Gate 2A-1
    manifest); gold labels attached from the pinned ``data.json`` only after this study's protocol freeze."""
    from experiments import gate2a1_common as g21
    man = g21.read(c.GATE2A1_COHORTS)["cohorts"][name]
    path = g21.PRIVATE / "cohorts" / f"{name}.json"
    assert g21.sha(path) == man["private_sha256"], "Gate 2A-1 private cohort drifted from its manifest"
    rows = g21.read(path)
    assert [g21.item_key(r["id"]) for r in rows] == man["order_item_keys"]
    for i, r in enumerate(rows):
        r["budget"] = g21.MAX_NEW
        r["_idx"] = i
    if gold:
        assert c.read(c.PROTOCOL).get("status") == "frozen", "gold before the Gate 2S-1 freeze"
        data, _ = g21.load_dataset_checked()
        labels = {d["_id"]: d["answer"] for d in data}
        for r in rows:
            r["gold"] = labels[r["id"]]
    return rows


def strat100_order(rows):
    """The exact pre-registered Gate 2A-1 ``stretch_c1_slice`` (first 50 short + first 50 medium of the seen395 order),
    executed interleaved short / medium (s0, m0, s1, m1, ...) so a guard stop leaves a length-balanced prefix."""
    from experiments import gate2a1_common as g21
    keys = g21.read(c.GATE2A1_COHORTS)["cohorts"]["llada_seen395"]["stretch_c1_slice"]["item_keys"]
    assert len(keys) == 100 == len(set(keys))
    by = {g21.item_key(r["id"]): r for r in rows}
    sel = [by[k] for k in keys]
    short = [r for r in sel if r["length"] == "short"]
    medium = [r for r in sel if r["length"] == "medium"]
    assert len(short) == 50 and len(medium) == 50 and short + medium == sel
    return [r for pair in zip(short, medium) for r in pair]


def humaneval_rows(model, *, gold):
    man = c.read(c.COHORTS / "cohort_manifest.json")["cohorts"][f"humaneval.{model}"]
    path = c.RENDERED / f"humaneval.{model}.json"
    assert c.sha(path) == man["file_sha256"], "HumanEval render drifted from the public manifest"
    rows = c.read(path)
    assert [c.item_key(r["id"]) for r in rows] == man["order_item_keys"]
    for i, r in enumerate(rows):
        r["_idx"] = i
        if not gold:
            r.pop("problem", None)
    return rows


def panel_rows(panel, *, gold=True):
    if panel in c.RULER_PANELS:
        rows = ruler_rows(panel, gold=gold)
        for i, r in enumerate(rows):
            r["_idx"] = i
        return rows
    if panel == "sdar_lbv2":
        return lbv2_rows("sdar_le32k", gold=gold)
    if panel == "llada_lbv2_strat100":
        return strat100_order(lbv2_rows("llada_seen395", gold=gold))
    return humaneval_rows(c.PANEL_MODEL[panel], gold=gold)


def capacity_rows(panel):
    """Rows that set the harness capacity: the reference run's full cohort (Gate 2A-2 panel, Gate 2A-1 cohort), so
    every Gate 2S-1 process has the reference run's static K/V capacity (bit-exact pairing)."""
    if panel == "llada_lbv2_strat100":
        return lbv2_rows("llada_seen395", gold=False)
    return panel_rows(panel, gold=False)


def item_key_of(panel, row):
    from experiments import gate2a1_common as g21
    from experiments import gate2a2_common as g22
    if panel in c.RULER_PANELS:
        return g22.item_key(row["id"])
    if panel in ("sdar_lbv2", "llada_lbv2_strat100"):
        return g21.item_key(row["id"])
    return c.item_key(row["id"])


def reference_records(panel, arm):
    """Frozen Gate 2A-2 / 2A-1 public records of an arm (parity digests and read-only merges), keyed by item key."""
    if panel in c.RULER_PANELS:
        p = c.GATE2A2_STAGE[panel] / c.arm_dir(arm) / "records.jsonl"
        paths = [p]
    elif panel == "sdar_lbv2":
        paths = [c.GATE2A1_SDAR / c.arm_dir(arm) / "records.jsonl"]
    elif panel == "llada_lbv2_strat100":
        paths = [c.GATE2A1_SEEN395 / c.arm_dir(arm) / "records.jsonl",
                 c.GATE2A2 / "stage0_lbv2_complete/attempt001" / c.arm_dir(arm) / "records.jsonl"]
    else:
        return {}
    out = {}
    for p in paths:
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                out[r["item_key"]] = r
    return out


# ================================================================================================ HumanEval render
def cmd_render_humaneval(args):
    """Private HumanEval renders (n = 164, previously examined): SDAR = the Gate 1.14 render (official SDAR chat
    template, digest asserted against the Gate 1.14 prompt-length audit); LLaDA = the official LLaDA2.2 chat template
    of the multi-model HumanEval prompt (``ModelHarness.encode``, the Gate 1.8 / 1.16 LLaDA HumanEval protocol). One
    seeded execution order (seed 2026121501) shared by both models; cap 1024; problems (tests) private."""
    os.umask(0o077)
    from transformers import AutoTokenizer
    os.environ.setdefault("HF_MODULES_CACHE", str(c.PRIVATE_CACHE / "hf_modules"))
    c.private_dir(c.PRIVATE)
    c.private_dir(c.PRIVATE_CACHE)
    c.private_dir(c.RENDERED)
    audit = c.read(c.G114_AUDIT)
    assert c.sha(c.G114_HUMANEVAL) == audit["rendered_private_sha256"]["humaneval"], "Gate 1.14 render drifted"
    sdar = {r["id"]: r for r in c.read(c.G114_HUMANEVAL)}
    llada_src = {r["id"]: r for r in c.read(c.LLADA_HUMANEVAL)}
    assert len(sdar) == len(llada_src) == 164 and set(sdar) == set(llada_src)
    same = sum(json.dumps(sdar[i]["problem"], sort_keys=True) == json.dumps(llada_src[i]["gold"], sort_keys=True)
               for i in sdar)
    assert same == 164, f"SDAR / LLaDA HumanEval problems differ on {164 - same} items"
    tok = AutoTokenizer.from_pretrained(str(c.LLADA_DIR), trust_remote_code=True)
    order = sorted(sdar)
    random.Random(c.HUMANEVAL_ORDER_SEED).shuffle(order)
    rows = {"sdar": [], "llada": []}
    for i in order:
        s = sdar[i]
        rows["sdar"].append(dict(id=i, ids=list(s["ids"]), problem=s["problem"], budget=c.HUMANEVAL_CAP, seed=42,
                                 task="humaneval", input_sha256=hsh(json.dumps(s["ids"]))))
        ids = c.g21.chat_ids(tok, llada_src[i]["prompt"])
        rows["llada"].append(dict(id=i, prompt=llada_src[i]["prompt"], ids=ids, problem=llada_src[i]["gold"],
                                  budget=c.HUMANEVAL_CAP, seed=42, task="humaneval",
                                  input_sha256=hsh(json.dumps(ids))))
    pub = dict(gate="2S-1", stage="0B_render_humaneval", utc=c.utc(), **c.git_identity(),
               label="previously_examined_short_context_stress_test (HumanEval n = 164 was run in Gates 0-1.17)",
               order_seed=c.HUMANEVAL_ORDER_SEED, cap=c.HUMANEVAL_CAP, cohorts={},
               sources=dict(sdar="Gate 1.14 private render (official SDAR chat template), sha asserted vs "
                                 "stage2_dense_sanity prompt_length_audit.json",
                            llada="multi_model_value_20261030 HumanEval prompts, official LLaDA2.2 chat template "
                                  "(ModelHarness.encode), Gate 1.8 / 1.16 protocol"),
               problems_identical_across_models=same == 164)
    for m, rs in rows.items():
        path = c.RENDERED / f"humaneval.{m}.json"
        data = json.dumps(rs).encode()
        path.write_bytes(data)
        path.chmod(0o600)
        lens = [len(r["ids"]) for r in rs]
        pub["cohorts"][f"humaneval.{m}"] = dict(
            n=len(rs), file_sha256=hashlib.sha256(data).hexdigest(), order_item_keys=[c.item_key(r["id"]) for r in rs],
            prompt_tokens=dict(min=min(lens), median=statistics.median(lens), max=max(lens)),
            id_commitment=c.id_commitment([r["id"] for r in rs]))
    c.write_public(c.COHORTS / "cohort_manifest.json", pub, exist_ok=args.overwrite)
    print(json.dumps({k: (v["n"], v["prompt_tokens"]) for k, v in pub["cohorts"].items()}))


# ================================================================================================ harness
def bind():
    """Gate 2A-1 runner module with its ``c`` bound to this study (paths, lease clock, cutoffs, writers)."""
    from experiments import gate2a1_longbench_runner as r21
    # pre-import every lazily used module: the LLaDA harness swaps the ``experiments`` package
    from experiments import gate2a2_ruler_runner, gate1_15_sota, gate1_bvsa_selectors  # noqa: F401
    from experiments import gate2a1_common, gate2a2_common  # noqa: F401
    if not c._COUNTED:
        c._COUNTED.append(c._counted_cls())
    r21.c = c
    return r21


def make_harness(r21, model, rows, out):
    if model == "sdar":
        cap = max(((len(r["ids"]) + r["budget"] + 31) // 32) * 32 for r in rows)
        return r21.SdarHarness(cap)
    cap = max(-(-(len(r["ids"]) + r["budget"] + 32) // 64) * 64 for r in rows)
    work = c.private_dir(out / "private") / f"worker_{int(time.time())}_{os.getpid()}"
    work.mkdir()
    return r21.LladaHarness(work, cap)


def make_route(h, r21, arm, *, audit=True):
    from experiments import gate2a2_ruler_runner as r22
    if arm.sota:
        if h.model == "sdar":
            return r21.SdarSota(c.make_sota_route(arm, h.rt.SCALE, audit=audit))
        sa = h.r15.SotaArm(arm.name)
        sa.factory = lambda: c.make_sota_route(arm, 128 ** -0.5, audit=audit)
        return r21.LladaSota(h, sa, arm.skip)
    route = h.route(arm, audit=audit)
    if route is None or arm.base == "native_dense":
        return route
    return r22.count_sdar(route) if h.model == "sdar" else r22.count_llada(route)


def accounting(h, arm, route, res):
    """Public accounting of one (item, arm): Gate 2A-2 fields + exact native rows (SOTA) / discovery tiles (in-house)
    + the D-062 EffKV per call."""
    if arm.sota:
        acc = c.sota_accounting(route.r if h.model == "sdar" else route.sota)
    else:
        acc = dict(res["accounting"])
        if route is not None and hasattr(route, "g22_refresh_opt"):
            acc.update(optional_tiles=float(route.g22_opt), refresh_opt_tiles=float(route.g22_refresh_opt))
        else:
            acc.setdefault("refresh_opt_tiles", 0.)
    acc["effkv_per_call"] = c.effkv_per_call(arm.name, acc)
    return acc


def public_record(row, arm, res, acc, prefill_s, panel, max_gb, score):
    T = len(res["tokens"])
    fa4_skip = 1 - acc["kept_tiles"] / acc["eligible_tiles"] if acc.get("eligible_tiles") else 0.
    rec = dict(item_key=item_key_of(panel, row), panel=panel, cohort_label=c.PANEL_LABEL[panel], arm=arm.name,
               setting=c.setting_class(arm.name), prompt_tokens=len(row["ids"]), cap=row["budget"], T=T, N=res["N"],
               C=res["C"], N_over_C=res["N"] / max(res["C"], 1), block_calls=res["block_calls"],
               eos=bool(res["finished"]), at_cap=bool(T >= row["budget"] and not res["finished"]),
               output_sha256=c.sha_text(json.dumps(res["tokens"])), accounting=acc,
               effkv_per_call=acc.get("effkv_per_call"),
               effkv_per_canvas=c.effkv_per_canvas(acc.get("effkv_per_call"), res["N"], res["C"]),
               fa4_tile64_skip=fa4_skip, events=res.get("events", {}), native=res.get("native", {}),
               S_audit_seconds=res["seconds"], prefill_seconds=prefill_s, W_audit_seconds=prefill_s + res["seconds"],
               S_over_N_ms=1000 * res["seconds"] / max(res["N"], 1), max_alloc_gb=max_gb,
               timing="instrumented audit pass (audit=True); not the Stage 4 clean timing")
    if panel in c.RULER_PANELS:
        rec.update(task=row.get("task"), task_base=row.get("task_base"), cohort=row.get("cohort"), score=score)
    elif panel in ("sdar_lbv2", "llada_lbv2_strat100"):
        rec.update(length=row.get("length"), difficulty=row.get("difficulty"), domain=row.get("domain"),
                   truncated=row.get("truncated"), original_prompt_tokens=row.get("original_prompt_tokens"),
                   correct=None if score is None else score["correct"],
                   parsed=None if score is None else score["parsed"])
    else:
        rec.update(task="humaneval", passed=None, scored="post hoc (score-humaneval, official v27 sandbox)")
    if arm.sota:
        e = acc.get("eligible_rows") or 0.
        rec["native_v_row_skip"] = 1 - acc["read_v_rows"] / e if e else 0.
        rec["native_k_row_skip"] = 1 - acc["read_k_rows"] / e if e else 0.
        sch = c.schedule_of(arm.name, [acc], res["N"], res["C"], c.LAYERS[arm.model])
        rec["schedule"] = {k: sch[k] for k in ("f_layer_dense", "f_call_dense", "p_sparse_v", "p_sparse_opt",
                                               "dense_prefix_layers", "mode", "exact_dense_rows")}
    else:
        rec["native_v_row_skip"] = fa4_skip
    return rec


def judge_of(panel):
    from experiments import gate2a1_common as g21
    from experiments import gate2a2_common as g22
    if panel in c.RULER_PANELS:
        return lambda text, row: g22.judge(text, row["gold"])["score"] if "gold" in row else None
    if panel in ("sdar_lbv2", "llada_lbv2_strat100"):
        return lambda text, row: g21.judge(text, row["gold"]) if "gold" in row else None
    return None                                                  # HumanEval: scored post hoc on CPU


# ================================================================================================ guard
class ItemGuard:
    """Pre-registered monotone item guard (protocol ``execution.guards``): before item ``i`` the panel's arms run only
    while ``lease_now + c_item <= deadline_h`` (``c_item`` = running mean of the measured per-item wall seconds:
    prefill + every arm; seeded with ``init_s``; the first item runs whenever ``lease_now < deadline_h``). Once an
    item is refused the panel stops (the completed items are a prefix of the pre-registered order). Decisions are
    public in ``item_guard.json``."""

    def __init__(self, out, *, deadline_h, init_s):
        self.path = Path(out) / "item_guard.json"
        st = c.read(self.path) if self.path.exists() else {}
        self.stopped_at = st.get("stopped_at")
        self.decisions = st.get("decisions", [])
        self.deadline_h = st.get("deadline_h", deadline_h)
        self.c_item, self.n = st.get("c_item_s", init_s), st.get("n", 0)

    def allow(self, idx):
        if self.stopped_at is not None:
            return False
        now = c.lease_hours()
        proj = now + (self.c_item if self.n else 0.) / 3600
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


# ================================================================================================ item-major loop
def run_items(h, r21, rows, arms, out, panel, *, stop_hours, judge, guard=None, label="run"):
    import torch
    shard_root = c.private_dir(out / "private" / "shards")
    for a in arms:
        c.private_dir(shard_root / c.arm_dir(a.name))
        (out / c.arm_dir(a.name)).mkdir(parents=True, exist_ok=True)

    def missing(i, a):
        return not (shard_root / c.arm_dir(a.name) / f"item_{i:03d}.json").exists()
    for pos, row in enumerate(rows):
        idx = row["_idx"]
        pending = [a for a in arms if missing(idx, a)]
        if not pending:
            continue
        c.checkpoint(stop_hours)
        if guard is not None and not guard.allow(idx):
            print(label, "guard stop before item", idx, f"lease={c.lease_hours():.3f}h", flush=True)
            break
        torch.cuda.reset_peak_memory_stats()
        t_item = time.perf_counter()
        prefill_s = h.prefill(row)
        if pos < 2 and h.model == "llada" and row.get("prompt"):
            assert h.encode_orig(row["prompt"], answer_prefix=row.get("answer_prefix", "")) == row["ids"], \
                "cached ids differ from the harness encode"
        line = {}
        for a in pending:
            route = make_route(h, r21, a, audit=True)
            res = h.generate(row, route)
            acc = accounting(h, a, route, res)
            score = judge(res["text"], row) if judge else None
            rec = public_record(row, a, res, acc, prefill_s, panel, torch.cuda.max_memory_allocated() / 2 ** 30,
                                score)
            c.write(shard_root / c.arm_dir(a.name) / f"item_{idx:03d}.json",
                    dict(id=row["id"], idx=idx, tokens=res["tokens"], text=res["text"],
                         score=score if not isinstance(score, dict) else score.get("correct"), public=rec),
                    exist_ok=True)
            c.append_public(out / c.arm_dir(a.name) / "records.jsonl", dict(rec, idx=idx))
            shown = score.get("correct") if isinstance(score, dict) else score    # never a parsed answer
            line[a.name] = (round(shown, 1) if isinstance(shown, float) else shown,
                            round(acc.get("effkv_per_call") or 0, 3), res["N"], round(res["seconds"], 1))
        if guard is not None:
            guard.observe(time.perf_counter() - t_item)
        print(label, idx, f"P={len(row['ids'])}", f"prefill={prefill_s:.1f}s", f"lease={c.lease_hours():.3f}h",
              json.dumps(line), flush=True)


def finalize(out, arms, rows, meta):
    shard_root = out / "private" / "shards"
    want = {r["_idx"] for r in rows}
    status = {}
    for a in arms:
        have = {int(p.stem.split("_")[1]) for p in (shard_root / c.arm_dir(a.name)).glob("item_*.json")} & want
        done = len(have) == len(want)
        status[a.name] = dict(items=len(have), of=len(want), complete=done)
        rec = dict(meta, arm=a.name, items_complete=len(have), items_planned=len(want),
                   status="complete" if done else "partial", utc=c.utc(), **c.git_identity())
        c.write_public(out / c.arm_dir(a.name) / ("final_complete.json" if done else "partial.json"), rec,
                       exist_ok=True)
    return status


# ================================================================================================ parity
PARITY = {"sdar_ruler32k": ("native_dense", "sota:allkept_exact"), "llada_ruler32k": ("native_dense",
                                                                                      "sota:allkept_exact"),
          "llada_ruler128k": ("native_dense", "sota:allkept_exact"), "sdar_lbv2": ("native_dense",),
          "llada_lbv2_strat100": ("native_dense",)}


def parity(h, r21, panel, row, out):
    """1-item bit-exact parity vs the frozen Gate 2A-2 / 2A-1 record of the same item (output token digest, N, C,
    T): proves zero drift between the reference run and this process (same capacity, same prefill)."""
    recs = {}
    h.prefill(row)
    for name in PARITY[panel]:
        arm = c.Arm(name, h.model)
        route = make_route(h, r21, arm, audit=True)
        res = h.generate(row, route)
        ref = reference_records(panel, name).get(item_key_of(panel, row))
        got = c.sha_text(json.dumps(res["tokens"]))
        recs[name] = dict(output_sha256=got, reference_sha256=ref and ref["output_sha256"], N=res["N"], C=res["C"],
                          T=len(res["tokens"]), reference_N=ref and ref["N"], reference_C=ref and ref["C"],
                          reference_T=ref and ref["T"], reference_found=ref is not None,
                          bit_exact=bool(ref and ref["output_sha256"] == got and ref["N"] == res["N"] and
                                         ref["C"] == res["C"]))
    rec = dict(gate="2S-1", stage="0C_parity", panel=panel, model=h.model, item_key=item_key_of(panel, row),
               item_index=row["_idx"], utc=c.utc(), lease_hours=c.lease_hours(), **c.git_identity(),
               reference="Gate 2A-2 records" if panel in c.RULER_PANELS else "Gate 2A-1 records", arms=recs,
               passed=all(v["bit_exact"] for v in recs.values()))
    if h.model == "sdar":
        rec["rmsnorm_pin"] = h.pin_receipt()
    c.write_public(c.S0 / "parity" / f"parity_{panel}.json", rec, exist_ok=True)
    print("parity", panel, json.dumps({k: v["bit_exact"] for k, v in recs.items()}), flush=True)
    return rec


# ================================================================================================ run
def cmd_run(args):
    """Stages 1-3: the pre-registered arms of one panel, item-major, shared prefill, resumable shards."""
    os.umask(0o077)
    c.sealed_guard(args.panel, args.out)
    protocol = c.read(c.PROTOCOL)
    assert protocol.get("status") == "frozen", "Gate 2S-1 runs require the frozen protocol"
    model = c.PANEL_MODEL[args.panel]
    allowed = protocol["arms"][args.panel]
    names = args.arms or allowed
    bad = [a for a in names if a not in allowed]
    if bad:
        raise SystemExit(f"arms {bad} not pre-registered for {args.panel}")
    names = [a for a in allowed if a in names]                       # pre-registered order
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY)
    rows = panel_rows(args.panel, gold=True)
    cap_rows = capacity_rows(args.panel)
    if args.limit:
        rows = rows[:args.limit]
    bl = {m: {k: protocol["blasst"][m][k] for k in ("c95", "c90", "c70", "c50")} for m in c.MODELS}
    arms = [c.Arm(a, model, bl) for a in names]
    c.checkpoint(args.stop_hours)
    c.lease_env()
    import torch
    torch.set_grad_enabled(False)
    r21 = bind()
    r21.STATE["model"] = model
    from scripts.llada_value_compile_gate import Gate
    out.mkdir(parents=True, exist_ok=True)
    c.private_dir(out / "private")
    h = make_harness(r21, model, cap_rows, out)
    meta = dict(gate="2S-1", panel=args.panel, model=model, cohort_label=c.PANEL_LABEL[args.panel],
                protocol_sha256=c.sha(c.PROTOCOL), gate3=h.gate3, rmsnorm_pin=h.pin_receipt() if model == "sdar"
                else None, read_only=c.read_only_clean()["unchanged"], arms={a.name: a.describe() for a in arms},
                capacity_rows=len(cap_rows))
    c.write_public(out / f"binding_{int(time.time())}.json", dict(meta, rows=len(rows), started_utc=c.utc(),
                                                                  lease_hours=c.lease_hours()))
    if args.parity:
        pr = parity(h, r21, args.panel, panel_rows(args.panel, gold=False)[0], out)
        if not pr["passed"]:
            raise SystemExit(f"parity FAILED for {args.panel}: {json.dumps(pr['arms'])}")
    guard = None
    if args.deadline_hours or args.deadline_half_to:
        dl = args.deadline_hours
        if args.deadline_half_to:
            now = c.lease_hours()
            dl = now + (args.deadline_half_to - now) / 2
        guard = ItemGuard(out, deadline_h=dl, init_s=args.guard_init_s)
    status = "complete"
    try:
        with Gate() as gate:
            run_items(h, r21, rows, arms, out, args.panel, stop_hours=args.stop_hours, judge=judge_of(args.panel),
                      guard=guard, label=args.panel)
            meta["gate_cumulative"] = gate.snapshot()
    except TimeoutError:
        status = "cutoff"
    if guard is not None and guard.stopped_at is not None:
        status = "guard_stop"
    if model == "sdar":
        meta["rmsnorm_pin"] = h.pin_receipt()
    st = finalize(out, arms, rows, dict(meta, run_status=status))
    print("run", args.panel, status, json.dumps({k: v["items"] for k, v in st.items()}), flush=True)


# ================================================================================================ smoke (pre-freeze)
SMOKE_LONG = tuple(dict.fromkeys(("sota:allkept_exact",) + c.PAPER_LONG8 + c.NOMINAL + ("allkept_fa4",)))
SMOKE_SHORT = tuple(dict.fromkeys(c.INHOUSE_HE[1:] + c.PAPER_SHORT9))


def smoke_row(h, r21, row, names, model, gate_log):
    out = {}
    h.prefill(row)
    for name in names:
        a = c.Arm(name, model)
        t0 = time.perf_counter()
        route = make_route(h, r21, a, audit=True)
        res = h.generate(row, route)
        acc = accounting(h, a, route, res)
        e = acc.get("eligible_rows") or 0.
        sch = c.schedule_of(name, [acc], res["N"], res["C"], c.LAYERS[model]) if a.sota else None
        out[name] = dict(N=res["N"], C=res["C"], T=len(res["tokens"]), effkv_per_call=acc["effkv_per_call"],
                         native_v_row_skip=(1 - acc["read_v_rows"] / e) if e and a.sota else None,
                         dense_layer_calls=acc.get("dense_layer_calls"), events=res.get("events", {}),
                         schedule=sch, nonfinite_layer_calls=acc.get("nonfinite_layer_calls", 0),
                         seconds=round(time.perf_counter() - t0, 2),
                         output_sha256=c.sha_text(json.dumps(res["tokens"])))
        print(gate_log, name, round(acc["effkv_per_call"] or 0, 4), res["N"], out[name]["seconds"], flush=True)
    return out


def cmd_smoke(args):
    """Pre-freeze label-free smoke: every distinct long-context Gate 2S-1 SOTA constructor once on ONE exposed
    RULER-32K dev item (Gate 1.14 SDAR / Gate 1.8 LLaDA dev26 render) and every HumanEval arm once on HumanEval item 0
    of the seeded order (previously examined; output digests only, no scoring): finite outputs, exact native reads in
    range, the ``DensePrefixLayers`` events."""
    import torch
    os.umask(0o077)
    c.lease_env()
    torch.set_grad_enabled(False)
    model = args.model
    c.sealed_guard(args.out)
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY)
    out.parent.mkdir(parents=True, exist_ok=True)
    r21 = bind()
    r21.STATE["model"] = model
    rows, input_sha = r21.dev_rows(model, 1)
    row = dict(rows[0], _idx=0)
    he = humaneval_rows(model, gold=False)[0]
    h = make_harness(r21, model, rows, out.parent)
    from scripts.llada_value_compile_gate import Gate
    rec = dict(gate="2S-1", stage="0C_smoke", model=model, utc=c.utc(), input_sha256=input_sha, exposed_dev=True,
               dev_item_key=c.item_key(row["id"]), prompt_tokens=len(row["ids"]),
               humaneval_item_key=c.item_key(he["id"]), humaneval_prompt_tokens=len(he["ids"]), **c.git_identity(),
               gate3=h.gate3)
    with Gate() as gate:
        rec["arms_long"] = smoke_row(h, r21, row, SMOKE_LONG, model, "smoke-long")
        rec["arms_short"] = smoke_row(h, r21, he, SMOKE_SHORT, model, "smoke-short")
        rec["gate_cumulative"] = gate.snapshot()
    if model == "sdar":
        rec["rmsnorm_pin"] = h.pin_receipt()
    lo, sh = rec["arms_long"], rec["arms_short"]
    every = list(lo.values()) + list(sh.values())
    rec["checks"] = dict(
        finite=all(v["nonfinite_layer_calls"] == 0 for v in every),
        long_sparse_effkv_in_0_1=all(0 < v["effkv_per_call"] < 1 for k, v in lo.items()
                                     if k.startswith("sota:") and k != "sota:allkept_exact"),
        short_effkv_in_0_1=all(0 < v["effkv_per_call"] <= 1 for v in sh.values()),
        allkept_effkv_1=lo["sota:allkept_exact"]["effkv_per_call"] == 1.0,
        d2_dense_layer_events=all(v["events"].get("dense_layer", 0) > 0 for k, v in {**lo, **sh}.items()
                                  if k.endswith("_d2")))
    rec["short_dense_equivalent"] = {k: v["native_v_row_skip"] for k, v in sh.items() if k.startswith("sota:")}
    rec["passed"] = all(rec["checks"].values())
    c.write_public(out, rec, exist_ok=False)
    print(json.dumps(rec["checks"]), "passed", rec["passed"], flush=True)


# ================================================================================================ HumanEval scoring
def cmd_score_humaneval(args):
    """Post-hoc official scoring (CPU, after generation): ``gate0_llada_suite_runner.score_humaneval`` = the
    ``scripts/v27_humaneval`` sandbox (extract_code / program_for / run_test). Writes public per-arm ``scores.jsonl``
    (item key, passed, extraction status, stub flag) next to ``records.jsonl``."""
    from experiments.gate0_llada_suite_runner import score_humaneval
    from scripts.v27_humaneval import sandbox_preflight
    os.umask(0o077)
    sandbox_preflight()
    out = Path(args.out).resolve()
    assert out.is_relative_to(c.STUDY)
    model = c.PANEL_MODEL[args.panel]
    problems = {r["_idx"]: r["problem"] for r in humaneval_rows(model, gold=True)}
    keys = {r["_idx"]: c.item_key(r["id"]) for r in humaneval_rows(model, gold=False)}
    summary = {}
    for d in sorted((out / "private" / "shards").iterdir()):
        arm = None
        rows = []
        for f in sorted(d.glob("item_*.json")):
            s = c.read(f)
            arm = s["public"]["arm"]
            sc = score_humaneval(s["text"], problems[s["idx"]])
            rows.append(dict(item_key=keys[s["idx"]], arm=arm, passed=bool(sc["passed"]),
                             extraction_status=sc["extraction"], stub=bool(sc["stub"])))
        if not rows:
            continue
        path = out / c.arm_dir(arm) / "scores.jsonl"
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        summary[arm] = dict(n=len(rows), pass_at_1=100. * sum(r["passed"] for r in rows) / len(rows),
                            extraction=dict(Counter(r["extraction_status"] for r in rows)))
    c.write_public(out / "humaneval_scoring.json", dict(gate="2S-1", stage="3_score", panel=args.panel, utc=c.utc(),
                                                       **c.git_identity(), scorer="scripts/v27_humaneval sandbox via "
                                                       "gate0_llada_suite_runner.score_humaneval", arms=summary),
                   exist_ok=True)
    print(json.dumps({k: (v["n"], round(v["pass_at_1"], 2)) for k, v in summary.items()}, indent=1))


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("render-humaneval")
    s.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("smoke")
    s.add_argument("model", choices=c.MODELS)
    s.add_argument("out")
    s = sub.add_parser("run")
    s.add_argument("panel", choices=tuple(c.STAGE_ARMS))
    s.add_argument("out")
    s.add_argument("--arms", nargs="*", default=None)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--parity", action="store_true")
    s.add_argument("--stop-hours", type=float, default=c.WORKER_CUTOFF_HOURS)
    s.add_argument("--deadline-hours", type=float, default=0.)
    s.add_argument("--deadline-half-to", type=float, default=0.)
    s.add_argument("--guard-init-s", type=float, default=0.)
    s = sub.add_parser("score-humaneval")
    s.add_argument("panel", choices=("sdar_humaneval", "llada_humaneval"))
    s.add_argument("out")
    args = ap.parse_args(argv)
    {"render-humaneval": cmd_render_humaneval, "smoke": cmd_smoke, "run": cmd_run,
     "score-humaneval": cmd_score_humaneval}[args.cmd](args)


if __name__ == "__main__":
    main()
