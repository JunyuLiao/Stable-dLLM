"""Gate 5 Stage 2 (D-112) GPU runner: the official panels of Lease 1 on the Stage 1A engine, one process per model.

    python -m experiments.gate5_stage2_runner --model sdar  --panels sdar_ruler32k sdar_longbench_v1 sdar_math500
    python -m experiments.gate5_stage2_runner --model llada --panels llada_ruler32k llada_ruler128k ...

Every arm of a panel runs the same items on the same engine, weights and sampler. Two orders:
* ``shared`` panels (long prompts): the arms take turns on a group of up to 8 (4) requests whose prompts stay in the cache, so
  each prompt is written once. All arms of the panel therefore finish together.
* other panels (short prompts, long outputs): one arm after the other over all items.

Every finished request is appended to a private file at once, so a stopped run continues where it was. Scoring runs in separate
CPU processes, which write the public per-item metrics of an arm when the arm has all its items.

Stops: more than 5% empty dense outputs, the RULER checks of ``gate5_stage2_score``, or the time limits of the lease.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_common as c  # noqa: E402

BUCKETS = {"sdar": (32768,), "llada": (32768, 131072)}      # cache length per slot; an item uses the smallest engine it fits in


class Stop(RuntimeError):
    """A guard fired or the lease ran out; the partial results stay."""


def partial(panel, arm):
    return c.PRIVATE_OUT / panel / "partial" / f"{c.slug(arm)}.jsonl"


def done_items(panel, arm):
    return {r["idx"] for r in c.read_jsonl(partial(panel, arm))}


def cut_tail(path):
    """Remove a half-written last line, so that the next record starts on a line of its own."""
    if path.exists():
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            with path.open("r+b") as f:
                f.truncate(data.rfind(b"\n") + 1)


def groups(rows, slots, seed=c.SEED):
    """Groups of requests that share the cache: similar output limits and lengths together (little idle time), groups in random order
    (the finished part is a fair sample of the panel at any time)."""
    order = sorted(rows, key=lambda r: (r["budget"], r["task"], len(r["ids"]), r["idx"]))
    out = [order[i:i + slots] for i in range(0, len(order), slots)]
    random.Random(seed).shuffle(out)
    return out


def buckets(rows, caps):
    """``[(cache length, rows)]``: every row in the first cache length that holds its prompt and output."""
    out, left = [], list(rows)
    for cap in caps:
        fit = [r for r in left if len(r["ids"]) + r["budget"] <= cap]
        left = [r for r in left if len(r["ids"]) + r["budget"] > cap]
        if fit:
            out.append((min(cap, -(-max(len(r["ids"]) + r["budget"] for r in fit) // c.BLOCK) * c.BLOCK), fit))
    assert not left, "an item does not fit into the model's window"
    return out


class Log:
    """Appends finished requests of one panel to the private files and keeps the running totals."""

    def __init__(self, panel, tok, spec):
        self.panel, self.tok, self.spec, self.files = panel, tok, spec, {}
        self.state_path = c.PRIVATE_OUT / panel / "partial/_state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.arm = None
        self.dense = [0, 0]                                 # finished and empty native_dense outputs
        for r in c.read_jsonl(partial(panel, "native_dense")):
            self.look(r["tokens"])

    def text(self, tokens):
        from experiments import gate5_stage1b_methods as m
        raw = self.tok.decode(tokens, skip_special_tokens=True)
        return raw if self.spec["kind"] == "ruler" else m.final_text(self.spec["model"], raw, thinking=self.spec["kind"] in ("math", "lcb"))

    def look(self, tokens):
        self.dense[0] += 1
        self.dense[1] += not self.text(tokens).strip()

    def add(self, q, wall):
        rec = dict(idx=q.key[1], tokens=list(map(int, q.tokens)), calls=list(map(int, q.calls)), finished=bool(q.finished), log=q.log, wall=round(wall, 5))
        f = self.files.get(self.arm)
        if f is None:
            p = partial(self.panel, self.arm)
            c.private_dir(p.parent)
            cut_tail(p)
            f = self.files[self.arm] = p.open("a")
            p.chmod(0o600)
        f.write(json.dumps(rec) + "\n")
        f.flush()
        if self.arm == "native_dense":
            self.look(rec["tokens"])

    def guard(self, final=False):
        n, empty = self.dense
        limit = c.GUARDS["dense_empty_fraction"]
        if n >= (1 if final else min(100, self.spec["n"] // 2)) and empty > limit * n:
            raise Stop(f"{self.panel}: {empty} of {n} native_dense outputs are empty (limit {limit:.0%})")

    def ran(self, arm, got, engine_cap):
        s = self.state.setdefault(arm, dict(seconds=0., prefill_seconds=0., passes=0, runs=0, engine_caps=[]))
        for x in ("seconds", "prefill_seconds", "passes"):
            s[x] += got[x]
        s["runs"] += 1
        if engine_cap not in s["engine_caps"]:
            s["engine_caps"].append(engine_cap)

    def save(self):
        c.write_atomic(self.state_path, json.dumps(self.state, indent=1), 0o600)

    def close(self):
        for f in self.files.values():
            f.flush()
            os.fsync(f.fileno())
            f.close()
        self.files = {}
        self.save()


def score(panel, arms, wait, workers):
    """Score finished arms in a CPU process of its own; ``wait``: need the result (and its checks) before going on."""
    log = c.private_dir(c.PRIVATE / "logs") / f"score_{panel}_{'all' if len(arms) > 1 else c.slug(arms[0])}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    for x in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY", "PYTHONPATH"):
        env.pop(x, None)
    cmd = ["nice", "-n", "5", c.PIN_PYTHON, "-m", "experiments.gate5_stage2_score", "score", "--panel", panel, "--workers", str(workers), "--arms", *arms]
    p = subprocess.Popen(cmd, cwd=c.REPO, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT)
    if wait and p.wait():
        raise Stop(f"scoring {panel} failed or a check fired, see {log.name}")
    return p


def deadline(hours):
    return time.time() + 3600 * (hours - c.lease_hours())


def load(model):
    """Tokenizer and the weights that Stage 1A's stack uses (the tensors of the earlier gates' harness, without the harness)."""
    from transformers import AutoTokenizer
    from experiments import gate2a1_common as a1
    from experiments import gate5_stage1a_bench as b
    tok = AutoTokenizer.from_pretrained(str(a1.SDAR_DIR if model == "sdar" else a1.LLADA_DIR), trust_remote_code=True)
    old = b.engine(model)
    weights = b.weights(model, old)
    del old
    b.free()
    return tok, weights


def selfcheck(e, name, rows, arms):
    """The counting arms must decode exactly like the frozen arms they wrap: same requests, same engine, tokens and steps compared.
    The frozen arm objects are built by the frozen constructors. Writes a receipt; the panel's own requests run again afterwards."""
    from experiments import gate5_stage1a_engine as en
    from experiments import gate5_stage1a_sota as sota
    from experiments import gate5_stage2_arms as ar
    from experiments.gate5_stage1a_engine import Request
    spec, out = c.PANELS[name], {}
    k_min = c.K_MIN[spec["track"]]

    def forget(arm):
        e.arms.pop(arm.name, None)
        for key in [k for k in e.cache if k[0] == arm.name]:
            del e.cache[key]
    hooks, e.on_done = e.on_done, None
    for arm in arms:
        if arm == "native_dense":
            frozen = en.Dense()
        elif arm.startswith("sota:"):
            frozen = sota.build(arm, spec["model"])
        else:
            frozen = en.Stable("a4b:c2:r4", skip=0. if arm == "allkept_fa4" else int(arm[-2:]) / 100, k_min=0 if arm == "allkept_fa4" else k_min)
        got = []
        for obj in (frozen, ar.build(arm, spec["model"], k_min)):
            reqs = [Request((name, r["idx"]), r["ids"], r["budget"], seed=r["seed"]) for r in rows]
            obj.after_pass = getattr(obj, "after_pass", lambda variant: None)       # the engine's hook; the frozen classes do not count
            e.run(reqs, obj)
            got.append([(q.tokens, q.calls) for q in reqs])
            forget(obj)
        out[arm] = dict(requests=len(rows), identical=sum(a == b for a, b in zip(*got)))
        print(f"[selfcheck] {arm}: {out[arm]['identical']} of {len(rows)} requests identical to the frozen arm", flush=True)
    e.on_done = hooks
    c.write_public(c.RECEIPTS / f"selfcheck_{spec['model']}.json", dict(gate=c.GATE, panel=name, utc=c.utc(), arms=out, passed=all(x["identical"] == len(rows) for x in out.values())),
                   exist_ok=True)
    return all(x["identical"] == len(rows) for x in out.values())


def run_panel(name, weights, tok, arms, limit=0, check=False):
    """All missing items of the given arms. Returns ``(every arm is complete, scoring processes)``."""
    import torch
    from experiments import gate5_stage2_arms as ar
    from experiments import gate5_stage2_cohorts as co
    from experiments.gate5_stage1a_engine import Request
    spec = c.PANELS[name]
    rows = co.load(spec["cohort"], spec["model"])[:limit or None]
    assert limit or len(rows) == spec["n"]
    log, began, soft, hard, children = Log(name, tok, spec), time.time(), deadline(c.SOFT_CUTOFF_HOURS), deadline(c.WATCHDOG_HOURS), []

    def on_pass():
        if time.time() > hard:
            raise Stop("hard time limit of the lease")
    have = {a: done_items(name, a) for a in arms}
    k_min, passes = c.K_MIN[spec["track"]], 0
    for cap, part in buckets(rows, BUCKETS[spec["model"]]):
        if all({r["idx"] for r in part} <= have[a] for a in arms):
            continue
        t = time.time()
        e = ar.CountingEngine(weights, spec["slots"], cap=cap, masks=True, keep=1.0)
        e.on_done, e.on_pass = log.add, on_pass
        print(f"[{name}] engine: {spec['slots']} slots x {e.cap} tokens, {len(part)} items, {time.time() - t:.1f} s, "
              f"{torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
        sets = groups(part, spec["slots"]) if spec["shared"] else [part]
        if check:
            if not selfcheck(e, name, sets[0], arms):
                raise Stop("a counting arm decodes differently from its frozen arm")
            check = False
        for n, group in enumerate(sets):
            if spec["shared"] and time.time() > soft:
                log.close()
                return False, children
            for arm in arms:
                todo = [r for r in group if r["idx"] not in have[arm]]
                if not todo:
                    continue
                if time.time() > soft and not spec["shared"]:
                    log.close()
                    return False, children
                new = arm not in e.arms
                t, log.arm = time.time(), arm
                e.use(e.arms.get(arm) or ar.build(arm, spec["model"], k_min))
                if new:
                    print(f"[{name}] {arm}: graphs ready in {time.time() - t:.1f} s", flush=True)
                got = e.run([Request((name, r["idx"]), r["ids"], r["budget"], seed=r["seed"]) for r in todo])
                have[arm] |= {r["idx"] for r in todo}
                log.ran(arm, got, e.cap)
                passes += got["passes"]
                log.guard()
                if not spec["shared"]:
                    log.save()
                    print(f"[{name}] {arm}: {len(todo)} items in {got['seconds']:.0f} s, {got['passes']} passes, lease {c.lease_hours():.2f} h", flush=True)
                    if len(have[arm]) == len(rows) and not limit:
                        children.append(score(name, [arm], False, 5))
            if spec["shared"]:
                log.save()
                if (n + 1) % max(1, len(sets) // 20) == 0 or n + 1 == len(sets):
                    left = (time.time() - began) / (n + 1) * (len(sets) - n - 1)
                    print(f"[{name}] group {n + 1}/{len(sets)}, {passes} passes, {time.time() - began:.0f} s, about {left:.0f} s left in this part, "
                          f"dense empty {log.dense[1]}/{log.dense[0]}, lease {c.lease_hours():.2f} h", flush=True)
        for a in e.arms.values():                           # break the cycles that keep device memory alive
            a.__dict__.clear()
        e.arms, e.cache, e.arm = {}, {}, None
        del e
        gc.collect()
        torch.cuda.empty_cache()
    log.guard(final=True)
    log.close()
    return all(len(have[a]) == len(rows) for a in arms), children


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=("sdar", "llada"), required=True)
    p.add_argument("--panels", nargs="+", required=True, choices=list(c.PANELS))
    p.add_argument("--arms", nargs="+", help="a subset of the panel's arms, or the stretch arms")
    p.add_argument("--selfcheck", action="store_true", help="first compare the counting arms with the frozen arms on one group of requests")
    a = p.parse_args(argv)
    os.umask(0o077)
    for x in (str(Path(c.PIN_OVERLAY) / "nvidia_cutlass_dsl/dsl_packages"), c.PIN_OVERLAY):
        if x in sys.path:
            sys.path.remove(x)
        sys.path.insert(1, x)
    c.tripwire()
    frozen = c.frozen_protocol()
    c.lease_env()
    c.k.assert_read_only()
    for name in a.panels:
        assert c.PANELS[name]["model"] == a.model
        assert tuple(frozen["panels"][name]["arms"]) == c.PANELS[name]["arms"], "the arm list differs from the protocol"
    import torch
    torch.set_grad_enabled(False)
    t = time.time()
    tok, weights = load(a.model)
    print(f"{a.model} loaded in {time.time() - t:.0f} s, {torch.cuda.memory_allocated() / 2 ** 30:.1f} GiB, torch {torch.__version__}, "
          f"lease {c.lease_hours():.2f} h", flush=True)
    children, code = [], 0
    try:
        with torch.inference_mode():
            for n, name in enumerate(a.panels):
                spec = c.PANELS[name]
                arms = tuple(a.arms or spec["arms"])
                assert all(x in spec["arms"] or (spec["kind"] == "longbench" and x in c.STRETCH_ARMS) for x in arms)
                if c.lease_hours() >= c.SOFT_CUTOFF_HOURS:
                    raise Stop("soft time limit of the lease")
                complete, kids = run_panel(name, weights, tok, arms, check=a.selfcheck and n == 0)
                children += kids
                if not complete:
                    raise Stop(f"soft time limit of the lease inside {name}")
                print(f"[{name}] complete, lease {c.lease_hours():.2f} h", flush=True)
                if spec["shared"]:
                    ruler = spec["kind"] == "ruler"
                    children.append(score(name, list(arms), ruler, 6))
    except Stop as stop:
        print(f"STOP: {stop}", flush=True)
        code = 4
    c.append_public(c.RECEIPTS / "runner.jsonl", dict(model=a.model, panels=a.panels, arms=a.arms, exit=code, utc=c.utc(), lease_hours=round(c.lease_hours(), 4),
                                                      tripwire=c.tripwire_record(), **c.git_identity()))
    for p in children:
        p.wait()
    sys.stdout.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
