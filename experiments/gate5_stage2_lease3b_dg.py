"""Gate 5 Stage 2, Lease 3B (D-120) Phase B: one ``PIECEWISE`` build on ``mpk``, the check against host 126, then the four missing arms.

Engine, attention hook, request loop and read counts are Lease 3's functions (``gate5_stage2_lease3_dg``), so the only differences to its run are the host and
the share of GPU memory vLLM may plan with (0.88 instead of 0.90; the cache is 6 GiB in both).

1. ``native_dense`` on the ten LiveCodeBench items that Lease 3 published hashes for, and SparseD on items 0 and 1. A CPU process compares them. One difference: stop.
2. Step-dLLM, FlashBlock, RISA and BLASST on all 175 problems. A finished request is appended to ``private/`` at once; a restarted process skips it.

No speed is reported: the published methods gather paged keys and values here, which says what they read and how accurate they are, not how fast they could be.
Exit status: 0 complete, 4 stopped by the lease clock or a check, 6 the hosts differ.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_lease3b_common as c  # noqa: E402  (binds Lease 3's module first)
from experiments import gate5_stage2_lease3_dg as dg3  # noqa: E402

HOSTS_DIFFER = 6


def plan_memory_share(share, seen):
    """Let vLLM's constructor plan with ``share`` of the GPU; every other argument stays the one in the frozen ``native.build``. ``seen`` receives the arguments."""
    import vllm
    from experiments.diffusiongemma_longbench_20261117 import native
    frozen_build = native.build

    def build(mode="PIECEWISE"):
        original = vllm.LLM

        def llm(**arguments):
            arguments["gpu_memory_utilization"] = share
            seen.update({x: arguments[x] for x in ("gpu_memory_utilization", "kv_cache_memory_bytes", "max_model_len", "max_num_seqs", "enable_prefix_caching", "compilation_config", "seed")})
            return original(**arguments)
        vllm.LLM = llm
        try:
            return frozen_build(mode)
        finally:
            vllm.LLM = original
    native.build = build


def start_scoring(*args):
    """A CPU process of this lease's scorer. It outlives this process, so that the GPU does not wait for the last grading."""
    log = c.private_dir(c.PRIVATE / "logs") / f"score_{'_'.join(c.slug(x) for x in args if not x.startswith('--'))}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO / "src"))
    for x in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY", "LD_PRELOAD"):
        env.pop(x, None)
    return subprocess.Popen(["nice", "-n", "5", c.PIN_PYTHON, "-m", "experiments.gate5_stage2_lease3b_score", *args], cwd=REPO, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)


def warm_up(worker, sparse, rows):
    """Dense and sparse request of 16K tokens, as in Lease 3; the prompt joins problems of this panel, because the RULER prompts are not on this host."""
    from experiments import gate5_stage1a_dg_bench as dgb
    c.bind()
    joined = [t for r in rows[:40] for t in r["ids"]]
    prompt = dgb.fit(joined, 16384)
    from experiments import gate5_stage1a_dg as dg
    for arm in (None, c.c3.STABLE):
        dg.request(worker, sparse, prompt, arm=arm, seed=1, max_tokens=512, skip=.95 if arm else None)
    assert set(sparse.softmax) == set(dg.SOFTMAX), "a softmax kernel of the sampling step was not found"


def hosts_agree(worker, sparse, rows):
    """Run the 10 + 2 requests and let the CPU process judge them."""
    reference = c.read(c.LEASE3_FINAL / "full_vs_piecewise_parity.json")["panels"][c.PANEL]["per_item"]
    folder = c.private_dir(c.PRIVATE / "parity")
    for arm, items in (("native_dense", [r["idx"] for r in reference]), (c.PARITY_SPARSE_ARM, c.PARITY_SPARSE_ITEMS)):
        t, out = time.time(), []
        for i in items:
            c.c3.checkpoint()
            out.append(dg3.run_item(worker, sparse, arm, rows[i], c.PANELS[c.PANEL]["track"]))
        c.write_atomic(folder / f"{c.slug(arm)}.jsonl", "".join(json.dumps(r) + "\n" for r in out), 0o600)
        print(f"[parity] {arm}: {len(out)} items in {time.time() - t:.0f} s", flush=True)
    code = start_scoring("parity").wait()
    v = c.read(c.PARITY) if c.PARITY.exists() else {}
    print(f"[parity] status {code}, dense {v.get('dense_identical')}/{v.get('dense_items')}, SparseD {v.get('sparse_identical')}/{v.get('sparse_items')} identical, lease {c.lease_hours():.2f} h", flush=True)
    return code == 0 and v.get("passed") is True


def main():
    assert not sys.argv[1:], "this process takes no arguments: the arms are those of the frozen protocol"
    os.umask(0o077)
    c.c3.overlay_paths()
    c.tripwire("dg_piecewise")
    frozen = c.c3.frozen_protocol()
    assert tuple(frozen["arms"]) == c.ARMS and frozen["host"]["gpu_uuid"] == c.GPU_UUID, "the arm list or the GPU differs from the protocol"
    c.lease_env()
    from experiments import gate5_stage2_lease3_cohorts as co                       # hides the GPU on import; make it visible again
    c.lease_env()
    rows = co.load(c.PANEL)
    assert [r["idx"] for r in rows] == list(range(c.PANELS[c.PANEL]["n"]))
    import torch
    import triton
    import vllm
    t0, code, done, engine = time.time(), 0, [], {}
    versions = dict(torch=torch.__version__, triton=triton.__version__, vllm=vllm.__version__, torch_from_overlay=torch.__file__.startswith(c.PIN_OVERLAY))
    try:
        with torch.inference_mode():
            plan_memory_share(c.GPU_MEMORY_UTILIZATION, engine)
            worker, sparse, flags = dg3.build(c.PIECEWISE)
            assert sparse.backbone is None and engine["gpu_memory_utilization"] == c.GPU_MEMORY_UTILIZATION
            c.bind()
            tok = worker.model.get_tokenizer()
            warm_up(worker, sparse, rows)
            print(f"engine ready in {time.time() - t0:.0f} s, {flags}, {versions}, lease {c.lease_hours():.2f} h", flush=True)
            if not hosts_agree(worker, sparse, rows):
                code = HOSTS_DIFFER
                raise dg3.Stop("this host does not reproduce host 126; no arm was started")
            for arm in c.ARMS:
                if not dg3.run_arm(worker, sparse, tok, c.PANEL, arm, rows, c.SOFT_CUTOFF_HOURS):
                    raise dg3.Stop(f"the lease passed {c.SOFT_CUTOFF_HOURS} h before {arm}")
                start_scoring("score", "--arms", arm)
                captures = sum(r["captures"] for r in c.read_jsonl(dg3.partial(c.PANEL, arm)))
                if captures:
                    raise dg3.Stop(f"{arm}: {captures} CUDA graph captures inside requests")
                done.append(arm)
    except (dg3.Stop, TimeoutError) as stop:
        print(f"STOP: {stop}", flush=True)
        code = code or 4
    c.append_public(c.RECEIPTS / "runner.jsonl", c.scrub_paths(dict(c.stamp(), process="dg_piecewise", panel=c.PANEL, arms_complete=done, exit=code, seconds=round(time.time() - t0), build=c.PIECEWISE, layers="vllm",
                    ranks=dg3.RANKS, flags=dict(FIX_51994=1, FA4_LOCAL_FIX=1, fix_softmax_blocks=True), engine=engine, versions=versions)))
    print(f"exit {code}, {len(done)} arms complete, lease {c.lease_hours():.2f} h", flush=True)
    c.save_tripwire()
    sys.stdout.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
