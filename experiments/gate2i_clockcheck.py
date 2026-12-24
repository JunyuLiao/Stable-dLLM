"""Gate 2I: does the 1755 MHz lock hold inside every timed burst?

Runs ``gate2i_e2e stage4`` unchanged except that ``time_jobs`` also stores the host start / end of each timed burst, while
a separate process logs the NVML SM clock (both use the system-wide monotonic clock). ``--gap-ms`` idles before each burst
so that average power stays below the board limit. ``summary`` joins both logs per operation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2i_common as c  # noqa: E402

SAMPLER = """
import sys, time, pynvml as n
n.nvmlInit(); h = n.nvmlDeviceGetHandleByUUID(sys.argv[1])
with open(sys.argv[2], "w", buffering=1) as f:
    while True:
        f.write(f"{time.monotonic():.5f} {n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM)} "
                f"{n.nvmlDeviceGetCurrentClocksThrottleReasons(h)} {n.nvmlDeviceGetPowerUsage(h)}\\n")
        time.sleep(0.004)
"""


def run(args, rest):
    from experiments import gate2i_e2e as e
    priv = c.private_dir(c.PRIVATE / "clockcheck" / args.tag)
    bursts = open(priv / "bursts.jsonl", "x", buffering=1)

    def time_jobs(graphs, jobs, rounds, repeats, gate, *, seed=1, warmup=2):
        import torch
        rng, labels, samples = e.random.Random(seed), list(jobs), e.defaultdict(list)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        def one(label, timed):
            key, setup = jobs[label]
            g = graphs[key][0]
            if setup is not None:
                setup()
                g.replay()
            torch.cuda.synchronize()
            if timed:
                if args.gap_ms:
                    time.sleep(args.gap_ms / 1e3)
                t0 = time.monotonic()
                start.record()
            for _ in range(repeats):
                g.replay()
            if timed:
                end.record()
                end.synchronize()
                t1, ms = time.monotonic(), start.elapsed_time(end) / repeats
                samples[label].append(ms)
                bursts.write(json.dumps(dict(seed=seed, label=label, t0=t0, t1=t1, ms=ms)) + "\n")
        for _ in range(warmup):
            for label in rng.sample(labels, len(labels)):
                one(label, False)
        before = gate.snapshot()
        for _ in range(rounds):
            for label in rng.sample(labels, len(labels)):
                one(label, True)
        after = gate.snapshot()
        assert before == after, ("graph capture or compile inside timing", before, after)
        return {k: e.med(v) for k, v in samples.items()}
    e.time_jobs = time_jobs
    p = subprocess.Popen([sys.executable, "-c", SAMPLER, c.GPU_UUID, str(priv / "clock.txt")])
    real_exit = e.os._exit

    def stop(code):
        p.terminate()
        real_exit(code)
    e.os._exit = stop
    try:
        e.main(["stage4", *rest])
    finally:
        p.terminate()


def summary(args):
    import numpy as np
    rows = []
    for tag in args.tags:
        priv, model = c.PRIVATE / "clockcheck" / tag, tag.split("_")[0]
        S = np.array([[float(x) for x in l.split()] for l in open(priv / "clock.txt") if len(l.split()) == 4])
        ops = {}
        for r in map(json.loads, open(priv / "bursts.jsonl")):
            if r["seed"] == 31:
                continue
            i, j = np.searchsorted(S[:, 0], [r["t0"], r["t1"]])
            clk = S[i:j, 1]
            label = r["label"] if "drift|" not in r["label"] or r["label"].split("|")[1].startswith(("spread", "whole", "layers")) \
                else r["label"].split("|")[0] + "|recorded"
            ops.setdefault((r["seed"], label), []).append((r["ms"], clk.min() if len(clk) else np.nan,
                                                            clk.mean() if len(clk) else np.nan, S[i:j, 3].max() / 1e3 if j > i else np.nan))
        geoms = {}
        for config in c.read(c.STUDY / f"stage4_e2e/clockcheck_{tag}/stage4_{model}.json")["table"]:
            if config["row_type"] == "primitives":
                geoms[config["length"] + config["batch"]] = config["config"]
        for (seed, label), v in ops.items():
            v = np.array(v)
            full = v[:, 1] >= c.LOCK_MHZ
            rows.append(dict(run=tag, model=model, config=next(geoms[seed - k] for k in (0, 1, 2) if seed - k in geoms),
                             op=label, bursts=len(v), bursts_below_lock=int((v[:, 1] < c.LOCK_MHZ).sum()),
                             unsampled=int(np.isnan(v[:, 1]).sum()), mean_mhz=round(float(np.nanmean(v[:, 2])), 1),
                             min_mhz=float(np.nanmin(v[:, 1])), max_power_w=round(float(np.nanmax(v[:, 3])), 1),
                             median_ms=round(float(np.median(v[:, 0])), 5),
                             median_ms_full_clock=round(float(np.median(v[full, 0])), 5) if full.any() else ""))
    out = c.STUDY / "stage4_e2e/clockcheck_summary.csv"
    c.write_csv(out, rows)
    for r in rows:
        if "drift|" not in r["op"] or r["op"].endswith("recorded"):
            print(f"{r['run']:12}{r['config']:9}{r['op'][:26]:27}n={r['bursts']:3} below={r['bursts_below_lock']:3} "
                  f"MHz={r['mean_mhz']:6.0f} min={r['min_mhz']:5.0f} P={r['max_power_w']:5.0f} ms={r['median_ms']:.3f} "
                  f"clean={r['median_ms_full_clock']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("run", "summary"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--gap-ms", type=float, default=0.)
    a, extra = ap.parse_known_args()
    run(a, extra) if a.cmd == "run" else summary(a)
