"""Gate 1.15 Stage 2 sequential queue: one compute worker at a time under the single persistent lease.

Each step starts only if the lease is below its admission limit (lease hours), runs through
``scripts/gpu_reservation.py exec`` with the pinned interpreter, and is recorded (start / end lease hours, return code)
in ``<stage2>/queue.jsonl``. A step that would start past its limit is recorded as ``skipped_time``. Workers carry
their own ``--stop-hours`` checkpoint (<= 3.5 h). Never signals any process.

Usage (host execution): ``gate1_15_queue.py [--wait-pid PID]``
"""
import argparse
from datetime import datetime, timezone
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
from experiments import gate1_15_common as g15  # noqa: E402

PY = "/home/exouser/miniconda3/envs/ljy_dlm/bin/python"
PYTHONPATH = "/home/exouser/dyh/v31_env_20261005/lib/python3.12/site-packages:/home/exouser/ljy/dlm"
S2 = g15.STUDY / "stage2_exposed_sanity/attempt001"
SOTA_CORE = ("sota:allkept_exact", "sota:sparse_d", "sota:mage", "sota:step_dllm", "sota:risa", "sota:blasst",
             "sota:flashblock_sparsed")


def steps():
    """Order: the item-major SDAR cell and its BLASST pass, the DG smoke (stopped at 2.7 h so it cannot starve the last
    cell), then LLaDA 32K with geo and the SOTA arms (screen mode, ~4 min per arm). LLaDA 32K in-house controls are the
    matched Gate 1.13 runs (same harness and cohort; this session reproduced Gate 1.13 4K-97 geo outputs bit-for-bit)."""
    cal = S2 / "sdar_ruler32k_95" / "blasst_calibration_sdar_0.95.json"
    return [
        dict(label="sdar_ruler32k_95", limit=2.2, stop=3.45,
             argv=["experiments/gate1_15_sdar_runner.py", "ruler32k", "95", str(S2 / "sdar_ruler32k_95"),
                   "--mode", "audit", "--arms", "geo:2:disc=fast", "allkept_fa4", "em:1", "em:2",
                   *[a for a in SOTA_CORE if a != "sota:blasst"], "sota:flashblock", "sota:duet", "sota:losa"]),
        dict(label="sdar_ruler32k_95_blasst", limit=2.0, stop=3.5, requires=cal,
             env=dict(GATE115_BLASST_CAL=str(cal)),
             argv=["experiments/gate1_15_sdar_runner.py", "ruler32k", "95", str(S2 / "sdar_ruler32k_95_blasst"),
                   "--mode", "audit", "--arms", "geo:2:disc=fast", "sota:blasst"]),
        dict(label="dg_gw45k_b64", limit=2.3, stop=2.7,
             argv=["experiments/gate1_15_dg_runner.py", "graphwalks45k", "64", str(S2 / "dg_gw45k_b64"),
                   "--mode", "screen", "--limit", "5", "--arms", "geo:2:disc=fast", "sota:allkept_exact",
                   "sota:risa", "sota:step_dllm", "sota:mage", "sota:sparse_d", "sota:blasst",
                   "sota:flashblock_sparsed"]),
        dict(label="dg_gw45k_b64_attempt002", limit=2.8, stop=3.45,
             argv=["experiments/gate1_15_dg_runner.py", "graphwalks45k", "64", str(S2 / "dg_gw45k_b64_attempt002"),
                   "--mode", "screen", "--limit", "5", "--arms", "geo:2:disc=fast", "sota:allkept_exact",
                   "sota:risa", "sota:step_dllm", "sota:mage", "sota:sparse_d", "sota:blasst",
                   "sota:flashblock_sparsed"]),
        dict(label="dg_gw45k_b64_attempt003", limit=2.75, stop=3.45,
             argv=["experiments/gate1_15_dg_runner.py", "graphwalks45k", "64", str(S2 / "dg_gw45k_b64_attempt003"),
                   "--mode", "screen", "--limit", "5", "--arms", "sota:allkept_exact", "sota:risa",
                   "sota:step_dllm", "sota:mage", "sota:sparse_d", "sota:blasst", "sota:flashblock_sparsed"]),
        dict(label="dg_gw45k_b64_attempt004", limit=3.25, stop=3.45,
             requires=S2 / "dg_gw45k_b64_attempt003" / "blasst_calibration_dg_gw45k_b64.json",
             env=dict(GATE115_BLASST_CAL=str(S2 / "dg_gw45k_b64_attempt003" / "blasst_calibration_dg_gw45k_b64.json")),
             argv=["experiments/gate1_15_dg_runner.py", "graphwalks45k", "64", str(S2 / "dg_gw45k_b64_attempt004"),
                   "--mode", "screen", "--ids", "gw-639", "--arms", "sota:step_dllm", "sota:mage",
                   "sota:sparse_d", "sota:blasst", "sota:flashblock_sparsed"]),
        dict(label="llada_ruler32k_95", limit=2.95, stop=3.5,
             argv=["experiments/gate1_15_llada_runner.py", "ruler32k", "95", str(S2 / "llada_ruler32k_95"),
                   "--mode", "screen", "--arms", "geo:2:disc=fast", "sota:allkept_exact", "sota:risa",
                   "sota:step_dllm", "sota:mage", "sota:sparse_d", "sota:blasst", "sota:flashblock_sparsed"]),
    ]


def log(rec):
    rec = dict(rec, utc=datetime.now(timezone.utc).isoformat(), lease_hours=round(g15.lease_hours(), 4))
    with (S2 / "queue.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-pid", type=int)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    os.umask(0o077)
    g15.assert_frozen()
    if args.wait_pid:
        log(dict(event="wait", pid=args.wait_pid))
        while alive(args.wait_pid):
            time.sleep(15)
    for step in steps():
        if args.only and step["label"] not in args.only:
            continue
        if (g15.LEASE / "release_requested.json").exists():
            log(dict(event="stop_release_requested", step=step["label"]))
            break
        if g15.lease_hours() >= step["limit"]:
            log(dict(event="skipped_time", step=step["label"], limit=step["limit"]))
            continue
        if step.get("requires") and not Path(step["requires"]).exists():
            log(dict(event="skipped_missing_input", step=step["label"], requires=str(step["requires"])))
            continue
        argv = [*step["argv"], "--stop-hours", str(step["stop"])]
        env = dict(os.environ, PYTHONPATH=PYTHONPATH, **step.get("env", {}))
        log(dict(event="start", step=step["label"], argv=argv))
        logf = (S2 / "private" / f"{step['label']}.log").open("x")
        code = subprocess.call([PY, "scripts/gpu_reservation.py", "exec", str(g15.LEASE), "--", PY, *argv],
                               cwd=REPO, env=env, stdout=logf, stderr=subprocess.STDOUT)
        log(dict(event="end", step=step["label"], returncode=code))
    log(dict(event="queue_done"))


if __name__ == "__main__":
    main()
