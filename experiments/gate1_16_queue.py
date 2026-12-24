"""Gate 1.16 sequential file queue: one compute worker at a time under the single persistent MPS lease.

``run <plan.json> [--only L ...]``: a plan is a JSON list of steps ``{label, argv, limit, stop, env?, requires?,
module?}``. A step starts only if no release was requested, the lease is below its admission ``limit`` (lease hours)
and its ``requires`` path exists. It runs through ``scripts/gpu_reservation.py exec`` with the pinned interpreter;
``--stop-hours <stop>`` (``stop <= 11.5``) is appended unless ``module`` steps say otherwise. Start / end (lease hours,
return code, wall seconds) go to ``<study>/queue/queue.jsonl``; logs go to ``<study>/queue/private/<label>.log``.
Never signals any process.

``health``: one health record (lease status, nvidia-smi memory / utilization / ECC / compute mode, MPS clients,
lease hours) appended to ``<study>/queue/health.jsonl`` (the ~15 min loop is driven by the coordinator).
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
from experiments import gate1_16_common as g  # noqa: E402

QDIR = g.STUDY / "queue"


def log(rec, name="queue.jsonl"):
    rec = dict(rec, utc=datetime.now(timezone.utc).isoformat(), lease_hours=round(g.lease_hours(), 4))
    QDIR.mkdir(parents=True, exist_ok=True)
    with (QDIR / name).open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def run(args):
    os.umask(0o077)
    g.assert_frozen()
    plan = json.loads(Path(args.plan).read_text())
    g.private_dir(QDIR / "private")
    for step in plan:
        label = step["label"]
        if args.only and label not in args.only:
            continue
        g.sealed_guard(label, *step["argv"])
        if (g.LEASE / "release_requested.json").exists():
            log(dict(event="stop_release_requested", step=label))
            break
        if g.lease_hours() >= min(step["limit"], g.WORKER_CUTOFF_HOURS):
            log(dict(event="skipped_time", step=label, limit=step["limit"]))
            continue
        if step.get("requires") and not Path(step["requires"]).exists():
            log(dict(event="skipped_missing_input", step=label, requires=str(step["requires"])))
            continue
        argv = list(step["argv"])
        if step.get("stop") is not None:
            argv += ["--stop-hours", str(min(float(step["stop"]), g.WORKER_CUTOFF_HOURS))]
        env = dict(os.environ, PYTHONPATH=g.PIN_OVERLAY + ":" + str(REPO), **step.get("env", {}))
        env.pop("CUDA_VISIBLE_DEVICES", None)
        log(dict(event="start", step=label, argv=argv))
        logp = QDIR / "private" / f"{label}.log"
        t0 = time.time()
        with logp.open("a") as logf:
            code = subprocess.call([g.PIN_PYTHON, "scripts/gpu_reservation.py", "exec", str(g.LEASE), "--",
                                    g.PIN_PYTHON, *argv], cwd=REPO, env=env, stdout=logf, stderr=subprocess.STDOUT)
        log(dict(event="end", step=label, returncode=code, seconds=round(time.time() - t0, 1)))
        if code != 0 and step.get("halt_on_error", True):
            log(dict(event="halt", step=label, returncode=code))
            break
    log(dict(event="queue_done", plan=str(args.plan)))


def health(args):
    env = dict(os.environ, PYTHONPATH=g.PIN_OVERLAY + ":" + str(REPO))
    st = subprocess.run([g.PIN_PYTHON, "scripts/gpu_reservation.py", "status", str(g.LEASE)], cwd=REPO, env=env,
                        capture_output=True, text=True, timeout=120)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.used,utilization.gpu,compute_mode,"
                          "ecc.errors.uncorrected.volatile.total,temperature.gpu,power.draw", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=60)
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=60)
    try:
        status = json.loads(st.stdout)
    except ValueError:
        status = dict(raw_tail=st.stdout[-400:], code=st.returncode)
    log(dict(event="health", status=status, smi=smi.stdout.strip(),
             compute_apps=[a.split(",")[1].strip() for a in apps.stdout.strip().splitlines() if a.strip()],
             release_requested=(g.LEASE / "release_requested.json").exists()), name="health.jsonl")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("plan")
    s.add_argument("--only", nargs="*")
    sub.add_parser("health")
    args = ap.parse_args()
    {"run": run, "health": health}[args.cmd](args)


if __name__ == "__main__":
    main()
