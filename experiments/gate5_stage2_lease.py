"""Gate 5 Stage 2 (D-112): take the H100 when it is free, and give it back with proof. CPU only, starts no CUDA context itself.

    acquire   polls until no compute process and no peer lock is left (three clean checks in a row), then starts the reservation
              holder ``scripts/gpu_reservation.py hold`` in the background. It never touches the device before that: the holder
              changes the compute mode, and a peer's guard stops its own job when a foreign process appears.
    release   refuses while a worker of this study uses the GPU; resets the clocks, releases the reservation (never SIGKILL), checks
              the device, removes host paths from the lease records and deletes ``private_cache/`` (``--keep-cache`` keeps it).
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_common as c  # noqa: E402

GPU = c.host_identity()["gpu_uuid"]


def smi(*q):
    return subprocess.run(["nvidia-smi", "-i", GPU, *q], capture_output=True, text=True, timeout=60).stdout.strip()


def gpu_state():
    row = smi("--query-gpu=compute_mode,memory.used,utilization.gpu,clocks.sm,ecc.errors.uncorrected.volatile.total", "--format=csv,noheader,nounits")
    mode, mem, util, sm, ecc = [x.strip() for x in row.split(",")]
    apps = [x for x in smi("--query-compute-apps=pid", "--format=csv,noheader").splitlines() if x.strip()]
    return dict(compute_mode=mode, memory_used_mib=int(mem), utilization_pct=int(util), clocks_sm_mhz=int(sm), ecc_uncorrected=int(ecc) if ecc.isdigit() else ecc, compute_apps=len(apps))


def busy(peer_locks=None):
    """Why the GPU is not free, or an empty string. ``peer_locks``: folder with the lock files of other users of this GPU."""
    s = gpu_state()
    if s["compute_apps"] or s["utilization_pct"] or s["memory_used_mib"] > 100:
        return f"{s['compute_apps']} compute processes, {s['memory_used_mib']} MiB, {s['utilization_pct']}%"
    locks = [p.name for p in Path(peer_locks).glob("gpu126*")] if peer_locks else []
    if locks:
        return "peer lock " + ", ".join(locks)
    if s["compute_mode"] != "Default":
        return f"compute mode {s['compute_mode']}: another reservation may be starting"
    return "an MPS daemon runs" if Path("/tmp/nvidia-mps/nvidia-cuda-mps-control.pid").exists() else ""


def acquire(every, peer_locks, checks=3):
    assert not (c.LEASE / "lease.json").exists(), "the lease directory is used already"
    clean, last = 0, None
    while clean < checks:
        why = busy(peer_locks)
        clean = 0 if why else clean + 1
        if (why or "free") != last:
            last = why or "free"
            print(c.utc(), last, flush=True)
        if clean < checks:
            time.sleep(20 if clean else every)
    log = c.private_dir(c.PRIVATE / "logs") / "reservation_holder.log"
    subprocess.Popen([c.PIN_PYTHON, str(REPO / "scripts/gpu_reservation.py"), "hold", str(c.LEASE)], cwd=REPO, stdout=log.open("a"), stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True, umask=0o077, env={k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"})
    for _ in range(120):
        time.sleep(1)
        if (c.LEASE / "failure.json").exists():
            raise SystemExit("the reservation failed: " + (c.LEASE / "failure.json").read_text()[:400])
        if (c.LEASE / "lease.json").exists() and c.read(c.LEASE / "lease.json")["status"] == "held":
            print(c.utc(), "reservation held", json.dumps(gpu_state()), flush=True)
            return
    raise SystemExit("the reservation did not come up within 2 minutes")


def release(keep_cache):
    from experiments.gate2m_common import HOST_PATH_RE
    from scripts.gpu_reservation import control, environment
    lease = c.read(c.LEASE / "lease.json")
    env = dict(os.environ, **environment(c.LEASE))
    clients = [int(v) for v in control(f"get_client_list {lease['mps_server_pid']}", env).split() if v.isdigit()]
    others = [p for p in clients if p != lease["keeper_pid"]]
    if others:
        raise SystemExit(f"refusing release: {len(others)} worker(s) of this study still use the GPU")
    rgc = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", GPU, "-rgc"], capture_output=True, text=True, timeout=60).returncode
    time.sleep(2)
    before, hours = gpu_state(), c.lease_hours()
    rel = subprocess.run([sys.executable, str(REPO / "scripts/gpu_reservation.py"), "release", str(c.LEASE)], capture_output=True, text=True, timeout=600)
    for _ in range(120):
        if (c.LEASE / "released.json").exists():
            break
        time.sleep(1)
    done = c.read(c.LEASE / "released.json") if (c.LEASE / "released.json").exists() else None
    time.sleep(3)
    after = gpu_state()
    for f in sorted(c.LEASE.glob("*.json")):
        text = f.read_text()
        if HOST_PATH_RE.search(text):
            shutil.copy2(f, c.private_dir(c.LEASE / "private") / f.name)
            c.write_public(f, c.scrub_paths(json.loads(text)), exist_ok=True)
    if not keep_cache:
        shutil.rmtree(c.PRIVATE_CACHE, ignore_errors=True)
    clean = after["compute_mode"] == "Default" and not any(after[k] for k in ("memory_used_mib", "utilization_pct", "compute_apps", "ecc_uncorrected"))
    rec = dict(gate=c.GATE, utc=c.utc(), verified=bool(done) and clean and rgc == 0, compute_mode=after["compute_mode"], memory_used_mib=after["memory_used_mib"],
               utilization_pct=after["utilization_pct"], compute_apps=after["compute_apps"], ecc_uncorrected=after["ecc_uncorrected"], final_rgc_returncode=rgc,
               before=before, after=after, release_returncode=rel.returncode, lease_hours_at_request=round(hours, 4),
               lease_hours_total=round(done["elapsed_seconds"] / 3600, 4) if done else None,
               released=dict(status=done["status"], utc=done["utc"], restored_compute_mode=done["restored_compute_mode"]) if done else None,
               private_cache_deleted=not c.PRIVATE_CACHE.exists())
    c.write_public(c.FINAL / "gpu_release_verification.json", rec, exist_ok=True)
    print(json.dumps(rec))
    sys.exit(0 if rec["verified"] else 3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("acquire", "release", "state"))
    p.add_argument("--every", type=float, default=60, help="seconds between checks while the GPU is busy")
    p.add_argument("--peer-locks", help="folder with the lock files of other users of this GPU")
    p.add_argument("--keep-cache", action="store_true")
    a = p.parse_args()
    os.umask(0o022)
    if a.cmd == "state":
        print(json.dumps(gpu_state()), "|", busy(a.peer_locks) or "free")
    elif a.cmd == "acquire":
        acquire(a.every, a.peer_locks)
    else:
        release(a.keep_cache)


if __name__ == "__main__":
    main()
