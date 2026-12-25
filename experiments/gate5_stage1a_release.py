"""Gate 5 Stage 1A (D-106): return the H100 and prove it.

Refuses while a worker of this study still uses the GPU. Resets the clocks, releases the reservation through
``scripts/gpu_reservation.py`` (never SIGKILL), checks the device with fresh ``nvidia-smi`` queries, removes host paths from the
lease records and deletes ``private_cache/``. ``--keep-cache`` leaves the cache in place (a lease that is taken again later).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

from experiments import gate5_stage1a_common as c
from experiments.gate2m_common import HOST_PATH_RE


def smi(*q):
    return subprocess.run(["nvidia-smi", "-i", c.GPU_UUID, *q], capture_output=True, text=True, timeout=60).stdout.strip()


def gpu_state():
    row = smi("--query-gpu=compute_mode,memory.used,utilization.gpu,clocks.sm,ecc.errors.uncorrected.volatile.total", "--format=csv,noheader,nounits")
    mode, mem, util, sm, ecc = [x.strip() for x in row.split(",")]
    apps = [x for x in smi("--query-compute-apps=pid", "--format=csv,noheader").splitlines() if x.strip()]
    return dict(compute_mode=mode, memory_used_mib=int(mem), utilization_pct=int(util), clocks_sm_mhz=int(sm),
                ecc_uncorrected=int(ecc) if ecc.isdigit() else ecc, compute_apps=len(apps))


def clock_receipts():
    """Every result file written under the clock lock, with the return code of its own reset where it has one."""
    out = []
    for f in sorted((*c.STUDY.glob("bench/*.json"), *c.STUDY.glob("runs/*.json"))):
        clk = c.read(f).get("clock")
        if isinstance(clk, dict) and clk.get("mhz"):
            out.append(dict(file=c.rel(f), mhz=clk["mhz"], reset_returncode=clk.get("reset_returncode")))
    return out


def main():
    os.umask(0o022)
    from scripts.gpu_reservation import control, environment
    lease = c.read(c.LEASE / "lease.json")
    env = dict(os.environ, **environment(c.LEASE))
    clients = [int(v) for v in control(f"get_client_list {lease['mps_server_pid']}", env).split() if v.isdigit()]
    others = [p for p in clients if p != lease["keeper_pid"]]
    if others:
        raise SystemExit(f"refusing release: {len(others)} worker(s) of this study still use the GPU")
    rgc = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", c.GPU_UUID, "-rgc"], capture_output=True, text=True, timeout=60).returncode
    time.sleep(2)
    before = gpu_state()
    hours = c.lease_hours()
    rel = subprocess.run([sys.executable, str(c.REPO / "scripts/gpu_reservation.py"), "release", str(c.LEASE)], capture_output=True, text=True, timeout=600)
    for _ in range(120):
        if (c.LEASE / "released.json").exists():
            break
        time.sleep(1)
    done = c.read(c.LEASE / "released.json") if (c.LEASE / "released.json").exists() else None
    time.sleep(3)
    after = gpu_state()
    for attempt in sorted(c.LEASES.glob("attempt*")):
        for f in sorted(attempt.glob("*.json")):
            text = f.read_text()
            if HOST_PATH_RE.search(text):
                shutil.copy2(f, c.private_dir(attempt / "private") / f.name)
                c.write_public(f, c.scrub_paths(json.loads(text)), exist_ok=True)
    if "--keep-cache" not in sys.argv[1:]:
        shutil.rmtree(c.PRIVATE_CACHE, ignore_errors=True)
    receipts = clock_receipts()
    failed = [r["file"] for r in receipts if r["reset_returncode"] not in (0, None)]
    clean = after["compute_mode"] == "Default" and not any(after[k] for k in ("memory_used_mib", "utilization_pct", "compute_apps", "ecc_uncorrected"))
    rec = dict(gate=c.GATE, utc=c.utc(), verified=bool(done) and clean and rgc == 0 and not failed, compute_mode=after["compute_mode"],
               memory_used_mib=after["memory_used_mib"], utilization_pct=after["utilization_pct"], compute_apps=after["compute_apps"],
               ecc_uncorrected=after["ecc_uncorrected"], final_rgc_returncode=rgc, sm_clock_after_final_rgc_mhz=before["clocks_sm_mhz"], lock_mhz=c.LOCK_MHZ,
               clock_receipts=dict(files=len(receipts), failed_resets=failed, note="the lock is device-wide, so the final reset clears every earlier one"),
               before=before, after=after, release_returncode=rel.returncode, lease_hours_at_request=round(hours, 4), lease_hours_total=round(c.lease_hours(), 4),
               leases=[dict(attempt=d.name, hours=round(c.read(d / "released.json")["elapsed_seconds"] / 3600, 4) if (d / "released.json").exists() else None)
                       for d in sorted(c.LEASES.glob("attempt*"))],
               released=dict(status=done["status"], utc=done["utc"], restored_compute_mode=done["restored_compute_mode"]) if done else None,
               private_cache_deleted=not c.PRIVATE_CACHE.exists())
    c.write_public(c.FINAL / "gpu_release_verification.json", rec, exist_ok=True)
    print(json.dumps({k: rec[k] for k in ("verified", "compute_mode", "memory_used_mib", "utilization_pct", "compute_apps", "ecc_uncorrected",
                                          "final_rgc_returncode", "sm_clock_after_final_rgc_mhz", "lease_hours_total")}))
    sys.exit(0 if rec["verified"] else 3)


if __name__ == "__main__":
    main()
