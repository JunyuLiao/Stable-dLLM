"""Gate 2S-4 (D-070) Stage 5 immediate H100 release (after Stage 4, BEFORE CPU scoring).

``python experiments/gate2s4_release.py release``:

1. refuses while a Gate 2S-4 worker is still an MPS client (only the reservation keeper may remain);
2. resets the SM clocks (``sudo -n nvidia-smi -i <uuid> -rgc``). Stages 2 and 4 lock 1755 MHz inside their
   processes and reset on exit; the reset is issued again here unconditionally, and the clocks before / after are
   recorded;
3. releases the lease gracefully (``scripts/gpu_reservation.py release``: waits for clients, stops the idle keeper
   and the private MPS service with SIGTERM / ``quit``, restores the saved compute mode; never SIGKILL);
4. verifies with a fresh ``nvidia-smi``: compute mode Default, 0 MiB used, 0 compute apps, 0 uncorrected ECC;
5. stops this study's own health monitor (SIGTERM to the PIDs whose command line is this study's ``health.sh``) and
   lets the watchdog exit on ``released.json``;
6. purges ``private_cache/``.

Writes ``final_report/attempt001/{clock_reset.json, gpu_release_verification.json}`` (public, no host paths).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2s4_common as c  # noqa: E402

GPU = c.GPU_UUID


def smi(*q):
    return subprocess.run(["nvidia-smi", "-i", GPU, *q], capture_output=True, text=True, timeout=60).stdout.strip()


def gpu_state():
    row = smi("--query-gpu=compute_mode,memory.used,utilization.gpu,clocks.sm,clocks.max.sm,"
              "ecc.errors.uncorrected.volatile.total", "--format=csv,noheader,nounits")
    mode, mem, util, sm, smax, ecc = [x.strip() for x in row.split(",")]
    apps = [x for x in smi("--query-compute-apps=pid", "--format=csv,noheader").splitlines() if x.strip()]
    return dict(compute_mode=mode, memory_used_mib=int(mem), utilization_pct=int(util), clocks_sm_mhz=int(sm),
                clocks_max_sm_mhz=int(smax), ecc_uncorrected=int(ecc) if ecc.isdigit() else ecc,
                compute_apps=len(apps))


def own_pids(pattern):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if int(p) != os.getpid()]


def mps_clients():
    lease = c.read(c.LEASE / "lease.json")
    from scripts.gpu_reservation import control, environment
    env = dict(os.environ, **environment(c.LEASE))
    ids = [int(v) for v in control(f"get_client_list {lease['mps_server_pid']}", env).split() if v.isdigit()]
    return [p for p in ids if p != lease["keeper_pid"]], lease


def cmd_release(args):
    os.umask(0o077)
    out = c.FINAL
    out.mkdir(parents=True, exist_ok=True)
    others, lease = mps_clients()
    if others:
        raise SystemExit(f"refusing release: {len(others)} worker MPS client(s) still running")
    t_lease = c.lease_hours()
    before = gpu_state()
    rgc = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", GPU, "-rgc"], capture_output=True, text=True, timeout=60)
    time.sleep(2)
    after_rgc = gpu_state()
    clock = dict(gate="2S-4", utc=c.utc(), lease_hours=round(c.lease_hours(), 4), command="nvidia-smi -i <uuid> -rgc",
                 returncode=rgc.returncode, output=rgc.stdout.strip().splitlines()[-1:] if rgc.stdout else [],
                 clocks_locked_in_this_gate=True,
                 note="Stage 2 (live clean W) and Stage 4 (5-GLOBAL E2E) locked 1755 MHz via gate3_stage1.locked_clocks (reset on exit); the final -rgc is issued here unconditionally",
                 before=dict(clocks_sm_mhz=before["clocks_sm_mhz"], clocks_max_sm_mhz=before["clocks_max_sm_mhz"]),
                 after=dict(clocks_sm_mhz=after_rgc["clocks_sm_mhz"],
                            clocks_max_sm_mhz=after_rgc["clocks_max_sm_mhz"]))
    clock["clock_reset_ok"] = rgc.returncode == 0
    c.write_public(out / "clock_reset.json", clock, exist_ok=True)
    rel = subprocess.run([sys.executable, str(REPO / "scripts/gpu_reservation.py"), "release", str(c.LEASE)],
                         capture_output=True, text=True, timeout=600)
    for _ in range(120):
        if (c.LEASE / "released.json").exists():
            break
        time.sleep(1)
    released = c.read(c.LEASE / "released.json") if (c.LEASE / "released.json").exists() else None
    time.sleep(3)
    final = gpu_state()
    hm = own_pids(f"{c.STUDY.name}/private/health.sh")
    for p in hm:
        os.kill(p, signal.SIGTERM)
    time.sleep(2)
    wd_left = own_pids(f"{c.STUDY.name}/private/watchdog.sh")
    for _ in range(90):
        if not wd_left:
            break
        time.sleep(1)
        wd_left = own_pids(f"{c.STUDY.name}/private/watchdog.sh")
    cache = c.PRIVATE_CACHE
    purged = False
    if cache.exists():
        shutil.rmtree(cache)
        purged = True
    started = c.read(c.LEASE / "lease.json")["started_utc"]
    rec = dict(gate="2S-4", utc=c.utc(), lease_started_utc=started, lease_hours_at_release_request=round(t_lease, 4),
               lease_hours_at_release=round(released["elapsed_seconds"] / 3600, 4) if released else None,
               released_receipt=dict(status=released["status"], utc=released["utc"],
                                     restored_compute_mode=released["restored_compute_mode"]) if released else None,
               release_returncode=rel.returncode, before=before, after=final,
               compute_mode=final["compute_mode"], memory_used_mib=final["memory_used_mib"],
               compute_apps=final["compute_apps"], ecc_uncorrected=final["ecc_uncorrected"],
               health_monitor_stopped=dict(signalled=len(hm), signal="SIGTERM"),
               watchdog_exited=not wd_left, private_cache_purged=purged or not cache.exists(),
               never_sigkill=True, clock_reset_ok=clock["clock_reset_ok"],
               rule="release immediately after Stage 4, before CPU scoring; graceful MPS exit; verify Default / 0 MiB "
                    "/ 0 compute apps / 0 ECC")
    rec["verified"] = bool(released) and final["compute_mode"] == "Default" and final["memory_used_mib"] == 0 and \
        final["compute_apps"] == 0 and final["ecc_uncorrected"] == 0
    c.write_public(out / "gpu_release_verification.json", rec, exist_ok=True)
    print(json.dumps({k: rec[k] for k in ("verified", "lease_hours_at_release", "compute_mode", "memory_used_mib",
                                          "compute_apps", "ecc_uncorrected", "private_cache_purged")}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("release")
    args = ap.parse_args(argv)
    {"release": cmd_release}[args.cmd](args)


if __name__ == "__main__":
    main()
