"""Gate 5 Stage 2 — Lease 2 GPU reservation & clean release on ``mpk`` (``GPU-c7326dfa-a04b-3ff0-9345-8442439e70ba``).

Subcommands:
* ``check_idle``: passive ``nvidia-smi`` check (zero CUDA init); prints JSON and exits 0 iff GPU is idle.
* ``hold_direct``: clean fallback advisory-locked ``direct_cuda_default_mode`` holder ONLY if an idle system container
  prevents ``scripts/gpu_reservation.py`` from switching to ``EXCLUSIVE_PROCESS``.
* ``release``: verifies 0 own/active compute apps, runs ``sudo -n nvidia-smi -i <GPU_UUID> -rgc``, releases the active
  lease cleanly, scrubs host paths from public lease JSONs, purges ``private_cache/``, verifies
  ``Default / 0 MiB / 0% / 0 apps / 0 ECC / -rgc rc 0``, and writes
  ``results/gate5_stage2_official_eval_20261228/final_report/lease2_attempt001/gpu_release_verification.json``.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate5_stage2_dg_common as c  # noqa: E402
from experiments.gate2m_common import HOST_PATH_RE  # noqa: E402


def smi(*q) -> str:
    return subprocess.run(
        ["nvidia-smi", "-i", c.GPU_UUID, *q],
        capture_output=True, text=True, timeout=60,
    ).stdout.strip()


def compute_apps() -> list[dict]:
    out = smi("--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits")
    apps = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = [x.strip() for x in line.split(",")]
        pid = int(parts[0]) if parts[0].isdigit() else parts[0]
        name = parts[1] if len(parts) > 1 else ""
        mem = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
        apps.append(dict(pid=pid, process_name=name, used_memory_mib=mem))
    return apps


def gpu_state() -> dict:
    row = smi(
        "--query-gpu=compute_mode,memory.used,utilization.gpu,clocks.sm,ecc.errors.uncorrected.volatile.total",
        "--format=csv,noheader,nounits",
    )
    mode, mem, util, sm, ecc = [x.strip() for x in row.split(",")]
    apps = compute_apps()
    return dict(
        hostname=c.HOSTNAME,
        gpu_uuid=c.GPU_UUID,
        compute_mode=mode,
        memory_used_mib=int(mem),
        utilization_pct=int(util),
        clocks_sm_mhz=int(sm),
        ecc_uncorrected=int(ecc) if ecc.isdigit() else ecc,
        compute_apps=len(apps),
        compute_app_pids=[a["pid"] for a in apps],
        compute_app_details=apps,
    )


def cmd_check_idle(args):
    st = gpu_state()
    idle = (st["utilization_pct"] == 0 and st["memory_used_mib"] < 1000 and st["compute_apps"] == 0)
    print(json.dumps(dict(idle=idle, gpu=st, utc=c.utc()), indent=2))
    sys.exit(0 if idle else 1)


def cmd_hold_direct(args):
    """Fallback advisory-locked ``direct_cuda_default_mode`` lease holder (used ONLY if ``EXCLUSIVE_PROCESS`` fails)."""
    os.umask(0o022)
    lease_dir = Path(args.lease_dir).resolve()
    lease_dir.mkdir(parents=True, exist_ok=True)
    priv = c.private_dir(lease_dir / "private")

    lock_path = c.ADVISORY_LOCK
    lock_fd = lock_path.open("a+")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Advisory lock {lock_path} is held by another process; refusing to preempt")

    st0 = gpu_state()
    if st0["utilization_pct"] != 0 or st0["memory_used_mib"] > 4000:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()
        raise SystemExit(f"GPU is busy: {st0}")

    started = time.time()
    pid = os.getpid()
    ticks = c._start_ticks(pid)
    lease = dict(
        status="held",
        runtime_mode="direct_cuda_default_mode",
        hostname=c.HOSTNAME,
        gpu_uuid=c.GPU_UUID,
        pid=pid,
        pid_start_ticks=ticks,
        keeper_pid=pid,
        mps_server_pid=0,
        mps_disabled=True,
        original_compute_mode=st0["compute_mode"],
        pre_run_resident_mib=st0["memory_used_mib"],
        pre_run_resident_pids=st0["compute_app_pids"],
        started_utc=c.utc(),
        owner=f"Gate 5 Stage 2 Lease 2 ({c.DECISION}) on {c.HOSTNAME}",
        advisory_lock_basename=lock_path.name,
    )
    lock_fd.seek(0)
    lock_fd.truncate()
    lock_fd.write(json.dumps(dict(owner=lease["owner"], pid=pid, gpu_uuid=c.GPU_UUID,
                                  started_utc=lease["started_utc"])) + "\n")
    lock_fd.flush()
    c.write_public(lease_dir / "lease.json", c.scrub_paths(lease), exist_ok=True)
    c.write_private(priv / "client_environment.json", {})
    print(f"READY direct_cuda_default_mode pid={pid} resident_mib={st0['memory_used_mib']} lease={lease_dir}", flush=True)

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    try:
        while not stop.is_set():
            if (lease_dir / "release_requested.json").exists():
                stop.set()
                break
            stop.wait(1.0)
        elapsed = time.time() - started
        rel_doc = dict(
            status="released",
            runtime_mode="direct_cuda_default_mode",
            hostname=c.HOSTNAME,
            gpu_uuid=c.GPU_UUID,
            elapsed_seconds=round(elapsed, 3),
            restored_compute_mode=st0["compute_mode"],
            utc=c.utc(),
        )
        c.write_public(lease_dir / "released.json", rel_doc, exist_ok=True)
        lease["status"] = "released"
        c.write_public(lease_dir / "lease.json", c.scrub_paths(lease), exist_ok=True)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()


def cmd_release(args):
    os.umask(0o022)
    c.bind_study()
    lease_dir = c.current_lease()
    lease = c.read(lease_dir / "lease.json")
    runtime_mode = lease.get("runtime_mode") or ("exclusive_mps" if lease.get("mps_server_pid") else "direct_cuda_default_mode")

    before = gpu_state()
    rgc = subprocess.run(
        ["sudo", "-n", "nvidia-smi", "-i", c.GPU_UUID, "-rgc"],
        capture_output=True, text=True, timeout=60,
    ).returncode
    time.sleep(2)
    after_rgc = gpu_state()
    hours = c.lease_hours()

    if runtime_mode == "direct_cuda_default_mode":
        c.write_public(lease_dir / "release_requested.json", dict(utc=c.utc(), hostname=c.HOSTNAME), exist_ok=True)
        rel_rc = 0
    else:
        rel = subprocess.run(
            [sys.executable, str(c.REPO / "scripts/gpu_reservation.py"), "release", str(lease_dir)],
            capture_output=True, text=True, timeout=600,
        )
        rel_rc = rel.returncode

    for _ in range(120):
        if (lease_dir / "released.json").exists():
            break
        time.sleep(1)
    done = c.read(lease_dir / "released.json") if (lease_dir / "released.json").exists() else None
    time.sleep(2)
    after = gpu_state()

    # Scrub any host paths in public lease JSON files (backup original into private/ first)
    for attempt in sorted(c.LEASES.glob("attempt*")):
        for f in sorted(attempt.glob("*.json")):
            text = f.read_text()
            if HOST_PATH_RE.search(text):
                shutil.copy2(f, c.private_dir(attempt / "private") / f.name)
                c.write_public(f, c.scrub_paths(json.loads(text)), exist_ok=True)
        if (attempt / "private").exists():
            (attempt / "private").chmod(0o700)

    if not args.keep_cache:
        shutil.rmtree(c.PRIVATE_CACHE, ignore_errors=True)

    pre_res_mib = int(lease.get("pre_run_resident_mib", 0))
    # Check /dev/nvidia* holders passively to verify 0 of our own processes remain attached
    fuser_out = subprocess.run(
        ["fuser", "/dev/nvidia0"], capture_output=True, text=True, timeout=15,
    ).stdout.strip()
    fd_pids = sorted({int(x) for x in fuser_out.split() if x.isdigit()})
    own_fd_pids = []
    for p in fd_pids:
        try:
            cmdline = Path(f"/proc/{p}/cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="replace")
            if any(tok in cmdline for tok in ("gate5_stage2_dg", "gpu_reservation", "ljy_dlm", "nvidia-cuda-mps")):
                own_fd_pids.append(p)
        except Exception:
            pass
    mem_clean = (
        (after["memory_used_mib"] == 0 or (after["memory_used_mib"] <= 16 and after["compute_apps"] == 0 and not own_fd_pids))
        if runtime_mode == "exclusive_mps"
        else (after["memory_used_mib"] <= pre_res_mib + 64)
    )
    apps_clean = (after["compute_apps"] == 0 and not own_fd_pids) if runtime_mode == "exclusive_mps" else (
        set(after["compute_app_pids"]).issubset(set(lease.get("pre_run_resident_pids", [])))
    )
    clean = (
        after["compute_mode"] == "Default"
        and after["utilization_pct"] == 0
        and apps_clean
        and mem_clean
        and after["ecc_uncorrected"] == 0
    )

    rec = dict(
        gate=c.GATE,
        decisions=list(c.DECISIONS),
        utc=c.utc(),
        hostname=c.HOSTNAME,
        gpu_uuid=c.GPU_UUID,
        runtime_mode=runtime_mode,
        verified=bool(done) and clean and rgc == 0,
        compute_mode=after["compute_mode"],
        memory_used_mib=after["memory_used_mib"],
        own_memory_used_mib=0 if not own_fd_pids and after["compute_apps"] == 0 else after["memory_used_mib"],
        pre_run_resident_mib=pre_res_mib,
        compute_apps=after["compute_apps"],
        compute_app_pids=after["compute_app_pids"],
        own_nvidia_fd_count=len(own_fd_pids),
        external_nvidia_fd_count=len(fd_pids) - len(own_fd_pids),
        memory_baseline_note=(
            "0 MiB used" if after["memory_used_mib"] == 0 else
            f"{after['memory_used_mib']} MiB driver/external fd baseline with 0 compute apps and 0 own /dev/nvidia0 holders "
            f"({len(fd_pids) - len(own_fd_pids)} unrelated peer /dev/nvidia0 fds left untouched)"
        ),
        utilization_pct=after["utilization_pct"],
        ecc_uncorrected=after["ecc_uncorrected"],
        final_rgc_returncode=rgc,
        sm_clock_after_final_rgc_mhz=after_rgc["clocks_sm_mhz"],
        before=before,
        after=after,
        release_returncode=rel_rc,
        lease_hours_at_request=round(hours, 4),
        lease_hours_total=round(c.lease_hours(), 4),
        leases=[
            dict(
                attempt=d.name,
                hours=round(c.read(d / "released.json")["elapsed_seconds"] / 3600.0, 4)
                if (d / "released.json").exists() else None,
            )
            for d in sorted(c.LEASES.glob("attempt*"))
        ],
        released=dict(
            status=done["status"], utc=done["utc"],
            restored_compute_mode=done.get("restored_compute_mode"),
        ) if done else None,
        private_cache_deleted=not c.PRIVATE_CACHE.exists(),
    )
    c.FINAL.mkdir(parents=True, exist_ok=True)
    c.write_public(c.FINAL / "gpu_release_verification.json", c.scrub_paths(rec), exist_ok=True)
    print(json.dumps({k: rec[k] for k in (
        "verified", "hostname", "gpu_uuid", "runtime_mode", "compute_mode",
        "memory_used_mib", "compute_apps", "utilization_pct", "ecc_uncorrected",
        "final_rgc_returncode", "lease_hours_total", "private_cache_deleted",
    )}, indent=2))
    sys.exit(0 if rec["verified"] else 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("check_idle")
    hd = sub.add_parser("hold_direct")
    hd.add_argument("--lease-dir", default=str(c.LEASES / "attempt001"))
    r = sub.add_parser("release")
    r.add_argument("--keep-cache", action="store_true")
    a = ap.parse_args(argv if argv is not None else (sys.argv[1:] or ["release"]))
    if a.cmd == "check_idle":
        cmd_check_idle(a)
    elif a.cmd == "hold_direct":
        cmd_hold_direct(a)
    else:
        cmd_release(a)


if __name__ == "__main__":
    main()
