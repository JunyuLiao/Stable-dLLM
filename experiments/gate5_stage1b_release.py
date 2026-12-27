"""Gate 5 Stage 1B (D-108/D-110): polite GPU idle check, direct-CUDA Default-mode lease holder, and clean release
with ``gpu_release_verification.json`` on secondary H100 server ``mpk`` (254).

Subcommands:
    check_idle  One passive nvidia-smi + ps check (zero CUDA init); prints JSON and exits 0 iff idle.
    hold        Wait for 2 consecutive passive idle checks 60s apart, acquire advisory lock
                ``/tmp/dllm_gpu_<GPU_UUID>.lock`` in ``direct_cuda_default_mode`` (leaving compute mode ``Default``
                and never disturbing resident container PID 3486684), write ``lease.json``, and hold until
                ``release_requested.json`` or SIGTERM/SIGINT.
    release     Verify no own CUDA apps remain, run ``sudo -n nvidia-smi -i <GPU_UUID> -rgc``, release the advisory
                lock, scrub paths, purge ``private_cache/`` (unless ``--keep-cache``), and write
                ``final_report/attempt001/gpu_release_verification.json``.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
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

from experiments import gate5_stage1b_common as c  # noqa: E402
from experiments.gate2m_common import HOST_PATH_RE  # noqa: E402

RESIDENT_CONTAINER_PIDS = {3486684}
IDLE_MAX_MEM_MIB = 4000
PEER_WORKER_RE = re.compile(r"cxll[a-z0-9_]*|sglang::|vllm\.entrypoints|torchrun|accelerate launch|deepspeed|"
                            r"gate5_stage[012]|gate2[a-z0-9_]*_runner", re.I)


def smi(*q):
    return subprocess.run(["nvidia-smi", "-i", c.GPU_UUID, *q], capture_output=True, text=True, timeout=60).stdout.strip()


def compute_apps():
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


def gpu_state():
    row = smi("--query-gpu=compute_mode,memory.used,utilization.gpu,clocks.sm,ecc.errors.uncorrected.volatile.total",
              "--format=csv,noheader,nounits")
    mode, mem, util, sm, ecc = [x.strip() for x in row.split(",")]
    apps = compute_apps()
    non_resident = [a for a in apps if a["pid"] not in RESIDENT_CONTAINER_PIDS]
    return dict(
        hostname=c.HOSTNAME, gpu_uuid=c.GPU_UUID,
        compute_mode=mode, memory_used_mib=int(mem), utilization_pct=int(util), clocks_sm_mhz=int(sm),
        ecc_uncorrected=int(ecc) if ecc.isdigit() else ecc,
        compute_apps=len(apps), compute_app_pids=[a["pid"] for a in apps],
        non_resident_compute_apps=len(non_resident), non_resident_pids=[a["pid"] for a in non_resident],
    )


def active_peer_gpu_workers():
    """Detect any live peer GPU worker / guard (e.g. dyh cxllop_20261227b) via passive ps."""
    me = os.getpid()
    ppid = os.getppid()
    out = subprocess.run(["ps", "-eo", "pid,ppid,user,args"], capture_output=True, text=True, timeout=30).stdout
    hits = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        pid, par, user, cmd = int(parts[0]), int(parts[1]), parts[2], parts[3]
        if pid in (me, ppid) or par == me:
            continue
        if "gate5_stage1b_release" in cmd:
            continue
        # Ignore historical Nov/Dec idle wrappers / rootless docker / known hung spc-lora from Dec 07
        if any(x in cmd for x in ("bxq_chain.sh", "psecomboq_20261112", "spc-lora", "rootlesskit", "dockerd", "containerd")):
            continue
        if PEER_WORKER_RE.search(cmd):
            hits.append(dict(pid=pid, user=user, cmd=cmd[:120]))
    return hits


def is_idle(state=None, peers=None):
    st = state if state is not None else gpu_state()
    pr = peers if peers is not None else active_peer_gpu_workers()
    ok = (
        st["utilization_pct"] == 0
        and st["memory_used_mib"] <= IDLE_MAX_MEM_MIB
        and st["non_resident_compute_apps"] == 0
        and not pr
    )
    return ok, st, pr


def clock_receipts():
    out = []
    if not c.RUNS.exists():
        return out
    for f in sorted(c.RUNS.glob("*.json")):
        clk = c.read(f).get("clock")
        if isinstance(clk, dict) and clk.get("mhz"):
            out.append(dict(file=c.rel(f), mhz=clk["mhz"], reset_returncode=clk.get("reset_returncode")))
    return out


def cmd_check_idle(args):
    ok, st, pr = is_idle()
    print(json.dumps(dict(idle=ok, gpu=st, peer_workers=pr, utc=c.utc()), indent=2))
    sys.exit(0 if ok else 1)


def cmd_hold(args):
    """Polite passive wait (2 consecutive idle checks 60s apart) -> advisory flock -> direct_cuda_default_mode lease."""
    os.umask(0o022)
    lease_dir = Path(args.lease_dir).resolve()
    lease_dir.mkdir(parents=True, exist_ok=True)
    priv = c.private_dir(lease_dir / "private")

    checks = []
    consecutive = 0
    while consecutive < args.consecutive:
        ok, st, pr = is_idle()
        rec = dict(utc=c.utc(), idle=ok, util=st["utilization_pct"], mem_mib=st["memory_used_mib"],
                   non_resident_apps=st["non_resident_compute_apps"], peer_workers=len(pr))
        checks.append(rec)
        print(f"[hold] passive check {len(checks)} (streak={consecutive + int(ok)}/{args.consecutive}): {rec}", flush=True)
        if ok:
            consecutive += 1
            if consecutive < args.consecutive:
                time.sleep(args.interval)
        else:
            consecutive = 0
            time.sleep(args.interval)

    lock_path = c.ADVISORY_LOCK
    lock_fd = lock_path.open("a+")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Advisory lock {lock_path} is currently held by another process; refusing to preempt")

    # Re-confirm idle right after acquiring flock
    ok, st0, pr0 = is_idle()
    if not ok:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()
        raise SystemExit(f"GPU became busy right as lock was acquired: {st0} peers={pr0}")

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
        passive_idle_checks=checks[-args.consecutive:],
        started_utc=c.utc(),
        owner=f"Gate 5 Stage 1B ({c.DECISION}/{c.RELOCATION_DECISION}) on {c.HOSTNAME}",
        advisory_lock_basename=lock_path.name,
    )
    lock_fd.seek(0)
    lock_fd.truncate()
    lock_fd.write(json.dumps(dict(owner=lease["owner"], pid=pid, gpu_uuid=c.GPU_UUID, started_utc=lease["started_utc"])) + "\n")
    lock_fd.flush()
    c.write_public(lease_dir / "lease.json", c.scrub_paths(lease), exist_ok=True)
    c.write_private(priv / "client_environment.json", {})
    print(f"READY direct_cuda_default_mode pid={pid} resident_mib={st0['memory_used_mib']} lease={lease_dir}", flush=True)

    stop = threading.Event()
    def _sig(*_):
        stop.set()
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    last_health = 0.0
    try:
        while not stop.is_set():
            if (lease_dir / "release_requested.json").exists():
                stop.set()
                break
            if time.time() - last_health >= 900:
                h = dict(utc=c.utc(), gpu=gpu_state(), elapsed_hours=round((time.time() - started) / 3600.0, 4))
                with (priv / "health.jsonl").open("a") as f:
                    f.write(json.dumps(h) + "\n")
                last_health = time.time()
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
    runtime_mode = lease.get("runtime_mode", "exclusive_mps")

    before = gpu_state()
    if before["non_resident_compute_apps"] > 0:
        raise SystemExit(f"refusing release: {before['non_resident_compute_apps']} non-resident CUDA app(s) still active: {before['non_resident_pids']}")

    rgc = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", c.GPU_UUID, "-rgc"],
                         capture_output=True, text=True, timeout=60).returncode
    time.sleep(2)
    after_rgc = gpu_state()
    hours = c.lease_hours()

    if runtime_mode == "direct_cuda_default_mode":
        c.write_public(lease_dir / "release_requested.json", dict(utc=c.utc(), hostname=c.HOSTNAME), exist_ok=True)
        rel_rc = 0
    else:
        rel = subprocess.run([sys.executable, str(c.REPO / "scripts/gpu_reservation.py"), "release", str(lease_dir)],
                             capture_output=True, text=True, timeout=600)
        rel_rc = rel.returncode

    for _ in range(120):
        if (lease_dir / "released.json").exists():
            break
        time.sleep(1)
    done = c.read(lease_dir / "released.json") if (lease_dir / "released.json").exists() else None
    time.sleep(2)
    after = gpu_state()

    for attempt in sorted(c.LEASES.glob("attempt*")):
        for f in sorted(attempt.glob("*.json")):
            text = f.read_text()
            if HOST_PATH_RE.search(text):
                shutil.copy2(f, c.private_dir(attempt / "private") / f.name)
                c.write_public(f, c.scrub_paths(json.loads(text)), exist_ok=True)

    if not args.keep_cache:
        shutil.rmtree(c.PRIVATE_CACHE, ignore_errors=True)

    receipts = clock_receipts()
    failed = [r["file"] for r in receipts if r["reset_returncode"] not in (0, None)]
    pre_res_mib = int(lease.get("pre_run_resident_mib", 0))
    mem_clean = (
        after["memory_used_mib"] <= pre_res_mib + 64
        if runtime_mode == "direct_cuda_default_mode"
        else after["memory_used_mib"] == 0
    )
    apps_clean = (
        after["non_resident_compute_apps"] == 0
        if runtime_mode == "direct_cuda_default_mode"
        else after["compute_apps"] == 0
    )
    clean = (
        after["compute_mode"] == "Default"
        and after["utilization_pct"] == 0
        and apps_clean
        and mem_clean
        and after["ecc_uncorrected"] == 0
    )
    rec = dict(
        gate=c.GATE, decision=c.DECISION, relocation_decision=c.RELOCATION_DECISION,
        utc=c.utc(), hostname=c.HOSTNAME, gpu_uuid=c.GPU_UUID, runtime_mode=runtime_mode,
        verified=bool(done) and clean and rgc == 0 and not failed,
        compute_mode=after["compute_mode"],
        memory_used_mib=after["memory_used_mib"],
        pre_run_resident_mib=pre_res_mib,
        resident_non_own_pids=after["compute_app_pids"],
        own_compute_apps=after["non_resident_compute_apps"],
        compute_apps_total=after["compute_apps"],
        utilization_pct=after["utilization_pct"],
        ecc_uncorrected=after["ecc_uncorrected"],
        final_rgc_returncode=rgc,
        sm_clock_after_final_rgc_mhz=after_rgc["clocks_sm_mhz"],
        lock_mhz=c.LOCK_MHZ,
        clock_receipts=dict(files=len(receipts), failed_resets=failed),
        before=before, after=after, release_returncode=rel_rc,
        lease_hours_at_request=round(hours, 4), lease_hours_total=round(c.lease_hours(), 4),
        leases=[dict(attempt=d.name, hours=round(c.read(d / "released.json")["elapsed_seconds"] / 3600, 4)
                     if (d / "released.json").exists() else None)
                for d in sorted(c.LEASES.glob("attempt*"))],
        released=dict(status=done["status"], utc=done["utc"],
                      restored_compute_mode=done["restored_compute_mode"]) if done else None,
        private_cache_deleted=not c.PRIVATE_CACHE.exists(),
    )
    c.write_public(c.FINAL / "gpu_release_verification.json", c.scrub_paths(rec), exist_ok=True)
    print(json.dumps({k: rec[k] for k in (
        "verified", "hostname", "gpu_uuid", "runtime_mode", "compute_mode",
        "memory_used_mib", "pre_run_resident_mib", "own_compute_apps", "utilization_pct",
        "ecc_uncorrected", "final_rgc_returncode", "sm_clock_after_final_rgc_mhz", "lease_hours_total",
    )}))
    sys.exit(0 if rec["verified"] else 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("check_idle")
    h = sub.add_parser("hold")
    h.add_argument("--lease-dir", default=str(c.LEASES / "attempt001"))
    h.add_argument("--consecutive", type=int, default=2)
    h.add_argument("--interval", type=int, default=60)
    r = sub.add_parser("release")
    r.add_argument("--keep-cache", action="store_true")
    a = ap.parse_args(argv if argv is not None else (sys.argv[1:] or ["release"]))
    if a.cmd == "check_idle":
        cmd_check_idle(a)
    elif a.cmd == "hold":
        cmd_hold(a)
    else:
        cmd_release(a)


if __name__ == "__main__":
    main()
