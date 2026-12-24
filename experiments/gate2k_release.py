"""Gate 2K (D-099) H100 release + verification (mirrors ``gate2i_release``).

Runs immediately after the last GPU worker (hard release < 8.5 h). Refuses while any worker MPS client remains;
graceful ``scripts/gpu_reservation.py release`` (never SIGKILL); stops Gate 2K health monitor / watchdog via SIGTERM;
verifies fresh ``nvidia-smi`` (Default / 0 MiB / 0% / 0 compute apps / 0 ECC); verifies every 1755 MHz timing block
reset its SM clocks (``-rgc`` rc 0); scrubs host paths from public lease JSONs; purges ``private_cache/``; writes
``results/gate2k_paper_hardening_20261223/final_report/attempt001/gpu_release_verification.json``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate2k_common as c  # noqa: E402
from experiments.gate2m_common import HOST_PATH_RE  # noqa: E402

GPU_UUID = c.GPU_UUID


def _smi(*q):
    return subprocess.run(["nvidia-smi", "-i", GPU_UUID, *q], capture_output=True, text=True, timeout=60).stdout.strip()


def gpu_state():
    row = _smi("--query-gpu=compute_mode,memory.used,utilization.gpu,clocks.sm,"
               "ecc.errors.uncorrected.volatile.total", "--format=csv,noheader,nounits")
    mode, mem, util, sm, ecc = [x.strip() for x in row.split(",")]
    apps = [x for x in _smi("--query-compute-apps=pid", "--format=csv,noheader").splitlines() if x.strip()]
    return dict(compute_mode=mode, memory_used_mib=int(mem), utilization_pct=int(util), clocks_sm_mhz=int(sm),
                ecc_uncorrected=int(ecc) if ecc.isdigit() else ecc, compute_apps=len(apps))


def clock_resets():
    out = []
    for root in (c.S1, c.S2, c.S3):
        if not root.exists():
            continue
        for f in sorted(root.rglob("*.json")):
            if f.name.endswith(".partial.json"):
                continue
            try:
                d = json.loads(f.read_text())
            except (ValueError, OSError):
                continue
            clk = d.get("clock") if isinstance(d, dict) else None
            if isinstance(clk, dict) and clk.get("mhz"):
                out.append(dict(file=c.rel(f), locked=clk.get("locked"), mhz=clk.get("mhz"),
                                reset_returncode=clk.get("reset_returncode"), reset_utc=clk.get("reset_utc")))
    return dict(blocks=len(out), all_reset=all(r["reset_returncode"] == 0 for r in out), detail=out)


def _own_pids(pattern):
    """This user's processes whose whole command line matches (a shell that merely mentions the script never does)."""
    out = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", pattern], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if int(p) != os.getpid()]


def recheck():
    """The live-decode receipts were written inside the clock lock, before its reset, so they hold no reset record. The lock is
    device-wide: one successful ``-rgc`` after the last timed block clears it, and an SM clock above the lock right after proves it.
    Uses only what the release recorded; the first-pass result stays in the file."""
    path = c.FINAL / "gpu_release_verification.json"
    rec = c.read(path)
    detail = rec["clock_resets"]["detail"]
    failed = [r["file"] for r in detail if r["reset_returncode"] not in (0, None)]
    missing = [r["file"] for r in detail if r["reset_returncode"] is None]
    lock_cleared = rec["final_rgc_returncode"] == 0 and rec["before"]["clocks_sm_mhz"] > c.LOCK_MHZ
    device = rec["after"]["compute_mode"] == "Default" and not any(rec["after"][k] for k in ("memory_used_mib", "utilization_pct", "compute_apps", "ecc_uncorrected"))
    rec.setdefault("verified_first_pass", rec["verified"])
    rec["clock_reset_check"] = dict(failed=failed, receipts_without_reset_record=missing, lock_cleared_by_final_rgc=lock_cleared,
                                    sm_clock_after_final_rgc_mhz=rec["before"]["clocks_sm_mhz"], lock_mhz=c.LOCK_MHZ,
                                    reason="these receipts were written before the lock was released; the final device-wide reset ran after them")
    rec["verified"] = bool(rec["released_receipt"]) and device and lock_cleared and not failed
    c.write_public(path, rec, exist_ok=True)
    print(json.dumps(dict(verified=rec["verified"], first_pass=rec["verified_first_pass"], missing=len(missing), failed=len(failed))))


def main():
    os.umask(0o077)
    if sys.argv[1:] == ["recheck"]:
        return recheck()
    from scripts.gpu_reservation import control, environment
    lease_path = c.LEASE / "lease.json"
    lease = c.read(lease_path)
    env = dict(os.environ, **environment(c.LEASE))
    ids = [int(v) for v in control(f"get_client_list {lease['mps_server_pid']}", env).split() if v.isdigit()]
    others = [p for p in ids if p != lease["keeper_pid"]]
    if others:
        raise SystemExit(f"refusing release: {len(others)} worker MPS client(s) still running: {others}")
    t_req = c.lease_hours()
    rgc = subprocess.run(["sudo", "-n", "nvidia-smi", "-i", GPU_UUID, "-rgc"], capture_output=True, text=True, timeout=60)
    before = gpu_state()                                             # explicit reset, whatever the workers did
    rel = subprocess.run([sys.executable, str(REPO / "scripts/gpu_reservation.py"), "release", str(c.LEASE)],
                         capture_output=True, text=True, timeout=600)
    for _ in range(120):
        if (c.LEASE / "released.json").exists():
            break
        time.sleep(1)
    released = c.read(c.LEASE / "released.json") if (c.LEASE / "released.json").exists() else None
    time.sleep(3)
    final = gpu_state()
    stopped = []
    for name in ("health.sh", "watchdog.sh"):
        for p in _own_pids(rf"^bash results/{c.STUDY.name}/private/{name[:-3]}\.sh$"):
            os.kill(p, signal.SIGTERM)
            stopped.append(name)
    sanitized = []
    if released:
        priv = c.private_dir(c.LEASE / "private")
        for f in sorted(c.LEASE.glob("*.json")):
            text = f.read_text()
            if HOST_PATH_RE.search(text):
                shutil.copy2(f, priv / f.name)
                c.write_public(f, c.scrub_paths(json.loads(text)), exist_ok=True)
                sanitized.append(f.name)
    purged = False
    if c.PRIVATE_CACHE.exists():
        shutil.rmtree(c.PRIVATE_CACHE)
        purged = True
    rec = dict(
        gate="2K", utc=c.utc(), lease_started_utc=lease["started_utc"],
        lease_hours_at_release_request=round(t_req, 4),
        lease_hours_at_release=round(released["elapsed_seconds"] / 3600, 4) if released else None,
        released_receipt=dict(status=released["status"], utc=released["utc"],
                              restored_compute_mode=released["restored_compute_mode"]) if released else None,
        release_returncode=rel.returncode, before=before, after=final, compute_mode=final["compute_mode"],
        memory_used_mib=final["memory_used_mib"], utilization_pct=final["utilization_pct"],
        compute_apps=final["compute_apps"], ecc_uncorrected=final["ecc_uncorrected"],
        monitors_stopped=dict(signalled=stopped, signal="SIGTERM"), never_sigkill=True,
        clocks_locked_in_this_gate=True, clock_resets=clock_resets(), final_rgc_returncode=rgc.returncode,
        private_cache_purged=purged or not c.PRIVATE_CACHE.exists(),
        reservation_markers_sanitized=sanitized,
    )
    rec["verified"] = bool(released) and final["compute_mode"] == "Default" and final["memory_used_mib"] == 0 and \
        final["utilization_pct"] == 0 and final["compute_apps"] == 0 and final["ecc_uncorrected"] == 0 and \
        rec["clock_resets"]["all_reset"] and rgc.returncode == 0
    rec["released_before_hard_cap"] = bool(released) and rec["lease_hours_at_release"] < c.HARD_CAP_HOURS
    c.write_public(c.FINAL / "gpu_release_verification.json", rec, exist_ok=True)
    print(json.dumps(dict(verified=rec["verified"], lease_hours=rec["lease_hours_at_release"], after=final)))


if __name__ == "__main__":
    main()
