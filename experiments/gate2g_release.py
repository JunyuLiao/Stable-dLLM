"""Gate 2G (D-087) H100 release (mirrors ``gate2e_release``, re-pointed at Gate 2G) + verification (run immediately after the last GPU worker, before CPU reporting).

Refuses while a worker MPS client remains; graceful ``scripts/gpu_reservation.py release`` (never SIGKILL); stops this
study's health monitor / watchdog (SIGTERM); fresh ``nvidia-smi`` verification (Default / 0 MiB / 0% / 0 compute apps /
0 uncorrected ECC); path-scrubbed public copies of the reservation markers (originals kept in a 0700 ``private/``);
purges ``private_cache/``. Writes ``final_report/attempt001/gpu_release_verification.json``.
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
from experiments import gate2g_common as c  # noqa: E402
from experiments.gate2m_common import HOST_PATH_RE  # noqa: E402

GPU_UUID = "GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee"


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
    """Every timing block (D1, Stage 2 E2E) locked the SM clock at 1755 MHz and reset it (``-rgc``) on exit; collect
    the receipts from the public timing JSONs (``clock.reset_returncode``)."""
    out = []
    files = sorted((c.STUDY / "d1_timing").rglob("*.json")) + sorted((c.STUDY / "stage2_e2e").rglob("*.json"))
    for f in files:
        if f.name.endswith(".partial.json"):                     # mid-run checkpoints, superseded by the final JSON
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
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if int(p) != os.getpid()]


def main():
    os.umask(0o077)
    from scripts.gpu_reservation import control, environment
    lease_path = c.LEASE / "lease.json"
    lease = c.read(lease_path)
    env = dict(os.environ, **environment(c.LEASE))
    ids = [int(v) for v in control(f"get_client_list {lease['mps_server_pid']}", env).split() if v.isdigit()]
    others = [p for p in ids if p != lease["keeper_pid"]]
    if others:
        raise SystemExit(f"refusing release: {len(others)} worker MPS client(s) still running")
    t_req = c.lease_hours()
    before = gpu_state()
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
    for pat in (f"{c.STUDY.name}/private/health.sh", f"{c.STUDY.name}/private/watchdog.sh"):
        for p in _own_pids(pat):
            os.kill(p, signal.SIGTERM)
            stopped.append(pat.rsplit("/", 1)[-1])
    sanitized = []
    if released:
        priv = c.private_dir(c.LEASE / "private")
        for f in sorted(c.LEASE.glob("*.json")):
            text = f.read_text()
            if HOST_PATH_RE.search(text):
                shutil.copy2(f, priv / f.name)
                c.write_public(f, c.scrub_paths(json.loads(text)))
                sanitized.append(f.name)
    purged = False
    if c.PRIVATE_CACHE.exists():
        shutil.rmtree(c.PRIVATE_CACHE)
        purged = True
    rec = dict(gate="2G", utc=c.utc(), lease_started_utc=lease["started_utc"],
               lease_hours_at_release_request=round(t_req, 4),
               lease_hours_at_release=round(released["elapsed_seconds"] / 3600, 4) if released else None,
               released_receipt=dict(status=released["status"], utc=released["utc"],
                                     restored_compute_mode=released["restored_compute_mode"]) if released else None,
               release_returncode=rel.returncode, before=before, after=final, compute_mode=final["compute_mode"],
               memory_used_mib=final["memory_used_mib"], utilization_pct=final["utilization_pct"],
               compute_apps=final["compute_apps"], ecc_uncorrected=final["ecc_uncorrected"],
               monitors_stopped=dict(signalled=stopped, signal="SIGTERM"), never_sigkill=True,
               clocks_locked_in_this_gate=True, clock_resets=clock_resets(), private_cache_purged=purged or not c.PRIVATE_CACHE.exists(),
               reservation_markers_sanitized=sanitized,
               rule="release immediately after the last GPU worker, before CPU reporting; verify Default / 0 MiB / "
                    "0% / 0 compute apps / 0 ECC")
    rec["verified"] = bool(released) and final["compute_mode"] == "Default" and final["memory_used_mib"] == 0 and \
        final["utilization_pct"] == 0 and final["compute_apps"] == 0 and final["ecc_uncorrected"] == 0 and \
        rec["clock_resets"]["all_reset"]
    rec["released_before_hard_cap"] = bool(released) and rec["lease_hours_at_release"] < c.HARD_CAP_HOURS
    c.write_public(c.FINAL / "gpu_release_verification.json", rec)
    print(json.dumps(dict(verified=rec["verified"], lease_hours=rec["lease_hours_at_release"], after=final)))


if __name__ == "__main__":
    main()
