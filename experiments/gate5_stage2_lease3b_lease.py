"""Gate 5 Stage 2, Lease 3B (D-120): take the H100 of ``mpk`` when it is free, and give it back with proof. CPU only.

    acquire   needs three checks in a row without a compute process, memory in use or a foreign MPS daemon, then starts the reservation holder in ``c.LEASE``.
              It never stops anybody's process. The holder is told this host's GPU explicitly, because its default is the GPU of host 126.
    release   refuses while a worker of this lease uses the GPU; resets the clocks, releases, checks the device, deletes ``private_cache/``
    state     one look at the device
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
from experiments import gate5_stage2_lease3b_common as c  # noqa: E402
from experiments import gate5_stage2_lease as lease1  # noqa: E402

c.bind()


def hold_command():
    """``--gpu`` must stand before the folder: the script takes everything after the folder as a command to run and would silently use host 126's GPU."""
    return [c.PIN_PYTHON, str(REPO / "scripts/gpu_reservation.py"), "--gpu", c.GPU_UUID, "hold", str(c.LEASE)]


def without_host_paths():
    """Public copies of the reservation records without host paths; the originals go to ``private/`` of each folder."""
    from experiments.gate2m_common import HOST_PATH_RE
    for d in c.reservations():
        for f in sorted(d.glob("*.json")):
            text = f.read_text()
            if HOST_PATH_RE.search(text):
                shutil.copy2(f, c.private_dir(d / "private") / f.name)
                c.write_public(f, c.scrub_paths(json.loads(text)), exist_ok=True)
            f.chmod(0o644)


def acquire(checks=3, pause=10):
    assert not (c.LEASE / "lease.json").exists(), "the lease directory is used already"
    uuid = lease1.smi("--query-gpu=uuid", "--format=csv,noheader")
    assert uuid == c.GPU_UUID, f"this host has {uuid}"
    for i in range(checks):
        why = lease1.busy(None)
        if why:
            raise SystemExit(f"the GPU is not free, nothing was changed: {why}")
        time.sleep(pause if i + 1 < checks else 0)
    log = c.private_dir(c.PRIVATE / "logs") / "reservation_holder.log"
    subprocess.Popen(hold_command(), cwd=REPO, stdout=log.open("a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, umask=0o077,
                     env={k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"})
    for _ in range(120):
        time.sleep(1)
        if (c.LEASE / "failure.json").exists():
            raise SystemExit("the reservation failed: " + (c.LEASE / "failure.json").read_text()[:400])
        if (c.LEASE / "lease.json").exists() and c.read(c.LEASE / "lease.json")["status"] == "held":
            print(c.utc(), "reservation held", json.dumps(lease1.gpu_state()), f"lease {c.lease_hours():.3f} h", flush=True)
            return
    raise SystemExit("the reservation did not come up within 2 minutes")


def release():
    try:
        lease1.release(False)
    except SystemExit as end:
        path = c.FINAL / "gpu_release_verification.json"
        if end.code not in (0, 3) or not path.exists():
            raise
        rec = dict(c.read(path), hostname=c.host_identity()["hostname"], gpu_uuid=c.GPU_UUID, decision=c.DECISION, runtime_mode=c.host_identity()["runtime_mode"], lease3b_gpu_hours=round(c.lease_hours(), 4),
                   lease3_plus_3b_gpu_hours=round(c.LEASE3_GPU_HOURS + c.lease_hours(), 4))
        c.write_public(path, rec, exist_ok=True)
        without_host_paths()
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("acquire", "release", "state"))
    a = p.parse_args()
    os.umask(0o022)
    assert lease1.GPU == c.GPU_UUID and lease1.c.LEASE == c.LEASE and lease1.c.FINAL == c.FINAL and lease1.c.PRIVATE_CACHE == c.PRIVATE_CACHE, "the reservation code does not point at Lease 3B"
    if a.cmd == "state":
        print(json.dumps(lease1.gpu_state()), "|", lease1.busy(None) or "free", "|", f"lease {c.lease_hours():.3f} h")
        return
    c.tripwire(f"lease_{a.cmd}")
    try:
        if a.cmd == "acquire":
            c.c3.frozen_protocol()
            acquire()
        else:
            release()
    finally:                                                    # ``release`` ends with ``sys.exit``
        c.save_tripwire()


if __name__ == "__main__":
    main()
