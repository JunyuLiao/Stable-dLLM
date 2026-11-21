"""Release the owned GraphWalks lease and bind the verified publication."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import io
import json
from pathlib import Path
import time

from .prepare import digest, save
from scripts.gpu_reservation import apps, environment, run, start_ticks, write


def worker_allocation(root):
    pending, observed = [root], set()
    samples, allocated, sampled, busy = 0, 0.0, 0.0, 0.0
    while pending:
        attempt = pending.pop().resolve()
        if attempt in observed:
            continue
        observed.add(attempt)
        binding = json.loads((attempt / "restart_binding.json").read_text())
        pending.extend(attempt.parent / name for name in binding["previous_attempts"])
        for path in attempt.rglob("*_gpu.jsonl"):
            for line in path.read_text().splitlines():
                sample = json.loads(line)
                seconds = sample["interval_seconds"]
                allocated += seconds
                if sample["utilization_pct"] is not None:
                    sampled += seconds
                    busy += seconds * sample["utilization_pct"] / 100
                    samples += 1
    return {"monitored_downstream_worker_seconds": allocated, "utilization_covered_seconds": sampled,
            "sampled_busy_equivalent_seconds": busy, "samples": samples,
            "scope": "CPU coordinator samples H100 utilization every 30 s and on worker exit; estimated busy "
                     "time includes initialization. Excludes the preceding control repair, synthetic operator "
                     "checks, host-only scoring and incomplete unsampled intervals."}


def release(root, reservation):
    publication = root / "publication" / "attempt001"
    verification = json.loads((publication / "verification.json").read_text())
    for name, expected in verification["artifact_hashes"].items():
        if digest((publication / name).read_bytes()) != expected:
            raise ValueError("Publication checksum changed")
    allocation = worker_allocation(root)
    lease = json.loads((reservation / "lease.json").read_text())
    gpu = lease["gpu_uuid"]
    if lease["status"] == "held":
        environment(reservation)
        write(reservation / "release_requested.json", {"utc": datetime.now(timezone.utc).isoformat()})
    elif lease["status"] != "released":
        raise ValueError("Unexpected reservation status at release")
    deadline = time.monotonic() + 70
    while not (reservation / "released.json").exists() or json.loads((reservation / "lease.json").read_text())["status"] != "released":
        if time.monotonic() > deadline:
            raise RuntimeError("Reservation holder did not publish a release receipt")
        time.sleep(1)
    released = json.loads((reservation / "released.json").read_text())
    with Path(lease["advisory_lock"]).open("r+") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                # The holder publishes the receipt before dropping its lock.
                if time.monotonic() >= deadline:
                    raise RuntimeError("GPU lock occupied after release")
                time.sleep(0.1)
        query = run(["nvidia-smi", "-i", gpu,
                     "--query-gpu=compute_mode,memory.used,ecc.errors.uncorrected.volatile.total",
                     "--format=csv,noheader,nounits"])
        mode, memory, ecc = [value.strip() for value in next(csv.reader(io.StringIO(query.stdout)))]
        active = apps(gpu)
    start_keys = {"pid": "pid_start_ticks", "mps_server_pid": "mps_server_start_ticks",
                  "keeper_pid": "keeper_start_ticks"}
    for key, start_key in start_keys.items():
        try:
            ticks = start_ticks(lease[key])
        except FileNotFoundError:
            continue
        if ticks == lease[start_key]:
            # A just-exited holder may still be visible as a reaped process.
            if Path(f"/proc/{lease[key]}/stat").read_text().split(") ", 1)[1][0] != "Z":
                raise RuntimeError(f"Reservation {key} is still live")
    if (mode.replace("_", "").lower() != released["restored_compute_mode"].replace("_", "").lower()
            or active or int(memory) or int(ecc)):
        raise RuntimeError("GPU state after release disagrees with the receipt")
    save(root / "gpu_release_verification.json", {
        "status": "restored_idle", "gpu_uuid": gpu, "compute_mode": mode, "memory_used_MiB": int(memory),
        "active_compute_clients": active, "uncorrected_ecc_errors": int(ecc),
        "reservation_wall_seconds": released["elapsed_seconds"],
        "worker_accounting": allocation,
        "release_receipt_sha256": digest((reservation / "released.json").read_bytes()),
    })
    save(root / "final_complete.json", {
        "status": "complete_independently_rescored_audited_timed_released",
        "source_commit": verification["source_commit"], "requests": verification["requests"],
        "confirmation_protocol_sha256": digest((root / "confirmation_freeze.json").read_bytes()),
        "publication_sha256": digest((publication / "verification.json").read_bytes()),
        "release_verification_sha256": digest((root / "gpu_release_verification.json").read_bytes()),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reservation", type=Path)
    args = parser.parse_args()
    release(args.root, args.reservation)
