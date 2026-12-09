"""Request and verify the release of the Gate 0.5 reservation."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


def query(*args):
    return subprocess.run(["nvidia-smi", *args, "--format=csv,noheader"],
                          check=True, text=True, capture_output=True, timeout=30).stdout.strip()


def main():
    reservation, out = map(Path, sys.argv[1:])
    released = reservation / "released.json"
    if not released.exists() and not (reservation / "release_requested.json").exists():
        subprocess.run([sys.executable, "scripts/gpu_reservation.py", "release", str(reservation)], check=True)
    deadline = time.monotonic() + 90
    while not released.is_file() and time.monotonic() < deadline:
        time.sleep(1)
    release = json.loads(released.read_text()) if released.is_file() else {}
    fields = ("name,compute_mode,memory.used,ecc.errors.corrected.volatile.total,"
              "ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.volatile.total,"
              "ecc.errors.uncorrected.aggregate.total")
    name, mode, memory, *ecc = next(csv.reader([query("--query-gpu=" + fields)], skipinitialspace=True))
    clients = query("--query-compute-apps=pid")
    assert not clients or all(p.isdigit() for p in clients.splitlines())
    duration = release.get("elapsed_seconds")
    valid = (release.get("status") == "released" and mode == "Default" and memory == "0 MiB"
             and not clients and all(value == "0" for value in ecc))
    result = {
        "status": "verified" if valid else "unexpected_device_state",
        "checked_utc": datetime.now(timezone.utc).isoformat(), "gpu": name,
        "compute_mode": mode, "memory_used_mib": int(memory.split()[0]),
        "compute_clients": len(clients.splitlines()) if clients else 0,
        "corrected_ecc_volatile": int(ecc[0]), "corrected_ecc_aggregate": int(ecc[1]),
        "uncorrected_ecc_volatile": int(ecc[2]), "uncorrected_ecc_aggregate": int(ecc[3]),
        "reservation_elapsed_seconds": duration, "reservation_receipt_status": release.get("status"),
    }
    for target in (out, reservation):
        with (target / "gpu_release_verification.json").open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    print(result, flush=True)
    if not valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
