"""Verify the released reservation and fresh host GPU state."""
import csv
import io
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
LEASE = ROOT / "reservation/attempt003"
UUID = "GPU-1ef41b0c-39fa-fea6-ec30-392d06c5e0ee"


def smi(*arguments):
    return subprocess.check_output(["nvidia-smi", "-i", UUID, *arguments], text=True)


def run():
    record = json.loads((LEASE / "released.json").read_text())
    lease = json.loads((LEASE / "lease.json").read_text())
    fields = ("uuid", "name", "compute_mode", "memory.used",
              "ecc.errors.corrected.volatile.total", "ecc.errors.uncorrected.volatile.total")
    query = smi("--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits")
    device, name, mode, memory, corrected, uncorrected = next(csv.reader(io.StringIO(query), skipinitialspace=True))
    clients = smi("--query-compute-apps=pid", "--format=csv,noheader,nounits").split()
    verified = (record["status"] == lease["status"] == "released"
        and lease["gpu_uuid"] == device == UUID and mode.lower() == "default"
        and memory == "0" and corrected == uncorrected == "0" and not clients)
    with (OUT / "gpu_release_verification.json").open("x") as stream:
        json.dump(dict(verified=verified, uuid=device, device=name, compute_mode=mode,
            memory_used_mib=int(memory), compute_clients=clients, ecc_corrected_volatile=int(corrected),
            ecc_uncorrected_volatile=int(uncorrected), elapsed_seconds=record["elapsed_seconds"],
            gpu_hours=record["elapsed_seconds"] / 3600, released_utc=record["utc"]), stream, indent=2)
        stream.write("\n")
    if not verified:
        raise RuntimeError("GPU release verification did not meet the defined end state")


if __name__ == "__main__":
    run()
