"""Verify the H100 is idle and restored after the Gate 1.5B lease."""
import json
from pathlib import Path
import subprocess

from experiments.gate1_study1a import sha, write

FINAL = Path(__file__).resolve().parent
LEASE = FINAL.parents[1] / "reservation/attempt001"


def smi(device, query):
    return subprocess.check_output(
        ["nvidia-smi", "-i", device, query, "--format=csv,noheader,nounits"], text=True).strip()


def main():
    current = json.loads((LEASE / "lease.json").read_text())
    released = json.loads((LEASE / "released.json").read_text())
    assert current["status"] == released["status"] == "released"
    gpu = current["gpu_uuid"]
    uuid, device, mode, memory, corrected, uncorrected = (
        field.strip() for field in smi(gpu, "--query-gpu=uuid,name,compute_mode,memory.used,"
                                       "ecc.errors.corrected.volatile.total,"
                                       "ecc.errors.uncorrected.volatile.total").split(","))
    clients = smi(gpu, "--query-compute-apps=pid,process_name").splitlines()
    assert uuid == gpu and mode == "Default" and memory == corrected == uncorrected == "0"
    assert not clients
    write(FINAL / "gpu_release_verification.json", dict(
        verified=True, gpu_uuid=gpu, device=device, compute_mode=mode, memory_used_mib=int(memory),
        compute_clients=clients, ecc_corrected_volatile=int(corrected), ecc_uncorrected_volatile=int(uncorrected),
        elapsed_seconds=released["elapsed_seconds"], gpu_hours=released["elapsed_seconds"]/3600,
        released_utc=released["utc"], released_receipt_sha256=sha(LEASE / "released.json")))


if __name__ == "__main__":
    main()
