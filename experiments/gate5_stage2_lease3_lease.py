"""Gate 5 Stage 2, Lease 3 (D-117): take the H100 of host 126 when it is free, and give it back with proof. CPU only.

    acquire   waits until no compute process, no memory in use and no lock file of the other user is left, three checks in a row, and
              only then starts the reservation holder in ``reservation/lease3/``
    release   refuses while a worker of this lease uses the GPU; resets the clocks, releases, checks the device, deletes ``private_cache/``
    state     one look at the device

The logic is Lease 1's (``gate5_stage2_lease``), which reads its paths from the module that ``bind_study`` points at this lease.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage2_lease3_common as c  # noqa: E402
from experiments import gate5_stage2_lease as lease1  # noqa: E402

c.bind_study()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("acquire", "release", "state"))
    p.add_argument("--every", type=float, default=45, help="seconds between checks while the GPU is busy")
    p.add_argument("--keep-cache", action="store_true")
    a = p.parse_args()
    os.umask(0o022)
    assert lease1.c.LEASE == c.LEASE and lease1.c.FINAL == c.FINAL and lease1.c.PRIVATE_CACHE == c.PRIVATE_CACHE, "the reservation code does not point at Lease 3"
    if a.cmd != "state":
        c.tripwire(f"lease_{a.cmd}")
    try:
        if a.cmd == "state":
            print(json.dumps(lease1.gpu_state()), "|", lease1.busy(c.PEER_LOCKS) or "free")
        elif a.cmd == "acquire":
            c.frozen_protocol()
            lease1.acquire(a.every, c.PEER_LOCKS)
        else:
            lease1.release(a.keep_cache)
    finally:                                                    # ``release`` ends with ``sys.exit``
        c.save_tripwire()


if __name__ == "__main__":
    main()
