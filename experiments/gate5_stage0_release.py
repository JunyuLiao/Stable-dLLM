"""Gate 5 Stage 0 (D-104) H100 release: the Gate 2K release and checks, re-pointed at this study's lease (no clock lock was used here)."""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate5_stage0_common as c  # noqa: E402  (re-points gate2k_common before the next import)
from experiments import gate2k_release as r  # noqa: E402

if __name__ == "__main__":
    assert r.c.LEASE == c.LEASE and r.c.PRIVATE_CACHE == c.PRIVATE_CACHE and r.c.FINAL == c.FINAL
    sys.argv = sys.argv[:1]
    r.main()
    path = c.FINAL / "gpu_release_verification.json"
    c.write_public(path, dict(c.read(path), gate=c.GATE, decision=c.DECISION, clocks_locked_in_this_gate=False), exist_ok=True)
