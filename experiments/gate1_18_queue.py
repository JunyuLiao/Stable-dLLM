"""Gate 1.18 sequential file queue: the read-only Gate 1.17 queue (``run <plan.json>`` / ``health``) re-pointed at
the Gate 1.18 study, lease and cutoffs (worker cutoff 9.5 lease hours; Gate 2 sealed-material guard; one compute
worker at a time through ``scripts/gpu_reservation.py exec``; never signals any process).

Gate 1.18 additions: ``assert_frozen`` before every step (the two frozen kernels byte-identical), and the
``budget_guard`` step field: a step whose ``budget_guard`` is set is skipped once the lease passes that many hours
(used to run Stage 3 before Tier 2 when Tier 1 ends past 7.0 h).
"""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate1_18_common as g18  # noqa: E402

g18.install()
from experiments import gate1_17_common as g17  # noqa: E402
from experiments import gate1_17_queue as q17  # noqa: E402

q17.QDIR = g18.QUEUE
assert g17.LEASE == g18.LEASE and g17.WORKER_CUTOFF_HOURS == g18.WORKER_CUTOFF_HOURS


def expand(plan_path):
    """Drop ``budget_guard`` steps whose guard has passed and record the decision; returns the filtered plan path."""
    plan = json.loads(Path(plan_path).read_text())
    hours = g18.lease_hours()
    kept = []
    for step in plan:
        guard = step.get("budget_guard")
        if guard is not None and hours >= float(guard):
            q17.log(dict(event="skipped_budget_guard", step=step["label"], guard=guard))
            continue
        kept.append({k: v for k, v in step.items() if k != "budget_guard"})
    out = g18.QUEUE / "private" / (Path(plan_path).stem + ".expanded.json")
    g18.private_dir(out.parent)
    out.write_text(json.dumps(kept, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("plan")
    s.add_argument("--only", nargs="*")
    sub.add_parser("health")
    args = ap.parse_args()
    g18.assert_frozen()
    if args.cmd == "run":
        args.plan = str(expand(args.plan))
        q17.run(args)
    else:
        q17.health(args)


if __name__ == "__main__":
    main()
