"""Gate 1.16 LLaDA2.2-mini worker: the read-only Gate 1.8 harness (``gate1_8_llada_runner``: archived exposed-dev
RULER 4K / 32K inputs and the Gate 0 HumanEval harness, native sampler, official scorers, per-arm audit / policy /
score files, ``--record-masks``) with the Gate 1.13 grammar (frozen Primal ``geo:2:disc=fast``) plus the Gate 1.16
Dual arms ``dual:<mode>:<lambda>:<cap>`` and the matched all-kept control ``allkept_fa4``, re-pointed at the Gate 1.16
lease, caches and 11.5 h cutoff. Every in-house arm runs through ``gate1_16_policy.Policy116`` (Primal selection is
bit-identical to ``Policy113``; Dual arms use ``select_threshold``), the inherited unsplit FA4 consumer and the exact
BOS-0 merge.

Usage (host execution through ``scripts/gpu_reservation.py exec``; exposed dev only, whole cohorts)::

    gate1_16_llada_runner.py <ruler4k|ruler32k|humaneval> <target> <output> --arms dual:geo:0.3:c128 ... \
        [--record-masks 20]
"""
import argparse
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
PANELS = {("ruler32k", 90), ("ruler32k", 95), ("ruler32k", 97), ("ruler4k", 95), ("ruler4k", 97),
          ("humaneval", 50), ("humaneval", 70)}
CONTROL = ("geo:2:disc=fast", "allkept_fa4")
POLICY_CLASS = None                     # Stage 0C capture installs a recording subclass of Policy116


def allowed(name):
    from experiments import gate1_16_policy as p16
    if name in CONTROL:
        return True
    if p16.is_dual(name):
        p16.parse_arm116(name)
        return True
    return False


def configure():
    """Gate 1.13 grammar + launch table on the Gate 1.8 harness, re-pointed at Gate 1.16, with dual / all-kept arms."""
    from experiments import gate1_13_llada_runner as r13
    from experiments import gate1_16_common as g
    from experiments import gate1_16_policy as p16
    r8 = r13.configure()
    g.repoint_g111()
    r8.STUDY, r8.LEASE, r8.WORKER_CUTOFF_HOURS = g.STUDY, g.LEASE, g.WORKER_CUTOFF_HOURS
    r13.POLICY_CLASS = POLICY_CLASS or p16.Policy116
    if not getattr(r8, "gate116", False):
        import experiments.gate1_8_policy as p8
        from experiments import gate1_15_llada_runner as r15          # AllKeptArm / AllKeptRoute classes only
        parse, route, hashes = p8.parse_arm, r8.Route, r8.source_hashes

        def parse_any(name):
            if name == "allkept_fa4":
                return r15.AllKeptArm(name)
            return p16.parse_arm116(name) if p16.is_dual(name) else parse(name)

        def route_any(harness, runtime, arm, *a, **kw):
            cls = r15.AllKeptRoute if isinstance(arm, r15.AllKeptArm) else route
            return cls(harness, runtime, arm, *a, **kw)
        p8.parse_arm, r8.Route = parse_any, route_any
        r8.source_hashes = lambda: dict(hashes(), **g.source_hashes(g.SOURCES), frozen=g.assert_frozen())
        r8.gate116 = True
    return r8


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("ruler4k", "ruler32k", "humaneval"))
    p.add_argument("target", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--mode", choices=("screen", "full"), default="screen")
    p.add_argument("--record-masks", type=int, default=0)
    p.add_argument("--stop-hours", type=float, default=11.5)
    return p


def guard(args):
    from experiments import gate1_16_common as g
    g.sealed_guard(args.panel, args.output, *args.arms)
    if (args.panel, args.target) not in PANELS:
        raise SystemExit(f"Gate 1.16 LLaDA panels are {sorted(PANELS)}")
    bad = [n for n in args.arms if not allowed(n)]
    if bad:
        raise SystemExit(f"Gate 1.16 LLaDA worker refused arms {bad}")


def run(args, rows_hook=None):
    from experiments import gate1_16_common as g
    args.diagnose, args.eps_file, args.bisect_steps = False, None, 0
    args.limit = getattr(args, "limit", 0)
    os.umask(0o077)
    args.output = args.output.resolve()
    args.stop_hours = min(args.stop_hours, g.WORKER_CUTOFF_HOURS)
    g.assert_frozen()
    g.checkpoint(args.stop_hours)
    g.lease_env()
    g.preimport()
    import experiments.gate1_15_llada_runner  # noqa: F401
    import torch
    torch.set_grad_enabled(False)
    r8 = configure()
    import experiments.gate1_8_policy as p8
    for name in args.arms:
        p8.parse_arm(name)
    if rows_hook is not None:
        rows_hook(r8)
    args.output.mkdir(parents=True, exist_ok=True)
    {"humaneval": r8.humaneval}.get(args.panel, r8.ruler)(args)


def main():
    args = parser().parse_args()
    guard(args)
    run(args)


if __name__ == "__main__":
    main()
