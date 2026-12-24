"""Gate 1.17 LLaDA2.2-mini worker: the read-only Gate 1.16 / 1.13 / 1.8 harness chain (archived exposed-dev RULER 4K /
32K inputs and the Gate 0 HumanEval harness, native sampler, official scorers, per-arm audit / policy / score files,
``--record-masks``) re-pointed at the Gate 1.17 study, lease, caches and 5.5 GPU-h cutoff, with the Gate 1.17 cond
arms ``cond:<rel|damp>:<lambda>:<cap>`` added to the grammar. Every in-house arm runs through
``gate1_17_policy.Policy117`` (frozen Primal ``geo:2:disc=fast`` selection is bit-identical to ``Policy113``; cond arms
use ``gate1_17_kernels.select_threshold``), the inherited unsplit FA4 consumer and the exact BOS-0 merge.

Usage (host execution through ``scripts/gpu_reservation.py exec``; exposed dev only, whole cohorts)::

    gate1_17_llada_runner.py <ruler4k|ruler32k|humaneval> <target> <output> --arms cond:rel:0.5:c128 ... \
        [--mode screen|full] [--record-masks 20]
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
          ("humaneval", 50)}
CONTROL = ("geo:2:disc=fast", "allkept_fa4")
POLICY_CLASS = None


def allowed(name):
    from experiments import gate1_17_policy as p17
    if name in CONTROL:
        return True
    if p17.is_cond(name):
        p17.parse_arm117(name)
        return True
    return False


def configure():
    """Gate 1.16 configuration of the Gate 1.8 harness (re-pointed at Gate 1.17) plus the cond grammar."""
    from experiments import gate1_17_common as g17
    g17.install()
    from experiments import gate1_16_llada_runner as r16
    from experiments import gate1_17_policy as p17
    r16.POLICY_CLASS = POLICY_CLASS or p17.Policy117
    r8 = r16.configure()
    if not getattr(r8, "gate117", False):
        import experiments.gate1_8_policy as p8
        parse, hashes = p8.parse_arm, r8.source_hashes

        def parse_any(name):
            return p17.parse_arm117(name) if p17.is_cond(name) else parse(name)
        p8.parse_arm = parse_any
        r8.source_hashes = lambda: dict(hashes(), **g17.source_hashes(), gate117_frozen=g17.assert_frozen())
        r8.gate117 = True
    return r8


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("ruler4k", "ruler32k", "humaneval"))
    p.add_argument("target", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--mode", choices=("screen", "full"), default="screen")
    p.add_argument("--record-masks", type=int, default=0)
    p.add_argument("--stop-hours", type=float, default=5.5)
    return p


def guard(args):
    from experiments import gate1_17_common as g17
    g17.sealed_guard(args.panel, args.output, *args.arms)
    if (args.panel, args.target) not in PANELS:
        raise SystemExit(f"Gate 1.17 LLaDA panels are {sorted(PANELS)}")
    if not str(Path(args.output).resolve()).startswith(str(g17.STUDY)):
        raise SystemExit(f"Gate 1.17 outputs must live under {g17.STUDY}")
    bad = [n for n in args.arms if not allowed(n)]
    if bad:
        raise SystemExit(f"Gate 1.17 LLaDA worker refused arms {bad}")


def run(args):
    from experiments import gate1_17_common as g17
    g = g17.install()
    args.diagnose, args.eps_file, args.bisect_steps = False, None, 0
    args.limit = 0
    os.umask(0o077)
    args.output = args.output.resolve()
    args.stop_hours = min(args.stop_hours, g17.WORKER_CUTOFF_HOURS)
    g17.assert_frozen()
    g17.checkpoint(args.stop_hours)
    g.lease_env()
    g.preimport()
    import experiments.gate1_15_llada_runner  # noqa: F401
    import experiments.gate1_17_kernels  # noqa: F401
    import experiments.gate1_17_policy  # noqa: F401
    import torch
    torch.set_grad_enabled(False)
    r8 = configure()
    import experiments.gate1_8_policy as p8
    for name in args.arms:
        p8.parse_arm(name)
    args.output.mkdir(parents=True, exist_ok=True)
    {"humaneval": r8.humaneval}.get(args.panel, r8.ruler)(args)


def main():
    args = parser().parse_args()
    guard(args)
    run(args)


if __name__ == "__main__":
    main()
