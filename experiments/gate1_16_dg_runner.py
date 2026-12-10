"""Gate 1.16 DiffusionGemma worker: the read-only Gate 1.8 DG worker (``gate1_8_dg_runner.main``: archived exposed
GW-45K dev15 / HumanEval protocols, FA4_LOCAL_FIX=1 / FIX_51994=1 runtime binding, native sampler, paged sparse FA4
consumer with the exact BOS-0 merge, official GraphWalks / HumanEval scoring) with the Gate 1.13 grammar (frozen
Primal ``geo:2:disc=fast``) plus the Gate 1.16 Dual arms, re-pointed at the Gate 1.16 lease, caches and 11.5 h
cutoff. Every in-house arm runs through ``gate1_16_policy.Policy116DG``. The archived protocol's ``HEAD ==
source_commit`` pin is replaced by ancestor + per-file SHA-256 identity (the Gate 1.15 rule, reused read-only).

Usage (host execution through ``scripts/gpu_reservation.py exec``; exposed dev only)::

    gate1_16_dg_runner.py <graphwalks45k|humaneval> <64|256|50> <output> --arms dual:geo:0.3:c128 ... \
        [--mode screen] [--record-masks 5] [--limit N (capture only)]
"""
import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
PANELS = {("graphwalks45k", 64), ("graphwalks45k", 256), ("humaneval", 50)}
POLICY_CLASS = None                 # Stage 0C capture installs a recording subclass of Policy116DG
SOURCE_CHECK = {}


def allowed(name):
    from experiments import gate1_16_policy as p16
    if name == "geo:2:disc=fast":
        return True
    if p16.is_dual(name):
        p16.parse_arm116(name)
        return True
    return False


def configure():
    from experiments import gate1_13_dg_runner as r13dg
    from experiments import gate1_15_dg_runner as r15dg
    from experiments import gate1_16_common as g
    from experiments import gate1_16_policy as p16
    r8dg = r13dg.configure()
    g.repoint_g111()
    r8dg.STUDY, r8dg.LEASE, r8dg.WORKER_CUTOFF_HOURS = g.STUDY, g.LEASE, g.WORKER_CUTOFF_HOURS
    r13dg.POLICY_CLASS = POLICY_CLASS or p16.Policy116DG
    if not getattr(r8dg, "gate116", False):
        import experiments.gate1_8_policy as p8
        parse, write, install = p8.parse_arm, r8dg.write, r8dg.install_runtime

        def parse_any(name):
            return p16.parse_arm116(name) if p16.is_dual(name) else parse(name)

        def write_any(path, value):
            if Path(path).name == "runtime_receipt.json":
                value = dict(value, gate116_source_sha256=g.source_hashes(g.SOURCES), frozen_kernels=g.assert_frozen(),
                             gate116_source_check=dict(r15dg.SOURCE_CHECK))
            return write(path, value)

        def install_any(skip, gqa):
            runner = install(skip, gqa)
            r15dg.patch_source_check(runner)
            return runner
        p8.parse_arm, r8dg.write, r8dg.install_runtime = parse_any, write_any, install_any
        r8dg.gate116 = True
    return r8dg


def guard(argv, allow_limit=False):
    from experiments import gate1_16_common as g
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("panel")
    p.add_argument("point", type=int)
    p.add_argument("output")
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ids", nargs="*")
    known, _ = p.parse_known_args(argv)
    g.sealed_guard(known.panel, known.output, *known.arms)
    if (known.panel, known.point) not in PANELS:
        raise SystemExit(f"Gate 1.16 DG panels are {sorted(PANELS)}")
    if (known.limit or known.ids) and not allow_limit:
        raise SystemExit("Gate 1.16 DG scored runs use whole exposed cohorts (no --limit / --ids)")
    bad = [n for n in known.arms if not allowed(n)]
    if bad:
        raise SystemExit(f"Gate 1.16 DG worker refused arms {bad}")
    return known


def run():
    from experiments import gate1_16_common as g
    g.assert_frozen()
    g.preimport()
    import experiments.gate1_15_dg_runner  # noqa: F401
    import experiments.gate1_bvsa_selectors  # noqa: F401
    r8dg = configure()
    if "--stop-hours" not in sys.argv:
        sys.argv += ["--stop-hours", str(g.WORKER_CUTOFF_HOURS)]
    if "--kernels" not in sys.argv:
        sys.argv += ["--kernels", "v2"]
    import torch
    torch.set_grad_enabled(False)
    r8dg.main()


def main():
    guard(sys.argv[1:])
    run()


if __name__ == "__main__":
    main()
