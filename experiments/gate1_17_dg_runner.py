"""Gate 1.17 DiffusionGemma worker: the read-only Gate 1.16 / 1.13 / 1.8 DG worker chain (archived exposed GW-45K dev15 /
HumanEval protocols, FA4_LOCAL_FIX=1 / FIX_51994=1 runtime binding, native sampler, paged sparse FA4 consumer with
the exact BOS-0 merge, official GraphWalks / HumanEval scoring) re-pointed at the Gate 1.17 study, lease, caches and
5.5 GPU-h cutoff, with the Gate 1.17 cond arms added. Every in-house arm runs through
``gate1_17_policy.Policy117DG``.

Naming note (inherited, read-only Gate 1.8 worker): the per-arm protocol file is ``Path(arm_dir).with_suffix('.json')``,
so two cond arms of the same family that differ only in lambda (``cond_rel_0.75_c128`` / ``cond_rel_0.80_c128``) would
both write ``cond_rel_0.json``; ``guard`` therefore refuses two arms with the same ``with_suffix`` stem in one output.

Usage (host execution through ``scripts/gpu_reservation.py exec``; exposed dev only)::

    gate1_17_dg_runner.py <graphwalks45k|humaneval> <64|50> <output> --arms cond:rel:0.75:c128 ... \
        [--mode screen|full] [--record-masks 5]
"""
import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
PANELS = {("graphwalks45k", 64), ("humaneval", 50)}


def allowed(name):
    from experiments import gate1_17_policy as p17
    if name == "geo:2:disc=fast":
        return True
    if p17.is_cond(name):
        p17.parse_arm117(name)
        return True
    return False


def configure():
    from experiments import gate1_17_common as g17
    g17.install()
    from experiments import gate1_16_dg_runner as r16dg
    from experiments import gate1_17_policy as p17
    r16dg.POLICY_CLASS = p17.Policy117DG
    r8dg = r16dg.configure()
    if not getattr(r8dg, "gate117", False):
        import experiments.gate1_8_policy as p8
        parse = p8.parse_arm

        def parse_any(name):
            return p17.parse_arm117(name) if p17.is_cond(name) else parse(name)
        p8.parse_arm = parse_any
        r8dg.gate117 = True
    return r8dg


def guard(argv):
    from experiments import gate1_17_common as g17
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("panel")
    p.add_argument("point", type=int)
    p.add_argument("output")
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ids", nargs="*")
    known, _ = p.parse_known_args(argv)
    g17.sealed_guard(known.panel, known.output, *known.arms)
    if (known.panel, known.point) not in PANELS:
        raise SystemExit(f"Gate 1.17 DG panels are {sorted(PANELS)}")
    if not str(Path(known.output).resolve()).startswith(str(g17.STUDY)):
        raise SystemExit(f"Gate 1.17 outputs must live under {g17.STUDY}")
    if known.limit or known.ids:
        raise SystemExit("Gate 1.17 DG scored runs use whole exposed cohorts (no --limit / --ids)")
    bad = [n for n in known.arms if not allowed(n)]
    if bad:
        raise SystemExit(f"Gate 1.17 DG worker refused arms {bad}")
    stems = [Path(n.replace(":", "_").replace("=", "-")).with_suffix("").name for n in known.arms]
    if len(set(stems)) != len(stems):
        raise SystemExit(f"Gate 1.17 DG arms collide on the inherited protocol-file stem: {stems}")
    return known


def run():
    from experiments import gate1_17_common as g17
    g = g17.install()
    g17.assert_frozen()
    g.preimport()
    import experiments.gate1_15_dg_runner  # noqa: F401
    import experiments.gate1_bvsa_selectors  # noqa: F401
    import experiments.gate1_17_kernels  # noqa: F401
    import experiments.gate1_17_policy  # noqa: F401
    r8dg = configure()
    if "--stop-hours" not in sys.argv:
        sys.argv += ["--stop-hours", str(g17.WORKER_CUTOFF_HOURS)]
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
