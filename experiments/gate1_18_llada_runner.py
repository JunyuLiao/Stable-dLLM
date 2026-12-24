"""Gate 1.18 LLaDA2.2-mini worker: the read-only Gate 1.17 / 1.16 / 1.13 / 1.8 harness chain (native sampler, official
RULER scorer, Gate 0 HumanEval harness, per-arm audit / policy / score files, ``--record-masks``) re-pointed at the
Gate 1.18 study, lease, caches and cutoff, on the fresh dev-only RULER cohorts (``ruler32k_cal``, ``ruler32k_dev65``,
``ruler64k_dev39``, ``ruler128k_dev26``) and HumanEval, with the ``rce:<head|gqa|layer>:<lambda>`` arms
(``gate1_18_policy.Policy118``) next to the controls ``allkept_fa4`` and Primal ``geo:2:disc=fast`` (budget
``prefix_budget(T, 1, 0.95)`` on every RULER cohort, 0.50 on HumanEval, as Gate 1.17).

Usage (through ``scripts/gpu_reservation.py exec``)::

    gate1_18_llada_runner.py <cohort|humaneval> <output> --arms allkept_fa4 geo:2:disc=fast rce:gqa:0.03 \
        [--limit N (HumanEval subsets only)] [--record-masks 20]
"""
import argparse
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments import gate1_18_common as g18  # noqa: E402

CONTROL = ("geo:2:disc=fast", "geo:1000:disc=fast", "allkept_fa4")   # geo:1000 = uncapped Primal (cap = m0)
COHORTS = ("ruler32k_cal", "ruler32k_dev65", "ruler64k_dev39", "ruler128k_dev26")
SOURCES = ("experiments/gate1_18_llada_runner.py", "experiments/gate1_18_policy.py", "experiments/gate1_18_kernels.py",
           "experiments/gate1_18_common.py")
STATE = dict(cohort=None, limit=0, smoke=0)


def allowed(name):
    from experiments import gate1_18_policy as p18
    if name in CONTROL:
        return True
    if p18.is_rce(name):
        p18.parse_arm118(name)
        return True
    return False


def cohort_rows(panel):
    """``r8.ruler_rows`` replacement: the selected Gate 1.18 cohort (rows carry prompt / answer_prefix / ids)."""
    import llada  # noqa: F401  (bind the inherited harness before it swaps ``experiments``, as r8.ruler_rows does)
    path = g18.cohort_path(STATE["cohort"], "llada")
    rows = json.loads(path.read_text())
    assert len(rows) == g18.EXPOSED[("llada", STATE["cohort"])]
    if STATE["smoke"]:                                  # smoke test only (output under .../smoke*)
        rows = rows[:STATE["smoke"]]
    capacity = max(-(-(len(r["ids"]) + r["budget"] + 32) // 64) * 64 for r in rows)
    return rows, {r["id"]: r for r in rows}, capacity, g18.sha(path), len(rows)  # expected = loaded rows


def configure():
    """Gate 1.17 configuration (Policy117 chain) with Policy118 installed, the RCE grammar, the value / sigma / W_O
    context route wrapper and the Gate 1.18 cohort loader (runtime binding only; no file modified)."""
    g18.install()
    from experiments import gate1_17_llada_runner as r17
    from experiments import gate1_18_policy as p18
    r17.POLICY_CLASS = p18.Policy118
    r8 = ORIGINAL_CONFIGURE()
    if not getattr(r8, "gate118", False):
        import experiments.gate1_8_policy as p8
        parse, route, hashes = p8.parse_arm, r8.Route, r8.source_hashes

        def parse_any(name):
            return p18.parse_arm118(name) if p18.is_rce(name) else parse(name)

        def route_any(harness, runtime, arm, *a, **kw):
            r = route(harness, runtime, arm, *a, **kw)
            if p18.CTX["layers"] is None or p18.CTX.get("owner") is not harness:
                layers = list(harness.model.model.layers)
                p18.register_layers(layers, ("attention", "dense"))
                p18.CTX["owner"] = harness
            if isinstance(arm, p18.Arm118):
                p18.hooks_on()
                inner = r.route

                def route_fn(q, k, v, layer, scale, instrument):
                    p18.CTX["v"] = v[0]
                    return inner(q, k, v, layer, scale, instrument)
                r.route = route_fn
            else:
                p18.hooks_off()
            return r
        p8.parse_arm, r8.Route = parse_any, route_any
        r8.source_hashes = lambda: dict(hashes(), **g18.source_hashes(SOURCES), gate118_frozen=g18.assert_frozen())
        r8.ruler_rows = cohort_rows
        r8.gate118 = True
    return r8


ORIGINAL_CONFIGURE = None


def run(args):
    global ORIGINAL_CONFIGURE
    from experiments import gate1_17_llada_runner as r17
    g18.install()
    g18.sealed_guard(args.panel, args.output, *args.arms)
    if args.panel not in COHORTS + ("humaneval",):
        raise SystemExit(f"Gate 1.18 LLaDA panels are {COHORTS + ('humaneval',)}")
    if not Path(args.output).resolve().is_relative_to(g18.STUDY):
        raise SystemExit(f"Gate 1.18 outputs must live under {g18.STUDY}")
    bad = [n for n in args.arms if not allowed(n)]
    if bad:
        raise SystemExit(f"Gate 1.18 LLaDA worker refused arms {bad}")
    if args.panel == "humaneval":
        args.target = 50
    elif args.target not in (90, 95):
        raise SystemExit("Gate 1.18 LLaDA RULER targets are 90 / 95 (Primal@90 for the budget regret)")
    if args.smoke and "smoke" not in Path(args.output).name:
        raise SystemExit("--smoke outputs must be named *smoke*")
    if args.limit and args.panel != "humaneval":
        raise SystemExit("--limit is for HumanEval subsets only (whole RULER cohorts)")
    if ORIGINAL_CONFIGURE is None:
        ORIGINAL_CONFIGURE = r17.configure
    r17.configure = configure
    r17.allowed = allowed
    STATE.update(cohort=args.panel if args.panel != "humaneval" else None, smoke=args.smoke)
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    g18.write_public(out / "cohort.json", dict(gate="1.18", model="llada", panel=args.panel, arms=args.arms,
                                               limit=args.limit, target=args.target,
                                               budget_skip=args.target / 100, cohort_sha256=g18.sha(g18.cohort_path(args.panel, "llada"))
                                               if args.panel != "humaneval" else None,
                                               source_sha256=g18.source_hashes(SOURCES), utc=g18.utc()),
                     exist_ok=False)
    ns = argparse.Namespace(panel="humaneval" if args.panel == "humaneval" else "ruler32k",
                            target=args.target, output=out, arms=args.arms,
                            mode=args.mode, record_masks=args.record_masks, stop_hours=args.stop_hours)
    if args.limit:
        # r17.run forces limit = 0; the HumanEval subset (lambda -> 0 pipeline control) goes through r8.humaneval
        from experiments import gate1_8_llada_runner as r8
        original = r8.humaneval

        def humaneval(a):
            a.limit = args.limit
            return original(a)
        r8.humaneval = humaneval
    r17.run(ns)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("panel")
    p.add_argument("output", type=Path)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--mode", choices=("screen", "full"), default="screen")
    p.add_argument("--record-masks", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--target", type=int, default=95)
    p.add_argument("--smoke", type=int, default=0, help="first N rows only (smoke test; output named *smoke*)")
    p.add_argument("--stop-hours", type=float, default=g18.WORKER_CUTOFF_HOURS)
    args = p.parse_args(argv)
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
