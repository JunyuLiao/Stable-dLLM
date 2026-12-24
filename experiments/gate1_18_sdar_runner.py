"""Gate 1.18 SDAR-8B-Chat-b32 worker: the read-only Gate 1.17 SDAR runner (direct HF submodules + static K/V, native
``block_diffusion_generate`` sampler, item-major same-process arms, Gate 1.16 RMSNorm ``num_warps`` determinism pin
-- mandatory on every SDAR run) re-pointed at the Gate 1.18 study, with the fresh dev-only cohorts ``ruler32k_cal`` /
``ruler32k_dev65`` (plus the exposed Gate 1.14 ``ruler4k`` / ``humaneval`` panels) and the
``rce:<head|gqa|layer>:<lambda>`` arms (``gate1_18_policy.Policy118``) next to ``allkept_fa4``, ``native_dense`` and
Primal ``geo:2:disc=fast`` (budget ``prefix_budget(T, 1, 0.95)``; HumanEval 0.50).

Usage::

    gate1_18_sdar_runner.py <ruler32k_cal|ruler32k_dev65|ruler4k|humaneval> <output> --arms ... [--record-masks N]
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

CONTROL = ("native_dense", "allkept_fa4", "geo:2:disc=fast", "geo:1000:disc=fast")   # geo:1000 = uncapped Primal
COHORTS = ("ruler32k_cal", "ruler32k_dev65")
PANELS = {("ruler32k_cal", 95): 0.95, ("ruler32k_dev65", 95): 0.95, ("ruler32k_dev65", 90): 0.90, ("ruler4k", 95): 0.95892,
          ("humaneval", 50): 0.50}   # ruler4k / humaneval: the inherited Gate 1.16 s16.SKIP values
SMOKE = dict(n=0)
SOURCES = ("experiments/gate1_18_sdar_runner.py", "experiments/gate1_18_policy.py", "experiments/gate1_18_kernels.py",
           "experiments/gate1_18_common.py")


def allowed(name):
    from experiments import gate1_18_policy as p18
    if name in CONTROL:
        return True
    if p18.is_rce(name):
        p18.parse_arm118(name)
        return True
    return False


def parse_sdar(name):
    from experiments import gate1_18_policy as p18
    return p18.parse_any(name)


class RCERoute:
    """Wrapper of a Gate 1.16 SDAR route: sets the value context before every routed layer call (RCE arms) and
    switches the sigma pre-hooks on for RCE arms / off for every other arm at each request."""

    def __init__(self, inner, rce):
        self.inner, self.rce = inner, rce

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def new_request(self):
        from experiments import gate1_18_policy as p18
        (p18.hooks_on if self.rce else p18.hooks_off)()
        return self.inner.new_request()

    def __call__(self, layer, q, k, v):
        from experiments import gate1_18_policy as p18
        if self.rce:
            p18.CTX["v"] = v
        return self.inner(layer, q, k, v)


def configure_factory(original_configure):
    def configure():
        g18.install()
        from experiments import gate1_14_sdar_runner as r14
        from experiments import gate1_14_sdar_runtime as rt
        from experiments import gate1_16_sdar_runner as s16
        from experiments import gate1_18_policy as p18
        g14 = original_configure()
        s16.POLICY_CLASS = p18.Policy118
        s16.parse_sdar = parse_sdar
        s16.allowed = allowed
        s16.SKIP = dict(s16.SKIP, **PANELS)
        s16.SOURCES = tuple(dict.fromkeys(SOURCES + tuple(s16.SOURCES)))
        if not getattr(s16, "gate118", False):
            make = s16.make_route

            def make_route(name, skip, **kw):
                return RCERoute(make(name, skip, **kw), p18.is_rce(name))
            s16.make_route = make_route
            load = r14.load_rows

            def load_rows(panel):
                if panel in COHORTS:
                    path = g18.cohort_path(panel, "sdar")
                    rows = json.loads(path.read_text())
                    assert len(rows) == g18.EXPOSED[("sdar", panel)]
                    return (rows[:SMOKE["n"]] if SMOKE["n"] else rows), g18.sha(path)
                rows, sha = load(panel)
                return (rows[:SMOKE["n"]] if SMOKE["n"] else rows), sha
            r14.load_rows = load_rows
            engine = rt.Engine

            class Engine118(engine):
                def __init__(self, model, capacity, device="cuda"):
                    super().__init__(model, capacity, device)
                    p18.register_layers(self.layers, ("self_attn", "o_proj"))
            rt.Engine = Engine118
            s16.gate118 = True
        s16.POLICY_CLASS = p18.Policy118
        return g14
    return configure


def run(args):
    from experiments import gate1_17_sdar_runner as r17
    g18.install()
    g18.sealed_guard(args.panel, args.output, *args.arms)
    if (args.panel, args.target) not in PANELS:
        raise SystemExit(f"Gate 1.18 SDAR panels are {sorted(PANELS)}")
    if not Path(args.output).resolve().is_relative_to(g18.STUDY):
        raise SystemExit(f"Gate 1.18 outputs must live under {g18.STUDY}")
    bad = [n for n in args.arms if not allowed(n)]
    if bad:
        raise SystemExit(f"Gate 1.18 SDAR worker refused arms {bad}")
    if args.smoke and "smoke" not in Path(args.output).name:
        raise SystemExit("--smoke outputs must be named *smoke*")
    SMOKE["n"] = args.smoke
    if not getattr(r17, "gate118_configure", None):
        r17.gate118_configure = configure_factory(r17.configure)
    r17.configure = r17.gate118_configure
    r17.allowed = allowed
    from experiments import gate1_16_sdar_runner as s16
    s16.SKIP = dict(s16.SKIP, **PANELS)
    r17.run(args)
    out = Path(args.output).resolve()
    g18.write_public(out / "cohort.json", dict(gate="1.18", model="sdar", panel=args.panel, arms=args.arms,
                                               budget_skip=PANELS[(args.panel, args.target)],
                                               cohort_sha256=g18.sha(g18.cohort_path(args.panel, "sdar"))
                                               if args.panel in COHORTS else None,
                                               policy="gate1_18_policy.Policy118 (Policy117 path for controls)",
                                               rmsnorm_pin="Gate 1.16 num_warps pin (mandatory, asserted)",
                                               source_sha256=g18.source_hashes(SOURCES), utc=g18.utc()),
                     exist_ok=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("panel")
    p.add_argument("output", type=Path)
    p.add_argument("--target", type=int, default=None)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--mode", choices=("audit", "full"), default="audit")
    p.add_argument("--clean-limit", type=int, default=0)
    p.add_argument("--record-masks", type=int, default=0)
    p.add_argument("--stop-hours", type=float, default=g18.WORKER_CUTOFF_HOURS)
    p.add_argument("--smoke", type=int, default=0, help="first N rows only (smoke test; output named *smoke*)")
    args = p.parse_args(argv)
    if args.target is None:
        args.target = 50 if args.panel == "humaneval" else 95
    args.limit = 0
    os.umask(0o077)
    run(args)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
