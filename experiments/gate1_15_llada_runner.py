"""Gate 1.15 LLaDA2.2-mini worker: the read-only Gate 1.8 RULER harness (``gate1_8_llada_runner.ruler``: archived
exposed-dev inputs, native sampler, official RULER scorer, per-arm audit / policy / score files) with the Gate 1.13
arm grammar and fast-lse launch table (``geo:2:disc=fast``, ``em:k``, ...) plus the faithful SOTA routes
(``sota:<method>``), re-pointed at the Gate 1.15 lease, caches and 3.5 h cutoff.

Usage (host execution through ``scripts/gpu_reservation.py exec``; exposed dev only)::

    gate1_15_llada_runner.py <ruler4k|ruler32k> <97|95> <output> --arms geo:2:disc=fast sota:allkept_exact ...
"""
import argparse
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
PANELS = {("ruler4k", 97): 130, ("ruler32k", 95): 26}
INHOUSE = ("geo:2:disc=fast", "allkept_fa4", "fsem:1", "fsem:2")    # fsem:k = Exact Mass k*B, fast-lse discovery
ACTIVE = {}


class SotaArm:
    """Arm object for ``sota:<method>`` in the Gate 1.8 harness (every layer call is its own accounted entry)."""

    eps = None
    tail = "plain"
    needs_tail = False

    def __init__(self, name):
        self.name = name
        self.skip = None

    def is_refresh(self, call):
        return True

    def describe(self):
        from experiments import gate1_15_common as g15
        return dict(g15.describe(self.name, self.skip, "llada"), budget_skip=self.skip)


class _Stats:
    def __init__(self, route):
        self.route = route

    def summary(self):
        return self.route.sota.summary()


class _Policy:
    diagnose = False
    masks = None

    def __init__(self, route):
        self.route = route
        self.stats = _Stats(route)

    def reset_request(self):
        r = self.route
        r.sota.new_request(prompt_len=ACTIVE.get("prompt_len"))
        r.canvas = None

    def new_canvas(self):
        pass


class LladaSotaRoute:
    """``gate1_15_sota.SotaRoute`` behind the Gate 1.8 ``Route.route(q, k, v, layer, scale, instrument)`` contract."""

    def __init__(self, harness, runtime, arm, skip, eps, fa4, record_masks, diagnose=False):
        from experiments import gate1_15_common as g15
        arm.skip = skip
        self.rt, self.arm, self.packed = runtime, arm, {}
        self.sota = g15.build_route(arm.name, model="llada", skip=skip, scale=128 ** -0.5,
                                    panel_key=("llada", skip), audit=True)
        self.policy = _Policy(self)
        self.canvas = None

    def route(self, q, k, v, layer, scale, instrument):
        qh, kh, vh = q[0], k[0], v[0]
        length = kh.shape[1]
        assert qh.shape[1] == 32 and length == self.rt.block_end
        canvas = (self.rt.block_start, self.rt.block_end)
        if canvas != self.canvas:
            self.canvas = canvas
            self.sota.new_canvas(*canvas)
        self.sota.scale = scale
        self.sota.begin_call(self.rt.call_in_block)
        out = self.sota(layer, qh, kh, vh)
        return out.transpose(0, 1)[None], "sota", self.sota.last_touched


class AllKeptArm(SotaArm):
    """``allkept_fa4``: the harness's own FA4 consumer (``llada_fa4``, the geo / fsem sparse path) with every KV64
    tile kept -- the matched all-kept control of the in-house arms."""

    def describe(self):
        return dict(name="allkept_fa4", control=True, budget_skip=self.skip,
                    consumer="Gate 1.8 harness FA4 llada_fa4 (block-sparse tensors, every KV64 tile kept)")


class AllKeptRoute:
    def __init__(self, harness, runtime, arm, skip, eps, fa4, record_masks, diagnose=False):
        import llada as inherited
        arm.skip = skip
        self.tail, self.fa4, self.rt, self.arm, self.packed = inherited.tail, fa4, runtime, arm, {}
        self.policy = _Policy(self)
        self.policy.reset_request = self.packed.clear
        self.policy.stats.summary = lambda: dict(method="allkept_fa4", events=dict(allkept=0))

    def route(self, q, k, v, layer, scale, instrument):
        import torch
        qh, kh, vh = q[0], k[0], v[0]
        tiles = (kh.shape[1] + 63) // 64
        keep = torch.ones((16, tiles), dtype=torch.bool, device=qh.device)
        if tiles not in self.packed:
            self.packed[tiles] = self.fa4.block_sparse_tensors(keep[None, :, None])
        out = self.tail.llada_fa4(qh, kh, vh, self.packed[tiles], scale, False)
        return out.transpose(0, 1)[None], "allkept", keep


def configure():
    """Gate 1.13 grammar + launch table on the Gate 1.8 harness, re-pointed at Gate 1.15, with ``sota:*`` arms."""
    from experiments import gate1_13_llada_runner as r13
    from experiments import gate1_15_common as g15
    r8 = r13.configure()
    g15.repoint_g111()
    r8.STUDY, r8.LEASE, r8.WORKER_CUTOFF_HOURS = g15.STUDY, g15.LEASE, g15.WORKER_CUTOFF_HOURS
    if not getattr(r8, "gate115", False):
        import experiments.gate1_8_policy as p8
        from scripts.ruler import llada4k as base
        parse, route, hashes, request = p8.parse_arm, r8.Route, r8.source_hashes, base.request

        def parse_any(name):
            if name == "allkept_fa4":
                return AllKeptArm(name)
            return SotaArm(name) if g15.is_sota(name) else parse(name)

        def route_any(harness, runtime, arm, *a, **kw):
            cls = AllKeptRoute if isinstance(arm, AllKeptArm) else LladaSotaRoute if isinstance(arm, SotaArm) \
                else route
            return cls(harness, runtime, arm, *a, **kw)

        def request_any(h, a, row, mode):
            ACTIVE["prompt_len"] = len(row["ids"])
            return request(h, a, row, mode)
        p8.parse_arm, r8.Route = parse_any, route_any
        r8.source_hashes = lambda: dict(hashes(), **g15.source_hashes())
        base.request = request_any
        r8.gate115 = True
    return r8


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("ruler4k", "ruler32k"))
    p.add_argument("target", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--mode", choices=("screen", "full"), default="screen")
    p.add_argument("--stop-hours", type=float, default=3.5)
    return p


def guard(args):
    from experiments import gate1_15_common as g15
    g15.sealed_guard(args.panel, args.output, *args.arms)
    if (args.panel, args.target) not in PANELS:
        raise SystemExit(f"Gate 1.15 LLaDA panels are {sorted(PANELS)}")
    bad = [n for n in args.arms if not (g15.is_sota(n) or n in INHOUSE)]
    if bad:
        raise SystemExit(f"Gate 1.15 LLaDA worker refused arms {bad}")


def run(args):
    from experiments import gate1_13_common as g13
    from experiments import gate1_15_common as g15
    args.limit, args.record_masks, args.diagnose, args.eps_file, args.bisect_steps = 0, 0, False, None, 0
    os.umask(0o077)
    args.output = args.output.resolve()
    args.stop_hours = min(args.stop_hours, g15.WORKER_CUTOFF_HOURS)
    g15.assert_frozen()
    g15.checkpoint(args.stop_hours)
    from scripts.gpu_reservation import environment
    os.environ.update(environment(g15.LEASE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    g15.bind_caches()
    g13.preimport()
    import experiments.gate1_15_sota  # noqa: F401  (bound before the harness swaps ``experiments``)
    import experiments.gate1_bvsa_selectors  # noqa: F401
    import experiments.numerical_qk_reuse.v27_fa4  # noqa: F401
    import torch
    torch.set_grad_enabled(False)
    r8 = configure()
    import experiments.gate1_8_policy as p8
    for name in args.arms:
        p8.parse_arm(name)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        r8.ruler(args)
    finally:
        for key, cal in g15.CAL.items():
            if key[0] == "llada" and cal.cal_total:
                g15.write(args.output / f"blasst_calibration_llada_{args.panel}.json",
                          g15.calibration_record("llada", key[1], cal), exist_ok=True)


def main():
    args = parser().parse_args()
    guard(args)
    run(args)


if __name__ == "__main__":
    main()
