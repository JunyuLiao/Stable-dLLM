"""Gate 1.15 SDAR-8B-Chat-b32 worker: the read-only Gate 1.14 item-major runner (``gate1_14_sdar_runner``: shared
prefill per prompt, native low_confidence_dynamic 0.9 sampler, official scorer) re-pointed at the Gate 1.15 lease /
caches / 3.5 h cutoff, with the faithful SOTA routes (``sota:<method>``) added next to the frozen Gate 1.14 arms.

Usage (host execution through ``scripts/gpu_reservation.py exec``; exposed dev only)::

    gate1_15_sdar_runner.py ruler32k 95 <output> --arms geo:2:disc=fast allkept_fa4 sota:allkept_exact ... --mode audit
"""
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


class SdarSota:
    """Adapts ``gate1_15_sota.SotaRoute`` to the Gate 1.14 SDAR route contract (``[n, H, D]`` output, ``acc``)."""

    def __init__(self, route):
        self.r = route
        self.acc = self

    def new_request(self):
        self.r.new_request()

    def new_canvas(self, s, e):
        self.r.new_canvas(s, e)

    def begin_call(self, call):
        self.r.begin_call(call)

    def __call__(self, layer, q, k, v):
        return self.r(layer, q, k, v).transpose(0, 1).contiguous()

    def summary(self):
        s = self.r.summary()
        return dict(s, kept_tiles=s.get("touched_tiles"), skip=s.get("skip_tiles"),
                    optional_skip=s.get("optional_skip_tiles"), denoise_layer_calls=s.get("layer_calls"))

    def policy_summary(self):
        m = self.r.method
        out = dict(method=m.name)
        if getattr(m, "fit", None) is not None or getattr(m, "calibration", None) is not None:
            out.update(blasst_c=getattr(m, "calibration", None))
        return out


def configure():
    from experiments import gate1_15_common as g15
    from experiments import gate1_14_policy as p14
    from experiments import gate1_14_sdar_runtime as rt
    g15.repoint_g114()
    sota = [f"sota:{n}" for n in __import__("experiments.gate1_15_sota", fromlist=["ARMS"]).ARMS]
    p14.ALLOWED = tuple(p14.ALLOWED) + tuple(sota)
    make, desc = p14.make_route, p14.describe

    def make_route(name, skip, *, audit=True, record_masks=0):
        if g15.is_sota(name):
            return SdarSota(g15.build_route(name, model="sdar", skip=skip, scale=rt.SCALE,
                                            panel_key=("sdar", skip), audit=audit))
        return make(name, skip, audit=audit, record_masks=record_masks)

    from experiments.gate1_14_sdar_runner import SKIP
    skip = SKIP.get((sys.argv[1], int(sys.argv[2])), 0.)

    def describe(name):
        if g15.is_sota(name):
            return dict(g15.describe(name, skip, "sdar"), budget_skip=skip)
        return desc(name)
    p14.make_route, p14.describe = make_route, describe
    return g15


def main():
    from experiments import gate1_15_common as g15
    g15.sealed_guard(*sys.argv[1:])
    configure()
    if "--stop-hours" not in sys.argv:
        sys.argv += ["--stop-hours", str(g15.WORKER_CUTOFF_HOURS)]
    from experiments import gate1_14_sdar_runner as r14
    try:
        r14.main()
    finally:
        write_calibration(sys.argv)


def write_calibration(argv):
    """Persist the BLASST Algorithm-2 calibration (grid, fit, chosen c) next to the arm outputs."""
    from experiments import gate1_15_common as g15
    out = Path(argv[3]).resolve()
    for key, cal in g15.CAL.items():
        if key[0] == "describe" or not cal.cal_total:
            continue
        if out.exists():
            g15.write(out / f"blasst_calibration_{key[0]}_{key[1]}.json", g15.calibration_record(key[0], key[1], cal),
                      exist_ok=True)


if __name__ == "__main__":
    main()
