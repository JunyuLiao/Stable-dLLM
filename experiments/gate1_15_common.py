"""Gate 1.15 (D-049) shared configuration: study / lease / cutoffs, frozen-kernel assertion, sealed-reserve guard, and
the adapters that run the faithful SOTA routes (``gate1_15_sota``) inside the read-only Gate 1.8 / 1.13 (LLaDA, DG)
and Gate 1.14 (SDAR) harnesses without modifying them.

SOTA arm names are ``sota:<method>`` with ``<method>`` in ``gate1_15_sota.ARMS``; ``sota:allkept_exact`` also records
the BLASST Algorithm-2 calibration sweep (label-free, on the dense trajectory) and ``sota:blasst`` uses the fitted
``c = alpha * exp(beta * S_target)`` of the same panel (transductive on exposed dev; disclosed).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "results/gate1_15_protocol_sota_audit_20261209"
LEASE = STUDY / "reservation/attempt001"
PRIVATE_CACHE = STUDY / "private_cache"
S2 = STUDY / "stage2_exposed_sanity/attempt001"
WORKER_CUTOFF_HOURS = 3.5
HARD_CAP_HOURS = 4.0
FROZEN = {
    "experiments/gate1_11_kernels.py": "e4fdf1e8e2c10324f4066791a68ccf9e01fb495ac0ff12f1ff768e30b5f2e668",
    "experiments/gate1_13_kernels.py": "146f175093389c1414be5d37347a3ed98a8ebd98521fac789813fea28a52593c",
}
SEALED_MARKERS = ("unseen", "longbench", "aime26", "aime_26", "graphwalks90k", "gw90k", "confirm", "reserve")
SOURCES = ("experiments/gate1_15_sota.py", "experiments/gate1_15_common.py", "experiments/gate1_15_llada_runner.py",
           "experiments/gate1_15_sdar_runner.py", "experiments/gate1_15_dg_runner.py")
STEPS_NOMINAL = {"llada": 32, "sdar": 32, "dg": 48}
BLOCK = {"llada": 32, "sdar": 32, "dg": 256}
CAL = {}                       # panel key -> Blasst calibration method (filled by sota:allkept_exact)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, exist_ok=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if exist_ok else "x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def assert_frozen():
    got = {rel: sha(REPO / rel) for rel in FROZEN}
    bad = {rel: h for rel, h in got.items() if h != FROZEN[rel]}
    if bad:
        raise AssertionError(f"frozen kernel hash mismatch: {bad}")
    return got


def source_hashes():
    return {s: sha(REPO / s) for s in SOURCES if (REPO / s).exists()}


def lease_hours():
    started = datetime.fromisoformat(read(LEASE / "lease.json")["started_utc"])
    return (datetime.now(timezone.utc) - started).total_seconds() / 3600


def checkpoint(stop_hours=WORKER_CUTOFF_HOURS):
    if lease_hours() >= min(stop_hours, WORKER_CUTOFF_HOURS) or (LEASE / "release_requested.json").exists():
        raise TimeoutError("Gate 1.15 worker cutoff reached")


def sealed_guard(*names):
    for name in names:
        low = str(name).lower()
        if any(m in low for m in SEALED_MARKERS):
            raise SystemExit(f"Gate 1.15 refuses sealed Gate 2 material: {name}")


def is_sota(name):
    return name.startswith("sota:") and name[5:] in _sota().ARMS


def _sota():
    from experiments import gate1_15_sota
    return gate1_15_sota


# ------------------------------------------------------------------------------------------------ SOTA route factory
def build_route(name, *, model, skip, scale, panel_key, audit=True, budget_fn=None):
    """``SotaRoute`` for ``sota:<method>`` with the panel's optional-tile budget rule (``prefix_budget``)."""
    S = _sota()
    from experiments.gate1_bvsa_selectors import prefix_budget
    method = name[5:]
    if method == "blasst":
        cal = CAL.get(panel_key)
        if cal is not None:
            c = blasst_c(cal, skip)
        elif os.environ.get("GATE115_BLASST_CAL"):
            rec = read(os.environ["GATE115_BLASST_CAL"])
            assert rec["model"] == model and abs(rec["target_skip"] - skip) < 1e-12, (rec["model"], model)
            c = rec["fit"]["c"]
        else:
            raise RuntimeError(f"sota:blasst needs the sota:allkept_exact calibration of {panel_key} first")
        m = S.Blasst(c=c)
        m.calibration = c
    elif method == "allkept_exact":
        m = S.Blasst(calibrate=True)
        m.name = "allkept_exact"
        CAL[panel_key] = m
    else:
        m = S.build(method, model=model, skip=skip, block=BLOCK[model], steps_nominal=STEPS_NOMINAL[model])
    if budget_fn is None:
        budget_fn = lambda tiles, mand: prefix_budget(tiles, mand, skip)            # noqa: E731
    return S.SotaRoute(m, budget_fn=budget_fn, scale=scale, audit=audit)


def blasst_points(cal):
    tot = cal.cal_total
    return [(c, float(k) / tot) for c, k in zip(cal.grid, cal.cal_skipped.tolist())] if tot else []


def calibration_record(model, target, cal):
    return dict(model=model, target_skip=target, grid=[dict(c=c, skip=s) for c, s in blasst_points(cal)],
                fit=getattr(cal, "fit", None) or (blasst_c(cal, target) and cal.fit),
                label="transductive: exposed-dev dense (allkept_exact) trajectory, label-free (no scores used)")


def blasst_c(cal, target):
    """Algorithm 2: fit ``lambda * L = alpha * exp(beta * s)`` and return ``c`` at the target skip; the fit and
    the grid point nearest the target are both recorded."""
    S = _sota()
    pts = blasst_points(cal)
    alpha, beta, n = S.blasst_fit(pts)
    c = alpha * math.exp(beta * target)
    cal.fit = dict(alpha=alpha, beta=beta, points_in_bounds=n, target=target, c=c,
                   grid=[dict(c=x, skip=s) for x, s in pts])
    return c


def describe(name, skip, model):
    S = _sota()
    m = S.Blasst(c=None) if name == "sota:blasst" else build_route(
        name, model=model, skip=skip, scale=1., panel_key=("describe", model), audit=False).method
    CAL.pop(("describe", model), None)
    return dict(name=name, method=m.name, source="experiments/gate1_15_sota.py", description=S.ARMS[name[5:]],
                parameters=m.describe(), consumer="exact FP32 softmax over the method's read set (shared by all "
                "SOTA arms; algorithmic emulation, not a kernel-speed claim)")


def bind_caches():
    for env, leaf in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("CUDA_CACHE_PATH", "cuda"), ("HF_MODULES_CACHE", "hf_modules"), ("VLLM_CACHE_ROOT", "vllm")):
        os.environ[env] = str(PRIVATE_CACHE / leaf)


# ------------------------------------------------------------------------------------------------ harness re-pointing
def repoint_g111():
    """Point ``experiments.gate1_11_common`` (used by the Gate 1.13 harness) at Gate 1.15 and install the adopted
    Gate 1.13 fast-lse launch table (the frozen ``geo:2:disc=fast`` configuration)."""
    from experiments import gate1_11_common as c
    from experiments import gate1_13_kernels as k13
    from experiments import gate1_14_common as g14
    assert_frozen()
    c.STUDY, c.LEASE, c.FIRST_LEASE = STUDY, LEASE, LEASE
    c.PRIVATE_CACHE = PRIVATE_CACHE
    c.WORKER_CUTOFF_HOURS, c.HARD_CAP_HOURS = WORKER_CUTOFF_HOURS, HARD_CAP_HOURS
    c.FINAL = STUDY / "final_report/attempt001"
    k13.install_adoption(g14.FAST_LSE_ADOPTION)
    return c


def repoint_g114():
    """Point ``experiments.gate1_14_common`` (SDAR harness) at the Gate 1.15 lease / caches / cutoff. The rendered
    cohorts, model pin and prompt-length audit stay the read-only Gate 1.14 artifacts."""
    from experiments import gate1_14_common as g
    g.LEASE = LEASE
    g.PRIVATE_CACHE = PRIVATE_CACHE
    g.WORKER_CUTOFF_HOURS, g.HARD_CAP_HOURS = WORKER_CUTOFF_HOURS, HARD_CAP_HOURS
    g_configure = g.configure

    def configure(study=None):
        g_configure(study)
        return repoint_g111()
    g.configure = configure
    return g
