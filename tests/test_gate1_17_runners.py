"""Gate 1.17 runner / config tests (CPU): frozen + read-only Gate 1.16 hashes, sealed-cohort guards, arm allow-lists,
panel sets, output-root guard, the DG protocol-stem collision guard and the Gate 1.16 re-pointing (``install``)."""
import argparse
from pathlib import Path

import pytest

from experiments import gate1_17_common as g
from experiments import gate1_17_dg_runner as dg
from experiments import gate1_17_llada_runner as ll
from experiments import gate1_17_sdar_runner as sd


def test_frozen_hashes_and_gate116_read_only():
    hashes = g.assert_frozen()
    assert hashes["experiments/gate1_11_kernels.py"].startswith("e4fdf1e8")
    assert hashes["experiments/gate1_13_kernels.py"].startswith("146f1750")
    assert len(g.FROZEN16) == 13


@pytest.mark.parametrize("name", ("graphwalks90k", "gw90k_parents", "gw45k_parents", "longbench_v2", "ruler_unseen",
                                  "x_20261215", "confirm_set", "reserve"))
def test_sealed_guard_refuses(name):
    with pytest.raises(SystemExit):
        g.sealed_guard(name)


def test_sealed_guard_allows_exposed():
    g.sealed_guard("ruler32k", "ruler4k", "humaneval", "graphwalks45k", str(g.S2A / "llada_ruler32k"),
                   str(g.LEASE), "cond:rel:0.50:c128", "cond:damp:0.65:sq4", "geo:2:disc=fast", "allkept_fa4")


def test_cutoffs():
    assert g.WORKER_CUTOFF_HOURS == 5.5 and g.HARD_CAP_HOURS == 6.0 and g.TARGET_HOURS == (3.5, 4.5)
    assert str(g.STUDY).endswith("results/gate1_17_cond_topp_20261210")


def test_llada_guard():
    ok = argparse.Namespace(panel="ruler32k", target=95, output=g.S2A / "llada", arms=["geo:2:disc=fast",
                            "cond:rel:0.5:c128", "cond:damp:0.65:sq4", "allkept_fa4"])
    ll.guard(ok)
    for bad in (dict(arms=["sota:quest"]), dict(arms=["em:1"]), dict(arms=["dual:geo:0.37:sq4"]), dict(target=50),
                dict(output=Path("results/x_graphwalks90k")),
                dict(output=Path("results/gate1_16_dual_topp_20261210/stage2_screen/x"))):
        with pytest.raises(SystemExit):
            ll.guard(argparse.Namespace(**dict(vars(ok), **bad)))


def test_sdar_allowed():
    for a in ("geo:2:disc=fast", "allkept_fa4", "cond:rel:0.45:c128", "cond:damp:0.55:c128"):
        assert sd.allowed(a)
    for a in ("sota:quest", "geo:3", "em:1", "dual:geo:0.37:sq4"):
        assert not sd.allowed(a)
    with pytest.raises(KeyError):
        sd.allowed("cond:rel:0.3:c999")
    assert sd.parse_sdar("cond:damp:0.55:c128").mode == "rel_damp"


def test_dg_guard():
    base = ["graphwalks45k", "64", str(g.S2A / "dg"), "--arms", "cond:rel:0.75:c128", "cond:damp:0.75:c128"]
    dg.guard(base)
    with pytest.raises(SystemExit):
        dg.guard(base + ["--limit", "3"])
    for bad in (["graphwalks45k", "128"], ["humaneval", "35"]):
        with pytest.raises(SystemExit):
            dg.guard(bad + base[2:])
    with pytest.raises(SystemExit):                       # same family, lambdas 0.75 / 0.80 -> cond_rel_0.json twice
        dg.guard(base[:4] + ["cond:rel:0.75:c128", "cond:rel:0.80:c128"])
    with pytest.raises(SystemExit):
        dg.guard(["graphwalks45k", "64", "results/elsewhere/dg", "--arms", "cond:rel:0.75:c128"])
    dg.guard(["humaneval", "50", str(g.S2B / "dg_he"), "--arms", "cond:rel:0.80:c128"])


def test_install_repoints_gate116_config():
    from experiments import gate1_16_common as g16
    saved = {k: getattr(g16, k) for k in ("STUDY", "LEASE", "PRIVATE", "PRIVATE_CACHE", "S0P", "S1", "S2A", "S2B",
                                          "S3", "FINAL", "QUEUE", "TARGET_HOURS", "WORKER_CUTOFF_HOURS",
                                          "HARD_CAP_HOURS", "EXPOSED", "SOURCES", "sealed_guard")}
    try:
        g.install()
        assert g16.STUDY == g.STUDY and g16.LEASE == g.LEASE and g16.WORKER_CUTOFF_HOURS == 5.5
        assert "experiments/gate1_17_kernels.py" in g16.SOURCES
        with pytest.raises(SystemExit):
            g16.sealed_guard("gw90k")
    finally:
        for k, v in saved.items():
            setattr(g16, k, v)
        g16.gate117 = False
