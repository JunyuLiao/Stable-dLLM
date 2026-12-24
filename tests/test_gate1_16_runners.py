"""Gate 1.16 runner tests (CPU): sealed-cohort guards, arm allow-lists, panel sets, the Stage 0B first-divergence
logic and the capture plans (exposed cells only)."""
import argparse
from pathlib import Path

import pytest

from experiments import gate1_16_capture as cap
from experiments import gate1_16_common as g
from experiments import gate1_16_dg_runner as dg
from experiments import gate1_16_llada_runner as ll
from experiments import gate1_16_sdar_runner as sd


def test_frozen_hashes():
    hashes = g.assert_frozen()
    assert hashes["experiments/gate1_11_kernels.py"].startswith("e4fdf1e8")
    assert hashes["experiments/gate1_13_kernels.py"].startswith("146f1750")


@pytest.mark.parametrize("name", ("graphwalks90k", "gw90k_parents", "longbench_v2", "ruler_unseen", "x_20261215",
                                  "confirm_set", "reserve"))
def test_sealed_guard_refuses(name):
    with pytest.raises(SystemExit):
        g.sealed_guard(name)


def test_sealed_guard_allows_exposed():
    g.sealed_guard("ruler32k", "ruler4k", "humaneval", "graphwalks45k", str(g.STUDY / "stage2_screen/attempt001"),
                   str(g.LEASE), "dual:geo:0.30:c128", "geo:2:disc=fast", "allkept_fa4", "em:1")


def test_llada_guard():
    ok = argparse.Namespace(panel="ruler32k", target=95, output=g.S2A / "llada", arms=["geo:2:disc=fast",
                            "dual:geo:0.3:c128", "dual:naive:0.2:sq4", "allkept_fa4"])
    ll.guard(ok)
    for bad in (dict(arms=["sota:quest"]), dict(arms=["em:1"]), dict(target=50), dict(panel="humaneval", target=35),
                dict(output=Path("results/x_graphwalks90k"))):
        with pytest.raises(SystemExit):
            ll.guard(argparse.Namespace(**dict(vars(ok), **bad)))


def test_sdar_allowed():
    for a in ("geo:2:disc=fast", "em:1", "em:2", "allkept_fa4", "native_dense", "dual:rms:0.4:c64"):
        assert sd.allowed(a)
    for a in ("sota:quest", "geo:3", "dual:geo:0.3:c999"):
        with pytest.raises(Exception) if a.startswith("dual") else _nothing():
            assert not sd.allowed(a)
    assert set(sd.SKIP) >= {("ruler32k", 95), ("ruler4k", 95), ("humaneval", 50)}


class _nothing:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_dg_guard():
    base = ["graphwalks45k", "64", str(g.S2A / "dg"), "--arms", "geo:2:disc=fast", "dual:geo:0.3:c128"]
    dg.guard(base)
    with pytest.raises(SystemExit):
        dg.guard(base + ["--limit", "3"])
    dg.guard(base + ["--limit", "3"], allow_limit=True)
    for bad in (["graphwalks45k", "128"], ["humaneval", "35"]):
        with pytest.raises(SystemExit):
            dg.guard(bad + base[2:])
    with pytest.raises(SystemExit):
        dg.guard(base[:4] + ["em:1"])


def test_first_divergence():
    a = [(0, "geo", 0, 1, 1, 0, "q", 5), (0, "geo", 0, 1, 1, 0, "keep", 7), (0, "geo", 0, 1, 1, 0, "out", 9)]
    assert sd.first_divergence(a, list(a)) is None
    b = list(a)
    b[1] = (0, "geo", 1, 1, 1, 0, "keep", 8)
    d = sd.first_divergence(a, b)
    assert d["kind"] == "value" and d["tag"] == "keep" and d["layer"] == 0
    assert sd.first_divergence(a, a[:2])["kind"] == "length"


def test_capture_plans_exposed_only():
    for (model, panel) in cap.CANVASES:
        g.sealed_guard(model, panel)
        if model == "dg":
            assert (panel, 64 if panel == "graphwalks45k" else 50) in dg.PANELS
    assert cap.ITEMS[("dg", "graphwalks45k")] <= 5
