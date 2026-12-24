"""Gate 1.17 Stage 3 harness tests (CPU): arm parsing (Primal budget points + cond arms), per-length Primal budgets,
the EM@2B reference point, real ragged maps from recorded events, and the cond planted selector."""
import argparse
from pathlib import Path

import pytest
import torch

from experiments import gate1_17_e2e as e


def test_parse_arms_and_reference():
    primal, cond, leaves = e.parse_arms(["primal@0.90=/a", "primal@0.95=/b", "primal@0.97=/c",
                                         "cond:rel:0.50:c128=/d", "cond:damp:0.65:sq4=/e"])
    assert primal == {"primal@0.90": 0.90, "primal@0.95": 0.95, "primal@0.97": 0.97}
    assert cond["cond:rel:0.50:c128"].mode == "rel_topp" and cond["cond:damp:0.65:sq4"].mode == "rel_damp"
    assert cond["cond:damp:0.65:sq4"].lam == 0.65 and cond["cond:damp:0.65:sq4"].caplaw == "sq4"
    assert leaves["primal@0.97"] == Path("/c") and e.ref_primal(primal) == "primal@0.95"
    assert e.ref_primal({"primal@64": 64.0}) == "primal@64"
    with pytest.raises(ValueError):
        e.parse_arms(["primal@0.95=/a", "primal@0.95=/b", "cond:rel:0.5:c128=/c"])
    with pytest.raises(ValueError):
        e.parse_arms(["cond:rel:0.5:c128=/c"])


def test_primal_budgets_per_point():
    T = 530
    pl = e.plans({"primal@0.90": 0.90, "primal@0.95": 0.95, "primal@0.97": 0.97}, T, T - 1)
    b = {n: v[0] for n, v in pl.items()}
    assert b["primal@0.90"] > b["primal@0.95"] > b["primal@0.97"] >= 1
    assert b["primal@0.95"] == e.budget_of(0.95, T)
    dg = e.plans({"primal@64": 64.0}, 700, 696, fixed=102)
    assert dg["primal@64"][0] == 102
    assert e.plans({"primal@64": 64.0}, 700, 696)["primal@64"][0] == 64


def _events(n_req, layers, units, gen):
    ev = {}
    for i in range(n_req):
        length = 30000 + 997 * i
        T = -(-length // 64)
        ev[f"r{i:02d}"] = dict(length=length, m0=T - 1,
                               maps=[torch.rand((units, T), generator=gen) < 0.1 for _ in range(layers)])
    return ev


def test_real_ragged_maps_common_capacity():
    gen = torch.Generator().manual_seed(0)
    events = {"primal@0.95": _events(3, 20, 16, gen), "cond:rel:0.50:c128": _events(3, 20, 16, gen)}
    primal, cond, _ = e.parse_arms(["primal@0.95=/a", "cond:rel:0.50:c128=/b"])
    maps, m0, length, src = e.maps_for("llada", "real", 4, events, primal, cond, 16)
    assert length == 30000 + 997 * 2 and src["distinct_requests"] == 3 and src["requests"][0] == "r02"
    assert set(maps) == set(events) and len(maps["primal@0.95"]) == 20
    T = -(-length // 64)
    for a in maps:
        assert maps[a][0].shape == (4 * 16, T) and bool(maps[a][0][:, m0:].all())


def test_cond_planted_selector_cpu_reference():
    from experiments import gate1_17_kernels as k17
    sels = e.selectors_planted({}, e.parse_arms(["primal@0.95=/a", "cond:damp:0.50:c128=/b"])[1])
    gen = torch.Generator().manual_seed(3)
    T, m0 = 300, 299
    lm = torch.log(torch.rand((8, T, 32), generator=gen) + 1e-3)

    class Geo:
        mandatory = range(299, 300)
    keep = sels["cond:damp:0.50:c128"](Geo(), lm, T, m0)
    ref = k17.cond_reference(lm, range(m0, T), k17.cap_of("c128", m0), 0.50, mode="rel_damp", tiles=T,
                             mandatory_tiles=range(m0, T))
    assert torch.equal(keep, ref)

