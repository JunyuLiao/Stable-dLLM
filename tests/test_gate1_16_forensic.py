"""Gate 1.16 Stage 0C forensic tests (CPU, FP64): the vectorized sweep reproduces ``threshold_reference`` per-unit
``k_u`` for every variant / cap / lambda, the Primal replay reproduces ``principled_reference`` (geo:2 plan) at the
runner budget rule, metrics are monotone in lambda, and analyze -> decide runs end to end on synthetic snapshots
(LLaDA layout with bos_subtract and DG layout with the bos phantom column)."""
import json
import math

import pytest
import torch

from experiments import gate1_11_kernels as k11
from experiments import gate1_13_kernels as k13
from experiments import gate1_16_forensic as fz
from experiments import gate1_16_kernels as k16
from experiments.gate1_bvsa_selectors import prefix_budget


def _rec(model, seed, m0=60, mand=2, layer=3, call=1, canvas=1):
    g = torch.Generator().manual_seed(seed)
    tiles = m0 + mand
    rows = 128 if model == "dg" else 32
    units = 16 if model != "sdar" else 32
    lm = torch.randn(units, tiles, rows, generator=g, dtype=torch.float64) * 2.5
    lm[:, 0] += 3.0                                                         # sink-like tile 0
    lm[:, 7] += 4.0 * (torch.rand(units, rows, generator=g) > 0.7)          # needles
    lm[3, :, 5:] = -math.inf                                                # dead rows
    bos = lm[:, 0] - 0.3 + 0.1 * torch.randn(units, rows, generator=g, dtype=torch.float64)
    fast = lm + 1e-3 * torch.randn(lm.shape, generator=g, dtype=torch.float64)
    if model == "dg":
        ext = torch.cat([fast, torch.full_like(fast[:, :1], -math.inf)], 1).float()
        k11.bos_phantom_inplace(ext, tiles, bos.float())
        fast = ext.double()
    return dict(kind="snapshot", model=model, layer=layer, canvas=canvas, call=call, length=64 * tiles, m0=m0,
                tiles=tiles, budget=4, lm_fast=fast.float(), lm_exact=lm.float(), bos_logit=bos.float())


@pytest.mark.parametrize("model", ("llada", "dg"))
def test_dual_k_matches_threshold_reference(model):
    rec = _rec(model, 1)
    st = fz.event_state(rec)
    m0, tiles = rec["m0"], rec["tiles"]
    lmf = rec["lm_fast"].double()
    cols = range(m0, tiles + 1) if model == "dg" else range(m0, tiles)
    bos_logit = None if model == "dg" else rec["bos_logit"].double()
    inter = k13.principled_intermediates(lmf, cols, m0, bos_logit=bos_logit)
    for v in fz.VARIANTS:
        for c in fz.CAPS:
            cap = k16.cap_of(c, m0)
            lams = (0.05, 0.2, 0.3, 0.65, 1.5)
            kv = fz.dual_k(st, v, cap, lams)
            s = k16.threshold_scores(inter, v)
            for j, lam in enumerate(lams):
                ref = k16.first_crossing(s[:, :cap], lam, torch.full((s.shape[0],), cap))
                assert torch.equal(kv[:, j], ref), (v, c, lam)


def test_dual_k_equals_production_reference_keep():
    rec = _rec("llada", 2)
    st = fz.event_state(rec)
    m0, tiles = rec["m0"], rec["tiles"]
    for v in ("geo_thr", "naive_topp"):
        cap = k16.cap_of("c64", m0)
        k = fz.dual_k(st, v, cap, (0.3,))[:, 0]
        inter = k13.principled_intermediates(rec["lm_fast"].double(), range(m0, tiles), cap,
                                             bos_logit=rec["bos_logit"].double())
        ku = k16.first_crossing(k16.threshold_scores(inter, v), 0.3, torch.full((k.shape[0],), cap))
        assert torch.equal(k, ku)


@pytest.mark.parametrize("model,kind,value", (("llada", "skip", 0.95), ("llada", "skip", 0.5), ("dg", "tiles", 8),
                                              ("dg", "skip", 0.5)))
def test_primal_replay_matches_principled_reference(model, kind, value):
    rec = _rec(model, 3)
    st = fz.event_state(rec)
    k, cap, B = fz.primal_k(st, kind, value)
    m0, tiles = rec["m0"], rec["tiles"]
    mand = tiles - m0
    expect_B = (min(value, m0) if kind == "tiles" else
                prefix_budget(tiles, mand if model == "dg" else 1, value))
    assert B == expect_B
    quota, pcap = min(m0, B), min(m0, max(3, math.ceil(2 * B)))
    assert cap == pcap
    lmf = rec["lm_fast"].double()
    if model == "dg":
        ids, val = k13.principled_scores_reference(lmf, range(m0, tiles + 1), pcap, "r1_geo_row")
    else:
        ids, val = k13.principled_scores_reference(lmf, range(m0, tiles), pcap, "r1_geo_row",
                                                   bos_logit=rec["bos_logit"].double())
    from experiments import gate1_12_kernels as k12
    keep = k12.commit_reference(ids, val, lmf.shape[0], tiles, range(m0, tiles), lmf.shape[0] * quota)
    assert torch.equal(keep[:, :m0].sum(1).long(), k)
    assert int(k.sum()) == lmf.shape[0] * quota


def test_metrics_monotone_in_lambda():
    st = fz.event_state(_rec("llada", 4))
    k = fz.dual_k(st, "geo_thr", k16.cap_of("c128", st["m0"]), fz.FINE)
    assert (k[:, 1:] <= k[:, :-1]).all()
    m = fz.metrics_for_k(st, k, k16.cap_of("c128", st["m0"]))
    assert (m["kept_opt"][1:] <= m["kept_opt"][:-1]).all()
    assert (m["Rmax"][1:] >= m["Rmax"][:-1] - 1e-12).all()
    # geo k = 0 iff sqrt(R0) <= lambda (sink-protection theorem on the selector's own fast-lse residual)
    assert torch.all(st["Ru"] >= 0) and torch.all(st["Ru"] < 1)


def test_analyze_decide_end_to_end(tmp_path, monkeypatch):
    from experiments import gate1_16_common as g
    cells = {"llada_ruler32k": ("llada", 300, 1), "sdar_ruler32k": ("sdar", 300, 1), "llada_ruler4k": ("llada", 50, 1),
             "llada_humaneval": ("llada", 8, 1), "dg_graphwalks45k": ("dg", 200, 4)}
    specs = []
    for i, (cell, (model, m0, mand)) in enumerate(cells.items()):
        d = tmp_path / cell / "snapshots" / "private"
        d.mkdir(parents=True)
        recs = [_rec(model, 10 * i + j, m0=m0, mand=mand, layer=j % 3, call=(1, 5, 9)[j % 3]) for j in range(3)]
        torch.save(recs, d / "snap_x_000.pt")
        specs.append(f"{cell}={tmp_path / cell}")
    out = tmp_path / "forensic"
    import argparse
    fz.analyze(argparse.Namespace(snap=specs, out=str(out)))
    rows = (out / "threshold_sweep.csv").read_text().splitlines()
    assert len(rows) > 1 and "needle_recall" in rows[0] and "layer_skip_early" in rows[0]
    n_expected = len(cells) * len(fz.CAPS) * (5 * len(fz.GRID) + len(fz.GRID_GEOREN))
    assert len(rows) - 1 == n_expected
    dec = fz.decide(argparse.Namespace(out=str(out)))
    assert dec["promoted"][0] == "geo_thr" and dec["promoted"][-1] == "naive_topp"
    assert dec["primary_cap"] in dec["eligible_caps"] and "f15" not in dec["eligible_caps"]
    assert all(a.startswith("dual:") for a in dec["wave2a_arms"])
    text = (out / "stage0_decision.json").read_text()
    assert not g.forbidden_keys_in(json.loads(text))
