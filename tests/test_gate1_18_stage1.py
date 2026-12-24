"""CPU tests of the Gate 1.18 Stage 1 helpers: real-map loading from Stage 0 capture records, ragged batching,
skew maps, unique-byte accounting, packed map round trip and the G1.4 verdict logic."""
import argparse

import torch

from experiments import gate1_18_screen as sc
from experiments import gate1_18_stage1 as s1


def fake_capture(root, model="llada", items=3, heads=16):
    snap = root / "cap" / "snapshots" / "private"
    snap.mkdir(parents=True)
    layers = s1.GEOM[model]["layers"]
    g = torch.Generator().manual_seed(0)
    for it in range(items):
        tiles = 40 + it
        m0 = tiles - 1
        recs = []
        for layer in range(layers):
            maps = {"primal": torch.rand((1, heads, m0), generator=g) < .2,
                    "primal_uncapped": torch.rand((1, heads, m0), generator=g) < .2,
                    "rce_gqa": torch.rand((len(sc.LAM), heads, m0), generator=g) < .3,
                    "rce_head": torch.rand((len(sc.LAM), heads, m0), generator=g) < .3}
            recs.append(dict(t=0, call=1, canvas=1, layer=layer, m0=m0, tiles=tiles, length=64 * tiles - 7,
                             maps={n: sc.pack_map(v) for n, v in maps.items()}))
            recs.append(dict(t=1, call=2, canvas=1, layer=layer, m0=m0, tiles=tiles, length=64 * tiles - 7))
        torch.save(dict(records=recs, probes=[], item=f"i{it}", task="niah"), snap / f"ev_{model}_cal_{it:03d}.pt")
    return root / "cap"


def test_pack_roundtrip():
    x = torch.rand((3, 5, 77)) < .4
    assert torch.equal(sc.unpack_map(sc.pack_map(x)), x)


def test_capture_events_and_batch(tmp_path):
    cap = fake_capture(tmp_path)
    decision = dict(winner="rce_gqa", winner_lambda={"llada": 0.016})
    ev = s1.capture_events("llada", [cap], decision)
    assert set(ev) == {"primal", "primal_uncapped", "rce_gqa@0.016"}
    for a in ev:
        assert len(ev[a]) == 3
        e = next(iter(ev[a].values()))
        assert len(e["maps"]) == 20 and e["maps"][0].shape[0] == 16
        assert bool(e["maps"][0][:, e["m0"]:].all())
    maps, meta = s1.batch_maps(ev, 4, 20)
    assert maps["primal"][0].shape == (64, meta["tiles"])
    assert meta["distinct_requests"] == 3


def test_load_maps_no_winner(tmp_path):
    cap = fake_capture(tmp_path)
    args = argparse.Namespace(decision=None, captures=[cap], leaf=[])
    ev, dec = s1.load_maps(args, "llada")
    assert dec is None and set(ev) == {"primal", "primal_uncapped"}


def test_skew_map_fixed_sum():
    g = torch.Generator().manual_seed(1)
    sums = []
    for s in s1.SKEWS:
        keep = s1.skew_map(2, 16, 4, 101, 5, s, g)
        opt = keep[:, :100].sum(1)
        assert int(opt[0]) == min(100, 5 * s)
        sums.append(int(opt[:16].sum()))
        assert bool(keep[:, 100:].all())
    assert max(sums) - min(sums) <= 16                         # rounding of the light heads only


def test_unique_bytes():
    keep = torch.zeros((8, 10), dtype=torch.bool)
    keep[0, 2] = keep[1, 2] = keep[2, 3] = True
    keep[4:, 9] = True
    b = s1.unique_bytes(keep, 4, 640)
    assert b == 3 * 64 * 128 * 4 + 2 * 8 * 32 * 128 * 2


def test_g14_verdict():
    def cell(model, batch, em, pf):
        w = "rce_gqa@0.016|balanced"
        return {f"{model}_{batch}x32768": dict(
            module_us={w: 1., "primal|folded": 1., "em2b": 1.},
            ratios={f"{w}__vs__em2b": dict(ratio=em, upper95=em + .01),
                    f"{w}__vs__primal|folded": dict(ratio=pf, upper95=pf + .01)},
            held_ratios={"primal|balanced__vs__primal|folded": dict(ratio=.9, upper95=.95)})}
    cells = {**cell("sdar", 1, .95, .9), **cell("sdar", 8, 1.2, .9), **cell("llada", 8, 1.2, .95)}
    v = s1.g14_verdict(dict(cells=cells), dict(winner="rce_gqa"))
    assert v["pass_g14"] and v["c2_beats_folded"]
    cells2 = {**cell("sdar", 1, 1.05, .9), **cell("sdar", 8, 1.2, .9), **cell("llada", 8, 1.2, .95)}
    assert not s1.g14_verdict(dict(cells=cells2), dict(winner="rce_gqa"))["pass_g14"]
    assert s1.g14_verdict(dict(cells=cells), None)["pass_g14"] is None
