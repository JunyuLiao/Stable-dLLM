"""CPU tests of the Gate 1.16 Stage 3 helpers (real-map batching, rates, amortization)."""
import json
import math

import numpy as np
import pytest
import torch

from experiments import gate1_16_e2e as e


def _event(units, length, layers, seed, mandatory=1):
    gen = torch.Generator().manual_seed(seed)
    T = math.ceil(length / 64)
    m0 = T - mandatory
    out = []
    for l in range(layers):
        keep = torch.rand((units, T), generator=gen) < 0.1
        keep[:, m0:] = True
        out.append(dict(layer=l, length=length, m0=m0, budget=8, cap=16, floor=0, kind="full", keep=keep))
    return out


def test_place_keeps_own_prefix_and_mandatory():
    keep = torch.zeros((4, 10), dtype=torch.bool)
    keep[:, 2] = True
    keep[:, 9] = True
    out = e.place(keep, 9, 11, 12)
    assert out.shape == (4, 12)
    assert out[:, 2].all() and out[:, 11].all()
    assert not out[:, 9:11].any()
    assert int(out[:, :11].sum()) == int(keep[:, :9].sum())
    with pytest.raises(AssertionError):
        e.place(keep, 12, 11, 12)


def test_ragged_batch_common_requests_longest_first(tmp_path):
    events = {}
    for arm, shift in (("primal", 0), ("dual", 100)):
        ev = {}
        for i, length in enumerate((33000, 33500, 32900)):
            ev[f"{i:03d}"] = dict(length=length, m0=math.ceil(length / 64) - 1,
                                  maps=[m["keep"] for m in _event(16, length, 3, shift + i)])
        events[arm] = ev
    events["dual"].pop("002")                                  # only 000 / 001 are common
    maps, meta = e.ragged_batch(events, 4, 3)
    assert meta["requests"] == ["001", "000", "001", "000"]
    assert meta["layer_shift"] == [0, 0, 1, 1]
    T = math.ceil(33500 / 64)
    assert meta["tiles"] == T and meta["m0"] == T - 1 and meta["length"] == 33500
    for arm in ("primal", "dual"):
        assert len(maps[arm]) == 3
        for l, m in enumerate(maps[arm]):
            assert m.shape == (64, T)
            assert m[:, T - 1].all()
            # batch element 0 = request 001 layer l; element 2 = request 001 layer l + 1
            src = events[arm]["001"]
            assert torch.equal(m[:16, :src["m0"]], src["maps"][l][:, :src["m0"]])
            assert torch.equal(m[32:48, :src["m0"]], src["maps"][(l + 1) % 3][:, :src["m0"]])
            short = events[arm]["000"]
            assert not m[16:32, short["m0"]:T - 1].any()
    assert 0 < meta["length_spread"] < 0.02


def test_first_events_requires_complete_event(tmp_path):
    priv = tmp_path / "arm" / "private"
    priv.mkdir(parents=True)
    torch.save(_event(16, 33000, 20, 1), priv / "masks_000.pt")
    torch.save(_event(16, 33000, 20, 2)[:12], priv / "masks_001.pt")     # truncated: skipped
    ev = e.first_events(tmp_path / "arm", 20)
    assert list(ev) == ["000"] and len(ev["000"]["maps"]) == 20
    with pytest.raises(FileNotFoundError):
        e.first_events(tmp_path / "arm", 36)
    # DG: masks keyed by item id with GLOBAL layer numbers
    dg = _event(32, 44988, 5, 3, mandatory=5)
    for l, m in zip((5, 11, 17, 23, 29), dg):
        m["layer"] = l
    torch.save(dg + dg, priv / "masks_gw-600.pt")
    assert "gw-600" in e.first_events(tmp_path / "arm", 5)


def test_rates_llada_and_sdar(tmp_path):
    (tmp_path / "llada").mkdir()
    (tmp_path / "llada" / "audit.jsonl").write_text("\n".join(json.dumps(dict(counts=dict(
        refresh_layer_calls=r, denoise_layer_calls=n, denoising_forwards=f, canvases=c)))
        for r, n, f, c in ((220, 800, 40, 4), (100, 400, 20, 2))))
    r = e.rates(tmp_path / "llada", "llada")
    assert r["f"] == pytest.approx(320 / 1200) and r["calls_per_canvas"] == pytest.approx(10.0)
    assert r["leaf"] == "llada"
    (tmp_path / "sdar").mkdir()
    (tmp_path / "sdar" / "records.jsonl").write_text(json.dumps(dict(
        N=12, C=3, accounting=dict(refresh_layer_calls=144, denoise_layer_calls=432))))
    r = e.rates(tmp_path / "sdar", "sdar")
    assert r["f"] == pytest.approx(1 / 3) and r["calls_per_canvas"] == 4.0 and r["requests"] == 1


def test_amortize_and_summarize():
    s = {"h0": [10., 10., 10.], "r0": [30., 30., 30.], "h1": [20., 20., 20.], "r1": [40., 40., 40.],
         "c": [8., 8., 8.], "d": [100., 100., 100.]}
    a0 = e.amortize(s, "h0", "r0", 0.25, "c", 4.)
    assert np.allclose(a0, 0.75 * 10 + 0.25 * 30 + 2)
    a1 = e.amortize(s, "h1", "r1", 0.25)
    out = e.summarize({"dual": [a0, a1], "dense": [np.asarray(s["d"])] * 2}, ["dense"])
    assert out["dual"]["module_us"] == pytest.approx(17 + 25)
    assert out["dual"]["layer_us_min"] == pytest.approx(17) and out["dual"]["layer_us_max"] == pytest.approx(25)
    assert out["dual"]["ratio_vs_dense"]["ratio"] == pytest.approx(42 / 200)
    assert "ratio_vs_dense" not in out["dense"]


def test_map_stats():
    m = torch.zeros((4, 11), dtype=torch.bool)
    m[:2, :5] = True
    m[:, 10] = True
    st = e.map_stats([m, m], 10, 5)
    assert st["kept_optional_per_unit_mean"] == pytest.approx(2.5)
    assert st["optional_skip"] == pytest.approx(0.75)
    assert st["cap_hit_rate"] == pytest.approx(0.5)


def test_replicate_rows_are_batch_times_units_per_request():
    base = {"a": torch.rand(16, 9) > .5}
    for batch in (1, 4, 8):
        for per_req in (16, 32):
            maps = e.replicate(base, per_req, batch, 3)["a"]
            assert len(maps) == 3 and all(m.shape == (batch * per_req, 9) for m in maps)
            assert sorted(maps[0][:16].sum(1).tolist()) == sorted(base["a"].sum(1).tolist())
    with pytest.raises(ValueError):
        e.replicate(base, 24, 1, 1)
