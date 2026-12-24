"""Gate 1.16 policy tests (CPU): dual arm grammar, the dual refresh equals ``threshold_reference`` on the frozen
fast-lse discovery, the Primal ``geo:2:disc=fast`` path through ``Policy116`` is bit-identical to ``Policy113``, and
the per-layer / per-call instrumentation."""
import pytest
import torch

from experiments import gate1_13_kernels as k13
from experiments import gate1_13_policy as p13
from experiments import gate1_16_kernels as k16
from experiments import gate1_16_policy as p16


def test_parse_dual_arms():
    a = p16.parse_arm116("dual:geo:0.30:c128")
    assert a.is_dual and a.mode == "geo_thr" and a.lam == 0.3 and a.caplaw == "c128" and a.disc == "fast"
    assert a.event(1) == "full" and a.event(2) is None and a.event(5) == "full"
    assert p16.parse_arm116("dual:naive:0.2:sq4").mode == "naive_topp"
    assert p16.parse_arm116("dual:l4:0.25:f15:bos=0").bos is False
    for bad in ("dual:geo:0.3", "dual:foo:0.3:c64", "dual:geo:0.3:c999", "dual:geo:0.3:c64:x=1"):
        with pytest.raises(KeyError):
            p16.parse_arm116(bad)
    assert not p16.parse_any("geo:2:disc=fast").__class__.__name__ == "Arm116"
    d = a.describe()
    assert d["budget_free"] and d["floor_used"] == 0 and d["cummin_used"] is False


def _llada(seed=0, prefix_tiles=40):
    g = torch.Generator().manual_seed(seed)
    length = 64 * prefix_tiles + 32
    q = (torch.randn(16, 32, 128, generator=g) * 0.4).to(torch.bfloat16)
    k = (torch.randn(4, length, 128, generator=g) * 0.4).to(torch.bfloat16)
    k[:, 0] *= 4                                                           # a strong BOS key
    tiles = (length + 63) // 64
    return q, k, length, range(prefix_tiles, tiles), tiles


@pytest.mark.parametrize("name", ("dual:geo:0.30:c128", "dual:naive:0.20:c64", "dual:l4:0.25:sq4"))
def test_dual_refresh_matches_reference(name):
    k13.FAST_NUMERICS.update(split=0, deg=3)
    q, k, length, must, tiles = _llada()
    arm = p16.parse_arm116(name)
    pol = p16.Policy116(arm, kv_heads=4)
    pol.reset_request()
    pol.new_canvas()
    pol.event(3, 1)
    keep = pol.refresh19(3, q, k, length, must, 5, 128 ** -0.5, discover=None)
    f8 = k13.k10.FP8Keys(4, length + 2048, 128, "cpu")
    f8.extend(k, 64 * must.start)
    lm = k13.llada_fast_lse_reference(q, k, f8.buf, f8.chan, 128 ** -0.5, must.start, length).contiguous()
    ref = k16.threshold_reference(lm, must, k16.cap_of(arm.caplaw, must.start), arm.lam, mode=arm.mode, tiles=tiles,
                                  mandatory_tiles=must, bos=True, q=q, k=k, scale=128 ** -0.5, units_per_kv=4)
    assert torch.equal(keep, ref)
    s = pol.stats.summary()
    assert s["events"]["full"] == 1 and "3" in s["layer_profile"] and "c1" in s["call_profile"]
    prof = s["layer_profile"]["3"]
    assert prof["optional"] == 16 * must.start
    assert abs(prof["optional_skip"] - (1 - float(keep[:, :must.start].sum()) / (16 * must.start))) < 1e-12


def test_primal_path_unchanged():
    k13.FAST_NUMERICS.update(split=0, deg=3)
    q, k, length, must, tiles = _llada(seed=4)
    arm = p13.parse_arm113("geo:2:disc=fast")
    a = p16.Policy116(arm, kv_heads=4)
    b = p13.Policy113(arm, kv_heads=4)
    for pol in (a, b):
        pol.reset_request()
        pol.new_canvas()
    ka = a.refresh19(0, q, k, length, must, 6, 128 ** -0.5, discover=None)
    kb = b.refresh19(0, q, k, length, must, 6, 128 ** -0.5, discover=None)
    assert torch.equal(ka, kb)
    assert "layer_profile" in a.stats.summary()
