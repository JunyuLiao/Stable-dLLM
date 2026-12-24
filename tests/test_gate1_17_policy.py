"""Gate 1.17 policy tests (CPU): cond arm grammar, the cond refresh equals ``cond_reference`` on the frozen fast-lse
discovery (LLaDA layout with exact bos_subtract), the Primal ``geo:2:disc=fast`` path through ``Policy117`` is
bit-identical to ``Policy113``, and the Gate 1.16 per-layer / per-call instrumentation is kept."""
import pytest
import torch

from experiments import gate1_13_kernels as k13
from experiments import gate1_13_policy as p13
from experiments import gate1_16_policy as p16
from experiments import gate1_17_kernels as k17
from experiments import gate1_17_policy as p17


def test_parse_cond_arms():
    a = p17.parse_arm117("cond:rel:0.50:c128")
    assert a.is_cond and a.is_dual and a.mode == "rel_topp" and a.lam == 0.5 and a.caplaw == "c128"
    assert a.disc == "fast" and a.bos is True
    assert a.event(1) == "full" and a.event(2) is None and a.event(5) == "full"
    b = p17.parse_arm117("cond:damp:0.65:sq4")
    assert b.mode == "rel_damp" and b.caplaw == "sq4"
    assert p17.parse_arm117("cond:damp:0.8:c128:bos=0").bos is False
    for bad in ("cond:rel:0.5", "cond:geo:0.5:c128", "cond:rel:0.5:c999", "cond:rel:0.5:c64:x=1",
                "dual:rel:0.5:c128"):
        with pytest.raises(KeyError):
            p17.parse_arm117(bad)
    assert isinstance(p17.parse_any("cond:rel:0.4:c128"), p17.Arm117)
    assert not isinstance(p17.parse_any("geo:2:disc=fast"), p17.Arm117)
    assert isinstance(p17.parse_any("dual:geo:0.37:sq4"), p16.Arm116)
    d = b.describe()
    assert d["gate"] == "1.17" and d["budget_free"] and d["floor_used"] == 0 and d["cummin_used"] is False
    assert d["extra_constants"] == 1 and abs(d["zero_tile_cutoff_r0"] - 0.65 / 0.35 * 0.01) < 1e-12
    assert a.describe()["zero_tile_cutoff_r0"] is None


def _llada(seed=0, prefix_tiles=40):
    g = torch.Generator().manual_seed(seed)
    length = 64 * prefix_tiles + 32
    q = (torch.randn(16, 32, 128, generator=g) * 0.4).to(torch.bfloat16)
    k = (torch.randn(4, length, 128, generator=g) * 0.4).to(torch.bfloat16)
    k[:, 0] *= 4                                                           # a strong BOS key
    tiles = (length + 63) // 64
    return q, k, length, range(prefix_tiles, tiles), tiles


@pytest.mark.parametrize("name", ("cond:rel:0.50:c128", "cond:damp:0.50:c128", "cond:rel:0.65:sq4",
                                  "cond:damp:0.40:c64"))
def test_cond_refresh_matches_reference(name):
    k13.FAST_NUMERICS.update(split=0, deg=3)
    q, k, length, must, tiles = _llada()
    arm = p17.parse_arm117(name)
    pol = p17.Policy117(arm, kv_heads=4)
    pol.reset_request()
    pol.new_canvas()
    pol.event(3, 1)
    keep = pol.refresh19(3, q, k, length, must, 5, 128 ** -0.5, discover=None)
    f8 = k13.k10.FP8Keys(4, length + 2048, 128, "cpu")
    f8.extend(k, 64 * must.start)
    lm = k13.llada_fast_lse_reference(q, k, f8.buf, f8.chan, 128 ** -0.5, must.start, length).contiguous()
    ref = k17.cond_reference(lm, must, k17.cap_of(arm.caplaw, must.start), arm.lam, mode=arm.mode, tiles=tiles,
                             mandatory_tiles=must, bos=True, q=q, k=k, scale=128 ** -0.5, units_per_kv=4)
    assert torch.equal(keep, ref)
    s = pol.stats.summary()
    assert s["events"]["full"] == 1 and "3" in s["layer_profile"] and "c1" in s["call_profile"]
    prof = s["layer_profile"]["3"]
    assert prof["optional"] == 16 * must.start
    assert abs(prof["optional_skip"] - (1 - float(keep[:, :must.start].sum()) / (16 * must.start))) < 1e-12


def test_rel_topp_policy_equals_gate116_rel_arm():
    k13.FAST_NUMERICS.update(split=0, deg=3)
    q, k, length, must, tiles = _llada(seed=2)
    a = p17.Policy117(p17.parse_arm117("cond:rel:0.50:c128"), kv_heads=4)
    b = p16.Policy116(p16.parse_arm116("dual:rel:0.50:c128"), kv_heads=4)
    for pol in (a, b):
        pol.reset_request()
        pol.new_canvas()
    ka = a.refresh19(1, q, k, length, must, 5, 128 ** -0.5, discover=None)
    kb = b.refresh19(1, q, k, length, must, 5, 128 ** -0.5, discover=None)
    assert torch.equal(ka, kb)


def test_primal_path_unchanged():
    k13.FAST_NUMERICS.update(split=0, deg=3)
    q, k, length, must, tiles = _llada(seed=4)
    arm = p13.parse_arm113("geo:2:disc=fast")
    a = p17.Policy117(arm, kv_heads=4)
    b = p13.Policy113(arm, kv_heads=4)
    for pol in (a, b):
        pol.reset_request()
        pol.new_canvas()
    ka = a.refresh19(0, q, k, length, must, 6, 128 ** -0.5, discover=None)
    kb = b.refresh19(0, q, k, length, must, 6, 128 ** -0.5, discover=None)
    assert torch.equal(ka, kb)
    assert "layer_profile" in a.stats.summary()
