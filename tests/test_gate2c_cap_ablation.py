"""Tests of the Gate 2C (D-078) per-head cap sensitivity ablation (``experiments/gate2c_cap_ablation.py``).

CPU: cap rules, bitwise selection vs ``gate1_13_kernels.principled_reference`` for all five caps (incl. ``cap_inf =
m0 = 511`` and U in {16, 32}), exact budget conservation, ``cap_2b`` through the frozen ``Policy3.refresh19``
verbatim, diagnostics and privacy writers. CUDA (``-m cuda``): the device path (``gate3_kernels.select_principled_fast``
and the frozen ``gate1_13_kernels.select_principled``) bitwise vs the FP64 reference and vs the exact commit of the
device priorities on the same geometries.
"""
import json
import math

import pytest
import torch

from experiments import gate1_10_kernels as k10
from experiments import gate1_12_kernels as k12
from experiments import gate1_13_kernels as k13
from experiments import gate1_13_policy as p13
from experiments import gate2c_cap_ablation as g
from experiments.gate1_bvsa_selectors import prefix_budget

CUDA = torch.cuda.is_available()
SCALE = 128 ** -0.5
GEOMS = ((16, 4, 512), (32, 8, 512), (16, 4, 490), (32, 8, 483))       # (U, KV, tiles): m0 = tiles - 1 (511 ... 482)


def _inputs(seed, U, KV, tiles, R=32, D=32, device="cpu"):
    """Synthetic skewed log masses: a few heads concentrate their optional mass on many tiles (cap-binding), others
    are diffuse, tile 0 is BOS-heavy; q / k drive the exact token-0 probability (bos = True)."""
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn((U, R, D), generator=gen)
    k = torch.randn((KV, tiles * 64 - 17, D), generator=gen)
    lm = torch.randn((U, tiles, R), generator=gen) * 2.0
    lm[:, 0] += 3.0
    for h in range(U):                                            # sharp heads: a handful of tiles hold the mass
        n = min(6, tiles - 1)
        cols = torch.randperm(tiles - 1, generator=gen)[:n]
        lm[h, cols] += 10.0
    hot = torch.randperm(U, generator=gen)[: max(2, U // 8)]
    lm[hot] = torch.randn(lm[hot].shape, generator=gen) * 0.1      # diffuse heads: need many tiles (cap-binding)
    t = (q, k, lm.float().contiguous())
    return tuple(x.to(device) for x in t)


def _arm():
    return p13.parse_arm113(g.PRIMAL)


# ------------------------------------------------------------------------------------------------ cap rules
@pytest.mark.parametrize("tiles", [8, 40, 483, 490, 500, 512, 1000])
def test_cap_plan_matches_closed_form_and_frozen_cap2b(tiles):
    m0 = tiles - 1
    B = prefix_budget(tiles, 1, g.SKIP)
    arm = _arm()
    frozen = p13.plan(arm, B, m0)
    for label in g.CAPS:
        quota, cap, floor = g.cap_plan(label, arm, B, m0)
        assert floor == 0 and quota == frozen[0] == min(m0, math.ceil(B - 1e-9))
        assert cap == g.cap_value(label, B, m0)
    assert g.cap_plan("cap_2b", arm, B, m0) == frozen
    assert g.cap_plan("cap_1b", arm, B, m0)[1] == frozen[0]
    assert g.cap_plan("cap_inf", arm, B, m0)[1] == m0
    caps = [g.cap_plan(a, arm, B, m0)[1] for a in g.CAPS]
    assert caps == sorted(caps)                                  # monotone in the multiplier


def test_cap_values_at_32k():
    # tiles 490: B = 24 -> 24 / 48 / 72 / 96 / 489
    assert [g.cap_value(a, 24, 489) for a in g.CAPS] == [24, 48, 72, 96, 489]
    assert g.cap_value("cap_3b", 0.5, 10) == 3                   # the max(3, .) floor of the frozen rule
    with pytest.raises(KeyError):
        g.cap_plan("cap_5b", _arm(), 24, 489)


# ------------------------------------------------------------------------------------------------ selection (CPU)
@pytest.mark.parametrize("U,KV,tiles", GEOMS)
@pytest.mark.parametrize("label", g.CAPS)
def test_select_cap_bitwise_reference_and_budget(U, KV, tiles, label):
    q, k, lm = _inputs(7 + tiles + U, U, KV, tiles)
    m0 = tiles - 1
    mand = range(m0, tiles)
    B = prefix_budget(tiles, 1, g.SKIP)
    quota, cap, _ = g.cap_plan(label, _arm(), B, m0)
    keep = g.select_cap(lm.clone(), q, k, SCALE, mand, cap, quota, tiles)
    ref = k13.principled_reference(lm.clone(), mand, cap, U * quota, form="r1_geo_row", tiles=tiles,
                                   mandatory_tiles=mand, bos=True, q=q, k=k, scale=SCALE, units_per_kv=U // KV)
    assert torch.equal(keep, ref)
    counts = keep[:, :m0].sum(1)
    assert int(counts.sum()) == U * quota                        # exact layer budget K = U * quota
    assert int(counts.max()) <= cap
    assert bool(keep[:, m0:].all())
    if label == "cap_1b":
        assert bool((counts == quota).all())                     # uniform
    st = g.head_alloc_stats(keep, m0, cap, quota)
    assert st["budget_ok"] and st["cap_ok"] and st["U"] == U


@pytest.mark.parametrize("U,KV,tiles", GEOMS[:2])
def test_caps_change_allocation_and_relax_monotonically(U, KV, tiles):
    q, k, lm = _inputs(3, U, KV, tiles)
    m0 = tiles - 1
    mand = range(m0, tiles)
    B = prefix_budget(tiles, 1, g.SKIP)
    keeps, maxes = {}, []
    for label in g.CAPS:
        quota, cap, _ = g.cap_plan(label, _arm(), B, m0)
        keeps[label] = g.select_cap(lm.clone(), q, k, SCALE, mand, cap, quota, tiles)
        maxes.append(int(keeps[label][:, :m0].sum(1).max()))
    assert maxes == sorted(maxes) and maxes[-1] > maxes[1]       # the hot heads use the relaxed caps
    assert not torch.equal(keeps["cap_1b"], keeps["cap_2b"])
    assert not torch.equal(keeps["cap_2b"], keeps["cap_inf"])


def test_cap_inf_is_uncapped_global_topk():
    """With c_h = m0 the selection is the global top-K of the per-unit priorities (no per-unit limit binds)."""
    U, KV, tiles = 16, 4, 512
    q, k, lm = _inputs(11, U, KV, tiles)
    m0 = tiles - 1
    mand = range(m0, tiles)
    B = prefix_budget(tiles, 1, g.SKIP)
    quota, cap, _ = g.cap_plan("cap_inf", _arm(), B, m0)
    bos_logit = k12.bos_logit_reference(q, k, SCALE, U // KV)
    ids, val = k13.principled_scores_reference(lm, mand, cap, "r1_geo_row", bos_logit=bos_logit)
    flat = val.reshape(-1)
    kth = flat.topk(U * quota).values[-1]
    keep = g.select_cap(lm.clone(), q, k, SCALE, mand, cap, quota, tiles)
    counts = keep[:, :m0].sum(1)
    assert int(counts.sum()) == U * quota
    assert int((val > kth).sum()) <= U * quota <= int((val >= kth).sum())


# ------------------------------------------------------------------------------------------------ policy (CPU)
class _FakeDiscovery:
    def __init__(self, lm):
        self.lm = lm

    def __call__(self, layer, q, k, length, m0, scale):
        return self.lm.clone()


def _policy(cls, lm):
    pol = cls(_arm(), kv_heads=4, record_masks=0)
    pol.principled_discovery = _FakeDiscovery(lm)
    return pol


@pytest.fixture(scope="module")
def policy3():
    from experiments import gate2a1_longbench_runner as r21
    return r21.make_policy3()


@pytest.mark.parametrize("label", g.CAPS)
def test_cap_policy_refresh(policy3, label):
    U, KV, tiles = 16, 4, 490
    q, k, lm = _inputs(5, U, KV, tiles)
    length = tiles * 64 - 17
    m0 = tiles - 1
    mand = range(m0, tiles)
    B = prefix_budget(tiles, 1, g.SKIP)
    cls = g.make_cap_policy(policy3, label)
    assert issubclass(cls, policy3) and cls.__name__ == f"CapPolicy_{label}"
    pol = _policy(cls, lm)
    keep = pol.refresh19(0, q, k[:, :length], length, mand, B, SCALE, discover=None)
    quota, cap, _ = g.cap_plan(label, _arm(), B, m0)
    ref = k13.principled_reference(lm.clone(), mand, cap, U * quota, form="r1_geo_row", tiles=tiles,
                                   mandatory_tiles=mand, bos=True, q=q, k=k[:, :length], scale=SCALE, units_per_kv=4)
    assert torch.equal(keep, ref)
    assert len(pol.cap_diag) == 1 and pol.cap_diag[0]["cap"] == cap and pol.cap_diag[0]["budget_ok"]
    assert pol.stats.optional[-1][3] == cap                      # frozen _record accounting carries the arm's cap
    if label == "cap_2b":                                        # the frozen Policy3 route, verbatim
        frozen = _policy(policy3, lm).refresh19(0, q, k[:, :length], length, mand, B, SCALE, discover=None)
        assert torch.equal(keep, frozen)


def test_cap_policy_rejects_non_primal_arm(policy3):
    cls = g.make_cap_policy(policy3, "cap_3b")
    pol = cls(p13.parse_arm113("geo:3:disc=fast"), kv_heads=4, record_masks=0)
    q, k, lm = _inputs(1, 16, 4, 40)
    pol.principled_discovery = _FakeDiscovery(lm)
    with pytest.raises(AssertionError):
        pol.refresh19(0, q, k, 40 * 64 - 17, range(39, 40), 2, SCALE, discover=None)


# ------------------------------------------------------------------------------------------------ diagnostics
def test_head_alloc_stats_hand_example():
    keep = torch.zeros((4, 11), dtype=torch.bool)
    keep[:, 10] = True                                           # mandatory
    keep[0, :6] = True                                           # k = 6 (= cap)
    keep[1, :2] = True                                           # k = 2
    keep[3, :0] = True                                           # k = 0 (heads 2, 3)
    st = g.head_alloc_stats(keep, 10, 6, 2)
    assert st["total"] == 8 and st["budget_ok"] and st["cap_ok"]
    assert st["cap_hits"] == 1 and st["zeros"] == 2 and st["max_over_mean"] == pytest.approx(3.0)
    assert st["gini"] == pytest.approx(g.gini([6, 2, 0, 0]))
    s = g.summarize_diag([st, dict(st, cap_hits=0, zeros=0, max_over_mean=1.0, gini=0.0)])
    assert s["cap_hit_frac"] == pytest.approx(1 / 8) and s["zero_opt_head_frac"] == pytest.approx(2 / 8)
    assert s["head_max_over_mean_mean"] == pytest.approx(2.0) and s["budget_violations"] == 0


def test_gini_and_quantile():
    assert g.gini([3, 3, 3, 3]) == 0.0
    assert g.gini([0, 0, 0, 8]) == pytest.approx(0.75)
    assert g.gini([]) == 0.0
    assert g.quantile([1, 2, 3, 4, 5], 0.95) == pytest.approx(4.8)
    import numpy as np
    v = list(np.random.default_rng(0).random(37))
    assert g.quantile(v, 0.95) == pytest.approx(float(np.quantile(v, 0.95)))
    assert g.summarize_diag([])["cap_hit_frac"] is None


# ------------------------------------------------------------------------------------------------ guards / io
@pytest.mark.parametrize("name", ["ruler4k_unseen", "gw90k_parents", "aime26", "ruler128k_unseen"])
def test_sealed_guard_refuses(name):
    with pytest.raises(SystemExit):
        g.sealed_guard(name)


def test_cohort_allowed():
    assert g.sealed_guard("ruler32k_unseen", "sdar", "results/gate2c_cap_ablation_20261218/runs/attempt001")


def test_public_writer_refuses_raw_fields(tmp_path):
    with pytest.raises(ValueError):
        g.write_public(tmp_path / "x.json", dict(tokens=[1, 2]))
    with pytest.raises(ValueError):
        g.append_public(tmp_path / "x.jsonl", dict(text="abc"))
    g.write_public(tmp_path / "ok.json", dict(score=1.0, item_key="ab"))
    assert json.loads((tmp_path / "ok.json").read_text())["score"] == 1.0


def test_frozen_paths_cover_handoff_list():
    paths = g.frozen_paths()
    for p in ("experiments/gate1_10_policy.py", "experiments/gate1_13_policy.py", "experiments/gate1_13_kernels.py",
              "experiments/gate3_kernels.py", "experiments/gate1_15_sota.py", "Global_Supervisor",
              "results/gate2a2_ruler_long_20261214"):
        assert p in paths
    assert not any(p.startswith("results/gate2c_") for p in paths)


# ------------------------------------------------------------------------------------------------ CUDA
@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("U,KV,tiles", GEOMS)
@pytest.mark.parametrize("label", g.CAPS)
@pytest.mark.parametrize("seed", [0, 1])
def test_cuda_select_cap_bitwise(U, KV, tiles, label, seed):
    from experiments import gate1_14_common as g14
    from experiments import gate2a1_common as g21
    from experiments import gate3_kernels as k3
    k13.install_adoption(g14.FAST_LSE_ADOPTION)
    k3.install_selector_adoption(g21.G3_SELECTOR_ADOPTION)
    q, k, lm = _inputs(seed * 100 + tiles + U, U, KV, tiles)
    m0 = tiles - 1
    mand = range(m0, tiles)
    B = prefix_budget(tiles, 1, g.SKIP)
    quota, cap, _ = g.cap_plan(label, _arm(), B, m0)
    qc, kc, lmc = q.cuda(), k.cuda(), lm.cuda()
    work = k10.FloorWorkspace(U, tiles, 32, cap, tiles, "cuda")
    dev = g.select_cap(lmc.clone(), qc, kc, SCALE, mand, cap, quota, tiles, workspace=work).clone()
    kw = dict(form="r1_geo_row", tiles=tiles, mandatory_tiles=mand, bos=True, scale=SCALE, units_per_kv=U // KV)
    w2 = k10.FloorWorkspace(U, tiles, 32, cap, tiles, "cuda")
    frozen = k13.select_principled(lmc.clone(), mand, cap, U * quota, workspace=w2, q=qc, k=kc, **kw).clone()
    assert torch.equal(dev, frozen)                              # fast commit == frozen selector
    own = k12.commit_reference(work.ids[:, :cap].long().cpu(), work.rmat[:, :cap].cpu(), U, tiles, mand, U * quota)
    assert torch.equal(dev.cpu(), own)                           # exact commit of the device priorities
    ref = k13.principled_reference(lm.clone(), mand, cap, U * quota, q=q, k=k, **kw)
    assert torch.equal(dev.cpu(), ref)                           # bitwise vs the FP64 reference
    counts = dev[:, :m0].sum(1)
    assert int(counts.sum()) == U * quota and int(counts.max()) <= cap
