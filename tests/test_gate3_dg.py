"""Gate 3 Stage 2: DiffusionGemma ``ResidentPagedFA4`` and the exposed-cohort serving rules.

CPU tests: the deterministic GW-45K / GW-90K subset rules, the GW-90K pilot guard (no overlap with the untouched
reserve; the reserve manifest is never opened) and the all-kept policy schedule. CUDA tests (pinned interpreter +
overlay with vLLM / FA4, inside the lease): the resident page-list builder reproduces ``make_lists`` +
``_page_lists`` entry for entry, and the resident consumer is bitwise equal to the inherited ``tail.paged_fa4`` +
``bos_merge_v2`` chain (partial canvases ``n < 256``, ``L % 64 != 0``, tile 0 kept / dropped) with 0 held-call
allocations.
"""
import json
import math
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
CUDA = torch.cuda.is_available()
G113 = REPO / ("results/gate1_13_principled_alloc_fast_lse_20261208/stage3_full_verify/attempt001/"
               "dg_graphwalks45k_64/geo_2_disc-fast")
PILOT = REPO / "results/diffusiongemma_graphwalks_global_20261121/attempt012/pilot/dense_full_fix51994"


def _e2e():
    return pytest.importorskip("experiments.gate3_dg_e2e")


def test_gw45k_subset_rule_reproduces():
    e = _e2e()
    if not G113.exists():
        pytest.skip("Gate 1.13 exposed audit records not present")
    recs = [json.loads(p.read_text()) for p in sorted(G113.glob("gw-*_audit.json"))]
    assert len(recs) == 15
    normal = sorted((r for r in recs if r["finish_reason"] != "length"), key=lambda r: (r["T"], r["id"]))
    groups = [normal[:4], normal[4:8], normal[8:]]
    picks = [g[len(g) // 2]["id"] for g in groups]
    runaway = sorted((r for r in recs if r["finish_reason"] == "length"), key=lambda r: r["counts"]["N"])
    picks += [runaway[0]["id"], runaway[-1]["id"]]
    assert tuple(picks) == e.GW45K_IDS


def test_gw90k_subset_rule_and_guard():
    e = _e2e()
    from experiments import gate3_common as g3
    if not (PILOT / "attempt001").exists():
        pytest.skip("GW-90K pilot records not present")
    recs = sorted((json.loads(p.read_text()) for p in (PILOT / "attempt001").glob("gw-*_audit.json")),
                  key=lambda r: (r["counts"]["N"], r["id"]))
    assert len(recs) == 12
    picks = tuple(recs[round(q * 11)]["id"] for q in (0.25, 0.5, 0.75))
    assert picks == e.GW90K_IDS
    receipt = g3.gw90k_pilot_guard(list(e.GW90K_IDS))
    assert receipt["overlap_with_untouched"] == 0 and receipt["inventory_untouched"] == 26
    with pytest.raises(SystemExit):
        g3.gw90k_pilot_guard(["gw-999"])


def test_allkept_schedule_matches_principled_refresh_period():
    e = _e2e()
    pol = e.AllKept()
    refresh = [c for c in range(1, 14) if pol.event(5, c) == "full"]
    assert refresh == [1, 5, 9, 13]
    q = torch.zeros(16, 200, 8)
    keep = pol.refresh(5, q, 45054, range(700, 704), 64, kind="full")
    assert keep.shape == (32, math.ceil(45054 / 64)) and bool(keep.all())


# ----------------------------------------------------------------------------- CUDA
def _paged(length, seed=3, ps=32, hk=2, d=512):
    g = torch.Generator(device="cuda").manual_seed(seed)
    padded = math.ceil(length / ps) * ps
    k = torch.randn(padded, hk, d, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(padded, hk, d, device="cuda", dtype=torch.bfloat16, generator=g)
    pages = torch.cat((k, v), -1).reshape(-1, ps, hk, 2 * d)
    perm = torch.randperm(pages.shape[0], device="cuda", generator=g)          # scattered physical pages
    phys = torch.empty_like(pages)
    phys[perm] = pages
    table = perm.to(torch.int32)
    return phys.transpose(1, 2), table, pages


def _keep(units, tiles, m0, b, seed, bos):
    g = torch.Generator().manual_seed(seed)
    keep = torch.zeros(units, tiles, dtype=torch.bool)
    keep[:, m0:] = True
    for u in range(units):
        keep[u, torch.randperm(m0, generator=g)[:b]] = True
    if bos == "kept":
        keep[:, 0] = True
    elif bos == "dropped":
        keep[:, 0] = False
    return keep.cuda()


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize("single", [True, False])
def test_resident_page_lists_match_inherited(single):
    pytest.importorskip("vllm")
    from experiments.diffusiongemma_longbench_20261117 import kernels as dgk
    from experiments.gate3_dg_consumer import ResidentPagedFA4
    length = 9000                                                             # L % 64 != 0
    cache, table, _ = _paged(length)
    tiles = math.ceil(length / 64)
    keep = _keep(32, tiles, tiles - 4, 17, 1, "selected")
    keep[3, -1] = False                                                       # a unit without the partial last tile
    res = ResidentPagedFA4(single=single)
    st = res.refresh(5, keep, cache, table, length, 256, 2)
    pages, lengths, _, combined = dgk.fa4_layout(cache, table, length, dgk.make_lists(keep), 256, 16)
    assert not combined
    width = pages.shape[1]
    got = st.pages[:, :width]
    if single:                                                                # page id also encodes the KV head
        b = res.bind(cache)
        kvhead = (torch.arange(32, device="cuda") // 2) // 8
        got = (got - kvhead[:, None]) // (b["subps"] * cache.shape[1])
    assert torch.equal(got, pages)
    assert torch.equal(st.lengths, lengths)
    assert torch.equal(st.bosk.bool(), keep[:, 0])


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_resident_consumer_bitwise_equal_and_allocation_free():
    pytest.importorskip("vllm")
    import experiments.gate1_8_dg_runner  # noqa: F401  (reference path for live_common.tail)
    from experiments import gate1_7_dllm_kernels as g7
    from experiments.gate1_5b_jdtc_kernels import KVCache
    from experiments.gate3_dg_consumer import ResidentPagedFA4, legacy_consume
    length = 9000
    cache, table, _ = _paged(length)
    pv = cache.transpose(1, 2)
    kv = KVCache(pv[..., :512], pv[..., 512:], table)
    tiles = math.ceil(length / 64)
    g = torch.Generator(device="cuda").manual_seed(9)
    query = torch.randn(256, 16, 512, device="cuda", dtype=torch.bfloat16, generator=g) / 512 ** .5 * 4
    res = ResidentPagedFA4()
    for n in (256, 200, 100):
        qb = math.ceil(n / 128)
        for bos in ("selected", "kept", "dropped"):
            for splits in (1, 2):
                keep = _keep(16 * qb, tiles, tiles - 4, 20, n + splits, bos)
                q = query[:n]
                flags = torch.zeros(16 * qb // 2, device="cuda", dtype=torch.int32)
                work = g7.no_tail(g7.TailWorkspaceV2.allocate(q.transpose(0, 1), 2, 1))
                ref = legacy_consume(q.transpose(0, 1), cache, table, length, keep, splits, flags, work, kv)
                out = torch.full((n, 16, 512), float("nan"), device="cuda", dtype=torch.bfloat16)
                res.refresh(5, keep, cache, table, length, n, splits)
                res.held(5, q, cache, table, out, n)
                assert torch.equal(out, ref), (n, bos, splits)
    torch.cuda.synchronize()
    a0 = torch.cuda.memory_stats()["allocation.all.allocated"]
    for _ in range(5):
        res.held(5, q, cache, table, out, n)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == a0
