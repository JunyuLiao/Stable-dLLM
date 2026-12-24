"""Gate 3 Stage 1 kernels: fast_lse launch table extension and the bitwise-exact fast selector commit.

CPU tests cover the launch-table lookup, the frozen commit-path rule, the adoption dispatch and the crossover L*
rule. CUDA tests (pinned interpreter + overlay, inside the lease) check 0.0 bitwise difference of the extended
fast_lse table against the frozen Gate 1.13 kernel and 0 keep-map mismatches of the radix / search commits against
``gate1_13_kernels.select_principled``::

    PYTHONPATH=<overlay>:. <pinned python> -m pytest -q tests/test_gate3_kernels.py
"""
import json
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
S1 = REPO / "results/gate3_final_e2e_serving_20261212/stage1_kernels/attempt001"
CUDA = torch.cuda.is_available()


def _k3():
    return pytest.importorskip("experiments.gate3_kernels")


@pytest.fixture
def adopted():
    k3 = _k3()
    lse, sel = S1 / "lse/gate3_fast_lse_adoption.json", S1 / "selector_adoption.json"
    if not (lse.exists() and sel.exists()):
        pytest.skip("Stage 1 adoption files not present")
    saved = (k3.SDAR_ROWS, set(k3.FAST_GEOMS), dict(k3.FAST_CFG))
    k3.install_fast_lse_adoption(lse)
    k3.install_selector_adoption(sel)
    yield k3, json.loads(lse.read_text()), json.loads(sel.read_text())
    k3.SDAR_ROWS = saved[0]
    k3.FAST_GEOMS.clear()
    k3.FAST_GEOMS.update(saved[1])
    k3.FAST_CFG.clear()
    k3.FAST_CFG.update(saved[2])


def test_fast_lse_table_extends_frozen_rows(adopted):
    k3, lse, _ = adopted
    from experiments import gate1_13_kernels as k13
    table = k3.fast_lse_table()
    assert tuple(table[len(k3.SDAR_ROWS):]) == tuple(k13.LLADA_FAST_TABLE)      # frozen rows untouched
    for row in lse["adopted_rows"]:
        assert row["max_kv"] in (8, 64)                                          # only new KV-head classes
    assert lse["unseen_recompiles"] == 0 and lse["zero_spills"] and lse["unseen_bitwise_equal"]


def test_fast_lse_lookup_uses_new_rows_only_for_new_kv(adopted):
    k3, lse, _ = adopted
    from experiments import gate1_13_kernels as k13
    for kv, tiles in ((4, 512), (16, 512), (32, 1024), (4, 2048)):
        assert k3.fast_lse_launch(kv, tiles) == k13.llada_fast_launch(kv, tiles)  # LLaDA rows unchanged
    rows = lse["adopted_rows"]
    for r in rows:
        cfg = k3.fast_lse_launch(r["max_kv"] if r["max_kv"] == 8 else 64, r["max_tiles"])
        assert cfg["tpp"] == r["tpp"] and cfg["tpi"] == r["tpi"]


def test_frozen_commit_path_rule():
    k3 = _k3()
    assert k3.frozen_path(32, 64) == k3.P_SORT                  # pow2(per) * bc = 2048 <= SORT_LIMIT
    assert k3.frozen_path(32, 128) == k3.P_SEARCH               # 4096: binary-search path
    assert k3.frozen_path(32, 256) == k3.P_TORCH                # > 4096: torch.topk path
    assert k3.frozen_path(32, 64, commit_sort=False) == k3.P_SEARCH


def test_dispatch_follows_adoption_and_falls_back(adopted):
    k3, _, sel = adopted
    for e in sel["adopted"]:
        assert k3.dispatch(e["per"], e["bc"], e["batch"], "r1_geo_row", 0) == e["commit"]
    assert k3.dispatch(7, 64, 1, "r1_geo_row", 0) is None        # not benched -> frozen
    assert k3.dispatch(32, 64, 1, "r1_geo_row", 1) is None       # floor != 0 -> frozen
    assert k3.dispatch(32, 64, 1, "other_form", 0) is None


def test_lstar_interpolation():
    from experiments.gate3_stage1 import lstar
    rows = [dict(model="m", batch=1, f_mode="observed", arm="a", length=L, ratio_vs_dense=r,
                 sparse_beats_dense=r < 0.97) for L, r in ((4096, 1.2), (8192, 0.9), (16384, 0.7))]
    out = lstar(rows)[0]
    assert out["first_winning_length"] == 8192
    assert 4096 < out["lstar_interpolated"] < 8192
    rows2 = [dict(r, ratio_vs_dense=0.8, sparse_beats_dense=True) for r in rows]
    assert lstar(rows2)[0]["lstar_interpolated"] == "<=4096"


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_fast_lse_bitwise_against_frozen(adopted):
    k3, lse, _ = adopted
    from experiments import gate1_13_kernels as k13
    from experiments.gate3_stage1 import lse_inputs
    for kv, length in ((8, 4096), (8, 12345), (8, 32768), (64, 8192)):
        q, k, f8, T, m0 = lse_inputs(kv, length)
        ref = k13.llada_fp8_fast_lse_discovery(q, k, f8.buf, f8.chan, 128 ** -.5, m0, length)
        got = k3.fast_lse(q, k, f8.buf, f8.chan, 128 ** -.5, m0, length)
        assert torch.equal(ref.view(torch.int32), got.view(torch.int32)), (kv, length)


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_radix_and_search_commits_bitwise_equal_to_frozen():
    _k3()
    from experiments.gate3_stage1 import parity_grid, run_parity
    cases = [c for c in parity_grid() if c["cap"] in (0, 25, 204, 10 ** 6) and c["kind"] in ("ties", "dup", "sharp")
             or c["dg"]]
    res = run_parity(cases)
    assert res["radix_mismatch"] == 0 and res["search_mismatch"] == 0, res["failures"][:3]
    assert {"sort", "search", "torch"} <= set(res["paths_seen"])


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_select_principled_fast_adopted_dispatch_equal(adopted):
    k3, _, _ = adopted
    from experiments import gate1_10_kernels as k10
    from experiments import gate1_13_kernels as k13
    from experiments.gate3_stage1 import synth_case
    gen = torch.Generator().manual_seed(7)
    for per, batch, T, cap in ((32, 1, 512, 50), (16, 4, 512, 50), (16, 1, 2048, 204), (32, 8, 512, 50)):
        lm, q, k = synth_case(per, batch, T, "ties", False, gen)
        U, width = lm.shape[:2]
        cols, must = range(T - 1, width), range(T - 1, T)
        kw = dict(form="r1_geo_row", tiles=T, mandatory_tiles=must, batch=batch, units_per_kv=4, floor=0)
        capc = min(cap, width - 1)
        ref = k13.select_principled(lm, cols, cap, per * 25, workspace=k10.FloorWorkspace(U, width, 32, capc, T, "cuda"),
                                    **kw).clone()
        got = k3.select_principled_fast(lm, cols, cap, per * 25,
                                        workspace=k10.FloorWorkspace(U, width, 32, capc, T, "cuda"), **kw).clone()
        assert torch.equal(ref, got), (per, batch, T, cap)
