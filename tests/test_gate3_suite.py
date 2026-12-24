"""CPU tests of the Gate 3 Stage 3 suite helpers and the Stage 4 report / sealing audit."""
import json
import random

import pytest

from experiments import gate3_common as g3
from experiments import gate3_e2e_suite as suite
from experiments import gate3_report as rep


def test_ragged_configs_match_handoff():
    assert suite.RAGGED["sdar"] == {4: [8192, 16384, 32768, 32768], 8: [4096, 8192, 16384, 16384] + [32768] * 4}
    assert suite.RAGGED["llada"] == {4: [16384, 32768, 65536, 131072], 8: [8192, 16384, 32768, 32768] + [65536] * 4}
    assert {(b, l) for b, l, _ in suite.CONFIGS["sdar"]} == {(1, 32768), (4, 32768), (8, 32768), (1, 65536),
                                                              (4, 65536)}
    assert {(b, l) for b, l, _ in suite.CONFIGS["llada"]} == {(1, 32768), (4, 32768), (8, 32768), (4, 65536),
                                                               (8, 65536), (1, 131072), (4, 131072)}
    assert set(suite.LEAVES["sdar"]) == {"primal@95", "primal@90"}
    assert set(suite.LEAVES["llada"]) == {"primal@95", "primal@90", "primal@97"}


@pytest.mark.skipif(not (g3.S1 / "crossover.json").exists(), reason="Stage 1C output not present")
def test_lstar_table_is_integral_and_complete():
    t = suite.lstar_table()
    assert set(t) == {"sdar", "llada"}
    for m in t:
        assert set(t[m]) == {1, 4, 8}
        assert all(isinstance(v, int) and v >= 0 for v in t[m].values())


@pytest.mark.parametrize("model", ["sdar", "llada"])
def test_request_stats_of_recorded_leaves(model):
    for arm, leaf in suite.LEAVES[model].items():
        if not leaf.exists():
            pytest.skip("recorded leaf not present")
        r = suite.req_stats(leaf, model)
        assert 0 < r["f"] < 1 and r["calls_per_canvas"] >= 1 and r["N_req"] >= 1 and r["requests"] == 26
        assert suite.skip_of(arm) == int(arm.split("@")[1]) / 100


def test_boot_ratio_pooled_point_and_ci():
    rng = random.Random(3)
    den = [rng.uniform(5, 50) for _ in range(8)]
    num = [0.8 * d for d in den]
    r = rep.boot_ratio(num, den)
    assert r["ratio"] == pytest.approx(0.8) and r["ci_lo"] == pytest.approx(0.8) and r["ci_hi"] == pytest.approx(0.8)
    num[0] *= 3
    r = rep.boot_ratio(num, den)
    assert r["ci_lo"] <= r["ratio"] <= r["ci_hi"] and r["items"] == 8


def test_sealing_audit_never_opens_the_reserve_and_passes():
    doc = g3.sealed_untouched()
    assert doc["untouched"] and doc["inventory_unchanged"]
    assert not doc["sealed_marker_paths"] and not doc["sources_naming_reserve_manifest"]
    assert set(doc["gw90k_ids_served"]) <= set(g3.gw90k_pilot_ids())
    json.dumps(doc)


def test_public_writes_refuse_forbidden_keys(tmp_path):
    for key in g3.FORBIDDEN_KEYS:
        with pytest.raises(ValueError):
            g3.write_public(tmp_path / "x.json", {"meta": {key: "x"}}, exist_ok=True)
    assert not (tmp_path / "x.json").exists()
