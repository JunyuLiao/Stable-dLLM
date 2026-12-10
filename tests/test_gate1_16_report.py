"""CPU tests of the Gate 1.16 report helpers (matched-skip rule, interpolation, freeze selection)."""
import json

import pytest

from experiments import gate1_16_report as R


def test_arm_dir_and_lambda():
    assert R.arm_dir("geo:2:disc=fast") == "geo_2_disc-fast"
    assert R.arm_dir("dual:geo:0.37:sq4") == "dual_geo_0.37_sq4"
    assert R.lam_of("dual:geo:0.37:sq4") == 0.37
    assert R.lam_of("dual:geo:0.37:sq4#2B") == 0.37
    assert R.lam_of(R.PRIMAL) is None


def test_matched_rule_prefers_no_lower_skip_advantage():
    pts = [dict(label="a", skip=0.930, accuracy=90.), dict(label="b", skip=0.947, accuracy=88.),
           dict(label="c", skip=0.962, accuracy=85.)]
    assert R.matched(pts, 0.949)["label"] == "b"          # 0.947 >= 0.949 - 0.005
    assert R.matched(pts, 0.953)["label"] == "c"          # b is 0.6 pp below: excluded
    assert R.matched(pts, 0.99) is None
    assert R.interp(pts, 0.9545) == pytest.approx(88. + (0.9545 - 0.947) / (0.962 - 0.947) * (85. - 88.))
    assert R.interp(pts, 0.92) is None


def _summary(acc, skip, runaways=None):
    s = dict(accuracy=acc, skip=skip, N_over_C=4.0, n=26)
    if runaways is not None:
        s["runaways"] = runaways
    return s


def test_freeze_selects_max_mean_with_constraints(tmp_path, monkeypatch):
    s2a = tmp_path / "s2a"
    s0f = tmp_path / "s0f"
    s2a.mkdir()
    s0f.mkdir()
    arms = ["dual:geo:0.37:sq4", "dual:georen:0.54:sq4", "dual:naive:0.33:sq4", "dual:geo:0.91:sq4",
            "dual:geo:0.76:c128", R.PRIMAL]
    (s2a / "wave2a_plan.json").write_text(json.dumps(dict(arms={a: "" for a in arms})))
    (s0f / "stage0_decision_amendment.json").write_text(json.dumps(dict(points={})))
    items = {f"q{i}": dict(stratum="t", score=float(i % 2) * 100, N=4, C=1, T=10, kept=1, eligible=10, S=None,
                           W=None, clean=False) for i in range(8)}
    table = {
        "llada_ruler32k": {"dual:geo:0.37:sq4": _summary(86., 0.956), "dual:georen:0.54:sq4": _summary(84., 0.957),
                           "dual:naive:0.33:sq4": _summary(82., 0.957), R.PRIMAL: _summary(89.1, 0.949)},
        "sdar_ruler32k": {"dual:geo:0.37:sq4": _summary(60., 0.92), "dual:georen:0.54:sq4": _summary(61., 0.89),
                          "dual:naive:0.33:sq4": _summary(55., 0.92)},
        "llada_ruler4k": {"dual:geo:0.37:sq4": _summary(80., 0.85), "dual:georen:0.54:sq4": _summary(85., 0.86),
                          "dual:naive:0.33:sq4": _summary(78., 0.85)},
        "dg_gw45k": {"dual:geo:0.37:sq4": _summary(45., 0.85, 1), "dual:naive:0.33:sq4": _summary(40., 0.85, 3)},
    }
    monkeypatch.setattr(R.g, "S2A", s2a)
    monkeypatch.setattr(R.g, "S0F", s0f)
    monkeypatch.setattr(R, "cell_arms", lambda root, cell: {a: (items, s, tmp_path) for a, s in table[cell].items()})
    doc = R.freeze(type("A", (), dict(force=False))())
    # georen has the higher common mean but misses the 90 % skip constraint on SDAR 32K -> geo
    assert doc["winner"] == "dual:geo:0.37:sq4"
    assert doc["eligible"] == ["dual:geo:0.37:sq4"]
    assert doc["checks"]["dual:geo:0.37:sq4"]["dg_ok"] is True
    assert doc["common_cells"] == ["llada_ruler32k", "sdar_ruler32k", "llada_ruler4k"]
    assert "dual:naive:0.33:sq4" in doc["winner_vs_naive"]
    assert doc["lambda_dg_needed"] is False
    assert (s2a / "dual_freeze.json").exists()
    with pytest.raises(FileExistsError):
        R.freeze(type("A", (), dict(force=False))())


def test_criterion4_thresholds_and_matched_fallback():
    w, m95 = "dual:geo:0.37:sq4", "dual:geo:0.54:sq4"
    e2e = []
    for arm, scale in ((w, 1.0), (m95, 1.2)):
        for b, L, sp in ((8, 65536, 1.15), (4, 131072, 1.30)):
            e2e.append(dict(model="llada", config=f"{b}x{L}", batch=b, arm=arm, speedup_vs_dense=sp * scale,
                            step_over_em2b_ci_hi=0.9))
        for b, L, sp in ((1, 33408, 1.1), (4, 33408, 1.3), (8, 33408, 1.5), (4, 65536, 1.5)):
            e2e.append(dict(model="sdar", config=f"{b}x{L}", batch=b, arm=arm, speedup_vs_dense=sp * scale,
                            step_over_em2b=0.95))
    lat = [dict(model="dg", config="dg_131072_stress", arm=a, ratio_vs_dense=0.3, ratio_vs_em2b=0.8) for a in (w, m95)]
    lat += [dict(model="dg", config="dg_45056_real", arm=w, ratio_vs_dense=0.7),
            dict(model="dg", config="dg_45056_real", arm="dual:geo:0.73:sq4", ratio_vs_dense=0.45)]
    frz = dict(winner=w, dg_stress_arm="dual:geo:0.73:sq4")
    out = R.criterion4(lat, e2e, frz, dict(llada=m95, sdar=None, dg=None))
    assert out["models"]["llada"]["arms"][w]["llada_8x65536"]["ok"] is False   # 1.15 < 1.18
    assert out["models"]["sdar"]["arms"][w]["sdar_4x33408"]["ok"] is True
    assert out["models"]["dg"]["arms"][w]["dg_45k_stress"]["ok"] is True
    assert out["passed"] and out["passed_at"] == dict(llada=m95, sdar=w, dg=w)
    assert not R.criterion4(lat, e2e, frz, dict(llada=None, sdar=None, dg=None))["passed"]


def test_criterion3_partial_and_thresholds():
    w = "dual:geo:0.37:sq4"

    def arm(acc, skip, nc=3.5, runaways=None):
        s = dict(accuracy=acc, skip=skip, N_over_C=nc, n=10)
        if runaways is not None:
            s["runaways"] = runaways
        return ({}, s, {})
    data = {"llada_ruler32k": {w: arm(89.5, 0.95)}, "llada_ruler4k": {w: arm(80., 0.86)},
            "llada_humaneval": {f"{w}#2B": arm(82., 0.3, 3.7), "cited:allkept": arm(84., 0., 3.58)},
            "sdar_ruler32k": {w: arm(61., 0.92)}, "sdar_ruler4k": {f"{w}#2B": arm(85., 0.8)},
            "sdar_humaneval": {f"{w}#2B": arm(69., 0.3)}, "dg_humaneval": {f"{w}#2B": arm(95., 0.2)},
            "dg_gw45k": {w: arm(45., 0.85, 10., 1)}}
    lat = [dict(model="dg", config="dg_45056_real", arm=w, ratio_vs_dense=0.7)]
    out = R.criterion3(dict(data=data), dict(winner=w, lambda_dg_needed=False), lat)
    assert out["status"] == "PASS", out
    data["llada_humaneval"][f"{w}#2B"] = arm(82., 0.3, 3.8)                    # N/C 3.8 > 1.05 x 3.58
    assert R.criterion3(dict(data=data), dict(winner=w), lat)["cells"]["llada_humaneval"]["passed"] is False
    data["llada_humaneval"][f"{w}#2B"] = arm(82., 0.3, 3.7)
    data["dg_gw45k"][w] = arm(30., 0.85, 10., 5)                             # DG misses at lambda_u
    assert R.criterion3(dict(data=data), dict(winner=w, lambda_dg_needed=True), lat)["status"] == "FAIL"
    data["dg_gw45k_lambda_dg"] = {"dual:geo:0.1:sq4": arm(46., 0.86, 10., 2)}
    assert R.criterion3(dict(data=data), dict(winner=w, lambda_dg_needed=True), lat)["status"] == \
        "PARTIAL_R32_UNIVERSAL"
    data["dg_gw45k_lambda_dg"] = {"dual:geo:0.1:sq4": arm(46., 0.86, 10., 5)}  # lambda_dg also has 5 runaways
    assert R.criterion3(dict(data=data), dict(winner=w, lambda_dg_needed=True), lat)["status"] == "FAIL"
