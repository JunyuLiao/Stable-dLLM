"""CPU tests of the Gate 1.18 report helpers (per-item rates, stratified W_req ratios, budget regret, C4 logic) and
the queue's budget-guard expansion."""
import json

from experiments import gate1_18_report as rp


def test_item_rates(tmp_path):
    (tmp_path / "audit.jsonl").write_text(json.dumps(dict(id="a/0", task="niah", block_calls=[5, 3], events={
        "full": 40}, counts=str(dict(denoising_forwards=8, canvases=2)))) + "\n")
    r = rp.item_rates("llada", tmp_path)["a/0"]
    assert r["N"] == 8 and r["C"] == 2 and abs(r["f"] - 40 / 160) < 1e-12
    s = tmp_path / "s"
    s.mkdir()
    (s / "records.jsonl").write_text(json.dumps(dict(id="b/0", task="cwe", N=6, C=2, accounting=dict(
        refresh_layer_calls=72, denoise_layer_calls=216))) + "\n")
    r = rp.item_rates("sdar", s)["b/0"]
    assert r["N"] == 6 and abs(r["f"] - 1 / 3) < 1e-12


def test_stratified_ratio():
    wa = {f"i{k}": 1.0 for k in range(20)}
    wb = {f"i{k}": 2.0 for k in range(20)}
    st = {f"i{k}": "t" + str(k % 4) for k in range(20)}
    r = rp.stratified_ratio(wa, wb, st, draws=500)
    assert abs(r["ratio"] - 0.5) < 1e-12 and r["ci_hi"] <= 0.5 + 1e-9 and r["n"] == 20


def test_regret_oracle():
    ids = [f"x{k}" for k in range(8)]
    tasks = {i: ("cwe" if k < 4 else "niah") for k, i in enumerate(ids)}
    ak = {i: dict(score=100.) for i in ids}
    p90 = {i: dict(score=100. if tasks[i] == "niah" else 0.) for i in ids}     # lossless only on niah
    p95 = {i: dict(score=100.) for i in ids}
    per = {"primal@0.90|balanced": ({i: 1.0 for i in ids}, tasks),
           "primal@0.95|balanced": ({i: 2.0 for i in ids}, tasks),
           "rce_gqa@0.5|balanced": ({i: 1.5 for i in ids}, tasks)}
    cell = {rp.ALLKEPT: (ak,), "primal@0.90": (p90,), rp.PRIMAL: (p95,)}
    r = rp.regret(per, cell, "rce_gqa@0.5|balanced")
    assert r["oracle_choice"] == {"cwe": "primal@0.95|balanced", "niah": "primal@0.90|balanced"}
    assert abs(r["regret"] - (12 / 12 - 1)) < 1e-12 and r["near_zero"]


def test_criterion4_primary():
    ids = [f"x{k}" for k in range(6)]
    st = {i: "niah" for i in ids}
    mk = lambda v: ({i: v for i in ids}, st)                                    # noqa: E731
    per = {"dense": mk(10.), "em2b|held": mk(8.), "primal@0.95|folded": mk(5.), "rce_gqa@0.5|balanced": mk(4.)}
    cells = {"sdar:sdar32k:1x32768": per, "sdar:sdar32k:4x32768": per, "sdar:sdar32k:8x32768": per}
    c4 = rp.criterion4(cells, {}, dict(winner="rce_gqa"))
    assert all(v["beats_dense"] and v["beats_em2b"] and v["le_097"] for v in c4["primary_checks"].values())
    assert not c4["passed"]                                         # no budget regret available -> not passed


def test_queue_budget_guard(tmp_path, monkeypatch):
    from experiments import gate1_18_queue as q
    plan = [dict(label="a", argv=["x"], limit=9), dict(label="b", argv=["y"], limit=9, budget_guard=7.0)]
    pf = tmp_path / "p.json"
    pf.write_text(json.dumps(plan))
    monkeypatch.setattr(q.g18, "lease_hours", lambda: 7.5)
    monkeypatch.setattr(q.g18, "QUEUE", tmp_path / "queue")
    monkeypatch.setattr(q.q17, "QDIR", tmp_path / "queue")
    monkeypatch.setattr(q.q17.g, "lease_hours", lambda: 7.5)
    out = q.expand(pf)
    assert [s["label"] for s in json.loads(out.read_text())] == ["a"]
