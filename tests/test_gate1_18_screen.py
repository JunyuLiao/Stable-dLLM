"""CPU tests of the Gate 1.18 Stage 0B forensic screen core and the mechanical G0.1-G0.5 decision."""
import json
import math

import torch

from experiments import gate1_18_screen as s

H, KV, R, D, HID = 8, 2, 32, 16, 64


def event_inputs(seed, tiles=10, sink=4.):
    g = torch.Generator().manual_seed(seed)
    L = tiles * 64 - 17
    q = torch.randn(H, R, D, generator=g) * 1.5
    kk = torch.randn(KV, L, D, generator=g)
    kk[:, 0] *= sink
    v = torch.randn(KV, L, D, generator=g) + 0.3
    wo = torch.randn(HID, H * D, generator=g) / 8
    sigma = torch.full((R,), 20.)
    masked = torch.rand(R, generator=g) < 0.6
    return q, kk, v, wo, sigma, masked


def run_events(f, item, task, seed):
    f.begin_request(item, task)
    f.begin_canvas(1)
    q, kk, v, wo, sigma, masked = event_inputs(seed)
    for call in range(1, 5):
        f.event(0, call, q + 0.05 * call, kk, v, wo, sigma, masked, D ** -0.5)
    return f.records


def test_event_records_and_bound():
    f = s.Forensics("toy", "ruler32k_cal", heads=H, kv=KV, dim=D, budget_skip=0.95, device="cpu")
    recs = run_events(f, "cwe/c000", "cwe", 0)
    assert [r["t"] for r in recs] == [0, 1, 2, 3]
    r0 = recs[0]
    for name in s.RCE:
        assert r0["kept"][name].shape == (len(s.LAM), H)
        assert bool((r0["head_true"][name] >= 0).all())
    # rce_head (spectral omega, sketch delta) bound: true head error <= the unit's bound up to the sketch-vs-exact delta
    ht, pr = r0["head_true"]["rce_head_dexact"], r0["proxy"]["rce_head_dexact"]
    assert int((ht > pr * (1 + 1e-6) + 1e-9).sum()) == 0
    # oracle certificate
    assert bool((r0["head_true"]["oracle"] <= torch.tensor(s.LAM)[:, None] * (1 + 1e-6) + 1e-9).all())
    # matched-work maps keep exactly Primal's optional tiles (gqa rounds up to whole groups)
    kp = int(r0["kept"]["primal"].sum())
    for n in ("m_rce_head", "m_rce_layer", "m_oracle", "m_rel_damp"):
        assert int(r0["kept"][n].sum()) == kp
    assert kp <= int(r0["kept"]["m_rce_gqa"].sum()) < kp + 2 * (H // KV) * KV
    assert all(len(v) for v in r0["phi"].values())
    assert "physics" in r0 and r0["physics"]["kappa_all"] is not None


def test_held_maps_reused():
    f = s.Forensics("toy", "ruler32k_cal", heads=H, kv=KV, dim=D, budget_skip=0.95, device="cpu")
    recs = run_events(f, "vt/c000", "vt", 1)
    for r in recs[1:]:
        assert torch.equal(r["kept"]["rce_head"], recs[0]["kept"]["rce_head"])


def test_probe_attention_allkept_is_dense():
    f = s.Forensics("toy", "ruler32k_cal", heads=H, kv=KV, dim=D, budget_skip=0.95, device="cpu")
    q, kk, v, wo, sigma, masked = event_inputs(2)
    o, n = f.probe_attention(("allkept_ref", None), 0, q, kk, v, wo, sigma, D ** -0.5)
    ref = torch.softmax(torch.einsum("hrd,hld->hrl", q, kk.repeat_interleave(4, 0)) * D ** -0.5, -1)
    dense = torch.einsum("hrl,hld->hrd", ref, v.repeat_interleave(4, 0))
    assert torch.allclose(o, dense, atol=1e-5)
    for cfg in f.probe_configs():
        o2, n2 = f.probe_attention(cfg, 0, q, kk, v, wo, sigma, D ** -0.5)
        assert o2.shape == o.shape and bool(o2.isfinite().all())


def test_accept_set_and_probe_metrics():
    logits = torch.zeros(4, 10)
    logits[0, 3] = 10.
    logits[1, 5] = 1.
    masked = torch.tensor([True, True, False, True])
    rows, tok = s.accept_set(logits, masked, 0.5)
    assert rows.tolist() == [True, False, False, False] and int(tok[0]) == 3
    m = s.probe_metrics(logits, logits, masked, 0.5)
    assert m["kl"] == 0. and m["agree"]
    other = logits.clone()
    other[0, 3] = 0.
    other[0, 4] = 10.
    assert not s.probe_metrics(logits, other, masked, 0.5)["agree"]


def fake_capture(tmp_path, model, seeds):
    d = tmp_path / model
    snap = d / "snapshots/private"
    snap.mkdir(parents=True)
    f = s.Forensics(model, "ruler32k_cal", heads=H, kv=KV, dim=D, budget_skip=0.95, device="cpu")
    tasks = ["niah_single_1", "cwe", "qa_1", "fwe", "niah_multikey_2", "vt"]
    for i, seed in enumerate(seeds):
        task = tasks[i % len(tasks)]
        recs = run_events(f, f"{task}/c{i:03d}", task, seed)
        probes = []
        for c in range(2):
            cfgs = {}
            for name, lam in f.probe_configs():
                kept = 5 + (10 if task in ("cwe", "fwe") else 0)
                cfgs[f"{name}@{lam}"] = dict(kl=0.01 * (1 + i % 3), agree=True, kept_optional=kept, layers=1)
            probes.append(dict(item=f"{task}/c{i:03d}", task=task, canvas=c + 1, call=1, masked=10, configs=cfgs,
                               optional_total=H * 9))
        torch.save(dict(records=recs, probes=probes, item=f"x{i}", task=task), snap / f"ev_{model}_{i:03d}.pt")
    (d / "capture_receipt.json").write_text(json.dumps(dict(model=model, panel="ruler32k_cal",
                                                            screen_sha256=s.SCREEN_SHA)))
    return d


def test_decide_runs_end_to_end(tmp_path):
    dirs = [fake_capture(tmp_path, "llada", range(6)), fake_capture(tmp_path, "sdar", range(10, 16))]
    screen, decision, physics, models = s.decide(dirs, tmp_path)
    assert set(decision["gates"]) == set(s.CANDIDATES)
    for v in s.CANDIDATES:
        assert set(decision["gates"][v]) == {"G0_1", "G0_2", "G0_3", "G0_4", "G0_5"}
    # only 3 of the 8 pre-registered cells exist per phase here -> G0.3 cannot pass
    assert not any(decision["gates"][v]["G0_3"] for v in s.CANDIDATES)
    assert decision["fast_fail"] == (decision["winner"] is None)
    json.dumps(screen, default=float)
    assert physics["llada"]


def test_task_group_and_spearman():
    assert s.task_group("niah_multikey_3") == "niah" and s.task_group("cwe") == "agg"
    assert s.task_group("qa_2") == "qa_vt" and s.task_group("humaneval") == "he"
    assert math.isclose(s._spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
