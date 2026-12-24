"""Gate 2J (D-094) CPU unit tests: guards, arm grammar, schedules, the frozen cohort, the block-causal reference and the
Stage 1 lock rule. GPU parity runs in ``experiments/gate2j_e2e.py parity`` (needs the lease)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments import gate2i_policy as gp
from experiments import gate2j_common as c
from experiments import gate2j_policy as pol


@pytest.mark.parametrize("bad", ["ruler4k", "sdar_ruler_4k", "gw45k_parents", "45k/parents", "gw90k_parents", "aime26",
                                 "ruler32k_seed20261215", "sdar_gt32k"])
def test_sealed_material_is_always_refused(bad, monkeypatch, tmp_path):
    lock = tmp_path / "lock.json"
    lock.write_text('{"status": "locked"}')
    monkeypatch.setattr(c, "STAGE1_LOCK", lock)
    for guard in (c.sealed_guard, c.dev_guard, c.unseen_guard, c.post_lock_guard):
        with pytest.raises(SystemExit):
            guard(bad)


def test_confirmation_panels_need_the_lock(monkeypatch, tmp_path):
    lock = tmp_path / "lock.json"
    monkeypatch.setattr(c, "STAGE1_LOCK", lock)
    for text in (None, '{"status": "draft"}'):
        if text:
            lock.write_text(text)
        for panel in c.PANELS:
            with pytest.raises(SystemExit):
                c.unseen_guard(panel)
            with pytest.raises(SystemExit):
                c.dev_guard(panel)
    lock.write_text('{"status": "locked"}')
    assert c.unseen_guard(*c.PANELS)
    with pytest.raises(SystemExit):
        c.unseen_guard("some_other_panel")
    for ok in ("lbv1", "lbv2", "ruler32k"):
        assert c.dev_guard(ok)


def test_arm_grammar_and_levels():
    for a in pol.ARMS:
        assert pol.parse(a).name == a
    assert pol.parse("a4b:c2:r4@50").skip == .5 and pol.parse("a4b:c2:r4@35").skip == .35
    assert pol.parse("a4b:c2:r4").skip == .95 and pol.parse("fix@50").skip == .5
    for bad in ("a4b:c2:a1_std_mmean_1.35", "a1:std:mmean:1.35", "a4b:c2:r5", "fix@90"):
        with pytest.raises(ValueError):
            pol.parse(bad)


def test_schedules_of_the_period_candidates():
    def sched(arm, canvas, n=10):
        s = pol.parse(arm)
        return [gp.action(s, canvas, t)[0] for t in range(1, n + 1)]
    assert "".join(sched("a4b:c2:r4", 2)) == "dfhhhfhhhf"
    assert "".join(sched("a4b:c2:r6", 2)) == "dfhhhhhfhh"
    assert "".join(sched("a2:carry:r8", 3)) == "cfhhhhhhhf"
    assert "".join(sched("a4b:c2:r8", 1)) == "fhhhhhhhfh"                # block 1 always selects at its own Step 0
    assert "".join(sched("a4b:c2:r4@50", 2)) == "dfhhhfhhhf"


def test_cohort_manifest_is_disjoint_and_complete():
    from experiments import gate2j_cohorts as co
    man = c.read(co.MANIFEST)
    assert not any(man["overlap_with_gate2e_dev"].values())
    assert man["cohorts"]["sdar"]["per_task"] == man["cohorts"]["llada"]["per_task"]
    for t, s in man["scanned"].items():
        assert s["selected"] == min(co.N_PER, s["qualifying"])
    for m in ("sdar", "llada", "dg"):
        keys = man["cohorts"][m]["order_item_keys"]
        assert len(set(keys)) == len(keys) == man["cohorts"][m]["n"]
    assert not c.forbidden_keys_in(man)


def test_block_causal_reference_equals_two_separate_passes():
    from experiments import gate2h_kernels as kh
    from experiments import gate2j_kernels as kj
    torch.manual_seed(0)
    b, nh, nkv, d, lc = 2, 4, 2, 16, 96
    q, k, v = torch.randn(b, 64, nh, d), torch.randn(b * nkv, lc + 32, d), torch.randn(b * nkv, lc + 32, d)
    out = kj.fused_reference(q, k, v, lc + 32, .25)
    g = k.repeat_interleave(nh // nkv, 0), v.repeat_interleave(nh // nkv, 0)
    u = q.permute(0, 2, 1, 3).reshape(b * nh, 64, d)
    sep = lambda qq, n: torch.softmax(qq @ g[0][:, :n].transpose(1, 2) * .25, -1) @ g[1][:, :n]
    want = torch.cat((sep(u[:, :32], lc), sep(u[:, 32:], lc + 32)), 1).view(b, nh, 64, d).transpose(1, 2)
    assert torch.allclose(out, want, atol=1e-5)
    old = kh.fused_commit_step0_reference(u, k, v, .25).view(64, b, nh, d).transpose(0, 1)
    assert torch.allclose(out, old, atol=1e-5)


def test_fused_key_ranges_address_the_right_rows():
    """The (offset, used length) pairs given to FA4 select exactly each request's own keys in the strided view."""
    b, nkv, alloc, d, total = 3, 2, 10, 4, 8
    k = torch.arange(b * nkv * alloc * d).view(b * nkv, alloc, d)
    view = k.as_strided(((b - 1) * nkv * alloc + alloc, nkv, d), (d, alloc * d, 1), k.storage_offset())
    for r in range(b):
        off = r * nkv * alloc
        for used in (total - 2, total):
            for h in range(nkv):
                assert torch.equal(view[off:off + used, h], k[r * nkv + h, :used])


def test_lock_rule():
    from experiments.gate2j_analyze import period_lock
    base = {"sdar": 50., "llada": 60., "dg": 40.}
    cost = {"sdar": 100., "llada": 100., "dg": 100.}
    ok = {"r6": ({k: v - .2 for k, v in base.items()}, {k: 96. for k in cost}), "r8": ({k: v - 2 for k, v in base.items()}, {k: 90. for k in cost})}
    assert period_lock((base, cost), ok)["locked"] == "r6"
    slow = {"r6": (base, {k: 98. for k in cost}), "r8": (base, dict(cost, sdar=90., llada=90.))}
    assert period_lock((base, cost), slow)["locked"] == "r4"
    one_bad = {"r6": (dict(base, dg=39.), {k: 80. for k in cost})}
    assert period_lock((base, cost), one_bad)["locked"] == "r4"


def test_read_only_paths_are_clean():
    ro = c.read_only_clean()
    assert ro["unchanged"], ro["changed"]


def test_protocol_is_frozen_and_public():
    if not c.PROTOCOL.exists():
        pytest.skip("protocol not frozen yet")
    p = c.read(c.PROTOCOL)
    assert p["status"] == "frozen" and "0.3 points" in p["stage1"]["refresh_period"]["lock_rule"]
    assert not c.forbidden_keys_in(p) and not c.HOST_PATH_RE.search(json.dumps(p))


# ------------------------------------------------------------------------------------------------ live samplers
def _llada_publisher():
    import importlib.util
    from transformers import AutoConfig  # noqa: F401  (the publisher module needs transformers)
    d = REPO / "results/multi_model_value_20261030/attempt001/private/models/llada22"
    if not (d / "modeling_llada2_moe.py").exists():
        pytest.skip("publisher code not available")
    sys.path.insert(0, str(d.resolve().parent))
    pkg = "llada22_pub"
    spec = importlib.util.spec_from_file_location(pkg, d / "__init__.py", submodule_search_locations=[str(d)])
    if pkg not in sys.modules:
        import types
        m = types.ModuleType(pkg)
        m.__path__ = [str(d)]
        sys.modules[pkg] = m
    import importlib
    return importlib.import_module(pkg + ".modeling_llada2_moe").LLaDA2MoeModelLM


def test_llada_live_sampler_equals_the_publisher_rule():
    from types import SimpleNamespace
    from experiments import gate2j_live as lv
    pub = _llada_publisher()
    vocab, mask, split, delete = 40, 36, 37, 38
    old = lv.SPLIT, lv.DELETE
    lv.SPLIT, lv.DELETE = split, delete
    try:
        for seed in range(150):
            def logits_of(block, step, seed=seed):
                """Deterministic toy model: depends on the block content and drifts with the step."""
                g = torch.Generator().manual_seed(hash((seed, tuple(block), step // (1 + seed % 7))) % (2 ** 31))
                x = torch.randn(32, vocab, generator=g) * (1 + seed % 5)
                x[:, mask] = -20.                                    # the model never proposes [MASK]
                if seed % 3:
                    x[:, [split, delete]] -= 3.
                return x
            calls = [0]

            class Fake:
                _get_num_transfer_tokens = staticmethod(pub._get_num_transfer_tokens)
                _apply_edit_operations_with_tracking = staticmethod(pub._apply_edit_operations_with_tracking)
                _diffusion_sample = pub._diffusion_sample
                _resample_to_escape_loop = pub._resample_to_escape_loop

                def forward(self, x, **kw):
                    lo = logits_of(x[0].tolist(), calls[0])
                    calls[0] += 1
                    return SimpleNamespace(logits=lo[None])
            x = torch.full((1, 32), mask)
            torch.manual_seed(seed)
            pub._joint_decode_block(Fake(), x, 0, 32, None, None, 0., None, None, 32, .5, 0., 16, mask, delete, split, 60)
            mine, n = lv.LladaBlock(mask), 0
            mine.CAP = 60
            torch.manual_seed(seed)
            while not mine.done:
                lo = logits_of(mine.cur, n)
                p, t = torch.softmax(lo, -1).max(-1)
                mine.update(t.tolist(), p.tolist(), lambda i: lo[i])
                n += 1
            assert mine.cur == x[0].tolist() and n == calls[0], (seed, n, calls[0])
    finally:
        lv.SPLIT, lv.DELETE = old


def test_sdar_live_sampler_equals_the_native_rule():
    from experiments import gate2j_live as lv
    from experiments.gate1_14_sdar_runtime import transfer_counts
    import math
    counts, mask = transfer_counts(), 99
    for seed in range(100):
        g, cur, n = torch.Generator().manual_seed(seed), torch.full((32,), mask), 0
        blk = lv.SdarBlock(mask)
        for step in range(33):
            masked = cur == mask
            if not masked.any():
                break
            lo = torch.randn(32, 90, generator=g) * (2 + seed % 6)
            x0 = lo.argmax(-1)
            conf = torch.softmax(lo, -1).gather(-1, x0[:, None])[:, 0]
            blk.update(x0.tolist(), conf.tolist(), None)
            conf = torch.where(masked, conf, torch.full_like(conf, -math.inf))
            high = conf > .9
            if int(high.sum()) < counts[min(step, 31)]:
                high = torch.zeros_like(high)
                high[torch.topk(conf, counts[min(step, 31)]).indices] = True
            cur[high] = x0[high]
            n += 1
        assert blk.done and blk.cur == cur.tolist() and blk.step == n


def test_middle_truncation_keeps_both_ends():
    from experiments.gate2j_live import middle_truncate
    assert middle_truncate(range(10), 4) == [0, 1, 8, 9] and middle_truncate(range(3), 4) == [0, 1, 2]


# ------------------------------------------------------------------------------------------------ composition
def test_call_counts():
    from experiments.gate2j_analyze import calls, decode_ms, step_costs
    from experiments.gate2j_e2e import STEP_OPS
    blocks = [6, 5, 1]
    assert calls("dense_std", blocks) == dict(dense=12, commit=2)
    assert calls("dense_fused", blocks) == dict(dense=10, fused=2)
    assert calls("fix@95", blocks) == dict(full=2 + 2 + 1, held=4 + 3, commit_fp8=2)
    assert calls("a4b:c2:r4", blocks) == dict(full=2 + 1, held=4 + 3, fused=2)
    assert calls("a2:carry:r4", blocks) == dict(full=2 + 1, held=4 + 3, carry=2, commit_fp8=2)
    assert decode_ms("dense_std", blocks, dict(dense=2., commit=1.)) == 26.
    stats = {k: dict(ms=float(i + 1)) for i, k in enumerate(["commit_fp8_pass", *STEP_OPS])}
    before, after, chosen = step_costs(stats)
    assert set(before) == set(after) and all(after[k] <= before[k] for k in ("dense", "commit", "held", "full", "allkept"))
    assert all(v in STEP_OPS for v in chosen.values())


def test_privacy_exception_is_exact(tmp_path):
    from experiments import gate2j_report as r
    (rel, key), text = next(iter(r.REVIEWED.items()))
    (tmp_path / "protocol").mkdir()
    hit = dict(file=rel, kind="forbidden_json_key", key=key)

    def put(value):
        obj = value
        for k in reversed(key.split(".")):
            obj = {k: obj}
        (tmp_path / rel).write_text(json.dumps(obj))
    put(text)
    assert r.split_reviewed([hit], tmp_path) == ([], [hit])
    put("some benchmark answer")
    assert r.split_reviewed([hit], tmp_path) == ([hit], [])
    other = dict(file=rel, kind="private_path", match="x")
    assert r.split_reviewed([other], tmp_path) == ([other], [])
