"""CPU tests for the Gate 1.15 Stage 2 aggregation (``experiments/gate1_15_report.py``) on synthetic arm outputs."""
import json

from experiments import gate1_15_report as rep


def _llada_arm(root, name, scores, kept, eligible, dense=0):
    d = root / name.replace(":", "_").replace("=", "-")
    d.mkdir(parents=True)
    (d / "binding.json").write_text(json.dumps(dict(arm=name)))
    with (d / "audit.jsonl").open("w") as f, (d / "policy.jsonl").open("w") as p:
        for i, s in enumerate(scores):
            f.write(json.dumps(dict(id=f"r{i}", task="t", score=s, T=10, generation_seconds=1.0, seconds=2.0,
                                    counts=dict(denoising_forwards=4, canvases=2, eligible_tiles=eligible,
                                                kept_tiles=kept))) + "\n")
            p.write(json.dumps(dict(id=f"r{i}", events={}, nonfinite_layer_calls=0, dense_layer_calls=dense,
                                    layer_calls=80, eligible_tiles=eligible, pv_tiles=kept)) + "\n")
    (d / "score.json").write_text(json.dumps(dict(equal_task_score=sum(scores) / len(scores))))
    (d / "final_complete.json").write_text(json.dumps(dict(status="complete", requests=len(scores),
                                                           gate_cumulative=dict(triton=0, cute=0, capture=0))))
    return d


def test_bootstrap_is_deterministic_and_brackets_mean():
    diffs = [0., 100., 0., 0., -100., 100., 0., 0.]
    lo, hi = rep.bootstrap(diffs)
    assert (lo, hi) == rep.bootstrap(diffs)
    assert lo <= sum(diffs) / len(diffs) <= hi


def test_summarize_physical_skip_and_pairing(tmp_path):
    cell = tmp_path / "llada_ruler4k_97"
    _llada_arm(cell, "geo:2:disc=fast", [100., 0., 100., 100.], kept=10, eligible=100)
    _llada_arm(cell, "sota:mage", [100., 100., 0., 100.], kept=40, eligible=100, dense=20)
    rows, paired = rep.summarize(tmp_path)
    by = {r["arm"]: r for r in rows}
    assert abs(by["geo:2:disc=fast"]["physical_skip"] - 0.9) < 1e-12
    assert abs(by["sota:mage"]["physical_skip"] - 0.6) < 1e-12
    assert abs(by["sota:mage"]["dense_layer_call_fraction"] - 0.25) < 1e-12
    assert by["sota:mage"]["complete"] and by["sota:mage"]["N_over_C"] == 2
    (p,) = paired
    assert p["arm"] == "sota:mage" and p["n_paired"] == 4 and p["mean_diff_pp"] == 0
    assert (p["wins"], p["losses"], p["ties"]) == (1, 1, 2)


def test_cited_ids_identical_subset_and_mismatch():
    import json
    from experiments.gate1_15_report import cited_ids
    ref = ("protocol", "m1", json.dumps(["a", "b", "c"]))
    assert cited_ids({ref}, ref) is None                                              # identical cohort: all ids
    assert cited_ids({("protocol", "m1", json.dumps(["b"]))}, ref) == {"b"}          # ordered subset, same manifest
    assert cited_ids({("protocol", "m2", json.dumps(["b"]))}, ref) is False          # other manifest
    assert cited_ids({("protocol", "m1", json.dumps(["z"]))}, ref) is False          # id outside the reference
    assert cited_ids({("binding", "x")}, ("binding", "y")) is False                  # LLaDA / SDAR input mismatch
    assert cited_ids(set(), ref) is False
