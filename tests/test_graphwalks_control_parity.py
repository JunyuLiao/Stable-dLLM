import json

import pytest

from experiments.diffusiongemma_graphwalks_20261121.prepare import digest, save
from experiments.diffusiongemma_graphwalks_20261121.verify_controls import CONTROLS, QUESTIONS, verify_controls


def write_controls(root, change):
    (root / "private").mkdir()
    (root / "scores").mkdir()
    for arm in CONTROLS:
        leaf = root / arm
        leaf.mkdir()
        config = root / "private" / (arm + ".json")
        save(config, dict(arm=arm, ids=list(QUESTIONS), clean=True, split="development", source_commit="test",
                          source_hashes={}, prepared="prep", manifest_sha256="split", reservation="lease"))
        save(leaf / "config_binding.json", dict(sha256=digest(config.read_bytes())))
        save(leaf / "runtime_receipt.json", dict(global_layers=[5, 11, 17, 23, 29], local_dense=True,
                                                 gpu_uuid="gpu", mask_fix="fixed", native_model_sha256="model"))
        scores = []
        for question in QUESTIONS:
            different = arm == "allkept_paged_fa4" and question == QUESTIONS[1]
            counts = dict(N=6, C=1, committed_canvases=0, global_kept=100, global_eligible=100,
                          local_kept=10, local_eligible=10, consumer_paged_calls=30, consumer_fa4_launches=60,
                          refresh_layer_calls=10, held_layer_calls=20, global_dense_fallback=0, discovery_qk_passes=0)
            if different and change == "route":
                counts["consumer_paged_calls"] = 0
            audit = dict(arm=arm, id=question, T=10, output_sha256="different" if different and change == "tokens" else "same",
                         rng_seed=1, input_sha256=question, finish_reason="stop", canvas_calls=[6], counts=counts)
            save(leaf / (question + "_audit.json"), audit)
            save(leaf / (question + "_clean.json"), dict(audit, clean_W_seconds=1, captures_inside=0,
                 compiles_inside=0, dynamo_stat_delta=0, allocation_retries=0))
            scores.append(dict(id=question, parsed=not (different and change == "parse"), has_final=True,
                               precision=0, recall=0, f1=0))
        files = {p.name: digest(p.read_bytes()) for p in leaf.glob("*.json")}
        save(leaf / "final_complete.json", dict(status="complete", requests=2, files=files))
        save(root / "scores" / (arm + ".json"), dict(rows=scores, status="independent_decoding_and_official_scores_agree",
             shard_sha256=digest((leaf / "final_complete.json").read_bytes()), grader_sha256="grader", tokenizer_sha256="tokenizer"))


@pytest.mark.parametrize("change", ["tokens", "parse", "route"])
def test_reproducible_allkept_still_has_to_match_native(tmp_path, change):
    write_controls(tmp_path, change)
    with pytest.raises(ValueError):
        verify_controls(tmp_path)


def test_native_and_allkept_pass_with_identical_trajectories(tmp_path):
    write_controls(tmp_path, None)
    assert verify_controls(tmp_path)["status"] == "passed"
