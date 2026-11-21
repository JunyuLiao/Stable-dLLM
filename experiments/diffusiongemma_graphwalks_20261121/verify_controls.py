"""Seal native/all-kept parity from complete source-bound qualification records."""

import argparse
import json
from pathlib import Path

from .prepare import digest, save
from .runner import assert_clean, replay_key

CONTROLS = ("dense_full_fix51994", "dense_piecewise", "allkept_paged_fa4")
QUESTIONS = ("gw-611", "gw-664")


def read(path):
    return json.loads(path.read_text())


def verify_controls(qualification):
    identity = None
    reference = {}
    files = {}
    for arm in CONTROLS:
        leaf = qualification / arm
        config_path = qualification / "private" / (arm + ".json")
        config = read(config_path)
        marker = read(leaf / "final_complete.json")
        scores_path = qualification / "scores" / (arm + ".json")
        scores = read(scores_path)
        required = {"runtime_receipt.json", "config_binding.json"}
        required.update(q + suffix for q in QUESTIONS for suffix in ("_audit.json", "_clean.json"))
        if (config["arm"] != arm or tuple(config["ids"]) != QUESTIONS or config["split"] != "development"
                or config["clean"] is not True or marker["status"] != "complete" or marker["requests"] != 2
                or not required.issubset(marker["files"])
                or read(leaf / "config_binding.json")["sha256"] != digest(config_path.read_bytes())
                or scores["status"] != "independent_decoding_and_official_scores_agree"
                or [r["id"] for r in scores["rows"]] != list(QUESTIONS)
                or scores["shard_sha256"] != digest((leaf / "final_complete.json").read_bytes())):
            raise ValueError(f"Incomplete source, audit, clean or score receipts for {arm}")
        for name, expected in marker["files"].items():
            if digest((leaf / name).read_bytes()) != expected:
                raise ValueError(f"Changed qualification artifact {arm}/{name}")
        rt = read(leaf / "runtime_receipt.json")
        key = (config["source_commit"], config["source_hashes"], config["prepared"], config["manifest_sha256"],
               config["reservation"], rt["gpu_uuid"], rt["mask_fix"], rt["native_model_sha256"],
               scores["grader_sha256"], scores["tokenizer_sha256"])
        if identity is not None and identity != key:
            raise ValueError(f"Control runtime or scoring identity differs for {arm}")
        identity = key
        if rt["global_layers"] != [5, 11, 17, 23, 29] or rt["local_dense"] is not True:
            raise ValueError("Incorrect attention scope")
        for q, score in zip(QUESTIONS, scores["rows"], strict=True):
            audit = read(leaf / (q + "_audit.json"))
            clean = read(leaf / (q + "_clean.json"))
            assert_clean(clean)
            a = audit["counts"]
            if (audit["arm"] != arm or clean["arm"] != arm or audit["id"] != q
                    or replay_key(audit) != replay_key(clean) or not clean["clean_W_seconds"] > 0
                    or a["global_eligible"] <= 0 or a["global_kept"] != a["global_eligible"]
                    or a["local_eligible"] <= 0 or a["local_kept"] != a["local_eligible"]):
                raise ValueError(f"Within-arm parity or work failed for {q}/{arm}")
            if arm == "allkept_paged_fa4":
                layers = 5 * a["N"]
                refresh = 5 * sum((n + 3) // 4 for n in audit["canvas_calls"])
                if (a["consumer_paged_calls"] != layers or a["consumer_fa4_launches"] < layers
                        or a["refresh_layer_calls"] != refresh or a["held_layer_calls"] != layers - refresh
                        or a["global_dense_fallback"] or a["discovery_qk_passes"]):
                    raise ValueError(f"All-kept page-dispatch or r4 lifecycle failed for {q}")
            paired = (replay_key(audit), audit["input_sha256"], audit["rng_seed"],
                      score["has_final"], score["parsed"], score["precision"], score["recall"], score["f1"])
            if q in reference and paired != reference[q]:
                raise ValueError(f"Native/all-kept token, trajectory or official score mismatch for {q}/{arm}")
            reference[q] = paired
        files[arm] = dict(shard_sha256=scores["shard_sha256"], independent_scores_sha256=digest(scores_path.read_bytes()))
    return dict(status="passed", source_commit=identity[0], manifest_sha256=identity[3],
                ids=list(QUESTIONS), arms=list(CONTROLS), receipts=files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qualification", type=Path)
    args = parser.parse_args()
    save(args.qualification / "controls_complete.json", verify_controls(args.qualification))
