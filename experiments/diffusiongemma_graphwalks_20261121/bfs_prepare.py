"""Freeze the original 50 GraphWalks BFS questions in the 45K bin."""

import os
import shutil
from pathlib import Path

from .accuracy import sha, verify_files
from .campaign import STUDY, load, manifests
from .checkpoints import file_hash, seal_json
from .prepare import PARQUET_SHA256, save
from .runner import request_seed

PRIOR = STUDY / "attempt003"
RENDERED = STUDY / "preparation/attempt003/rendered"
ORIGINAL = STUDY / "preparation/attempt002/rendered"
PREPARED = STUDY / "preparation/attempt004/rendered"
SOURCE = STUDY / "source/attempt001/private/graphwalks_128k_and_shorter.parquet"
COHORTS = {"development": 15, "calibration": 4, "confirmation_reserve": 31}
EXECUTION = "4f73e316a5f5a9ef2b79324ba4cdf591b53620bd"


def prior_seals():
    final_file = PRIOR / "final_complete.json"
    final = load(final_file)
    publication = PRIOR / "publication/attempt001"
    verified = load(publication / "verification.json")
    if (final["status"] != "complete_accuracy_only_independently_rescored_released"
            or final["source_commit"] != EXECUTION or final["requests"] != 570
            or final["publication_sha256"] != file_hash(publication / "verification.json")
            or final["protocol_sha256"] != file_hash(PRIOR / "protocol.json")
            or verified["preparation_sha256"] != file_hash(RENDERED / "receipt.json")):
        raise ValueError("Prior accuracy execution and publication identity differ")
    verify_files(publication, verified["artifact_hashes"])
    return load(PRIOR / "protocol.json"), load(publication / "rescore.json")


def verified_splits(prepared):
    receipt = load(prepared / "receipt.json")
    splits = {name: manifests(prepared, name) for name in COHORTS}
    for name, rows in splits.items():
        if sha(rows) != receipt["splits"][name]["sha256"]:
            raise ValueError(f"Stored split fingerprint differs: {prepared}/{name}")
    return receipt, splits


def prepare():
    import pyarrow.parquet as pq

    os.umask(0o077)
    prior_seals()
    rendered, latest = verified_splits(RENDERED)
    _, original = verified_splits(ORIGINAL)
    if (file_hash(ORIGINAL / "receipt.json") != rendered["original_preparation_sha256"]
            or file_hash(ORIGINAL / "private/gold.json") != rendered["original_gold_sha256"]
            or file_hash(RENDERED / "private/gold.json") != rendered["panel_gold_sha256"]
            or file_hash(SOURCE) != PARQUET_SHA256):
        raise ValueError("Archived preparation or official release changed")
    reserve = {row["id"]: row for row in original["confirmation_reserve"]}
    selected = {name: [r for r in rows if r["bin"] == "45k" and r["problem_type"] == "bfs"]
                for name, rows in latest.items()}
    if {name: len(rows) for name, rows in selected.items()} != COHORTS:
        raise ValueError("BFS inventory differs from the frozen split counts")
    for row in selected["confirmation_reserve"]:
        if reserve[row["id"]] != row or row["exposure"] != "unexposed":
            raise ValueError("Reserve row differs from the original 45K reserve")
    cohort = [row for rows in selected.values() for row in rows]
    for key in ("id", "graph_sha256", "source_row"):
        if len({row[key] for row in cohort}) != 50:
            raise ValueError(f"Expected 50 distinct BFS questions by {key}")
    # Check the answers against the hash-bound release as well as the archived
    # gold. Read only selected answers into the new scorer's private directory.
    selected_indices = {row["source_row"]: row for row in cohort}
    official_gold = {}
    index = -1
    for batch in pq.ParquetFile(SOURCE).iter_batches(batch_size=8):
        for source in batch.to_pylist():
            index += 1
            if index in selected_indices:
                row = selected_indices[index]
                if sha(source) != row["source_sha256"]:
                    raise ValueError("Selected GraphWalks parquet row changed")
                official_gold[row["id"]] = source["answer_nodes"]
    if len(official_gold) != 50:
        raise ValueError("Missing official gold")
    private = PREPARED / "private"
    private.mkdir(parents=True)
    for name, rows in selected.items():
        archive = ORIGINAL if name == "confirmation_reserve" else RENDERED
        archive_gold = load(archive / "private/gold.json")
        for row in rows:
            question = row["id"]
            input_file = archive / "private" / f"{question}.json"
            tokens = load(input_file)
            if (sha(tokens) != row["input_sha256"] or len(tokens) != row["prompt_tokens"]
                    or official_gold[question] != archive_gold[question]):
                raise ValueError(f"Input or gold differs from the frozen source for {question}")
            shutil.copyfile(input_file, private / input_file.name)
    save(private / "bfs.json", cohort)
    save(private / "gold.json", official_gold)
    save(private / "cohorts.json", {name: [row["id"] for row in rows] for name, rows in selected.items()})
    seal_json(PREPARED / "receipt.json", {
        **{key: rendered[key] for key in ("dataset_revision", "parquet_sha256", "dataset_card_sha256",
                                         "grader_sha256", "tokenizer_sha256", "chat_template_sha256", "sampler_settings")},
        "splits": {"bfs": {"questions": len(cohort), "sha256": sha(cohort)}},
        "cohorts": COHORTS, "cohorts_sha256": file_hash(private / "cohorts.json"),
        "gold_sha256": file_hash(private / "gold.json"),
        "seed_schedule_sha256": sha([(r["id"], request_seed(r["id"])) for r in cohort]),
        "prior_completion_sha256": file_hash(PRIOR / "final_complete.json"),
        "prior_preparation_sha256": file_hash(RENDERED / "receipt.json"),
        "original_preparation_sha256": file_hash(ORIGINAL / "receipt.json"),
        "verified_source_rows": len(official_gold), "previously_untouched_bfs": 31,
    })


if __name__ == "__main__":
    prepare()
