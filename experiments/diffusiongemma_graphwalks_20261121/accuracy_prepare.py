"""Freeze the expanded 45K development cohort from the verified inventory."""

import os
from pathlib import Path
import shutil

from .campaign import STUDY, load, manifests
from .checkpoints import file_hash
from .prepare import MODEL, PARQUET_SHA256, digest, graph_digest, json_bytes, save
from .runner import request_seed

PREVIOUS = STUDY / "preparation/attempt002/rendered"
PREPARED = STUDY / "preparation/attempt003/rendered"
SOURCE = STUDY / "source/attempt001/private/graphwalks_128k_and_shorter.parquet"


def prepare():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    if file_hash(SOURCE) != PARQUET_SHA256:
        raise ValueError("Pinned parquet checksum differs")
    original_receipt = load(PREVIOUS / "receipt.json")
    original = {split: manifests(PREVIOUS, split) for split in original_receipt["splits"]}
    for split, entries in original.items():
        if digest(json_bytes(entries)) != original_receipt["splits"][split]["sha256"]:
            raise ValueError(f"Original manifest changed: {split}")

    inventory = load(PREVIOUS / "private/inventory.json")
    reserved = {row["graph_sha256"] for rows in original.values() for row in rows}
    development, promoted, exposed = [], [], []
    development_45k = [row for row in original["development"] if row["bin"] == "45k"]
    types = sorted({row["problem_type"] for row in development_45k})
    if len(types) != 2:
        raise ValueError("Expected two problem types")
    for kind in types:
        existing = [row for row in development_45k if row["problem_type"] == kind]
        unused = [row for row in inventory if row.get("bin") == "45k" and row["problem_type"] == kind
                  and row["exposure"] == "exposed" and row["graph_sha256"] not in reserved]
        promotion = [row for row in original["confirmation_reserve"]
                     if row["bin"] == "45k" and row["problem_type"] == kind][:7]
        if (len(existing), len(unused), len(promotion)) != (4, 4, 7):
            raise ValueError("Unexpected 45K inventory")
        development.extend(existing + unused + promotion)
        exposed.extend(unused)
        promoted.extend(promotion)
    moved = {row["graph_sha256"] for row in promoted}
    reserve = [row for row in original["confirmation_reserve"] if row["graph_sha256"] not in moved]
    calibration = [row for row in original["calibration"] if row["bin"] == "45k"]
    for kind in types:
        if sum(row["bin"] == "45k" and row["problem_type"] == kind for row in reserve) != 31:
            raise ValueError("Expected 31 remaining untouched graphs per 45K type")
        if sum(row["problem_type"] == kind for row in calibration) != 4:
            raise ValueError("Expected four calibration graphs per 45K type")
    splits = {"development": development, "calibration": calibration, "confirmation_reserve": reserve}
    graphs = [row["graph_sha256"] for rows in splits.values() for row in rows]
    if len(set(graphs)) != len(graphs) or any(row["exposure"] != "unexposed" for row in reserve):
        raise ValueError("Graph overlap or exposed confirmation graph")

    os.umask(0o077)
    private = PREPARED / "private"
    private.mkdir(parents=True, exist_ok=False)
    model = Path(MODEL)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    if (file_hash(model / "tokenizer.json") != original_receipt["tokenizer_sha256"]
            or digest(tokenizer.chat_template.encode()) != original_receipt["chat_template_sha256"]):
        raise ValueError("Tokenizer identity changed")
    archived_gold = load(PREVIOUS / "private/gold.json")
    gold = {}
    index = -1
    rerender = {row["source_row"]: row for row in exposed}
    for batch in pq.ParquetFile(SOURCE).iter_batches(batch_size=8):
        for source in batch.to_pylist():
            index += 1
            if index not in rerender:
                continue
            row = rerender[index]
            prompt = source["prompt"]
            if (digest(json_bytes(source)) != row["source_sha256"]
                    or digest(prompt.encode()) != row["prompt_sha256"]
                    or graph_digest(prompt) != row["graph_sha256"]):
                raise ValueError(f"Official source identity differs for {row['id']}")
            encoded = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                    tokenize=True, add_generation_prompt=True,
                                                    enable_thinking=True)
            tokens = list(encoded["input_ids"])
            if len(tokens) != row["prompt_tokens"] or digest(json_bytes(tokens)) != row["input_sha256"]:
                raise ValueError(f"Rendered input differs for {row['id']}")
            save(private / f"{row['id']}.json", tokens)
            gold[row["id"]] = source["answer_nodes"]
    if len(gold) != 8:
        raise ValueError("Missing exposed gold")
    for row in development + calibration:
        question = row["id"]
        if question not in gold:
            source = PREVIOUS / "private" / f"{question}.json"
            if digest(json_bytes(load(source))) != row["input_sha256"]:
                raise ValueError(f"Archived input differs for {question}")
            shutil.copyfile(source, private / source.name)
            gold[question] = archived_gold[question]
    for split, rows in splits.items():
        save(private / f"{split}.json", rows)
    save(private / "gold.json", gold)
    receipt = {key: original_receipt[key] for key in (
        "dataset_revision", "parquet_sha256", "dataset_card_sha256", "grader_sha256",
        "tokenizer_sha256", "chat_template_sha256", "sampler_settings")}
    save(PREPARED / "receipt.json", {**receipt,
        "original_preparation_sha256": file_hash(PREVIOUS / "receipt.json"),
        "original_inventory_sha256": file_hash(PREVIOUS / "private/inventory.json"),
        "original_gold_sha256": file_hash(PREVIOUS / "private/gold.json"),
        "panel_gold_sha256": file_hash(private / "gold.json"),
        "splits": {name: {"questions": len(rows), "sha256": digest(json_bytes(rows))}
                   for name, rows in splits.items()},
        "calibration_45k": 8, "development_45k": 30, "development_per_task": 15,
        "development_existing": 8, "development_exposed_added": 8,
        "development_from_reserve": 14, "confirmation_45k_remaining": 62,
        "confirmation_45k_remaining_per_task": 31,
        "seed_schedule_sha256": digest(json_bytes([(r["id"], request_seed(r["id"]))
                                                   for r in development + calibration])),
    })


if __name__ == "__main__":
    prepare()
