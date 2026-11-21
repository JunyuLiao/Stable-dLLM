"""Verify the pinned November vLLM, Hopper FA4, model and projection identity."""

import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import sys

from .prepare import MODEL, digest

PIN = Path("results/diffusiongemma_ruler4k130_global70_20261120/attempt001/protocol.json")


def runtime_identity():
    import torch

    pinned = json.loads(PIN.read_text())["runtime_identity"]
    python = digest(Path(sys.executable).read_bytes())
    if python != pinned["interpreter_sha256"]:
        raise ValueError("Pinned Python interpreter changed")
    root = Path(importlib.util.find_spec("vllm").origin).parent
    packages = {name: importlib.metadata.version(name) for name in pinned["packages"]}
    if packages != pinned["packages"]:
        raise ValueError("Pinned runtime package versions changed")
    fields = {}
    for group in ("upstream_sources", "vllm_compiled_binaries"):
        fields[group] = {name: digest((root / name).read_bytes()) for name in pinned[group]}
        if fields[group] != pinned[group]:
            raise ValueError(f"Pinned vLLM {group} changed")
    model = Path(MODEL)
    for name, details in pinned["model_files"].items():
        file = model / name
        attributes = file.stat()
        if [attributes.st_size, attributes.st_mtime_ns] != details["stat"]:
            raise ValueError(f"Pinned model file stat changed for {name}")
        actual_hash = file.resolve().name if name.endswith(".safetensors") else digest(file.read_bytes())
        if actual_hash != details["sha256"]:
            raise ValueError(f"Pinned model file identity changed for {name}")
    banks = {
        str(layer): digest((torch.randn((2, 512, 32), generator=torch.Generator().manual_seed(1729 + layer))
                           / math.sqrt(32)).numpy().tobytes())
        for layer in (5, 11, 17, 23, 29)
    }
    if banks != pinned["gaussian_bank_identity"]:
        raise ValueError("Projection bank identity changed")
    return {"interpreter_sha256": python, "packages": packages, **fields, "model_revision": model.name,
            "model_files": pinned["model_files"], "gaussian_bank_sha256": banks, "sampler": pinned["sampler"],
            "weight_hash_mode": "Hugging Face content-addressed blob names and pinned stat for safetensors"}
