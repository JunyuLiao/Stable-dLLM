"""Measure sampled dense GLOBAL/LOCAL attention GPU activity on native trajectories."""

import argparse
import json
import os
from pathlib import Path

from scripts.v31_refresh_headroom_profile import PREFIX, summarize_chrome
from .prepare import digest, json_bytes, save
from .runner import Worker, replay_key, verify_sources


def profile(config_path, qualification, out):
    os.umask(0o077)
    config = json.loads(config_path.read_text())
    verify_sources(config)
    private = out / "private"
    private.mkdir(parents=True, exist_ok=False)
    worker = Worker(Path(config["reservation"]), "dense_piecewise", 0.0, 128)
    import torch
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    prepared = Path(config["prepared"]) / "private"
    rows = json.loads((prepared / "development.json").read_text())
    if digest(json_bytes(rows)) != config["manifest_sha256"]:
        raise ValueError("Changed development manifest")
    rt = worker.rt
    original = FlashAttentionImpl.forward
    results = []
    for item in config["ids"]:
        row = next(r for r in rows if r["id"] == item)
        tokens = json.loads((prepared / (item + ".json")).read_text())
        if digest(json_bytes(tokens)) != row["input_sha256"]:
            raise ValueError("Changed headroom input")
        full = json.loads((qualification / "dense_full_fix51994" / (item + "_clean.json")).read_text())
        warm, _ = worker.request(row, tokens, clean=True)
        if replay_key(warm) != replay_key(full):
            raise ValueError("Headroom warm-up changed the native trajectory")
        total = full["counts"]["N"]
        # Each sample represents a disjoint contiguous group of denoising calls.
        groups = min(8, total)
        weights = {}
        for i in range(groups):
            beginning, end = total * i // groups, total * (i + 1) // groups
            weights[1 + (beginning + end - 1) // 2] = end - beginning
        trace = None
        samples = []
        labels = {}

        def measured(impl, layer, q, k, v, cache, metadata, output, *args, **kwargs):
            nonlocal trace, labels
            call = rt.counts["N"]
            if (not worker.native.STATE.get("active") or metadata is None or rt.phase != "denoise"
                    or call not in weights):
                return original(impl, layer, q, k, v, cache, metadata, output, *args, **kwargs)
            index = int(layer.layer_name.split("layers.")[1].split(".")[0])
            if index == 0:
                trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                           torch.profiler.ProfilerActivity.CUDA])
                trace.start()
                labels = {}
            scope = "global" if impl.head_size == 512 else "local"
            if trace is None or str(index) in labels:
                raise ValueError("Unexpected attention dispatch order")
            labels[str(index)] = scope
            with torch.profiler.record_function(PREFIX + str(index)):
                result = original(impl, layer, q, k, v, cache, metadata, output, *args, **kwargs)
            if index == 29:
                trace.stop()
                path = private / f"{item}_call{call}.json"
                trace.export_chrome_trace(str(path))
                # Exclude copy and memset records. Scope attribution uses the
                # CPU launch correlation of each individual GPU kernel.
                events = [e for e in json.loads(path.read_text())["traceEvents"]
                          if e.get("cat") not in ("gpu_memcpy", "gpu_memset")]
                data = summarize_chrome(events, labels)
                if list(labels.values()).count("global") != 5 or len(labels) != 30:
                    raise ValueError("Missing native layers in kernel profile")
                categories = data["exclusive_activity_categories"]
                samples.append({"call": call, "represented_calls": weights[call],
                                "global": categories.get("global"), "local": categories.get("local"),
                                "unlinked_activities": data["unlinked_activities"]})
                trace = None
            return result

        FlashAttentionImpl.forward = measured
        try:
            record, _ = worker.request(row, tokens, clean=True)
        finally:
            FlashAttentionImpl.forward = original
            if trace is not None:
                trace.stop()
        if replay_key(record) != replay_key(full) or len(samples) != groups:
            raise ValueError("Headroom diagnostic changed or incompletely sampled the native trajectory")
        linked = all(s["global"] and s["local"] for s in samples)
        fraction = {}
        if linked:
            for scope in ("global", "local"):
                estimated_ms = sum(s[scope]["activity_sum_ms"] * s["represented_calls"] for s in samples)
                fraction[scope] = estimated_ms / (1000 * full["clean_W_seconds"])
        results.append({"id": item, "bin": row["bin"], "N": total, "clean_FULL_W_seconds": full["clean_W_seconds"],
                        "coverage": "linked" if linked else "missing kernel correlation",
                        "estimated_denoising_kernel_time_fraction_of_clean_W": fraction, "samples": samples})
    save(out / "final_complete.json", {"results": results, "status": "completed_diagnostic",
         "interpretation": "CPU-correlated kernel activity inside native PIECEWISE attention on a matched trajectory; "
                           "systematic call-sample estimate divided by independently measured corrected-FULL W; "
                           "excludes prefill and commit, may include overlapping activity."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "qualification", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    profile(args.config, args.qualification, args.out)
