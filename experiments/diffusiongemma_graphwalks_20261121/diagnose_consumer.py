"""Compare two selected-page reductions on the same native development states."""

import argparse
import json
import math
import os
from pathlib import Path

from .native_splits import native_global_splits
from .prepare import digest, json_bytes, save
from .runner import Worker, replay_key


def compare(worker, row, tokens, out):
    import torch
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
    from experiments.diffusiongemma_longbench_20261117 import kernels

    native = FlashAttentionImpl.forward
    rt = worker.rt
    records = []

    def shadow(impl, layer, q, k, v, cache, metadata, output, *args, **kwargs):
        result = native(impl, layer, q, k, v, cache, metadata, output, *args, **kwargs)
        if (not worker.native.STATE.get("active") or metadata is None or rt.phase != "denoise"
                or impl.head_size != 512 or (rt.canvas, rt.call) not in {(1, 1), (1, 5), (2, 1)}):
            return result
        layer_id = int(layer.layer_name.split("layers.")[1].split(".")[0])
        n, length = metadata.num_actual_tokens, rt.length
        if metadata.seq_lens.tolist() != [length] or metadata.causal.tolist() != [0]:
            raise ValueError("Native denoising geometry disagrees with selected-page geometry")
        keep = torch.ones((16 * math.ceil(n / 128), math.ceil(length / 64)), device=q.device, dtype=torch.bool)
        layout = kernels.fa4_layout(cache, metadata.block_table[0], length, kernels.make_lists(keep), n, 16)
        if layout[1].tolist() != [length] * len(keep):
            raise ValueError("Packed length differs from native KV length")
        splits = native_global_splits(impl, q, metadata)
        # Validate the physical page mapping independently of list compaction.
        page_size = min(64, cache.shape[2])
        offsets = torch.arange(0, length, page_size, device=q.device)
        physical = metadata.block_table[0, offsets // cache.shape[2]]
        heads = torch.arange(len(keep), device=q.device) // math.ceil(n / 128) // 8
        base = physical[None, :] * 2 + heads[:, None] if layout[3] else physical[None, :]
        expected = base * (cache.shape[2] // page_size) + (offsets % cache.shape[2] // page_size)
        if not (layout[0][:, :len(offsets)] == expected).all():
            raise ValueError("Packed logical-to-physical page mapping changed")
        item = dict(layer=layer_id, canvas=rt.canvas, call=rt.call, n=n, length=length,
                    resolved_split_count=splits, metadata_splits=metadata.max_num_splits,
                    cache_page_size=cache.shape[2], cache_stride=list(cache.stride()))
        flags = torch.zeros(layout[2].numel() - 1, device=q.device, dtype=torch.int32)
        for label, count, flag in (("legacy", 1, None), ("static_matched_splits", splits, None),
                                   ("dynamic_matched_splits", splits, flags)):
            selected = kernels.consume_paged_fa4(q[:n], cache, layout, length, impl.scale,
                                                 num_splits=count, bidirectional_flags=flag)
            delta = (selected.float() - output[:n].float()).abs()
            item[label] = dict(unequal=int(delta.count_nonzero()), max_abs=float(delta.max()),
                               mean_abs=float(delta.mean()), elements=delta.numel())
        records.append(item)
        save(out / f"{row['id']}_c{rt.canvas}_n{rt.call}_l{layer_id}.json", item)
        return result

    FlashAttentionImpl.forward = shadow
    try:
        record, _ = worker.request(row, tokens, clean=False)
    finally:
        FlashAttentionImpl.forward = native
    if len(records) != 15:
        raise ValueError(f"Expected 15 native GLOBAL states, got {len(records)}")
    return record


def main(campaign, reservation, out):
    os.umask(0o077)
    out.mkdir(exist_ok=False, parents=True)
    prepared = campaign / "preparation/attempt002/rendered/private"
    development = json.loads((prepared / "development.json").read_text())
    worker = Worker(reservation, "dense_piecewise", 0, 128)
    for question in ("gw-611", "gw-664"):
        row = next(r for r in development if r["id"] == question)
        tokens = json.loads((prepared / (question + ".json")).read_text())
        if digest(json_bytes(tokens)) != row["input_sha256"]:
            raise ValueError("Input fingerprint mismatch")
        record = compare(worker, row, tokens, out)
        frozen = json.loads((campaign / "qualification/attempt001/dense_piecewise" /
                             (question + "_audit.json")).read_text())
        if replay_key(record) != replay_key(frozen):
            raise ValueError("Shadow diagnostic changed native trajectory")
        save(out / (question + "_complete.json"), {"native_trajectory_reproduced": True})
    save(out / "final_complete.json", {"status": "complete", "graphs": 2, "same_state_comparisons": 30})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "reservation", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.campaign, args.reservation, args.out)
