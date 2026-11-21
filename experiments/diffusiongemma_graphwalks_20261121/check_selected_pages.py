"""Check ragged selected-page attention against independent masked FP64 rows."""

import argparse
import math
from pathlib import Path

from .prepare import save


def run(out):
    import torch
    from experiments.diffusiongemma_longbench_20261117 import kernels

    torch.manual_seed(117)
    rows = []
    for n, length, splits in ((256, 44995, 2), (129, 90513, 3), (65, 4161, 4), (255, 1301, 2)):
        page_size = 32
        pages = math.ceil(length / page_size)
        cache = torch.randn((pages, page_size, 2, 1024), device="cuda", dtype=torch.bfloat16)
        table = torch.randperm(pages, device="cuda", dtype=torch.int32)
        q = torch.randn((n, 16, 512), device="cuda", dtype=torch.bfloat16)
        qb, jt = math.ceil(n / 128), math.ceil(length / 64)
        tiles = torch.arange(jt, device="cuda")
        units = torch.arange(16 * qb, device="cuda")[:, None]
        keep = (tiles[None] + units) % (3 + units % 7) == 0
        keep[:, -1] = True
        # A thin support and a different head with the same query block
        # exercise independent lengths, including a partial final KV tile.
        keep[0, :-1] = False
        # SplitKV on this SM90 revision expects at least one tile per split.
        # Test attainable native support under the canvas-mandatory contract.
        mandatory_start = (length - n) // 64
        keep[:, mandatory_start:] = True
        packed = kernels.fa4_layout(cache.transpose(1, 2), table, length, kernels.make_lists(keep), n, 16)
        flags = torch.zeros(packed[2].numel() - 1, dtype=torch.int32, device="cuda")
        result = kernels.consume_paged_fa4(q, cache.transpose(1, 2), packed, length, 0.125,
                                           num_splits=splits, bidirectional_flags=flags)
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite output on valid sparse queries")
        all_positions = torch.arange(length, device="cuda")
        worst = 0.
        for h in (0, 1, 7, 8, 15):
            for i in sorted({0, min(127, n - 1), n - 1}):
                positions = all_positions[keep[h * qb + i // 128, all_positions // 64]]
                if packed[1][h * qb + i // 128].item() != len(positions):
                    raise ValueError("Incorrect selected token length")
                physical = cache[table[positions // page_size].long(), positions % page_size, h // 8]
                keys, values = physical.double().split(512, dim=1)
                exact = ((keys @ q[i, h].double()) * 0.125).softmax(0) @ values
                relative = float(torch.linalg.vector_norm(result[i, h].double() - exact) /
                                 torch.linalg.vector_norm(exact))
                worst = max(worst, relative)
        if worst > 0.01:
            raise ValueError(f"Selected-page masked FP64 relative error {worst:.5g} exceeds 0.01")
        rows.append(dict(query_rows=n, length=length, splits=splits, worst_sampled_relative_l2=worst))
    save(out, dict(status="passed", source="synthetic shuffled physical pages, heterogeneous per-head/Q128 masks",
                   sampled_relative_l2_limit=0.01, rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
