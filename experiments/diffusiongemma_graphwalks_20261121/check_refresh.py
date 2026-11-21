"""GPU checks for paged summaries, exact selection and C-gate weights."""

import argparse
import math
import os
from pathlib import Path
from types import SimpleNamespace

from .prepare import save
from .native_splits import native_global_splits


def test_selected_pages(q, data, table, length):
    """Compare retained-only attention to FP64 across heads, Q128 units, and tails."""
    import torch
    from experiments.diffusiongemma_longbench_20261117 import kernels

    n, heads, dim = q.shape
    qb, jt = math.ceil(n / 128), math.ceil(length / 64)
    mask = torch.zeros((heads * qb, jt), device=q.device, dtype=torch.bool)
    for unit in range(heads * qb):
        tiles = {(unit * 19) % jt, (unit + 3) % jt}
        if unit % 3 == 0:
            tiles = {jt - 1}
        elif unit % 3 == 1:
            tiles.add(jt - 1)
        mask[unit, sorted(tiles)] = True
    mandatory_start = (length - n) // 64
    mask[:, mandatory_start:] = True
    cache = data.permute(0, 2, 1, 3)
    layout = kernels.fa4_layout(cache, table, length, kernels.make_lists(mask), n, heads)
    flags = torch.zeros(layout[2].numel() - 1, device=q.device, dtype=torch.int32)
    splits = native_global_splits(
        SimpleNamespace(head_size=512, num_heads=16, num_kv_heads=2), q,
        SimpleNamespace(max_query_len=n, max_seq_len=length,
                        query_start_loc=torch.tensor([0, n], device=q.device), max_num_splits=0))
    # Independent canonical logical-position enumeration. Retained indices
    # include unordered physical pages, partial KV64 tails, a singleton tile,
    # and different supports across GQA heads and adjacent Q128 blocks.
    positions = torch.arange(length, device=q.device)
    inputs = sorted({0, min(n - 1, 127), min(n - 1, 128), n - 1})
    errors = []
    for held in (False, True):
        if held:
            # The same selected logical pages must read the changed live V.
            last_page = int(table[-1])
            data[last_page, :, :, dim:].add_(0.25)
        output = kernels.consume_paged_fa4(q, cache, layout, length, 1.0, num_splits=splits,
                                           bidirectional_flags=flags)
        for row in inputs:
            for head in range(heads):
                unit = head * qb + row // 128
                valid = positions[mask[unit, positions // 64]]
                page_size = data.shape[1]
                kv = data[table[valid // page_size].long(), valid % page_size, head // 8].double()
                weights = torch.softmax(kv[:, :dim] @ q[row, head].double(), dim=0)
                reference = weights @ kv[:, dim:]
                observed = output[row, head].double()
                torch.testing.assert_close(observed, reference, atol=0.00125, rtol=0.012)
                errors.append(float((observed - reference).abs().max()))
    return {"sampled_rows_per_head": len(inputs), "heads": heads, "native_splits": splits,
            "mandatory_tiles_per_unit": jt - mandatory_start,
            "minimum_selected_tiles_per_unit": int(mask.sum(1).min()),
            "max_abs_vs_fp64": max(errors), "atol": 0.00125, "rtol": 0.012, "held_live_update": True}


def check(out):
    import torch
    from experiments.diffusiongemma_longbench_20261117 import kernels, runtime
    from experiments.diffusiongemma_longbench_20261117.derived_cache import LayerCache
    from experiments.diffusiongemma_longbench_20261117.selector_optimizations import mass_exact_prefix

    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(421)
    records = []
    for length, n, page_size in ((44719, 256, 32), (89611, 129, 32), (327, 1, 16)):
        pages = math.ceil(length / page_size)
        table = torch.randperm(pages, device=device, generator=generator, dtype=torch.int32)
        data = torch.randn((pages, page_size, 2, 1024), generator=generator, device=device, dtype=torch.bfloat16) * 0.02
        q = torch.randn((n, 16, 512), generator=generator, device=device, dtype=torch.bfloat16) * 0.02
        cache = data.permute(0, 2, 1, 3)
        bank = torch.randn((2, 512, 32), generator=generator, device=device) / math.sqrt(32)
        ref = LayerCache(device, q.dtype, True, True)
        candidate = LayerCache(device, q.dtype, True, True)
        for canvas, start in ((1, length - n - 9), (1, length - n - 9), (2, length - n)):
            # Emulate write/commit of the live portion of the native cache.
            positions = torch.arange(start, length, device=device)
            active_pages = table[positions // page_size].long()
            active_offsets = positions % page_size
            data[active_pages, active_offsets] *= -1
            k, _, rn, _ = ref.update(cache, table, length, start, canvas, bank)
            _, _, cn, _ = candidate.update(cache, table, length, start, canvas, bank, copy_keys=False)
            torch.testing.assert_close(cn, rn, rtol=0, atol=0)
            ref_stats = kernels.statistics(q, k, ref.projected[:length], 1.0, rows=128)
            page_stats = kernels.statistics(q, cache, candidate.projected[:length], 1.0, rows=128,
                                           page_table=table, length=length)
            torch.testing.assert_close(ref_stats.lm, page_stats.lm, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(ref_stats.maximum, page_stats.maximum, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(ref_stats.mean, page_stats.mean, rtol=1e-6, atol=1e-6)
            qi = torch.arange(math.ceil(length / 64), device=device)
            must = (qi * 64 < start + n) & ((qi + 1) * 64 > start)
            assert must.any()
            for budget in (32, 64, 128, 256, 512):
                assert torch.equal(mass_exact_prefix(ref_stats, must, budget),
                                   mass_exact_prefix(page_stats, must, budget))
            norm = rn[torch.arange(16, device=device) // 8].repeat_interleave(math.ceil(n / 128))
            interval = (start // 64, math.ceil((start + n) / 64))
            ref_mask = kernels.online(ref_stats, norm, must, 0.021, mandatory_interval=interval)
            new_mask = kernels.online(page_stats, norm, must, 0.021, mandatory_interval=interval)
            assert torch.equal(new_mask, ref_mask)
            assert torch.equal(new_mask, kernels.online(page_stats, norm, must, 0.021,
                                torch.ones((16 * math.ceil(n / 128), 128), device=device), mandatory_interval=interval))
            # The unit with invalid statistics falls back to its eligible support.
            corrupted = SimpleNamespace(lm=page_stats.lm.clone())
            corrupted.lm[0, 0, 0] = torch.inf
            keep = mass_exact_prefix(corrupted, must, 32)
            assert corrupted.fallback_units[0] and keep[0, 1:].all()
            del ref_stats, page_stats, corrupted
        records.append({"kv_length": length, "query_rows": n, "page_size": page_size, "parity": True,
                        "heterogeneous_consumer": test_selected_pages(q, data, table, length)})
        if length == 89611:
            records[-1]["one_query_heterogeneous_consumer"] = test_selected_pages(q[:1], data, table, length)
    # Native one-row final canvas at a long prefix. Exactly one mandatory
    # tile and one valid token remain at its tail; other heads consume
    # distinct optional prefix support on the very same layer call.
    length, n, page_size = 89857, 1, 32
    pages = math.ceil(length / page_size)
    table = torch.randperm(pages, device=device, generator=generator, dtype=torch.int32)
    data = torch.randn((pages, page_size, 2, 1024), generator=generator, device=device, dtype=torch.bfloat16) * 0.02
    q = torch.randn((n, 16, 512), device=device, generator=generator, dtype=torch.bfloat16) * 0.02
    records.append({"kv_length": length, "query_rows": n, "page_size": page_size,
                    "heterogeneous_consumer": test_selected_pages(q, data, table, length)})
    gate = runtime.Runtime("v2_cti_cgate_r4", cache_gate_weights=True)
    for canvas, length, calls in ((1, 129, 6), (2, 255, 2)):
        gate.canvas = canvas
        gate.gate.clear()
        gate.gate.bind(canvas * 256, length)
        for call in range(1, calls + 1):
            gate.call = call
            qb = math.ceil(length / 128)
            first, packed = gate.gate_weights(length, qb, device)
            reuse, reuse_packed = gate.gate_weights(length, qb, device)
            assert reuse is first and reuse_packed is packed
            gate.cache_gate_weights = False
            second, second_packed = gate.gate_weights(length, qb, device)
            assert torch.equal(first, second) and torch.equal(packed, second_packed)
            gate.cache_gate_weights = True
            accepted = torch.rand(length, generator=generator, device=device) > 0.5
            top = torch.randint(0, 7, (length,), device=device, generator=generator)
            probabilities = torch.rand(length, generator=generator, device=device)
            gate.gate.observe(accepted, top, probabilities, count=False)
    save(out, {"status": "pass", "shapes": records, "gate_packing_exact": True, "neutral_gate_support_exact": True,
               "coverage": "partial tiles, page permutations, changed live KV, canvas transitions, fallback and neutral gate"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("reservation", type=Path)
    args = parser.parse_args()
    from scripts.gpu_reservation import environment
    os.environ.update(environment(args.reservation))
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    check(args.out)
