"""Measure a copy-reduced paged FA4 consumer on matched synthetic 4K states."""

import argparse
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dg_ruler4k_global70 import bind_live_reservation, read, runtime, sha, write


def consume_into(q, cache, layout, length, output, packed_output, flash_attn):
    """Write FA4 results into adjacent slices, then reorder into native output."""
    n, heads, dim = q.shape
    pages, lengths, cuq, combined = layout
    page_size = cache.shape[2]
    packed = q.transpose(0, 1).contiguous().view(-1, 1, dim)
    groups = 1 if combined else cache.shape[1]
    query_per_group = n * heads // groups
    units_per_group = len(lengths) // groups
    alias = (cache.view(-1, page_size, 1, 2 * dim) if combined else
             cache.permute(0, 2, 1, 3).view(-1, page_size, groups, 2 * dim))
    for group in range(groups):
        indices = slice(group * units_per_group, (group + 1) * units_per_group)
        query = slice(group * query_per_group, (group + 1) * query_per_group)
        data = alias if combined else alias[:, :, group:group + 1]
        flash_attn(
            packed[query], data[..., :dim], data[..., dim:], cu_seqlens_q=cuq,
            seqused_k=lengths[indices], max_seqlen_q=128, max_seqlen_k=length,
            page_table=pages[indices], softmax_scale=1., causal=False, pack_gqa=False,
            out=packed_output[query],
        )
    output.copy_(packed_output.view(heads, n, dim).transpose(0, 1))


def probe(output, threshold_receipt):
    bind_live_reservation()
    import torch
    from experiments.diffusiongemma_longbench_20261117 import kernels
    from vllm.vllm_flash_attn.cute.interface import flash_attn_varlen_func

    output.mkdir(parents=True, exist_ok=False)
    cases = []
    rng = torch.Generator(device="cuda").manual_seed(42)
    for length, page_size in ((4209, 16), (4209, 32), (4465, 32)):
        n, heads, dim = 256, 16, 512
        npages = (length + page_size - 1) // page_size
        q = torch.randn(n, heads, dim, generator=rng, device="cuda", dtype=torch.bfloat16)
        cache = torch.randn(npages, page_size, 2, 2 * dim, generator=rng, device="cuda",
                            dtype=q.dtype).permute(0, 2, 1, 3)
        page_table = torch.randperm(npages, generator=rng, device="cuda", dtype=torch.int32)
        ntile = (length + 63) // 64
        scores = torch.rand(heads * 2, ntile, generator=rng, device="cuda")
        mandatory = torch.arange(ntile, device="cuda") >= (length - n) // 64
        scores[:, mandatory] = 2
        indices = scores.topk((3 * ntile + 9) // 10).indices
        keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, indices, True)
        layout = kernels.fa4_layout(cache, page_table, length, kernels.make_lists(keep), n, heads)
        baseline_out, fast_out = torch.empty_like(q), torch.empty_like(q)
        packed_out = torch.empty((n * heads, 1, dim), device=q.device, dtype=q.dtype)

        def baseline():
            baseline_out.copy_(kernels.consume_paged_fa4(q, cache, layout, length))

        def fast():
            consume_into(q, cache, layout, length, fast_out, packed_out, flash_attn_varlen_func)

        baseline()
        fast()
        torch.cuda.synchronize()
        assert torch.equal(baseline_out, fast_out), (length, page_size)
        for _ in range(5):
            baseline()
            fast()
        torch.cuda.synchronize()

        def timed(fn):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(40):
                fn()
            end.record()
            end.synchronize()
            return 1000 * start.elapsed_time(end) / 40

        eager = [[], []]
        for i in range(6):
            order = [0, 1] if i % 2 == 0 else [1, 0]
            for j in order:
                eager[j].append(timed((baseline, fast)[j]))
        case = dict(kv_tokens=length, queries=n, page_size=page_size,
                    selected_per_unit=indices.shape[1], eligible_per_unit=ntile,
                    bitwise_output_equal=True, baseline_us=median(eager[0]),
                    copy_reduced_us=median(eager[1]), samples_us=eager)
        write(output / f"eager_case{len(cases)+1:03}.json", case)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fast()
        # Confirm replay reads live inputs under a fixed map.
        q.mul_(0.75)
        cache.mul_(0.875)
        baseline()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(baseline_out, fast_out), (length, page_size, "graph replay")
        replay_samples = [timed(graph.replay) for _ in range(6)]
        case.update(static_buffer_graph_replay_us=median(replay_samples),
                    graph_samples_us=replay_samples, graph_live_operand_parity=True)
        cases.append(case)
    # The D512 full-output pass splits the prefix across CTAs. Try smaller
    # chunks as an engineering diagnostic while holding Q/K/V and epsilon fixed.
    n, heads, dim = 256, 16, 512
    length = 4209
    q = torch.randn(n, heads, dim, generator=rng, device="cuda", dtype=torch.bfloat16) * .1
    k = torch.randn(length, 2, dim, generator=rng, device="cuda", dtype=q.dtype) * .1
    v = torch.randn(length, 2, dim, generator=rng, device="cuda", dtype=q.dtype)
    norm = kernels.value_norm(v).repeat_interleave(16)
    mandatory = torch.arange((length + 63) // 64, device="cuda") >= (length - n) // 64
    stat = kernels.statistics(q, k, None, 1., rows=32)
    threshold = read(threshold_receipt)
    assert threshold["arm"] == runtime.CUMULATIVE
    epsilon = threshold["parameter"]

    def route(chunk, rows_full, rows_cost):
        return kernels.cumulative_fused(q, k, v, stat, norm, mandatory, epsilon,
                                       chunk_tiles=chunk, rows_full=rows_full, rows_cost=rows_cost)

    expected = route(64, 32, 32)
    cumulative = []
    config = ((64, 32, 32), (32, 32, 32), (16, 32, 32), (16, 16, 32), (16, 32, 16))
    for chunk, rows_full, rows_cost in config:
        def fn():
            return route(chunk, rows_full, rows_cost)

        mask = fn()
        fn()
        torch.cuda.synchronize()
        times = [timed(fn) for _ in range(3)]
        cumulative.append(dict(chunk_tiles=chunk, rows_full=rows_full, rows_cost=rows_cost,
                               mean_span_us=median(times), samples_us=times,
                               changed_tiles=int((mask != expected).sum()),
                               kept=int(mask.sum()), eligible=mask.numel()))
    write(output / "cumulative.json", dict(status="complete_synthetic_cumulative_split_probe",
          method=runtime.CUMULATIVE, length=length, query_rows=n, epsilon=epsilon,
          threshold_receipt_sha256=sha(threshold_receipt), measurements=cumulative))
    write(output / "final_complete.json",
          dict(status="complete_synthetic_matched_consumer_only", cases=cases,
               source_sha256=sha(Path(__file__)), device=torch.cuda.get_device_name(),
               consumer_definition="Kernel plus dispatch CUDA event spans for matched held support"))
    for case in cases:
        print(case["kv_tokens"], case["page_size"], case["baseline_us"], case["copy_reduced_us"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("threshold_receipt", type=Path)
    args = parser.parse_args()
    probe(args.output, args.threshold_receipt)
