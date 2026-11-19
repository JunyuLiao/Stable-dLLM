"""Replay frozen V2-CTI on 13 development prompts with fewer FA4 output copies."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median

from probe_held import consume_into
from dg_ruler4k_global70 import Worker, read, replay_equal, rows, runtime, sha, validate_warmed, write


def probe(attempt, output):
    import torch

    threshold = attempt / "calibration" / runtime.VALUE / "selected.json"
    qualification = attempt / "protocol.json"
    parameter = read(threshold)["parameter"]
    output.mkdir(parents=True, exist_ok=False)
    worker = Worker(runtime.VALUE, parameter)
    from vllm.vllm_flash_attn.cute.interface import flash_attn_varlen_func
    original_consumer = runtime.kernels.consume_paged_fa4
    buffers = {}
    calls = Counter()

    def fast(q, cache, layout, length, scale):
        n, h, d = q.shape
        assert n == 256 and scale == 1.0
        if q.shape not in buffers:
            buffers[q.shape] = (torch.empty_like(q), torch.empty((n*h, 1, d), device=q.device, dtype=q.dtype))
        dest, scratch = buffers[q.shape]
        consume_into(q, cache, layout, length, dest, scratch, flash_attn_varlen_func)
        calls["copy_reduced"] += 1
        return dest

    original_module = worker.rt.consume

    def dispatch(*args):
        optimized = args[-1]
        try:
            if optimized:
                runtime.kernels.consume_paged_fa4 = fast
            return original_module(*args[:-1])
        finally:
            runtime.kernels.consume_paged_fa4 = original_consumer

    def generate(row, phase, optimized=False):
        worker.rt.consume = lambda *args: dispatch(*args, optimized)
        return worker.generate(row, phase)[0]

    cases = []
    try:
        for row in rows("development"):
            base = generate(row, "audit")
            new = generate(row, "audit", True)
            replay_equal(base, new)
            for field in ("counts", "allocation", "support_sequence_sha256"):
                assert base[field] == new[field], (row["id"], field)
            generate(row, "clean")
            generate(row, "clean", True)
            samples = {False: [], True: []}
            for j in range(4):
                for variant in (False, True) if j % 2 == 0 else (True, False):
                    result = generate(row, "clean", variant)
                    replay_equal(base, result)
                    validate_warmed(result)
                    samples[variant].append(result["clean_seconds"])
            cases.append(dict(task=row["task"], benchmark_row_hash=row["input_sha256"],
                              baseline_seconds=samples[False], copy_reduced_seconds=samples[True],
                              calls=base["counts"]["N"], C=base["counts"]["C"], T=base["T"]))
    finally:
        worker.rt.consume = original_module

    baseline = mean(median(c["baseline_seconds"]) for c in cases)
    optimized = mean(median(c["copy_reduced_seconds"]) for c in cases)
    assert len(cases) == 13 and calls["copy_reduced"] > 0
    write(output / "final_complete.json", dict(
        status="complete_native_v2_development_parity_and_timing", requests=len(cases),
        repeats_per_path=4, clean_mean_of_request_medians_ms=1000*baseline,
        copy_reduced_clean_mean_of_request_medians_ms=1000*optimized, latency_ratio=optimized/baseline,
        bitwise_output_and_exact_support_trajectory_equal=True, cases=cases,
        threshold=parameter, threshold_sha256=sha(threshold), protocol_sha256=sha(qualification),
        sources={p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("probe_held.py"))},
    ))
    print(json.dumps(dict(baseline_ms=1000*baseline, optimized_ms=1000*optimized, ratio=optimized/baseline)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    probe(args.attempt, args.output)
