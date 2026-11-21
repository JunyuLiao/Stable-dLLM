"""Check page-native discovery and C-gate packing at the same native states."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median

from .prepare import digest, json_bytes, save
from .runner import Worker, assert_clean, replay_key, verify_sources
from .native_splits import native_global_splits

PARITY_RTX = ("global_eligible", "global_kept", "global_skipped", "local_eligible",
              "local_kept", "discovery_qk_pairs", "consumer_paged_calls", "N", "C",
              "committed_canvases", "refresh_layer_calls", "held_layer_calls")


class CandidateMismatch(ValueError):
    """The audited optimization changed the selected support or numerical output."""


def compare_snapshot(query, cache, table, length, start, end, arm, scale, bank, gate, splits):
    import torch
    from experiments.diffusiongemma_longbench_20261117 import kernels
    from experiments.diffusiongemma_longbench_20261117.derived_cache import LayerCache
    from experiments.diffusiongemma_longbench_20261117.selector_optimizations import mass_exact_prefix

    n, heads, _ = query.shape
    with_value = arm in ("v2_cti_r4", "cgate_v2_cti_r4")
    rows = 128 if with_value else 32
    projected = with_value
    contiguous = LayerCache(query.device, query.dtype, with_value, projected)
    paged = LayerCache(query.device, query.dtype, with_value, projected)
    tiles = torch.arange(math.ceil(length / 64), device=query.device)
    mandatory = (tiles * 64 < end) & ((tiles + 1) * 64 > start)
    # Scope candidate arithmetic tolerance to individual summary elements.
    # Selection, page lists and BF16 attention must be identical.
    def steps(layer, use_pages):
        keys, _, norm, _ = layer.update(cache, table, length, start, 1, bank, copy_keys=not use_pages)
        value = layer.projected[:length] if projected else None
        summary = kernels.statistics(
            query, cache if use_pages else keys, value, scale, rows=rows,
            page_table=table if use_pages else None, length=length,
        )
        if norm is not None:
            norm = norm[torch.arange(16, device=query.device) // 8].repeat_interleave(math.ceil(n / 128))
        return summary, norm

    def select(summary, norm, budget):
        if arm == "mass_prefix_r4":
            return mass_exact_prefix(summary, mandatory, budget)
        options = {"mandatory_interval": (start // 64, math.ceil(end / 64)), "audit": True}
        if arm == "blasst_cti_r4":
            return kernels.online(summary, torch.ones(heads * math.ceil(n / 128), device=query.device),
                                  mandatory, -math.log(length), value=False, **options)
        threshold = 0.084 if gate is not None else 0.021
        return kernels.online(summary, norm, mandatory, threshold, gate, **options)

    def timed(function, repeats=7):
        # Warm compilation outside the measurement, then retain medians.
        function()
        elapsed = []
        for _ in range(repeats):
            t0, t1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            t0.record()
            function()
            t1.record()
            t1.synchronize()
            elapsed.append(t0.elapsed_time(t1))
        return median(elapsed)

    def compare(reference, candidate, label):
        if not torch.allclose(reference, candidate, atol=1e-6, rtol=1e-6, equal_nan=True):
            raise CandidateMismatch(f"Summary parity failed for {label}")

    first_ms, changed_ms = {}, {}
    for label, layer, pages in (("reference", contiguous, False), ("candidate", paged, True)):
        def fill():
            layer.invalidate()
            steps(layer, pages)
        first_ms[label] = timed(fill)
        changed_ms[label] = timed(lambda: steps(layer, pages))
    a, an = steps(contiguous, False)
    b, bn = steps(paged, True)
    compare(a.lm, b.lm, "log mass")
    compare(a.maximum, b.maximum, "maximum")
    if projected:
        compare(a.mean, b.mean, "projected mean")
        compare(an, bn, "value norm")
    matched_budgets = [32, 64, 128, 256, 512] if arm == "mass_prefix_r4" else [128]
    selector_ms = timed(lambda: select(a, an, 128))
    for budget in matched_budgets:
        old = select(a, an, budget)
        new = select(b, bn, budget)
        if not torch.equal(old, new):
            raise CandidateMismatch(f"Reference and paged discovery selected different support at B={budget}")
    old = select(a, an, 128)
    lists = kernels.make_lists(old)
    layout = kernels.fa4_layout(cache, table, length, lists, n, heads)
    flags = torch.zeros(layout[2].numel() - 1, device=query.device, dtype=torch.int32)
    packing_ms = timed(lambda: kernels.fa4_layout(cache, table, length, kernels.make_lists(old), n, heads))
    consumer_ms = timed(lambda: kernels.consume_paged_fa4(
        query, cache, layout, length, scale, num_splits=splits, bidirectional_flags=flags))
    return {"arm": arm, "length": length, "real_query_rows": n,
            "tested_budgets": matched_budgets, "selection_exact": True,
            "first_fill_and_discovery_ms": first_ms, "changed_KV_and_discovery_ms": changed_ms,
            "reference_vote_or_rank_ms": selector_ms, "pack_and_page_list_ms": packing_ms,
            "paged_consumer_ms": consumer_ms, "consumer_splits": splits,
            "summary_atol": 1e-6, "summary_rtol": 1e-6}


def qualify(config_path, out):
    config = json.loads(config_path.read_text())
    verify_sources(config)
    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=False)
    prepared = Path(config["prepared"]) / "private"
    manifest = json.loads((prepared / "development.json").read_text())
    if config["manifest_sha256"] != digest(json_bytes(manifest)):
        raise ValueError("Unexpected development source")
    arm = config["arm"]
    worker = Worker(Path(config["reservation"]), arm, config["parameter"], 128)
    import torch
    save(out / "runtime_receipt.json", worker.receipt)
    rt = worker.rt
    normal_attention = rt.attention
    calls = set()

    def snapshot(impl, layer, q, key, value, cache, metadata, output, *args, **kwargs):
        position = rt.canvas, rt.call
        if rt.phase == "denoise" and layer.layer_name.endswith("layers.5.self_attn.attn") and position in {(1, 1), (4, 5)} and position not in calls:
            calls.add(position)
            n = metadata.num_actual_tokens
            qb = math.ceil(n / 128)
            gate = rt.gate_weights(n, qb, q.device)[1] if arm == "cgate_v2_cti_r4" else None
            generator = torch.Generator(device="cpu").manual_seed(1729 + 5)
            bank = (torch.randn((2, 512, 32), generator=generator) / math.sqrt(32)).to(q.device)
            profile = compare_snapshot(q[:n], cache, metadata.block_table[0], rt.length,
                                       rt.current_start, rt.current_end, arm, impl.scale, bank, gate,
                                       native_global_splits(impl, q, metadata))
            save(out / f"{profile['length']}_{position[0]}_{position[1]}.json", profile)
        return normal_attention(impl, layer, q, key, value, cache, metadata, output, *args, **kwargs)

    results = []
    for bin_name in ("45k", "90k"):
        row = next(r for r in manifest if r["bin"] == bin_name and r["problem_type"] == "bfs")
        tokens = json.loads((prepared / (row["id"] + ".json")).read_text())
        if digest(json_bytes(tokens)) != row["input_sha256"]:
            raise ValueError("Input changed")
        calls.clear()
        rt.page_native_refresh = False
        rt.cache_gate_weights = False
        rt.attention = snapshot
        try:
            reference, _ = worker.request(row, tokens, clean=False)
        finally:
            rt.attention = normal_attention
        if calls != {(1, 1), (4, 5)}:
            raise CandidateMismatch(f"{bin_name} did not reach the prespecified refresh states: {sorted(calls)}")
        cell = {"bin": bin_name, "native_snapshot_coordinates": sorted(calls), "reference": reference}
        rt.page_native_refresh = True
        rt.cache_gate_weights = arm == "cgate_v2_cti_r4"
        candidate, _ = worker.request(row, tokens, clean=False)
        if (replay_key(reference) != replay_key(candidate)
                or reference["support_sequence_sha256"] != candidate["support_sequence_sha256"]
                or any(reference["counts"].get(key, 0) != candidate["counts"].get(key, 0) for key in PARITY_RTX)):
            raise CandidateMismatch(f"{bin_name} run-level support, output, trajectory or physical work changed")
        if arm == "cgate_v2_cti_r4":
            gate_fields = ("gate_actual_risk_voting_rows", "gate_weights")
            if any(reference[key] != candidate[key] for key in gate_fields):
                raise CandidateMismatch(f"{bin_name} C-gate voting or weights changed")
        clean = {mode: [] for mode in ("reference", "candidate")}
        # Counterbalance the warmed exact implementations within each development input.
        for trial, mode in enumerate(("reference", "candidate", "candidate", "reference",
                                      "reference", "candidate")):
            rt.page_native_refresh = mode == "candidate"
            rt.cache_gate_weights = mode == "candidate" and arm == "cgate_v2_cti_r4"
            measured, _ = worker.request(row, tokens, clean=True)
            if replay_key(measured) != replay_key(reference):
                if mode == "candidate":
                    raise CandidateMismatch(f"{bin_name} clean candidate output or trajectory differs")
                raise ValueError("Reference clean replay changed")
            if trial >= 2:
                assert_clean(measured)
                clean[mode].append(measured["clean_W_seconds"])
        cell.update(candidate=candidate, clean_W_seconds=clean,
                    candidate_ratio=median(clean["candidate"]) / median(clean["reference"]))
        save(out / f"{bin_name}_native_parity.json", cell)
        results.append({"bin": bin_name, "candidate_ratio": cell["candidate_ratio"], "exact": True})
    save(out / "final_complete.json", {
        "status": "qualified_refresh_comparison",
        "arm": arm, "bins": results,
        "promote": all(result["candidate_ratio"] < 1 for result in results),
        "receipts_sha256": {p.name: digest(p.read_bytes()) for p in sorted(out.glob("*.json"))},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        qualify(args.config, args.out)
    except CandidateMismatch as exc:
        save(args.out / "final_complete.json", {
            "status": "rejected_candidate_parity", "arm": json.loads(args.config.read_text())["arm"],
            "reason": str(exc), "promote": False,
            "receipts_sha256": {p.name: digest(p.read_bytes()) for p in sorted(args.out.glob("*.json"))},
        })
