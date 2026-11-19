"""Independent RULER4K operator checks, profiles, and immutable qualification seal."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.dg_ruler4k_global70 import (
    QUALIFICATION, Worker, append, bind_live_reservation, jsonl, qualify, read, replay_equal, rows,
    runtime, runtime_identity, sha, source_paths, validate_warmed, write,
)

def mass_from_reference(lm, mandatory):
    mass = (lm - lm.logsumexp(dim=1, keepdim=True)).exp().nan_to_num().amax(dim=-1)
    keep = mandatory.expand(lm.shape[:2]).clone()
    budget = max(0, (3 * lm.shape[1] + 9) // 10 - int(mandatory.sum()))
    for unit in range(lm.shape[0]):
        order = sorted((~mandatory).nonzero().flatten().tolist(),
                       key=lambda j: (-float(mass[unit, j]), j))
        keep[unit, order[:budget]] = True
    return keep


def check_operators():
    bind_live_reservation()
    import torch
    from experiments.diffusiongemma_fresh_20261113 import reference
    from experiments.diffusiongemma_longbench_20261117 import kernels

    torch.set_num_threads(4)
    path = QUALIFICATION / 'operators'
    path.mkdir(parents=True, exist_ok=False)
    results = []
    for n, heads, length in [(7, 16, 4277), (131, 2, 4133)]:
        g = torch.Generator().manual_seed(992 + n)
        q = (torch.randn(n, heads, 512, generator=g) * .1).bfloat16()
        k = (torch.randn(length, 2, 512, generator=g) * .1).bfloat16()
        v = torch.randn(length, 2, 512, generator=g).bfloat16()
        bank = (torch.randn(2, 512, 32, generator=torch.Generator().manual_seed(1734)) / math.sqrt(32))
        vproj = torch.einsum('khd,hdr->khr', v.double(), bank.double())
        mandatory = reference.mandatory_tiles(length, length - n, length)
        num_blocks = math.ceil(n / 128)
        cuda_start, cuda_end = (length - n) // 64, math.ceil(length / 64)
        nu = (v.double().square().sum(-1).mean(0).sqrt()
              .repeat_interleave(heads // 2 * num_blocks).float().cuda())
        qc, kc, vc = q.cuda(), k.cuda(), v.cuda()
        m = mandatory.cuda()
        no_value = kernels.statistics(qc, kc, None, 1., rows=32)
        vals = torch.empty(length, 2, 32, dtype=torch.float32, device='cuda')
        kernels.project(vc, bank.cuda(), vals)
        proj = kernels.statistics(qc, kc, vals, 1., rows=128)
        measured = {
            runtime.MASS: runtime.mass_mask(no_value, m),
            runtime.BLASST: kernels.online(no_value, nu, m, 6. - math.log(length), value=False,
                                           mandatory_interval=(cuda_start, cuda_end), audit=False),
            runtime.VALUE: kernels.online(proj, nu, m, .003, mandatory_interval=(cuda_start, cuda_end), audit=False),
            runtime.CUMULATIVE: kernels.cumulative_fused(qc, kc, vc, no_value, nu, m, .05, rows_full=32, rows_cost=32),
        }
        expected = {arm: [] for arm in measured}
        for qi in range(0, n, 128):
            query = q[qi:qi + 128]
            full_lm, mu, maximum, norm = reference.statistics(query, k, v, 1.)
            plm, projected_mu, projected_maximum, _ = reference.statistics(query, k, vproj, 1.)
            expected[runtime.MASS].append(mass_from_reference(full_lm, mandatory))
            expected[runtime.BLASST].append(reference.select(full_lm, mu[..., :1], maximum, norm,
                                             mandatory, 'blasst', 6. - math.log(length)))
            expected[runtime.VALUE].append(reference.select(plm, projected_mu, projected_maximum, norm,
                                            mandatory, 'v2', .003))
            expected[runtime.CUMULATIVE].append(reference.select(full_lm, mu, maximum, norm, mandatory, 'bound', .05))
        for arm, mask in measured.items():
            oracle = torch.stack(expected[arm], dim=1).reshape(mask.shape)
            assert torch.equal(mask.cpu(), oracle), (arm, n, length, int((mask.cpu() != oracle).sum()))
        for page_size in [16, 32]:
            pages = math.ceil(length / page_size)
            table = torch.randperm(pages, generator=g).cuda().int()
            logical = torch.zeros((pages * page_size, 2, 1024), device='cuda', dtype=qc.dtype)
            logical[:length, :, :512] = kc
            logical[:length, :, 512:] = vc
            physical = torch.empty((pages, page_size, 2, 1024), device='cuda', dtype=qc.dtype)
            physical[table.long()] = logical.reshape(physical.shape)
            cache = physical.permute(0, 2, 1, 3)
            for arm, mask in [(runtime.ALL_KEPT, torch.ones_like(measured[runtime.MASS])), *measured.items()]:
                layout = kernels.fa4_layout(cache, table, length, kernels.make_lists(mask), n, q.shape[1])
                got = kernels.consume_paged_fa4(qc, cache, layout, length)
                worst = 0.
                for h in range(q.shape[1]):
                    kv_head = h // (heads // 2)
                    for b in range(num_blocks):
                        query = slice(b*128, min(n, (b+1)*128))
                        selected = mask[h*num_blocks+b].cpu().repeat_interleave(64)[:length]
                        weights = (q[query, h].double() @ k[selected, kv_head].double().T).softmax(-1)
                        reference_output = weights @ v[selected, kv_head].double()
                        error = float((got[query, h].cpu().double()-reference_output).norm()
                                      / reference_output.norm().clamp_min(1.e-12))
                        worst = max(worst, error)
                assert worst < .004, (arm, n, length, page_size, worst)
                result = dict(arm=arm, native_LBNHC=True, page_size=page_size, length=length, query_heads=heads,
                              valid_query_rows=n, relative_l2_max=worst, tolerance=.004,
                              exact_reference_mask=True, selected_tiles=int(mask.sum()), eligible_tiles=mask.numel())
                append(path / 'records.jsonl', result)
                results.append(result)
    write(path / 'final_complete.json', dict(status='pass_operator_reference_and_paged_consumer',
          records=len(results), source_sha256=source_paths(), records_sha256=sha(path / 'records.jsonl')))


def profile_full(arm, worker=None):
    import torch
    path = QUALIFICATION / 'profiles' / arm
    path.mkdir(parents=True, exist_ok=False)
    if worker is None:
        worker = Worker(arm, runtime.INITIAL.get(arm, 0.))
    # Use the same development request across arm-specific processes.
    prompt = rows('development')[0]
    warm, _ = worker.generate(prompt, 'clean')
    repeat, _ = worker.generate(prompt, 'clean')
    replay_equal(warm, repeat)
    validate_warmed(repeat)
    private = path / 'private'
    private.mkdir(mode=0o700)
    trace = private / 'trace.json'
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        record, _ = worker.generate(prompt, 'audit')
    replay_equal(repeat, record)
    validate_warmed(record)
    prof.export_chrome_trace(str(trace))
    grouped = defaultdict(lambda: dict(cuda_time_us=0., calls=0))
    for event in read(trace)['traceEvents']:
        if event.get('cat') == 'kernel':
            data = grouped[event['name']]
            data['cuda_time_us'] += event['dur']
            data['calls'] += 1
    kernels = sorted([dict(name=name, **work) for name, work in grouped.items()],
                     key=lambda entry: -entry['cuda_time_us'])
    assert kernels, 'expected profiled CUDA activities'
    write(path / 'profile_receipt.json', dict(
        status='pass_actual_state_profile', arm=arm, trace_sha256=sha(trace),
        output_sha256=record['output_sha256'], captures_inside=record['captures_inside'],
        compiles_inside=record['compiles_inside'], attention_span_calls=record.get('attention_span_calls', {}),
        attention_cuda_seconds=record.get('attention_cuda_seconds', {}),
        native_step_cuda_seconds=record.get('audit_step_cuda_seconds', {}), kernels=kernels,
        native_phase_geometry=worker.rt.geometry,
        ordered_started_canvas_calls=worker.rt.canvas_calls + [worker.rt.call],
        baseline_note='FULL graph replay does not expose Python layer timing; use visible CUPTI activities and matched PIECEWISE module spans',
    ))


def seal():
    expected = {r['id'] for r in rows('development')}
    data = {}
    marker = QUALIFICATION / 'operators/final_complete.json'
    operators = read(marker)
    assert operators['status'] == 'pass_operator_reference_and_paged_consumer'
    assert operators['source_sha256'] == source_paths()
    assert operators['records_sha256'] == sha(marker.parent / 'records.jsonl')
    for arm in runtime.ARMS:
        base = QUALIFICATION / arm
        audit, clean = (jsonl(base / phase / 'records.jsonl') for phase in ('audit', 'clean'))
        assert len(audit) == len(clean) == len(expected)
        assert {r['id'] for r in audit} == expected
        for a, c in zip(audit, clean):
            replay_equal(a, c)
            validate_warmed(a)
            validate_warmed(c)
        for phase in ('audit', 'clean'):
            leaf = base / phase
            assert read(leaf / 'import_receipt.json')['capture_count_after_build'] > 0
            assert read(leaf / 'config.json')['runtime_adapter_sha256'] == sha(Path(runtime.__file__))
            marker_data = read(leaf / 'final_complete.json')
            assert marker_data['records_sha256'] == sha(leaf / 'records.jsonl')
            assert marker_data['config_sha256'] == sha(leaf / 'config.json')
        arm_counts = {name: sum(r['counts'].get(name, 0) for r in audit)
                      for name in ('N', 'C', 'global_eligible', 'global_skipped', 'consumer_paged_calls',
                                   'local_eligible', 'local_kept', 'global_invalid_full_support_units')}
        data[arm] = dict(counts=arm_counts, audit_requests=len(audit), clean_requests=len(clean),
                         max_peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in audit + clean),
                         markers={phase: sha(base / phase / 'final_complete.json') for phase in ('audit', 'clean')})
        assert arm_counts['local_eligible'] == arm_counts['local_kept']
        if arm == runtime.DENSE_PIECEWISE:
            assert sum(r['attention_span_calls']['native_dense_global_module'] for r in audit) == arm_counts['N']*5
        if arm not in (runtime.DENSE_FULL, runtime.DENSE_PIECEWISE):
            spans = sum(sum(r['attention_span_calls'].get(k, 0) for k in ('module_refresh', 'module_held'))
                        for r in audit)
            assert spans == arm_counts['N']*5
    audits = {arm: jsonl(QUALIFICATION / arm / 'audit/records.jsonl') for arm in runtime.REFERENCE[:3]}
    native_full = audits[runtime.DENSE_FULL]
    dense_pw = audits[runtime.DENSE_PIECEWISE]
    all_kept = audits[runtime.ALL_KEPT]
    for full, piecewise in zip(native_full, dense_pw):
        replay_equal(full, piecewise)
    allkept_parity = sum(a['output_sha256'] == b['output_sha256'] for a,b in zip(native_full, all_kept))
    profiles = {}
    for arm in runtime.ARMS:
        receipt = QUALIFICATION / 'profiles' / arm / 'profile_receipt.json'
        profile = read(receipt)
        assert profile['status'] == 'pass_actual_state_profile'
        assert profile['trace_sha256'] == sha(receipt.parent / 'private/trace.json')
        names = ' '.join(row['name'] for row in profile['kernels'])
        assert 'FlashAttentionForwardSm90' in names, arm
        if arm in runtime.ADAPTIVE:
            expected_kernels = {
                runtime.BLASST: ('_stats', '_online'),
                runtime.VALUE: ('_stats', '_project', '_online'),
                runtime.CUMULATIVE: ('_stats', '_full_parts', '_direct_cost', '_bound'),
            }[arm]
            assert all(name in names for name in expected_kernels), arm
        if arm == runtime.MASS:
            assert '_stats' in names and 'topk' in names.lower(), arm
        profiles[arm] = sha(receipt)
    write(QUALIFICATION / 'final_complete.json', dict(
        status='pass_all_required_gates', source_sha256=source_paths(), runtime_identity=runtime_identity(),
        development_requests_per_arm=13, arms=data, allkept_vs_native_exact_output_hashes=allkept_parity,
        full_vs_piecewise_exact_output_hashes=13, allkept_consumer_FP64_tolerance=.004,
        operator_gate_sha256=sha(marker), actual_state_profile_receipts=profiles,
        native_scope_check='five GLOBAL layers only, prefill/commit/LOCAL dense',
        timing_check='separate audit-free clean replays, exact token/trajectory hashes, zero capture/JIT/retry',
    ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('gate', choices=['operators', 'native', 'profile', 'seal'])
    parser.add_argument('arm', choices=runtime.ARMS, nargs='?')
    args = parser.parse_args()
    if args.gate == 'operators':
        check_operators()
    elif args.gate == 'native':
        profile_full(args.arm, qualify(args.arm))
    elif args.gate == 'profile':
        profile_full(args.arm)
    else:
        seal()


if __name__ == '__main__':
    main()
