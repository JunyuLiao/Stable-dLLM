"""Immutable execution and count-only calibration for the seven-arm RULER4K panel."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1', VLLM_ENABLE_V1_MULTIPROCESSING='0',
                  VLLM_WORKER_MULTIPROC_METHOD='fork', TOKENIZERS_PARALLELISM='false',
                  HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')

from experiments.diffusiongemma_ruler4k_20261120 import runtime
from experiments.diffusiongemma_longbench_20261117 import timing_observer
from scripts.dg_longbench_component_accounting import work_model
from scripts.gpu_reservation import control, environment
from scripts.v31_official import cut_at_end

STUDY = ROOT / 'results/diffusiongemma_ruler4k130_global70_20261120'
SPEC = STUDY / 'WORKER_HANDOFF.md'
INPUTS = STUDY / 'inputs/attempt001'
RESERVATION = STUDY / 'reservation/attempt001'
QUALIFICATION = STUDY / 'qualification/attempt002'
SCORE = ROOT / 'scripts/ruler/global70/cohort.py'
REVIEW = ROOT / 'scripts/ruler/global70/review.py'
HISTORICAL_PROTOCOL = ROOT / 'results/diffusiongemma_longbench503_k8192_20261117/attempt002/protocol.json'
SHARDS = 2
LIMIT_CANDIDATES = 12
TOLERANCE = .005
OFFSETS = (0., 1., -1., 2., -2., 4., -4., 8., -8., 12., -12.)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def append(path, obj):
    with path.open('a') as stream:
        stream.write(json.dumps(obj, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def rows(split):
    manifest = INPUTS / 'private' / (split + '.json')
    receipt = read(INPUTS / 'cohort_receipt.json')['splits'][split]
    assert sha(manifest) == receipt['runner_index_sha256']
    selected = read(manifest)
    assert len(selected) == len({item['id'] for item in selected}) == receipt['rows']
    assert Counter(item['task'] for item in selected) == receipt['per_task']
    return selected


def shard_rows(shard):
    counters = Counter()
    for row in rows('final'):
        task = row['task']
        if counters[task] % SHARDS == shard:
            yield row
        counters[task] += 1


def bind_live_reservation():
    mp_env = environment(RESERVATION)
    lease = read(RESERVATION / 'lease.json')
    clients = control(f'get_client_list {lease["mps_server_pid"]}', dict(os.environ, **mp_env))
    assert [int(pid) for pid in clients.split() if pid.isdigit()] == [lease['keeper_pid']], clients
    os.environ.update(mp_env)
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    private = STUDY / 'reservation/attempt001/private'
    os.environ.update(VLLM_CACHE_ROOT=str(private / 'vllm_cache'),
                      TRITON_CACHE_DIR=str(private / 'triton_cache'),
                      TORCHINDUCTOR_CACHE_DIR=str(private / 'inductor_cache'),
                      CUDA_CACHE_PATH=str(private / 'cuda_cache'))
    return lease


def source_paths():
    paths = [Path(__file__), SPEC, SCORE, REVIEW, ROOT / 'scripts/dg_ruler4k_global70_qualify.py',
             ROOT / 'scripts/v31_official.py',
             ROOT / 'scripts/gpu_reservation.py', ROOT / 'scripts/dg_longbench_component_accounting.py',
             ROOT / 'tests/test_dg_ruler4k_global70.py']
    for package in ('diffusiongemma_ruler4k_20261120', 'diffusiongemma_longbench_20261117',
                    'diffusiongemma_fresh_20261113'):
        paths.extend((ROOT / 'experiments' / package).glob('*.py'))
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(paths)}


def runtime_identity():
    import torch

    prior = read(HISTORICAL_PROTOCOL)
    packages = {name: importlib.metadata.version(name) for name in prior['packages']}
    assert packages == prior['packages'], (packages, prior['packages'])
    vllm = Path(importlib.util.find_spec('vllm').origin).parent
    sources = {path: sha(vllm / path) for path in prior['upstream_sources']}
    assert sources == prior['upstream_sources'], sources
    from experiments.diffusiongemma_longbench_20261117.native import MODEL
    path = Path(MODEL)
    model_files = {}
    for name, value in prior['model_files'].items():
        stat = (path / name).stat()
        assert [stat.st_size, stat.st_mtime_ns] == value['stat'], name
        if name.endswith('.safetensors'):
            assert (path / name).resolve().name == value['sha256'], name
        else:
            assert sha(path / name) == value['sha256'], name
        model_files[name] = value
    binary_files = ('_C_stable_libtorch.abi3.so', '_moe_C_stable_libtorch.abi3.so')
    binaries = {name: sha(vllm / name) for name in binary_files}
    gen = read(path / 'generation_config.json')
    sampler = {name: gen[name] for name in (
        'max_denoising_steps', 'stability_threshold', 't_min', 't_max', 'confidence_threshold')}
    sampler['entropy_bound'] = gen['sampler_config']['entropy_bound']
    assert sampler == dict(max_denoising_steps=48, stability_threshold=1, t_min=.4,
                           t_max=.8, confidence_threshold=.005, entropy_bound=.1)
    banks = {}
    for layer in runtime.GLOBAL:
        generator = torch.Generator(device='cpu').manual_seed(1729 + layer)
        matrix = torch.randn((2, 512, 32), generator=generator) / math.sqrt(32)
        banks[str(layer)] = hashlib.sha256(matrix.numpy().tobytes()).hexdigest()
    assert banks == prior['gaussian_bank_sha256']
    return dict(packages=packages, upstream_sources=sources, vllm_compiled_binaries=binaries,
                model_revision=prior['model_revision'], sampler=sampler,
                model_files=model_files, gaussian_bank_identity=banks,
                interpreter_sha256=sha(Path(sys.executable).resolve()))


class NoStore:
    def append(self, value):
        pass


class Worker:
    def __init__(self, arm, parameter):
        lease = bind_live_reservation()
        import torch
        from vllm.utils import jit_monitor

        self.torch = torch
        self.arm = arm
        self.rt = runtime.Runtime(arm, parameter)
        self.rt.profile = False
        self.receipt = runtime.install(self.rt)
        self.captures = 0
        self.compiles = 0
        capture_begin = torch.cuda.CUDAGraph.capture_begin
        jit_event = jit_monitor._handle_jit_event

        def capture(graph, *args, **kwargs):
            self.captures += 1
            return capture_begin(graph, *args, **kwargs)

        def compile_event(**kwargs):
            self.compiles += 1
            return jit_event(**kwargs)

        torch.cuda.CUDAGraph.capture_begin = capture
        jit_monitor._handle_jit_event = compile_event
        self.model = runtime.build(arm)
        mp_env = dict(os.environ, **environment(RESERVATION))
        clients = control(f'get_client_list {lease["mps_server_pid"]}', mp_env)
        assert {int(pid) for pid in clients.split() if pid.isdigit()} == {lease['keeper_pid'], os.getpid()}
        self.receipt.update(gpu_uuid=lease['gpu_uuid'], mps_server_pid=lease['mps_server_pid'],
                            mps_client_pid=os.getpid(), capture_count_after_build=self.captures,
                            profile_definition='CUDA event spans in audit, nested GPU work plus scheduling gaps',
                            consumer='paged FA4 SM90 live native-cache alias, selected Q128/KV64 lists',
                            routed_layers=list(runtime.GLOBAL), native_sampler_arithmetic_unchanged=True,
                            detokenization='pinned native vLLM detokenizer, skip_special_tokens=False, then first end marker')

    def generate(self, row, phase):
        import numpy as np
        from torch._dynamo.utils import counters
        from vllm import SamplingParams
        from experiments.diffusiongemma_fresh_20261113.native import STATE

        torch = self.torch
        rt = self.rt
        source = Path(row['input_file'])
        payload = source.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == row['input_sha256']
        tokens = json.loads(payload)['prompt_token_ids']
        budget = row['max_tokens']
        assert budget in {30, 32, 50, 120, 128} and len(tokens) + 512 <= runtime.CONTEXT_LIMIT
        assert row['seed'] == 42
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        rt.audit = phase != 'clean'
        rt.profile = phase == 'audit'
        rt.reset(len(tokens))
        STATE.update(active=True, calls=NoStore())
        params = SamplingParams(max_tokens=budget, temperature=1., skip_special_tokens=False)
        retries = torch.cuda.memory_stats()['num_alloc_retries']
        captures = self.captures
        compiles = self.compiles
        stats = sum(counters['stats'].values())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            result = self.model.generate([{'prompt_token_ids': tokens}], params, use_tqdm=False)[0].outputs[0]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        finally:
            STATE['active'] = False
        metrics = rt.finish()
        output = list(result.token_ids)
        assert len(output) <= budget, 'native task output budget'
        assert result.finish_reason in {'stop', 'length'}
        if result.finish_reason == 'length':
            assert len(output) == budget, 'native length finish did not hit original budget'
        counts = metrics['counts']
        calls = metrics['canvas_call_histogram']
        assert all(1 <= n <= 48 for n in calls), calls
        assert sum(calls.values()) == counts['C'] > 0, counts
        assert sum(n * freq for n, freq in calls.items()) == counts['N'], counts
        if rt.audit:
            metrics.update(timing_observer.finish(rt))
            metrics['component_work_model'] = work_model(self.arm, rt.geometry, counts)
            assert counts['global_kept'] + counts['global_skipped'] == counts['global_eligible']
            assert counts['local_kept'] == counts['local_eligible']
            if self.arm in (runtime.DENSE_FULL, runtime.DENSE_PIECEWISE):
                assert counts['global_skipped'] == 0 and not counts.get('consumer_paged_calls')
            else:
                assert counts['consumer_paged_calls'] == counts['N'] * len(runtime.GLOBAL)
                refreshes = sum(((n + 3) // 4) * freq for n, freq in calls.items())
                assert counts['refresh_layer_calls'] == refreshes * len(runtime.GLOBAL)
                assert counts.get('held_layer_calls', 0) + counts['refresh_layer_calls'] == counts['consumer_paged_calls']
                assert counts['global_invalid_full_support_units'] == 0
                assert counts.get('mass_quota_violations', 0) == 0
                assert all(metrics['allocation'][f'layer/{layer:02}']['calls'] == counts['N'] for layer in runtime.GLOBAL)
                if self.arm == runtime.ALL_KEPT:
                    assert counts['global_skipped'] == counts.get('discovery_qk_pairs', 0) == 0
        record = dict(
            id=row['id'], task=row['task'], row_idx=row['row_idx'], arm=self.arm, phase=phase,
            seed=42, rng_seed=42, budget=budget, prompt_tokens=len(tokens), T=len(output),
            finish_reason=result.finish_reason, input_sha256=row['input_sha256'],
            output_sha256=hashlib.sha256(json.dumps(output).encode()).hexdigest(),
            captures_inside=self.captures - captures, compiles_inside=self.compiles - compiles,
            dynamo_stat_delta=sum(counters['stats'].values()) - stats,
            allocation_retries=torch.cuda.memory_stats()['num_alloc_retries'] - retries,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            clean_seconds=elapsed if phase == 'clean' else None,
            instrumented_seconds=elapsed if phase == 'audit' else None, **metrics,
        )
        assert record['allocation_retries'] == 0, 'allocation retry'
        return record, dict(prediction=cut_at_end(result.text), raw_text=result.text, tokens=output)


def replay_equal(audit, clean):
    for key in ('id', 'T', 'input_sha256', 'output_sha256', 'finish_reason', 'canvas_call_histogram'):
        assert audit[key] == clean[key], (audit['id'], key)
    for key in ('N', 'C', 'committed_canvases'):
        assert audit['counts'][key] == clean['counts'][key], (audit['id'], key)


def validate_warmed(record):
    assert record['captures_inside'] == record['compiles_inside'] == record['dynamo_stat_delta'] == 0, (
        record['id'], record['phase'], record['captures_inside'], record['compiles_inside'], record['dynamo_stat_delta'])


def run_requests(worker, selected, audit, clean, config):
    for phase, dest in [('audit', audit), ('clean', clean)]:
        dest.mkdir(parents=True, exist_ok=False)
        write(dest / 'config.json', dict(config, phase=phase, expected_ids=[row['id'] for row in selected]))
        write(dest / 'import_receipt.json', worker.receipt)
    private = audit / 'private'
    private.mkdir(mode=0o700)
    audit_records = {}
    # Warm audit graph shape and native sampler compilation once, then prewarm
    # any previously unseen request geometry before recording that request.
    seen = set()
    for row in selected:
        tokens = json.loads(Path(row['input_file']).read_bytes())['prompt_token_ids']
        geometry = (len(tokens), row['max_tokens'])
        if geometry not in seen:
            worker.generate(row, 'audit')
            seen.add(geometry)
        record, generation = worker.generate(row, 'audit')
        validate_warmed(record)
        append(audit / 'records.jsonl', record)
        append(private / 'generations.jsonl', dict(id=row['id'], **generation,
               output_sha256=record['output_sha256'], T=record['T'], finish_reason=record['finish_reason']))
        audit_records[row['id']] = record
    seal_leaf(audit, len(selected))
    for row in selected:
        expected = audit_records[row['id']]
        warm, _ = worker.generate(row, 'clean')
        replay_equal(expected, warm)
        record, _ = worker.generate(row, 'clean')
        replay_equal(expected, record)
        validate_warmed(record)
        append(clean / 'records.jsonl', record)
    seal_leaf(clean, len(selected))


def seal_leaf(out, count):
    write(out / 'final_complete.json', dict(status='complete', requests=count,
          records_sha256=sha(out / 'records.jsonl'), config_sha256=sha(out / 'config.json')))


def verify_frozen(root):
    p = read(root / 'protocol.json')
    assert p['status'] == 'frozen_before_primary_generation'
    assert p['source_sha256'] == source_paths()
    assert p['runtime_identity'] == runtime_identity()
    assert p['input_receipt_sha256'] == sha(INPUTS / 'cohort_receipt.json')
    assert p['qualification_sha256'] == sha(ROOT / p['qualification_receipt'])
    lease = read(RESERVATION / 'lease.json')
    assert p['reservation_binding'] == current_binding(lease)
    return p


def current_binding(lease):
    return {k: lease[k] for k in ('pid', 'pid_start_ticks', 'mps_server_pid', 'mps_server_start_ticks',
                                  'keeper_pid', 'keeper_start_ticks', 'gpu_uuid', 'original_compute_mode',
                                  'client_environment_sha256', 'source_sha256', 'started_utc')}


def run_panel(root, arm, shard):
    p = verify_frozen(root)
    parameter = 0.
    if arm in runtime.ADAPTIVE:
        sealed = read(root / 'stage_B_thresholds.json')
        assert sealed['status'] == 'all_three_count_only_thresholds_frozen'
        arm_receipt = root / 'calibration' / arm / 'selected.json'
        assert sha(arm_receipt) == sealed['parameter_receipts'][arm]
        assert sha(root / 'reference_work.json') == sealed['reference_work_sha256']
        parameter = read(arm_receipt)['parameter']
    audit = leaf(root, arm, 'audit', shard)
    clean = leaf(root, arm, 'clean', shard)
    assert not audit.exists() and not clean.exists()
    worker = Worker(arm, parameter)
    run_requests(worker, list(shard_rows(shard)), audit, clean,
                 dict(arm=arm, seed=42, parameter=parameter, shard=shard,
                      protocol_sha256=sha(root / 'protocol.json'), pinned_runtime=p['runtime_identity']['packages']))


def qualify(arm):
    root = QUALIFICATION
    parameter = runtime.INITIAL.get(arm, 0.)
    worker = Worker(arm, parameter)
    run_requests(worker, rows('development'), root / arm / 'audit', root / arm / 'clean',
                 dict(arm=arm, parameter=parameter, split='development', seed=42,
                      runtime_adapter_sha256=sha(Path(runtime.__file__))))
    return worker


def work_counts(records):
    eligible = sum(r['eligible'] for r in records)
    kept = sum(r['kept'] for r in records)
    assert 0 <= kept <= eligible and eligible > 0
    return dict(eligible=eligible, kept=kept, sparsity=1 - kept / eligible)


def next_log_parameter(points, center, target):
    by_parameter = sorted(points, key=lambda row: row['log_parameter'])
    brackets = []
    for low, high in zip(by_parameter, by_parameter[1:]):
        a, b = low['sparsity'] - target, high['sparsity'] - target
        if a * b < 0:
            bounds = low['log_parameter'], high['log_parameter']
            brackets.append((min(abs(a), abs(b)), bounds[1] - bounds[0], bounds))
    if brackets:
        low, high = min(brackets)[-1]
        return (low + high) / 2
    explored = {p['log_parameter'] for p in points}
    return next((center + offset for offset in OFFSETS if center + offset not in explored), None)


def calibrate(root, arm):
    protocol = verify_frozen(root)
    reference_file = root / 'reference_work.json'
    reference = read(reference_file)
    assert reference['status'] == 'frozen_complete_mass_reference_counts_only'
    assert reference['requests'] == 130
    assert protocol['calibration']['candidate_limit'] == LIMIT_CANDIDATES
    target = reference['sparsity']
    out = root / 'calibration' / arm
    out.mkdir(parents=True, exist_ok=False)
    parameter0 = runtime.INITIAL[arm]
    center = parameter0 if arm == runtime.BLASST else math.log(parameter0)
    selected = rows('calibration')
    assert len(selected) == 26
    write(out / 'protocol.json', dict(arm=arm, candidate_limit=LIMIT_CANDIDATES, target=target,
          tolerance=TOLERANCE, center=center, log_offsets=OFFSETS, reference_work_sha256=sha(reference_file),
          expected_ids=[r['id'] for r in selected], criterion='absolute pooled physical count-rate distance',
          tie='earliest tested candidate', quality_used=False))
    worker = Worker(arm, parameter0)
    write(out / 'import_receipt.json', worker.receipt)
    points = []
    for trial in range(LIMIT_CANDIDATES):
        log_parameter = next_log_parameter(points, center, target)
        if log_parameter is None:
            break
        parameter = log_parameter if arm == runtime.BLASST else math.exp(log_parameter)
        worker.rt.parameter = parameter
        counts = []
        for row in selected:
            record, _ = worker.generate(row, 'calibration')
            counts.append(dict(id=row['id'], task=row['task'],
                               eligible=record['counts']['global_eligible'], kept=record['counts']['global_kept']))
            append(out / 'counts.jsonl', dict(counts[-1], trial=trial, parameter=parameter))
        point = dict(candidate=trial, parameter=parameter, log_parameter=log_parameter, **work_counts(counts))
        points.append(point)
        append(out / 'trials.jsonl', point)
        if abs(point['sparsity'] - target) <= TOLERANCE:
            break
    # Stable first-candidate ties. The shared chooser has a ten-point legacy
    # bound, so use its core rule with this study's prospectively bound limit.
    best = min(enumerate(points), key=lambda pair: (abs(pair[1]['sparsity'] - target), pair[0]))[1]
    write(out / 'selected.json', dict(best, arm=arm, target=target, quality_used=False,
          requests=26 * len(points), achieved_tolerance=abs(best['sparsity'] - target) <= TOLERANCE,
          reference_work_sha256=sha(reference_file), counts_sha256=sha(out / 'counts.jsonl'),
          trials_sha256=sha(out / 'trials.jsonl')))
    write(out / 'final_complete.json', dict(status='count_only_parameter_frozen',
          requests=26 * len(points), selected_sha256=sha(out / 'selected.json')))


def leaf(root, arm, phase, shard):
    return root / 'panels' / arm / phase / f'shard{shard + 1:03}' / 'attempt001'


def call(out, name, *args):
    private = out / 'private'
    private.mkdir(mode=0o700, exist_ok=True)
    log = private / (name + '.log')
    start = time.monotonic()
    with log.open('x') as stream:
        cmd = [sys.executable, *map(str, args)]
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        append(out / 'events.jsonl', dict(stage=name, event='start', pid=proc.pid, timestamp=time.time()))
        code = proc.wait()
    append(out / 'events.jsonl', dict(stage=name, event='exit', code=code, worker_wall_seconds=time.monotonic()-start,
                                    timestamp=time.time(), log_sha256=sha(log)))
    if code:
        raise RuntimeError(f'{name} failed with {code}; see {log}')


def score_arms(root, arms):
    for arm in arms:
        out = root / 'scores' / arm
        private = out / 'private'
        private.mkdir(mode=0o700, parents=True, exist_ok=False)
        predictions = private / 'predictions.jsonl'
        with predictions.open('xb') as stream:
            for shard in range(SHARDS):
                streams = (leaf(root, arm, 'audit', shard) / 'private/generations.jsonl').read_bytes()
                stream.write(streams)
        call(out, 'official_score', SCORE, 'score', '--split', 'final', '--predictions', predictions,
             '--output', out / 'official.json')


def stage_a_barrier(root, review_path):
    arms = {}
    expected = {item['id'] for item in rows('final')}
    for arm in runtime.REFERENCE:
        all_records = []
        leaves = {}
        for shard in range(SHARDS):
            audit = leaf(root, arm, 'audit', shard)
            clean = leaf(root, arm, 'clean', shard)
            for out in (audit, clean):
                marker = read(out / 'final_complete.json')
                assert marker['requests'] == 65 and marker['records_sha256'] == sha(out / 'records.jsonl')
                leaves[str(out.relative_to(root))] = sha(out / 'final_complete.json')
            a, c = (jsonl(out / 'records.jsonl') for out in (audit, clean))
            assert len(a) == len(c) == 65
            for left, right in zip(a, c):
                replay_equal(left, right)
                validate_warmed(right)
            all_records.extend(a)
        assert {item['id'] for item in all_records} == expected
        for r in all_records:
            counts = r['counts']
            assert counts['global_kept'] <= counts['global_eligible'] and counts['local_kept'] == counts['local_eligible']
        score = root / 'scores' / arm / 'official.json'
        assert read(score)['n'] == len(expected)
        arms[arm] = dict(requests=len(all_records), score_sha256=sha(score), leaves=leaves)
        if arm == runtime.MASS:
            assert all(r['counts']['mass_quota_violations'] == 0 for r in all_records)
            mass = work_counts([dict(eligible=r['counts']['global_eligible'], kept=r['counts']['global_kept'])
                                for r in all_records])
    barrier = root / 'stage_A'
    barrier.mkdir(exist_ok=False)
    write(barrier / 'final_complete.json', dict(status='complete_scored_audited_clean_timing', arms=arms,
          requests=520, independent_review_sha256=sha(review_path / 'analysis.json')))
    write(root / 'reference_work.json', dict(status='frozen_complete_mass_reference_counts_only',
          requests=130, arm=runtime.MASS, stage_a_sha256=sha(barrier / 'final_complete.json'),
          mass_leaf_hashes=arms[runtime.MASS]['leaves'], **mass))


def execute(root):
    verify_frozen(root)
    coordinator = root / 'coordinator/attempt001'
    coordinator.mkdir(parents=True, exist_ok=False)
    try:
        for stage, arms in [('A', runtime.REFERENCE), ('B', runtime.ADAPTIVE)]:
            if stage == 'B':
                for arm in runtime.ADAPTIVE:
                    call(coordinator, f'B_calibration_{arm}', __file__, 'calibrate', root, arm)
                write(root / 'stage_B_thresholds.json', dict(status='all_three_count_only_thresholds_frozen',
                      reference_work_sha256=sha(root / 'reference_work.json'),
                      parameter_receipts={arm: sha(root / 'calibration' / arm / 'selected.json')
                                          for arm in runtime.ADAPTIVE}))
            for shard in range(SHARDS):
                for i in range(len(arms)):
                    arm = arms[(i + shard) % len(arms)]
                    call(coordinator, f'{stage}_{shard + 1:03}_{arm}', __file__, 'panel', root, arm, shard)
            score_arms(root, arms)
            if stage == 'A':
                review_path = root / 'reference_review/attempt001'
                call(coordinator, 'A_independent_review', REVIEW, root, review_path, '--reference-only')
                stage_a_barrier(root, review_path)
        review_path = root / 'independent_review/attempt001'
        call(coordinator, 'B_final_independent_review', REVIEW, root, review_path)
        write(coordinator / 'final_complete.json', dict(status='generation_clean_and_scoring_complete',
              audit_requests=910, clean_requests=910, independent_review_sha256=sha(review_path / 'analysis.json'),
              supervisor_audit_pending=True))
    except BaseException as exc:
        write(coordinator / 'failure.json', dict(type=type(exc).__name__, error=str(exc)))
        raise


def freeze(root, qualification_root):
    qual_file = qualification_root / 'final_complete.json'
    qualification = read(qual_file)
    assert qualification['status'] == 'pass_all_required_gates'
    assert qualification['source_sha256'] == source_paths()
    lease = bind_live_reservation()
    root.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    for name, digest in qualification['source_sha256'].items():
        source = subprocess.check_output(['git', 'show', f'{commit}:{name}'], cwd=ROOT)
        assert hashlib.sha256(source).hexdigest() == digest, name
    gpu = subprocess.check_output([
        'nvidia-smi', '-i', lease['gpu_uuid'],
        '--query-gpu=uuid,name,driver_version,compute_mode,memory.total', '--format=csv,noheader',
    ], text=True).strip()
    write(root / 'protocol.json', dict(
        status='frozen_before_primary_generation', source_commit=commit, source_sha256=source_paths(),
        reservation_binding=current_binding(lease), runtime_identity=runtime_identity(),
        gpu_runtime=gpu, host_identity_sha256=hashlib.sha256(os.uname().nodename.encode()).hexdigest(),
        input_receipt_sha256=sha(INPUTS / 'cohort_receipt.json'), qualification_sha256=sha(qual_file),
        qualification_receipt=str(qual_file.relative_to(ROOT)),
        model_context_limit=runtime.CONTEXT_LIMIT, kv_cache_bytes=2*1024**3, prefix_cache=False,
        language_model_only=True, prior_runtime_identity_sha256=sha(HISTORICAL_PROTOCOL),
        native=dict(canvas=256, maximum_calls=48, entropy_bound=.1, confidence_threshold=.005,
                    stability_threshold=1, t_min=.4, t_max=.8, thinking=False, seed=42),
        arms=list(runtime.ARMS), full_cohort_requests=910, separate_clean_replays=910,
        timing='audit and audit-free clean passes per arm and shard, balanced 5 rows/task/shard with arm rotation',
        provenance='Yuhan inherited cross-step-reuse machinery; Junyu Gaussian32 value selector; November paged runtime',
        calibration=dict(initial=runtime.INITIAL, log_offsets=OFFSETS, candidate_limit=LIMIT_CANDIDATES,
                         tolerance=TOLERANCE, quality_used=False, full_panel_retune=False, prompts=26)))
    write(root / 'generation_source_freeze.json', dict(
        status='frozen_before_primary_generation', source_commit=commit,
        protocol_sha256=sha(root / 'protocol.json'), qualification_sha256=sha(qual_file),
        input_receipt_sha256=sha(INPUTS / 'cohort_receipt.json'), arms=list(runtime.ARMS),
        full_cohort_requests=910, calibration_requests_per_candidate=26,
        generation_started=False, thresholds_frozen=False))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('identity')
    q = sub.add_parser('qualify')
    q.add_argument('arm', choices=runtime.ARMS)
    for command in ('freeze', 'execute', 'calibrate', 'panel'):
        p = sub.add_parser(command)
        p.add_argument('root', type=Path)
        if command == 'freeze':
            p.add_argument('--qualification', type=Path, default=QUALIFICATION)
        if command == 'calibrate':
            p.add_argument('arm', choices=runtime.ADAPTIVE)
        if command == 'panel':
            p.add_argument('arm', choices=runtime.ARMS)
            p.add_argument('shard', type=int, choices=range(SHARDS))
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == 'identity':
        print(json.dumps(runtime_identity(), indent=2))
    elif args.command == 'qualify':
        qualify(args.arm)
    elif args.command == 'freeze':
        freeze(args.root.resolve(), args.qualification.resolve())
    elif args.command == 'execute':
        execute(args.root.resolve())
    elif args.command == 'panel':
        run_panel(args.root.resolve(), args.arm, args.shard)
    else:
        calibrate(args.root.resolve(), args.arm)


if __name__ == '__main__':
    main()
