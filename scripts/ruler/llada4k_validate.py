"""Independently rebuild frozen calibration and delivered small-panel joins."""
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys
import runpy

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts/ruler/global70')]

from scripts.ruler.llada4k import inputs, next_point, pooled
from scripts.ruler.llada4k_runtime import ARMS, ADAPTIVE, DENSE, FA4, ALL, MASS, BLASST
from scripts.longbench_multimodel import read, rows, sha, write
from cohort import cohort, METRICS, RULER
from scripts.ruler.global70.review import processed


def verify(run, out):
    p = read(run/'protocol.json')
    done = read(run/'final_complete.json')
    report = read(run/'final_review/summary.json')
    stage_a = read(run/'reference_review/summary.json')
    assert done['audit_requests'] == done['clean_replays'] == report['requests'] == 910
    assert done['review_sha256'] == sha(run/'final_review/final_complete.json')
    root_hash = sha(run/'protocol.json')
    assert root_hash == p_hash(run/'final_review') == p_hash(run/'reference_review') == done['protocol_sha256']
    for path, value in p['sources'].items():
        assert sha(ROOT/path) == value
    for path, value in report['sources'].items():
        assert sha(run/path) == value
    reference = read(run/'reference_work.json')
    assert reference['review_sha256'] == sha(run/'reference_review/summary.json')
    mass_work = {k:reference[k] for k in ('eligible_tiles','kept_tiles','sparsity')}
    assert mass_work == stage_a['arms'][MASS]['physical'] == report['arms'][MASS]['physical']
    data = ROOT/p['data']
    ref_ids = {r['id'] for r in inputs(data, 'calibration')}
    score_ids = {r['id'] for r in inputs(data, 'final')}
    assert len(ref_ids) == 26 and len(score_ids) == 130 and not (ref_ids & score_ids)
    policy = p['calibration']
    calibrations = {}
    for arm in ADAPTIVE:
        loc = run/'calibration'/arm
        select = read(loc/'selected.json')
        assert sha(loc/'selected.json') == read(run/'threshold_barrier.json')[arm]
        assert select['reference_sha256'] == sha(run/'reference_work.json')
        assert select['accuracy_used'] is False
        records = defaultdict(list)
        for row in rows(loc/'counts.jsonl'):
            assert set(row) == {'id','trial','eligible_tiles','kept_tiles'}
            assert 0 <= row['kept_tiles'] <= row['eligible_tiles']
            records[row['trial']].append(row)
        trials = rows(loc/'trials.jsonl')
        assert 0 < len(trials) <= policy['max_trials']
        assert len(trials) == len(records)
        for i,t in enumerate(trials):
            assert i == t['index']
            assert len(records[i]) == 26 and {r['id'] for r in records[i]} == ref_ids
            assert all(t[k]==v for k,v in pooled(records[i]).items())
            assert next_point(trials[:i], policy['starts'][arm], reference['sparsity']) == t['x']
            assert t['parameter'] == (t['x'] if arm==BLASST else math.exp(t['x']))
            if i < len(trials)-1:
                assert abs(t['sparsity']-reference['sparsity']) > policy['tolerance']
        optimal = min(trials,key=lambda t:abs(t['sparsity']-reference['sparsity']))
        assert all(select[k]==v for k,v in optimal.items())
        assert select['requests'] == 26*len(trials)
        observed = report['arms'][arm]['physical']['sparsity']
        calibrations[arm] = {'parameter':select['parameter'], 'trials':len(trials),
                             'calibration_sparsity':select['sparsity'], 'final_sparsity':observed,
                             'final_drift_pp':(observed-select['sparsity'])*100}
    arms = {}
    dense = {}
    for arm in ARMS:
        a,c = ({r['id']:r for path in (run/'panels'/arm).glob(f'shard*/attempt001/{mode}.jsonl')
                for r in rows(path)} for mode in ('audit','clean'))
        assert set(a) == set(c) == score_ids
        if arm == DENSE:
            dense = a
        counts = report['arms'][arm]['counts']
        assert sum(r['counts']['denoising_forwards'] for r in a.values()) == counts['denoising_forwards']
        assert sum(r['counts']['canvases'] for r in a.values()) == counts['canvases']
        assert sum(r['counts']['eligible_tiles'] for r in a.values()) == counts['eligible_tiles']
        assert sum(r['counts']['kept_tiles'] for r in a.values()) == counts['kept_tiles']
        assert all(not any(r['timed_compile_capture'].values()) for r in c.values())
        t = report['arms'][arm]
        assert statistics.mean(r['seconds'] for r in c.values()) == t['statistics']['W']['mean'] or math.isclose(
            statistics.mean(r['seconds'] for r in c.values()),t['statistics']['W']['mean'],rel_tol=1e-14)
        arms[arm] = {'output_hash_agreement_with_dense':sum(a[k]['output_sha256']==dense[k]['output_sha256'] for k in a),
                     'same_canvas_call_vector_as_dense':sum(a[k]['block_calls']==dense[k]['block_calls'] for k in a),
                     'clean_replays_discarded_for_compilation_or_capture':sum(r['discarded_compiling_replays'] for r in c.values()),
                     'value_width':{ 'v2_cti_r4':32, 'cumulative_d128_r4':128 }.get(arm,0),
                     'discovery_qk_pairs':counts.get('discovery_qk_pairs',0),
                     'discovery_pv_pairs':counts.get('discovery_pv_pairs',0)}
    out.mkdir(parents=True, exist_ok=False)
    write(out/'verification.json',dict(status='verified',requests=910,clean_replays=910,
          protocol_sha256=root_hash, complete_sha256=sha(run/'final_complete.json'), reference_sparsity=reference['sparsity'],
          calibrations=calibrations, arms=arms,paired_trajectories=paired_trajectories(run)))


def p_hash(review):
    marker = read(review/'final_complete.json')
    assert marker['status']=='complete'
    assert marker['summary_sha256']==sha(review/'summary.json')
    return marker['protocol_sha256']


def paired_trajectories(run):
    """Group identical prompts by the direction of official item-credit change."""
    archive = {row['id']:row for row in cohort('final')}
    metrics = runpy.run_path(str(RULER/METRICS))['TASKS']
    samples = {}
    for arm in (DENSE, MASS, BLASST, *ADAPTIVE[1:]):
        base = run/'panels'/arm
        scored = {}
        for path in base.glob('shard*/attempt001/private/generations.jsonl'):
            for row in rows(path):
                source = archive[row['id']]
                metric = metrics[source['task_base']]['metric_fn']
                scored[row['id']] = metric([processed(row['prediction'])], [source['outputs']])
        timed = {row['id']: row for path in base.glob('shard*/attempt001/clean.jsonl') for row in rows(path)}
        assert set(scored) == set(timed) == set(archive)
        samples[arm] = {key: {'score': score, 'N': timed[key]['counts']['denoising_forwards'],
                         'C': timed[key]['counts']['canvases'], 'T': timed[key]['T'], 'W': timed[key]['seconds']}
                        for key, score in scored.items()}
    result = {}
    for arm in ADAPTIVE[1:]:
        for control in (DENSE, MASS, BLASST):
            groups = defaultdict(list)
            for key, item in samples[arm].items():
                other = samples[control][key]
                group = 'gains' if item['score']>other['score'] else 'losses' if item['score']<other['score'] else 'ties'
                groups[group].append({k:item[k]-other[k] for k in ('N','C','T','W')})
            result[f'{arm} vs {control}'] = {
                group: {'n':len(records), 'mean_changes':{k:statistics.mean(row[k] for row in records) for k in records[0]}}
                for group, records in groups.items()}
    return result


if __name__=='__main__':
    verify(*(Path(x) for x in sys.argv[1:]))
