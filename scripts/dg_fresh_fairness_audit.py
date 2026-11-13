"""Additional source, sampler-lifecycle, shard and calibration identity joins."""
import argparse, collections, importlib.metadata, importlib.util, json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import dg_fresh_campaign as c


def main(root, score, out):
    protocol = c.verify(root)
    if 'calibration_amendment' in protocol:
        from scripts.dg_fresh_recovery import verify
        verify(root)
    out.mkdir(parents=True, exist_ok=False)
    from scripts import v31_official as official
    _, numeric_identity = official.aime_numeric_score()
    assert numeric_identity == c.read(root / 'scorer_preflight.json')['aime_identity']
    for package, version in protocol['packages'].items():
        assert importlib.metadata.version(package) == version, package
    vllm = Path(importlib.util.find_spec('vllm').origin).parent
    for relative, digest in protocol['upstream_sources'].items(): assert c.sha(vllm / relative) == digest
    scored = [json.loads(line) for line in (score / 'scored_records.jsonl').read_text().splitlines()]
    assert len(scored) == 2286
    indexed = {(r['suite'], r['arm'], r['id'], r['seed']): r for r in scored}
    assert len(indexed) == 2286
    shard_count, record_count, panel_records, all_calibration = 0, 0, {}, []
    for suite in ('aime26', 'humaneval'):
        rows = c.read(root / 'private/pools' / suite / (suite + '_generation_manifest.json'))
        cells = [(row['id'], seed) for row in rows for seed in ((42,43,44) if suite == 'aime26' else (42,))]
        for arm in c.ARMS:
            leaf = root / 'panels' / suite / arm / 'attempt001'
            inherited = next((x for x in protocol.get('inherited_panels',[]) if x['suite']==suite and x['arm']==arm),None)
            expected_root_hash = inherited['root_protocol_sha256'] if inherited else c.sha(root / 'protocol.json')
            p, done, cal = [c.read(leaf / name) for name in ('protocol.json','final_complete.json','calibration.json')]
            assert p['root_protocol_sha256'] == expected_root_hash
            assert p['arm'] == arm and p['suite'] == suite and p['cap'] == 8192
            assert p['seeds'] == ([42,43,44] if suite == 'aime26' else [42])
            assert done['calibration_sha256'] == c.sha(leaf / 'calibration.json')
            imports = c.read(leaf / 'import_receipt.json')
            assert imports['sources'] == protocol['sources']
            assert imports['integration']['sampler_observer']['stripped_return_ast_identical']
            assert imports['integration']['sampler_observer']['no_rng_added']
            assert all(not name.startswith('experiments.') or name.startswith('experiments.diffusiongemma_fresh_20261113') for name in imports['project_modules'])
            assert c.read(leaf / 'warmup_receipt.json')['replay_exact']
            trial_count = len(cal['trials'])
            assert trial_count <= 10 and not cal['accuracy_used'] and not cal['full_retry']
            if trial_count:
                cr = [json.loads(line) for line in (leaf / 'calibration/records.jsonl').read_text().splitlines()]
                assert len(cr) == trial_count * 6
                for trial in cal['trials']:
                    selected = [r for r in cr if r['candidate'] == trial['candidate']]
                    assert len(selected) == 6
                    assert {r['id'] for r in selected} == set(protocol['calibration']['manifests'][suite]['calibration_ids'])
                    assert all(r['seed'] == 42 and r['phase'] == 'calibration' and r['cap'] == 8192 and r['parameter'] == trial['parameter'] and 'correct' not in r for r in selected)
                assert cal['chosen'] == min(cal['trials'], key=lambda t: abs(t['sparsity']-.5))
            else: assert arm not in protocol['calibration']['initial']
            records = []
            for shard in range(8):
                path = leaf / 'runs' / f'shard{shard:03}' / 'attempt001'
                receipt, config = c.read(path / 'receipt.json'), c.read(path / 'config.json')
                assert receipt['config_sha256'] == c.sha(path / 'config.json')
                assert config['input_sha256'] == protocol['inputs'][suite]
                assert config['panel_protocol_sha256'] == c.sha(leaf / 'protocol.json')
                assert config['parameter'] == cal['chosen']['parameter']
                rs = [json.loads(line) for line in (path / 'records.jsonl').read_text().splitlines()]
                assert [(r['id'], r['seed']) for r in rs] == [cell for i,cell in enumerate(cells) if i % 8 == shard]
                for r in rs:
                    assert r['phase'] == 'full' and r['protocol_sha256'] == expected_root_hash
                    assert r['panel_protocol_sha256'] == c.sha(leaf / 'protocol.json')
                    assert r['T'] <= 8192 and r['finish_reason'] in ('stop','eos','length')
                    counts, hist = r['counts'], r['canvas_call_histogram']
                    assert counts.get('native_denoising_cap_canvases', 0) == hist.get('48', 0)
                    assert all(0 < int(n) <= 48 for n in hist)
                    assert counts['local_eligible'] == counts['local_kept']
                    assert 0 < counts['global_mandatory'] <= counts['global_kept'] <= counts['global_eligible']
                    if not arm.startswith('dense_'):
                        refresh = 5 * sum(math.ceil(int(n)/4) * canvases for n,canvases in hist.items())
                        assert counts['refresh_layer_calls'] == refresh
                        assert counts.get('held_layer_calls',0) == 5 * counts['N'] - refresh
                        mandatory = r['allocation']['support/mandatory']
                        assert mandatory['eligible'] == mandatory['kept'] == counts['global_mandatory']
                    if arm == 'blasst_cti_r4':
                        assert min(r['lambda_range']) > 0
                    if arm == 'v2_cti_cgate_r4':
                        weights = r['gate_weights']
                        assert .99999 <= weights['min'] <= weights['max'] <= 4.00001
                        assert len(r['gate_actual_risk_voting_rows']) == 128
                        assert counts['gate_uniform_four_refresh_layers'] >= 5*counts['C']
                        assert counts['gate_uniform_four_refresh_layers'] + counts['gate_history_refresh_layers'] == counts['refresh_layer_calls']
                    full = indexed[suite, arm, r['id'], r['seed']]
                    assert all(full[k] == value for k,value in r.items())
                records += rs; shard_count += 1
            record_count += len(records); panel_records[suite, arm] = records
            all_calibration.append(dict(suite=suite,arm=arm,calibration_sha256=c.sha(leaf / 'calibration.json'),
                candidates=trial_count,closest_count_only=True,accuracy_used=False,full_retry=False))
    controls = []
    for suite in ('aime26','humaneval'):
        for arm in c.ARMS[1:3]:
            reference = {(r['id'],r['seed']):r for r in panel_records[suite,c.ARMS[0]]}
            rs = panel_records[suite,arm]
            controls.append(dict(suite=suite,arm=arm,reference=c.ARMS[0],requests=len(rs),
                output_hash_equal=sum(r['output_sha256'] == reference[r['id'],r['seed']]['output_sha256'] for r in rs),
                N_equal=sum(r['counts']['N'] == reference[r['id'],r['seed']]['counts']['N'] for r in rs),
                C_equal=sum(r['counts']['C'] == reference[r['id'],r['seed']]['counts']['C'] for r in rs)))
    assert shard_count == 144 and record_count == 2286
    c.write(out / 'control_trajectory_comparison.json',controls)
    c.write(out / 'calibration_audit.json',all_calibration)
    c.write(out / 'final_complete.json',dict(status='complete_fairness_audit',
        source_sha256=c.sha(Path(__file__)),root_protocol_sha256=c.sha(root / 'protocol.json'),
        official_numeric_identity=numeric_identity,upstream_and_packages_exact=True,
        shards=shard_count,requests=record_count,actual_four_call_reuse_counts_exact=True,
        mandatory_support_all_kept=True,local_zero_skips=True,previously_examined_exploratory=True,
        limitations=['FULL/PIECEWISE and native/all-kept trajectories may differ; controls kept separate',
            'Physical GLOBAL consumer tile denominator; LOCAL denominator is mapped legal opportunities',
            'Same counts or local error do not establish native task quality preservation']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('root','score','out'): parser.add_argument(name,type=Path)
    a = parser.parse_args(); main(a.root.resolve(),a.score.resolve(),a.out.resolve())
