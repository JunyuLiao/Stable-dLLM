"""Independent, read-only control/scorer/history audit; writes a new receipt."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(root):
    from scripts import v31_official as op
    from scripts.multi_model_score import final_text
    p=read(root/'protocol.json');summary=read(root/'analysis001/summary.json')
    assert read(root/'final_complete.json')['status']=='complete'
    assert read(root/'final_audit.json')['status']=='pass'
    paths={'runner':'scripts/trado_repro_controls.py',
        'numerical_pin':'experiments/numerical_qk_reuse/trado_numerical_runtime.py',
        'spec':'docs/TRADO_AIME_REPRODUCIBILITY_20261107.md',
        'amendment001':'docs/TRADO_AIME_REPRODUCIBILITY_AMENDMENT001_20261107.md',
        'tests':'tests/test_trado_numerical_runtime.py'}
    for alias,path in paths.items():
        committed=subprocess.check_output(['git','show',p['source_commit']+':'+path],cwd=ROOT)
        assert hashlib.sha256(committed).hexdigest()==p['source_sha256'][alias]==sha(ROOT/path)
    assert p['variant']=='trado_rmsnorm_w4_sdpa_flash_fixed_v2'
    data={r['id']:r for r in read(root/'private/data/aime26.json')}
    expected={(i,s) for i,r in data.items() for s in r['seeds']}
    numeric,scorer=op.aime_numeric_score();assert scorer==p['scorer']
    scored={(r['arm'],r['id'],r['seed']):r for r in rows(root/'analysis001/scored_records.jsonl')}
    total=0
    for arm in p['arms']:
        joined={};counts=Counter();correct=0
        for shard in sorted((root/'controls'/arm).glob('shard*/attempt001')):
            assert read(shard/'receipt.json')['records_sha256']==sha(shard/'records.jsonl')
            raw={(r['id'],r['seed']):r for r in rows(shard/'private/generation.private.jsonl')}
            for r in rows(shard/'records.jsonl'):
                k=r['id'],r['seed'];assert k not in joined;joined[k]=r
                v=raw[k];assert sha_bytes(v['tokens'])==r['output_sha256']
                assert all(v[f]==r[f] for f in ('counts','output_tokens','finished','generation_cap','prompt_sha256'))
                assert r['prompt_sha256']==hashlib.sha256(data[k[0]]['prompt'].encode()).hexdigest()
                quality=float(numeric(final_text(v['text']),data[k[0]]['gold'])['correct'])
                assert quality==scored[arm,*k]['quality'];correct+=quality
                c=r['counts'];counts.update(c)
                assert c['kept_tiles']==c['eligible_tiles'] and c['eligible_tiles']%1152==0
                assert c['prefill_model_forwards']==1 and c['denoising_forwards']==c['denoise_model_forwards']
                assert c['dense_prefix_attention_calls']==36*(1+c['commit_model_forwards'])
                assert c['total_model_forwards']==1+c['commit_model_forwards']+c['denoising_forwards']
                assert c['canvases']<=c['denoising_forwards']<=4*c['canvases']
                assert not c.get('selection_layer_calls',0) and not c.get('discovery_qk_pairs',0)
                assert r['generation_cap']==2000 and 0<=r['output_tokens']<=2000
                assert r['numerical_variant']==p['variant'] and r['protocol_sha256']==sha(root/'protocol.json')
        assert joined.keys()==expected and len(joined)==90
        s=summary[arm];assert s['requests']==90 and s['full_credit']==correct and abs(s['accuracy']-correct/90)<1e-12
        assert s['N']==counts['denoising_forwards'] and s['C']==counts['canvases']
        assert s['counts']==dict(counts) and s['T']==sum(r['output_tokens'] for r in joined.values())
        assert s['consumer_sparsity']==0 and s['eligible_tiles']==s['kept_tiles']
        total+=len(joined)
    fields=('output_sha256','output_tokens','counts','prompt_sha256','prompt_tokens','generation_cap','finished')
    cold={(r['arm'],r['id'],r['seed']):r for r in rows(root/'validation/check_cold/records.jsonl')}
    warm={(r['arm'],r['id'],r['seed']):r for r in rows(root/'validation/check_warm/records.jsonl')}
    assert cold.keys()==warm.keys() and len(cold)==10
    for key,r in cold.items():
        assert all(r[f]==warm[key][f]==scored[key][f] for f in fields)
    for leaf in ('check_cold','check_warm'):
        r=read(root/f'validation/{leaf}/numerical_receipt.json')
        assert r['launch']=={'num_warps':4,'num_stages':3,'num_ctas':1}
        assert r['native_sdpa_backend']=='FLASH_ATTENTION' and not r['timing_autotune']
    protected=read(root/'historical_inventory.json');assert all(sha(ROOT/k)==v for k,v in protected.items())
    health=rows(root/'private/health.jsonl');assert health and all(r['returncode']==0 for r in health)
    receipt={'status':'pass','requests_independently_rescored':total,'full_trajectory_process_pairs_exact':10,
        'full_panel_replays_exact':10,'historical_files_unchanged':len(protected),
        'source_commit_verified':p['source_commit'],'scorer_identity':scorer,'native_work_accounting':True,
        'health_checks':len(health),'auditor_source_sha256':sha(__file__),'sparse_comparison':'requires same numerical runtime reruns'}
    with (root/'independent_audit.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps(receipt))


def sha_bytes(tokens):return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);a=parser.parse_args();main(a.root.resolve())
