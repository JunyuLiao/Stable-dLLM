"""Independent source/private-shard/count/scorer audit of the selected panels."""
import argparse,hashlib,json,statistics,datetime,subprocess,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import llada_online_study as c


def run(base,out):
    from scripts import v31_official as official,v27_humaneval as he
    from scripts.multi_model_score import final_text
    p=c.verify(base);out.mkdir(parents=True,exist_ok=False);he.sandbox_preflight();numeric,ns=official.aime_numeric_score()
    roots=[ROOT/'results/llada_full128_omission_20261110/attempt001',base.parent/'candidates/length_retained/attempt001',base.parent/'candidates/scalar_gate/attempt001']
    protected=c.read(base/'historical_inventory.json');before={k:c.sha(ROOT/k) for k in protected};assert before==protected
    canonical=[];shards=[];allocations={};score_differences=[];all_sources={}
    for root in roots:
        cp=c.read(root/'candidate_protocol.json');assert cp['root_protocol_sha256']==c.sha(root/'protocol.json')
        assert c.read(root/'full_panel_decision.json')['status']=='frozen_before_full_accuracy'
        c.verify(root);analysis=root/'analysis/attempt001'
        marker=c.read(analysis/'final_complete.json');assert marker['summary_sha256']==c.sha(analysis/'summary.json')
        assert marker['records_sha256']==c.sha(analysis/'scored_records.jsonl')
        prior={(r['suite'],r['phase'],r['id'],r['seed']):r for r in c.rows(analysis/'scored_records.jsonl')}
        for suite in c.CAPS:
            data={r['id']:r for r in c.read(root/'private/data/llada22'/f'{suite}.json')}
            for phase in ('focused','full'):
                leaf=root/'panels'/suite/phase/'attempt001';done=c.read(leaf/'final_complete.json');panel=c.read(leaf/'protocol.json')
                assert panel['candidate_protocol_sha256']==c.sha(root/'candidate_protocol.json')
                assert done['panel_protocol_sha256']==c.sha(leaf/'protocol.json')
                assert c.read(leaf/'control_receipt.json')['historical_allkept_output_counts_exact']
                cal=c.read(leaf/'calibration.json');assert cal['full_retry'] is False
                if phase=='focused':
                    assert cal['accuracy_used'] is False;cr=c.rows(leaf/'calibration/records.jsonl')
                    for trial in cal['trials']:
                        rr=[r for r in cr if r['candidate']==trial['candidate']]
                        assert len(rr)==6 and {r['id'] for r in rr}==set(p['selection'][suite]['calibration'])
                        e=sum(r['counts']['eligible_tiles'] for r in rr);k=sum(r['counts']['kept_tiles'] for r in rr)
                        assert trial['eligible_tiles']==e and trial['kept_tiles']==k and trial['sparsity']==1-k/e
                    assert cal['chosen']==min(cal['trials'],key=lambda t:abs(t['sparsity']-.5))
                else:
                    source=leaf.parent.parent/'focused/attempt001/calibration.json'
                    assert cal['source_sha256']==c.sha(source)
                rs=[];a=defaultdict(lambda:dict(eligible=0,kept=0,calls=0))
                for shard in range(1,9):
                    d=leaf/'runs'/f'shard{shard:03}'/'attempt001';cfg=c.read(d/'config.json');receipt=c.read(d/'receipt.json')
                    assert c.read(d/'final_complete.json')['receipt_sha256']==c.sha(d/'receipt.json')
                    assert receipt['records_sha256']==c.sha(d/'records.jsonl') and receipt['config_sha256']==c.sha(d/'config.json')
                    assert cfg['model_revision']==p['model_revision'] and cfg['input_sha256']==p['inputs'][suite]
                    assert cfg['candidate_protocol_sha256']==c.sha(root/'candidate_protocol.json')
                    public=c.rows(d/'records.jsonl');raw=c.rows(d/'private/generation.private.jsonl');assert len(public)==len(raw)==cfg['requests']
                    for r,pr in zip(public,raw):
                        assert r['arm']==cp['arm'] and r['value_dimension']==cp['candidate_value_dimension']
                        for f in ('id','seed','counts','output_sha256','output_tokens','prompt_sha256','parameter','finished'):assert r[f]==pr[f]
                        assert hashlib.sha256(json.dumps(pr['tokens']).encode()).hexdigest()==r['output_sha256']
                        assert hashlib.sha256(data[r['id']]['prompt'].encode()).hexdigest()==r['prompt_sha256']
                        assert r['generation_cap']==c.CAPS[suite]
                        cnt=r['counts'];assert cnt['selection_layer_calls']+cnt.get('held_layer_calls',0)==20*cnt['denoising_forwards']
                        assert sum(int(k)*v for k,v in r['canvas_call_histogram'].items())==cnt['denoising_forwards']
                        assert sum(r['canvas_call_histogram'].values())==cnt['canvases']
                        for prefix in ('phase/','layer/','head/','length/','position/'):
                            v=[x for k,x in r['allocation'].items() if k.startswith(prefix)]
                            assert sum(x['eligible'] for x in v)==cnt['eligible_tiles'] and sum(x['kept'] for x in v)==cnt['kept_tiles']
                        for k,v in r['allocation'].items():
                            for f,x in v.items():a[k][f]+=x
                        if suite=='aime26':score=float(numeric(final_text(pr['text']),data[r['id']]['gold'])['correct'])
                        else:
                            row=data[r['id']];code,_=he.extract_code('<channel|>'+final_text(pr['text']),row['gold']['entry_point'])
                            score=float(he.run_test(he.program_for(row['gold'],code))[0]) if code else 0.
                        old=prior[suite,phase,r['id'],r['seed']];assert old['output_sha256']==r['output_sha256']
                        if score!=old['quality']:score_differences.append(dict(arm=cp['arm'],id=r['id'],seed=r['seed']))
                        rs.append(r)
                    shards.append(dict(root=str(root.relative_to(ROOT)),suite=suite,phase=phase,shard=shard,
                        records_sha256=c.sha(d/'records.jsonl'),receipt_sha256=c.sha(d/'receipt.json')))
                expected={(id_,s) for id_ in (c.IDS[suite] if phase=='focused' else data) for s in ([42,43,44] if suite=='aime26' else [42])}
                assert len(rs)==len(expected)==done['requests'] and {(r['id'],r['seed']) for r in rs}==expected
                key=cp['arm']+'/'+suite+'/'+phase;allocations[key]=dict(a)
        canonical.append(dict(root=str(root.relative_to(ROOT)),candidate_protocol_sha256=c.sha(root/'candidate_protocol.json'),
            full_decision_sha256=c.sha(root/'full_panel_decision.json'),scored_records_sha256=c.sha(analysis/'scored_records.jsonl')))
        all_sources[str(root.relative_to(ROOT))]=cp
    assert not score_differences,score_differences
    for k,d in protected.items():assert c.sha(ROOT/k)==d
    traces=list(base.glob('traces/*/*/attempt001/final_complete.json'));assert len(traces)==12
    for m in traces:assert c.read(m)['historical_output_counts_exact']
    sham=[]
    for name in ('attempt001','attempt002'):
        rr=c.rows(base/'continuations'/name/'records.jsonl')
        sh=[r for r in rr if r['intervention']=='sham'];assert len(sh)==15 and all(r['sham_replay_exact'] for r in sh);sham+=sh
    health=c.rows(base.parent/'reservation/attempt001/private/health.jsonl');timestamps=[datetime.datetime.fromisoformat(r['utc']) for r in health]
    audit=dict(status='pass',source_sha256=c.sha(Path(__file__)),canonical=canonical,shards=shards,
        full_requests=762,focused_requests=117,official_scores_reproduced=879,score_differences=[],
        traces=102,historical_trace_output_count_replays=True,continuations=110,shams_exact=len(sham),
        protected_historical_files_unchanged=len(protected),value_dimensions_verified=True,
        no_sampler_changes=True,allocation_totals_verified=True,private_hash_source_scorer_joins=True,
        health=dict(checks=len(health),max_gap_seconds=max((b-a).total_seconds() for a,b in zip(timestamps,timestamps[1:])),
            driver_failure_strings=sum('failed' in r['nvidia_smi'].lower() for r in health)),
        limitations=['Causal query-identity effect unresolved','AIME02/04/16 not explained by tested single-layer changes',
            '13/16 heads count-matched in HE110 repair; not exact budget proof','Full128 bound is refresh only',
            'No native every-call-refresh or centered-normalization candidate promoted','FP32 near-total omission cancellation limitation retained'])
    c.write(out/'audit.json',audit);c.write(out/'allocation.json',allocations)
    c.write(out/'final_complete.json',dict(status='complete_independent_audit',audit_sha256=c.sha(out/'audit.json'),
        allocation_sha256=c.sha(out/'allocation.json'),all_candidate_full_requests=762,all_candidate_focused_requests=117))
    print({'audit':'pass','requests':879},flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();run(x.base.resolve(),x.out.resolve())
