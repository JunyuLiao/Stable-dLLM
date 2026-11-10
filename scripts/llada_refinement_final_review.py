"""Independent final joins/rescoring for the authorized reduced refinement scope."""
import argparse,csv,datetime,hashlib,json,statistics,subprocess,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import llada_refinement_campaign as c


def run(root,out):
    from scripts import v27_humaneval as he,v31_official as official
    from scripts.multi_model_score import final_text
    from scripts.multimodel_followups_report import code_diagnostics,summarize
    from scripts.current_tile_campaign_report import contrasts
    p=c.verify(root);scope=c.read(root/'execution_scope_change/attempt001.json')
    handoff=c.read(root/'worker_handoff.json');boundary=c.read(root/'execution_boundary/attempt001/receipt.json')
    assert scope['status']=='user_authorized_scope_reduction' and scope['requests']==630
    assert handoff['scope_change_sha256']==c.sha(root/'execution_scope_change/attempt001.json')
    assert boundary['scope_change_sha256']==handoff['scope_change_sha256'] and boundary['generation_worker_exited']
    arms={'humaneval':list(c.ARMS),'aime26':scope['retained_arms']}
    for arm in scope['cancelled_arms']:
        assert not list((root/'panels/aime26'/arm).glob('attempt*/runs/*/attempt*/records.jsonl'))
    out.mkdir(parents=True,exist_ok=False)
    dependencies=[root/'protocol.json',root/'worker_handoff.json',root/'execution_scope_change/attempt001.json',
        root/'execution_boundary/attempt001/receipt.json',root/'historical_inventory.json']
    old={}
    for suite,folder in [('humaneval','partial_humaneval/attempt001'),('aime26','aime_scoring/attempt001')]:
        base=root/folder;marker=c.read(base/'final_complete.json')
        assert marker['root_protocol_sha256']==c.sha(root/'protocol.json')
        for name in ('scored_records','summary'):
            path=base/(name+('.jsonl' if name=='scored_records' else '.json'))
            assert c.sha(path)==marker[name+'_sha256'];dependencies.append(path)
        for r in c.rows(base/'scored_records.jsonl'):
            old[suite,r['arm'],r['id'],r['seed']]=r
    protected=c.read(root/'historical_inventory.json')
    for path,digest in protected.items():assert c.sha(ROOT/path)==digest,('historical drift',path)
    c.write(out/'protocol.json',dict(status='frozen_review',source_sha256=c.sha(Path(__file__)),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        campaign_protocol_sha256=c.sha(root/'protocol.json'),scope=arms,requests=2106,
        dependencies={str(x.relative_to(ROOT)):c.sha(x) for x in dependencies},
        no_model_generation=True,official_rescoring=True))
    he.sandbox_preflight();numeric,numeric_identity=official.aime_numeric_score()
    assert numeric_identity==c.read(root/'aime_scoring/attempt001/scorer_receipt.json')['numeric_scorer_identity']
    summary={};byarm={};allocations={};calibrations={};strata={};shards=[];score_discrepancies=[];scored=[]
    model_stats={}
    for name,meta in p['model_files'].items():
        path=root/'private/models/llada22'/name;stat=path.stat()
        assert [stat.st_size,stat.st_mtime_ns]==meta['stat'];model_stats[name]=True
    for suite,methods in arms.items():
        data=c.read(root/'private/data/llada22'/f'{suite}.json');data_byid={r['id']:r for r in data}
        cells=[(r,s) for r in data for s in r['seeds']];expected={(r['id'],s) for r,s in cells}
        for arm in methods:
            key=suite+'/'+arm;leaf=root/'panels'/suite/arm/'attempt001'
            done=c.read(leaf/'final_complete.json');pp=c.read(leaf/'protocol.json');cal=c.read(leaf/'calibration.json')
            assert done['status']=='complete' and done['protocol_sha256']==c.sha(leaf/'protocol.json')
            assert done['calibration_sha256']==c.sha(leaf/'calibration.json')
            assert pp['root_protocol_sha256']==c.sha(root/'protocol.json') and pp['source_sha256']==p['sources']
            assert pp['input_sha256']==p['inputs'][suite] and c.read(leaf/'control_receipt.json')['status']=='pass'
            assert not cal['accuracy_used'] and not cal['full_retry']
            if cal['trials']:
                cr=c.rows(leaf/'calibration/records.jsonl')
                for trial in cal['trials']:
                    part=[r for r in cr if r['candidate']==trial['candidate']]
                    assert len(part)==6 and {r['id'] for r in part}==set(cal['calibration_ids'])
                    assert all(r['seed']==42 and r['parameter']==trial['parameter'] for r in part)
                    for field,value in c.pool(part).items():assert value==trial[field]
                assert cal['chosen']==min(cal['trials'],key=lambda t:abs(t['sparsity']-.5))
            records=[]
            for shard in range(1,9):
                dest=leaf/'runs'/f'shard{shard:03}'/'attempt001';cfg=c.read(dest/'config.json');rec=c.read(dest/'receipt.json')
                assert c.read(dest/'final_complete.json')['receipt_sha256']==c.sha(dest/'receipt.json')
                assert rec['config_sha256']==c.sha(dest/'config.json') and rec['records_sha256']==c.sha(dest/'records.jsonl')
                assert cfg['root_protocol_sha256']==c.sha(root/'protocol.json') and cfg['panel_protocol_sha256']==c.sha(leaf/'protocol.json')
                assert cfg['model_revision']==p['model_revision'] and cfg['input_sha256']==p['inputs'][suite]
                assert cfg['parameter']==cal['chosen']['parameter']
                public=c.rows(dest/'records.jsonl');private=c.rows(dest/'private/generation.private.jsonl')
                expected_shard={(r['id'],s) for i,(r,s) in enumerate(cells) if i%8==shard-1}
                assert len(public)==len(private)==rec['requests']==cfg['requests']==len(expected_shard)
                assert {(r['id'],r['seed']) for r in public}==expected_shard
                for r,raw in zip(public,private):
                    for field in ('id','seed','counts','output_sha256','output_tokens','finished','prompt_sha256','prompt_tokens','generation_cap','parameter'):
                        assert r[field]==raw[field]
                    assert hashlib.sha256(json.dumps(raw['tokens']).encode()).hexdigest()==r['output_sha256']
                    row=data_byid[r['id']];assert hashlib.sha256(row['prompt'].encode()).hexdigest()==r['prompt_sha256']
                    assert r['generation_cap']==c.CAPS[suite] and r['parameter']==cal['chosen']['parameter']
                    counts=r['counts'];assert 0<counts['kept_tiles']<=counts['eligible_tiles']
                    assert sum(int(k)*v for k,v in r['canvas_call_histogram'].items())==counts['denoising_forwards']
                    assert sum(r['canvas_call_histogram'].values())==counts['canvases']
                    assert r['native_safety_cap_canvases']==sum(v for k,v in r['canvas_call_histogram'].items() if int(k)>=1000)
                    if arm in ('dense_flash','allkept_fa4'):assert counts['kept_tiles']==counts['eligible_tiles']
                    else:
                        # Counter omits a zero held count when every call refreshes.
                        assert counts['selection_layer_calls']+counts.get('held_layer_calls',0)==20*counts['denoising_forwards']
                        for prefix in ('phase/','layer/','head/','length/','position/'):
                            part=[v for k,v in r['allocation'].items() if k.startswith(prefix)]
                            assert sum(x['kept'] for x in part)==counts['kept_tiles']
                            assert sum(x['eligible'] for x in part)==counts['eligible_tiles']
                    if 'cgate' in arm:
                        assert r['cgate_audit']['completed_calls']==counts['denoising_forwards']
                        assert r['cgate_audit']['first_calls']==counts['canvases']+r['cgate_audit']['structural_resets']
                    if suite=='humaneval':
                        code,detail=he.extract_code('<channel|>'+final_text(raw['text']),row['gold']['entry_point'])
                        quality=float(he.run_test(he.program_for(row['gold'],code))[0]) if code else 0.
                        extra={'code_diagnostics':code_diagnostics(code,detail,row['gold']['entry_point'])}
                    else:quality=float(numeric(final_text(raw['text']),row['gold'])['correct']);detail='official_aime_exact';extra={}
                    prior=old[suite,arm,r['id'],r['seed']]
                    assert prior['output_sha256']==r['output_sha256']
                    oldscore=prior['quality'] if suite=='humaneval' else float(prior['official_correct'])
                    if quality!=oldscore:score_discrepancies.append(dict(suite=suite,arm=arm,id=r['id'],seed=r['seed'],before=oldscore,after=quality))
                    result=dict(r,quality=quality,score_detail=detail,**extra);records.append(result);scored.append(result)
                shards.append(dict(suite=suite,arm=arm,shard=shard,records_sha256=c.sha(dest/'records.jsonl'),
                    private_sha256=c.sha(dest/'private/generation.private.jsonl'),receipt_sha256=c.sha(dest/'receipt.json')))
            assert len(records)==len(expected) and {(r['id'],r['seed']) for r in records}==expected
            for field,value in c.pool(records).items():assert done[field]==value
            byarm[key]=records;x=summarize(records)
            x['calibration_sparsity']=cal['chosen']['sparsity'];x['parameter']=cal['chosen']['parameter']
            x['calibration_candidates']=len(cal['trials']);x['target_met']=.48<=x['consumer_sparsity']<=.52 if cal['trials'] else None
            x['worker_seconds']=done['worker_seconds']
            x['additional_maximum_discovery_qk_pairs']=x['counts'].get('additional_maximum_discovery_qk_pairs',0)
            x['total_discovery_qk_pairs']=x['discovery_qk_pairs']+x['additional_maximum_discovery_qk_pairs']
            x['per_seed_correct']={str(seed):sum(r['quality'] for r in records if r['seed']==seed) for seed in sorted({r['seed'] for r in records})}
            x['mean_request_sparsity']=statistics.mean(1-r['counts']['kept_tiles']/r['counts']['eligible_tiles'] for r in records)
            summary[key]=x;calibrations[key]=cal
            strata[key]={str(t):summarize([r for r in records if r['prompt_tercile']==t]) for t in range(3)}
            a=defaultdict(lambda:dict(eligible=0,kept=0,calls=0))
            for r in records:
                for label,v in r['allocation'].items():
                    for field,count in v.items():a[label][field]+=count
            for v in a.values():v['sparsity']=1-v['kept']/v['eligible'] if v['eligible'] else None
            allocations[key]=dict(a)
            print(json.dumps(dict(panel=key,correct=x['full_credit'],sparsity=x['consumer_sparsity'],score_discrepancies=len(score_discrepancies))),flush=True)
    c.write(out/'scorer_replay.json',dict(status='pass' if not score_discrepancies else 'fail',discrepancies=score_discrepancies,requests=len(scored)))
    assert not score_discrepancies, 'official score repeat differs; investigate before publication'
    paired={}
    for suite,methods in arms.items():
        for arm in methods:
            for baseline in methods:
                if arm==baseline:continue
                a,b=byarm[suite+'/'+arm],byarm[suite+'/'+baseline];pair=contrasts(a,b);assert pair is not None
                ref={(r['id'],r['seed']):r for r in b}
                pair['gains']=sum(r['quality']>ref[r['id'],r['seed']]['quality'] for r in a)
                pair['losses']=sum(r['quality']<ref[r['id'],r['seed']]['quality'] for r in a)
                paired[suite+'/'+arm+'/'+baseline]=pair
    for path,digest in protected.items():assert c.sha(ROOT/path)==digest
    for name,obj in [('summary',summary),('paired',paired),('allocation',allocations),('prompt_terciles',strata),('calibration',calibrations)]:c.write(out/(name+'.json'),obj)
    for r in scored:c.append(out/'scored_records.jsonl',r)
    cols=['benchmark','arm','accuracy','full_credit','requests','calibration_sparsity','consumer_sparsity','target_met','parameter',
        'N','C','T','N_per_request','C_per_request','N_per_C','mean_output_tokens','eligible_tiles','kept_tiles','skipped_tiles',
        'finished','caps','eos_rate','output_cap_rate','native_safety_cap_canvases','total_discovery_qk_pairs','projected_value_tokens','instrumented_gpu_seconds','worker_seconds']
    with (out/'results.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,lineterminator='\n');w.writeheader()
        for key,x in summary.items():
            suite,arm=key.split('/');w.writerow(dict(benchmark=suite,arm=arm,**{k:x[k] for k in cols[2:]}))
    health=c.rows(root.parent/'reservation/attempt001/private/health.jsonl')
    stamps=[datetime.datetime.fromisoformat(r['utc']) for r in health]
    health_info=dict(checks=len(health),first=health[0]['utc'],last=health[-1]['utc'],
        max_gap_seconds=max((b-a).total_seconds() for a,b in zip(stamps,stamps[1:])),
        driver_failure_strings=sum('failed' in r['nvidia_smi'].lower() for r in health),
        multiple_compute_clients=sum(len([v for v in r['clients'].split() if v.isdigit()])>2 for r in health),
        worker_interactive_check_seconds=handoff['health']['monitor_interval_seconds'],
        actual_automatic_health_policy_seconds=900)
    c.write(out/'audit.json',dict(status='pass',panels=len(summary),requests=len(scored),shards=shards,
        source_protocol_sha256=c.sha(root/'protocol.json'),source_files_checked=len(p['sources']),model_file_stats_checked=len(model_stats),
        qualification=c.read(root/'qualification/attempt001/final_complete.json'),CPU=c.read(root/'cpu_test_receipt.json')['passed'],
        full_official_rescore_identical=True,numeric_scorer=numeric_identity,calibration_count_selection_reconstructed=True,
        private_hash_joins=True,exact_seed_prompt_cap_joins=True,allocation_denominators_verified=True,
        corrected_hybrid_second_QK_count=True,historical_files_unchanged=len(protected),
        scope_change=scope,health=health_info,privacy='Only sanitized output records and hashes in public artifacts; private text remains ignored',
        timing_limit='Instrumented generation wall time includes no GPU-busy isolation; not clean latency. Worker time includes qualification/calibration/loading.',
        diagnostic_limit='Six all-kept-path questions, early canvases only; corrected analysis/attempt003; no benchmark accuracy inference'))
    c.write(out/'review_complete.json',dict(status='complete',requests=len(scored),panels=len(summary),
        source_sha256=c.sha(Path(__file__)),artifacts_sha256={f.name:c.sha(f) for f in out.iterdir() if f.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);x=p.parse_args();run(x.root.resolve(),x.out.resolve())
