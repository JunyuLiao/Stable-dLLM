"""Official scoring and integrity checks for completed refinement panels."""
import csv,hashlib,json,statistics
from collections import defaultdict
from scripts import llada_refinement_campaign as c


def run(root):
    from scripts import v27_humaneval as he,v31_official as official
    from scripts.multi_model_score import final_text
    from scripts.multimodel_followups_report import code_diagnostics,summarize
    from scripts.current_tile_campaign_report import contrasts
    p=c.verify(root);out=root/'analysis/attempt001';out.mkdir(parents=True,exist_ok=False)
    he.sandbox_preflight();numeric,scorer=official.aime_numeric_score()
    summaries={};scored={};calibrations={};allrows=[];shards=[];allocation={};slice_summary={}
    for suite in c.CAPS:
        data={r['id']:r for r in c.read(root/'private/data/llada22'/f'{suite}.json')}
        expected={(r['id'],s) for r in data.values() for s in r['seeds']}
        for arm in c.ARMS:
            key=suite+'/'+arm;leaf=root/'panels'/suite/arm/'attempt001'
            complete=c.read(leaf/'final_complete.json');protocol=c.read(leaf/'protocol.json');cal=c.read(leaf/'calibration.json')
            assert complete['status']=='complete' and complete['protocol_sha256']==c.sha(leaf/'protocol.json')
            assert protocol['root_protocol_sha256']==c.sha(root/'protocol.json')
            assert c.read(leaf/'control_receipt.json')['status']=='pass'
            assert not cal['accuracy_used'] and not cal['full_retry']
            if cal['trials']:
                cr=c.rows(leaf/'calibration/records.jsonl')
                for trial in cal['trials']:
                    rs=[r for r in cr if r['candidate']==trial['candidate']]
                    assert {r['id'] for r in rs}==set(cal['calibration_ids']) and len(rs)==6
                    for k,v in c.pool(rs).items():assert v==trial[k]
                assert cal['chosen']==min(cal['trials'],key=lambda t:abs(t['sparsity']-.5))
            records=[]
            for shard in range(1,9):
                d=leaf/'runs'/f'shard{shard:03}'/'attempt001';config=c.read(d/'config.json');receipt=c.read(d/'receipt.json')
                assert c.read(d/'final_complete.json')['receipt_sha256']==c.sha(d/'receipt.json')
                assert receipt['records_sha256']==c.sha(d/'records.jsonl') and receipt['config_sha256']==c.sha(d/'config.json')
                assert config['parameter']==cal['chosen']['parameter'] and config['model_revision']==p['model_revision']
                public=c.rows(d/'records.jsonl');private=c.rows(d/'private/generation.private.jsonl')
                assert len(public)==len(private)==receipt['requests']==config['requests']
                for r,raw in zip(public,private):
                    for field in ('id','seed','counts','output_sha256','output_tokens','finished','generation_cap','prompt_sha256','prompt_tokens'):
                        assert r[field]==raw[field]
                    assert hashlib.sha256(json.dumps(raw['tokens']).encode()).hexdigest()==r['output_sha256']
                    row=data[r['id']]
                    assert hashlib.sha256(row['prompt'].encode()).hexdigest()==r['prompt_sha256']
                    assert r['generation_cap']==c.CAPS[suite] and r['parameter']==cal['chosen']['parameter']
                    assert r['counts']['eligible_tiles']>=r['counts']['kept_tiles']>0
                    assert sum(int(k)*v for k,v in r['canvas_call_histogram'].items())==r['counts']['denoising_forwards']
                    assert sum(r['canvas_call_histogram'].values())==r['counts']['canvases']
                    for prefix in ('phase/','layer/','head/','length/','position/'):
                        parts=[v for k,v in r['allocation'].items() if k.startswith(prefix)]
                        if parts:
                            assert sum(x['kept'] for x in parts)==r['counts']['kept_tiles']
                            assert sum(x['eligible'] for x in parts)==r['counts']['eligible_tiles']
                    if suite=='humaneval':
                        code,detail=he.extract_code('<channel|>'+final_text(raw['text']),row['gold']['entry_point'])
                        quality=float(he.run_test(he.program_for(row['gold'],code))[0]) if code else 0.
                        extra={'code_diagnostics':code_diagnostics(code,detail,row['gold']['entry_point'])}
                    else:
                        quality=float(numeric(final_text(raw['text']),row['gold'])['correct']);extra={};detail='official_aime_exact'
                    result=dict(r,quality=quality,score_detail=detail,**extra);records.append(result);allrows.append(result)
                shards.append(dict(suite=suite,arm=arm,shard=shard,receipt_sha256=c.sha(d/'receipt.json')))
            assert len(records)==len(expected) and {(r['id'],r['seed']) for r in records}==expected
            for name,value in c.pool(records).items():assert complete[name]==value
            scored[key]=records;summaries[key]=summarize(records);calibrations[key]=cal
            slice_summary[key]={str(t):summarize([r for r in records if r['prompt_tercile']==t]) for t in range(3)}
            a=defaultdict(lambda:dict(eligible=0,kept=0,calls=0))
            for r in records:
                for label,values in r['allocation'].items():
                    for n,v in values.items():a[label][n]+=v
            allocation[key]=dict(a)
            for val in allocation[key].values():val['sparsity']=1-val['kept']/val['eligible'] if val['eligible'] else None
            print(json.dumps({'scored':key,'accuracy':summaries[key]['accuracy'],'N':summaries[key]['N']}),flush=True)
    paired={}
    for suite in c.CAPS:
        for arm in c.ARMS:
            if arm in ('dense_flash','allkept_fa4'):continue
            for baseline in ('allkept_fa4','v2_cti','blasst_cti','cgate_v2_cti'):
                if arm==baseline:continue
                a,b=scored[suite+'/'+arm],scored[suite+'/'+baseline]
                result=contrasts(a,b);assert result is not None
                by={(r['id'],r['seed']):r for r in b}
                result.update(gains=sum(r['quality']>by[r['id'],r['seed']]['quality'] for r in a),
                              losses=sum(r['quality']<by[r['id'],r['seed']]['quality'] for r in a))
                paired[suite+'/'+arm+'/'+baseline]=result
    for path,digest in c.read(root/'historical_inventory.json').items():assert c.sha(c.ROOT/path)==digest,('historical changed',path)
    c.write(out/'summary.json',summaries);c.write(out/'paired.json',paired);c.write(out/'allocation.json',allocation)
    c.write(out/'prompt_terciles.json',slice_summary);c.write(out/'calibration.json',calibrations)
    for r in allrows:c.append(out/'scored_records.jsonl',r)
    columns=['suite','arm','accuracy','full_credit','requests','N','C','T','N_per_request','C_per_request','N_per_C',
             'mean_output_tokens','eligible_tiles','kept_tiles','skipped_tiles','consumer_sparsity','finished','caps',
             'instrumented_gpu_seconds','discovery_qk_pairs','projected_value_tokens','native_safety_cap_canvases']
    with (out/'accuracy.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,lineterminator='\n');w.writeheader()
        for key,x in summaries.items():
            suite,arm=key.split('/');w.writerow(dict(suite=suite,arm=arm,**{k:x[k] for k in columns[2:]}))
    lines=['# LLaDA2.2-mini refinement: complete native evaluation','',
        'Previously examined exploratory cohorts. All methods use one reserved MPS runtime and the unchanged pinned FA4 consumer. Same-state diagnostic output error is not benchmark accuracy.','',
        '| Benchmark | Method | Correct | Accuracy | Sparsity | N/request | C/request | N/C | Tokens/request | EOS / cap |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,x in summaries.items():
        suite,arm=key.split('/');lines.append(f'| {suite} | {arm} | {x["full_credit"]}/{x["requests"]} | {100*x["accuracy"]:.2f}% | {100*x["consumer_sparsity"]:.2f}% | {x["N_per_request"]:.2f} | {x["C_per_request"]:.2f} | {x["N_per_C"]:.3f} | {x["mean_output_tokens"]:.1f} | {x["finished"]}/{x["caps"]} |')
    lines+=['','HumanEval164seed42cap1024;AIME30×42/43/44cap32768. Native block32,steps32,M2T.5,T2T0,max_post16,temperature0,EOS/edits/loop escape unchanged. All20layers,Q128/KV64,dense prefill/commit,reuse4,no cross-canvas carry. Early2 C-gate adds a history-bearing selection without adding a model forward.','',
        'Each sparse cell calibrated from six prompt-length-stratified count-only requests, max8candidates; target48–52%. Retain final sparsity misses. Full calibration details in calibration.json; allocation by layer/head/phase/context/position in allocation.json; fixed prompt strata in prompt_terciles.json. Paired intervals cluster AIME seeds by problem. Instrumented GPU seconds do not establish clean latency or speedup. Nonsignificance is not noninferiority.','',
        'Historical panels and stopped scopes remain unchanged. Fresh dense pins Flash SDPA; all-kept exposes the consumer difference. Private generations remain excluded from Git.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    c.write(out/'audit.json',dict(status='pass',requests=len(allrows),shards=shards,source_protocol_sha256=c.sha(root/'protocol.json'),
        scorer= scorer,calibration_reconstructed=True,private_hash_joins=True,allocation_denominators=True,
        native_counts=True,historical_files_unchanged=len(c.read(root/'historical_inventory.json')),
        no_accuracy_directed_retuning=True,privacy='sanitized records only in public artifacts'))
    c.write(out/'final_complete.json',dict(status='complete',requests=len(allrows),summary_sha256=c.sha(out/'summary.json'),
        scored_records_sha256=c.sha(out/'scored_records.jsonl'),audit_sha256=c.sha(out/'audit.json')))
