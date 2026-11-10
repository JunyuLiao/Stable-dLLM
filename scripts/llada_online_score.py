"""Independent score/count/privacy joins for new focused/full candidate panels."""
import argparse,json,hashlib,statistics
from collections import Counter,defaultdict
from pathlib import Path
from scripts import llada_online_study as c


def run(root,out):
    from scripts import v31_official as op,v27_humaneval as he
    from scripts.multi_model_score import final_text
    from scripts.multimodel_followups_report import code_diagnostics
    from scripts.current_tile_campaign_report import contrasts
    p=c.verify(root);candidate=c.read(root/'candidate_protocol.json');out.mkdir(parents=True,exist_ok=False)
    numeric,ns=op.aime_numeric_score();he.sandbox_preflight();old=c.rows(c.REVIEW/'scored_records.jsonl')
    summaries={};paired={};allrs=[];inputs=[]
    for suite in c.CAPS:
        data={r['id']:r for r in c.read(root/'private/data/llada22'/f'{suite}.json')}
        for phase in ('focused','full'):
            leaf=root/'panels'/suite/phase/'attempt001'
            if not (leaf/'final_complete.json').exists():continue
            marker=c.read(leaf/'final_complete.json');assert marker['status']=='complete'
            assert marker['panel_protocol_sha256']==c.sha(leaf/'protocol.json')
            assert marker['candidate_protocol_sha256']==c.sha(root/'candidate_protocol.json')
            assert c.read(leaf/'control_receipt.json')['status']=='pass'
            cal=c.read(leaf/'calibration.json');assert cal['full_retry'] is False
            if phase=='focused':
                assert cal['accuracy_used'] is False
                cr=c.rows(leaf/'calibration/records.jsonl')
                for t in cal['trials']:
                    rr=[r for r in cr if r['candidate']==t['candidate']]
                    assert len(rr)==6 and {r['id'] for r in rr}==set(cal['ids'])
                    e=sum(r['counts']['eligible_tiles'] for r in rr);k=sum(r['counts']['kept_tiles'] for r in rr)
                    assert t['eligible_tiles']==e and t['kept_tiles']==k and t['sparsity']==1-k/e
                assert cal['chosen']==min(cal['trials'],key=lambda t:abs(t['sparsity']-.5))
            rs=[]
            for shard in range(1,9):
                d=leaf/'runs'/f'shard{shard:03}'/'attempt001';cfg=c.read(d/'config.json');receipt=c.read(d/'receipt.json')
                assert c.read(d/'final_complete.json')['receipt_sha256']==c.sha(d/'receipt.json')
                assert receipt['records_sha256']==c.sha(d/'records.jsonl') and receipt['config_sha256']==c.sha(d/'config.json')
                assert cfg['candidate_protocol_sha256']==c.sha(root/'candidate_protocol.json')
                pub=c.rows(d/'records.jsonl');private=c.rows(d/'private/generation.private.jsonl');assert len(pub)==len(private)==cfg['requests']
                for r,pr in zip(pub,private):
                    for k in ('id','seed','output_tokens','output_sha256','prompt_sha256','counts','parameter'):assert r[k]==pr[k]
                    assert hashlib.sha256(json.dumps(pr['tokens']).encode()).hexdigest()==r['output_sha256']
                    row=data[r['id']];assert hashlib.sha256(row['prompt'].encode()).hexdigest()==r['prompt_sha256']
                    assert r['generation_cap']==c.CAPS[suite] and r['model_revision']==p['model_revision']
                    if suite=='aime26':quality=float(numeric(final_text(pr['text']),row['gold'])['correct']);extra={}
                    else:
                        code,detail=he.extract_code('<channel|>'+final_text(pr['text']),row['gold']['entry_point'])
                        quality=float(he.run_test(he.program_for(row['gold'],code))[0]) if code else 0.
                        extra={'code_diagnostics':code_diagnostics(code,detail,row['gold']['entry_point'])}
                    rr=dict(r,quality=quality,**extra);rs.append(rr);allrs.append(rr)
                inputs.append(dict(suite=suite,phase=phase,shard=shard,records_sha256=c.sha(d/'records.jsonl'),private_sha256=c.sha(d/'private/generation.private.jsonl')))
            ids=c.IDS[suite] if phase=='focused' else list(data)
            expected={(id_,s) for id_ in ids for s in ([42,43,44] if suite=='aime26' else [42])}
            assert len(rs)==len(expected)==marker['requests'] and {(r['id'],r['seed']) for r in rs}==expected
            N=sum(r['counts']['denoising_forwards'] for r in rs);C=sum(r['counts']['canvases'] for r in rs);T=sum(r['output_tokens'] for r in rs)
            e=sum(r['counts']['eligible_tiles'] for r in rs);k=sum(r['counts']['kept_tiles'] for r in rs);counts=Counter()
            for r in rs:counts.update(r['counts'])
            result=dict(requests=len(rs),correct=sum(r['quality'] for r in rs),accuracy=statistics.mean(r['quality'] for r in rs),
                N=N,C=C,T=T,N_per_request=N/len(rs),C_per_request=C/len(rs),N_per_C=N/C,T_per_request=T/len(rs),
                eligible_tiles=e,kept_tiles=k,skipped_tiles=e-k,sparsity=1-k/e,
                mean_request_sparsity=statistics.mean(1-r['counts']['kept_tiles']/r['counts']['eligible_tiles'] for r in rs),
                EOS=sum(r['finished'] for r in rs),caps=sum(not r['finished'] for r in rs),
                instrumented_seconds=sum(r['instrumented_seconds'] for r in rs),counts=dict(counts),calibration=cal,
                per_seed_correct={str(s):sum(r['quality'] for r in rs if r['seed']==s) for s in sorted({r['seed'] for r in rs})})
            if suite=='humaneval':result['code_diagnostics']={k:sum(r['code_diagnostics'][k] for r in rs) for k in rs[0]['code_diagnostics']}
            key=suite+'/'+phase;summaries[key]=result
            for baseline in c.CONTROLS:
                ref=[r for r in old if r['suite']==suite and r['arm']==baseline and (r['id'],r['seed']) in expected]
                value=contrasts(rs,ref);assert value is not None
                by={(r['id'],r['seed']):r for r in ref}
                value.update(gains=sum(r['quality']>by[r['id'],r['seed']]['quality'] for r in rs),losses=sum(r['quality']<by[r['id'],r['seed']]['quality'] for r in rs))
                paired[key+'/'+baseline]=value
    c.write(out/'summary.json',summaries);c.write(out/'paired.json',paired)
    for r in allrs:c.append(out/'scored_records.jsonl',r)
    c.write(out/'receipt.json',dict(status='pass',source_sha256=c.sha(Path(__file__)),candidate_protocol_sha256=c.sha(root/'candidate_protocol.json'),
        requests=len(allrs),input_shards=inputs,scorers={'aime':ns,'he':c.sha(Path(he.__file__))},
        no_raw_text_gold_or_tokens_in_public=True,previously_examined_exploratory_cohorts=True))
    c.write(out/'final_complete.json',dict(status='complete_scoring',requests=len(allrs),summary_sha256=c.sha(out/'summary.json'),records_sha256=c.sha(out/'scored_records.jsonl')))
    print(json.dumps({k:{'correct':v['correct'],'n':v['requests'],'sparsity':v['sparsity']} for k,v in summaries.items()}),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);x=a.parse_args();run(x.root.resolve(),x.out.resolve())
