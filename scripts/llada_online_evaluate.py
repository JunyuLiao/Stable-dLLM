"""Count-calibrated focused/full panels for a separately frozen candidate."""
import argparse,json,math,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import llada_online_study as c


def prepare(base,root,arm,decision):
    p=c.verify(base);assert c.read(decision)['status']=='frozen_before_native_accuracy'
    assert arm in c.read(decision)['arms']
    root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir()
    for n in ('models','source','compat','data'):(root/'private'/n).symlink_to((base/'private'/n).resolve(),target_is_directory=True)
    # Numerical dependencies are exactly the qualified source family. Candidate
    # decision/runner/calibration receive distinct immutable bindings.
    (root/'protocol.json').write_bytes((base/'protocol.json').read_bytes())
    write=c.write
    write(root/'candidate_protocol.json',dict(status='frozen',arm=arm,base_root=str(base.relative_to(ROOT)),
       source_sha256=c.sha(Path(__file__)),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
       root_protocol_sha256=c.sha(root/'protocol.json'),decision_sha256=c.sha(decision),decision=str(decision.relative_to(ROOT)),
       candidate_value_dimension=128 if 'full128' in arm else 32,focus_ids=c.IDS,
       focused_requests={'aime26':33,'humaneval':6},full_requests={'aime26':90,'humaneval':164},
       count_calibration_ids=p['selection'],thresholds_not_transferred=True,calibration_max=8,
       consumer='original FA4',native_sampler_unchanged=True,reuse=4,targets=[.48,.52],full_retries=0))


def verify(root):
    p=c.verify(root);candidate=c.read(root/'candidate_protocol.json')
    assert candidate['source_sha256']==c.sha(Path(__file__))
    assert candidate['root_protocol_sha256']==c.sha(root/'protocol.json')
    assert candidate['decision_sha256']==c.sha(ROOT/candidate['decision'])
    return p,candidate


def panel(root,suite,phase):
    import torch
    p,candidate=verify(root);arm=candidate['arm'];leaf=root/'panels'/suite/phase/'attempt001';leaf.mkdir(parents=True,exist_ok=False)
    c.write(leaf/'protocol.json',dict(candidate_protocol_sha256=c.sha(root/'candidate_protocol.json'),suite=suite,phase=phase,
        arm=arm,input_sha256=p['inputs'][suite],cap=c.CAPS[suite]))
    start=time.time();h,worker,a,obs,receipt,_=c.harness(root,arm,False)
    data=c.read(root/'private/data/llada22'/f'{suite}.json');byid={r['id']:r for r in data}
    # No-op qualified control under the same observer/consumer, before candidate.
    saved_arm=a.arm;saved_method=a.method_name;saved_rt=a.rt.arm
    a.arm='allkept_fa4';a.method_name='allkept_fa4';a.rt.arm='allkept_fa4'
    control,_=c.generate(h,worker,a,obs,data[0],suite,42)
    old=next(r for r in c.rows(c.REVIEW/'scored_records.jsonl') if (r['suite'],r['arm'],r['id'],r['seed'])==(suite,'allkept_fa4',data[0]['id'],42))
    for f in ('output_sha256','output_tokens','finished'):assert control[f]==old[f]
    for f in ('denoising_forwards','canvases','eligible_tiles','kept_tiles'):assert control['counts'][f]==old['counts'][f]
    c.write(leaf/'control_receipt.json',dict(status='pass',historical_allkept_output_counts_exact=True))
    a.arm=saved_arm;a.method_name=saved_method;a.rt.arm=saved_rt
    if phase=='focused':
        theta=.5 if 'cumulative' in arm else p['thresholds'][suite+'/cgate_v2_cti'] if 'cgate' in arm else p['thresholds'][suite+'/v2_cti_length'] if 'length' in arm else p['thresholds'][suite+'/v2_cti']
        lo,hi=math.log(1e-8),math.log(64.);x=math.log(theta);trials=[]
        for index in range(1,9):
            a.parameter=math.exp(x);rs=[]
            for id_ in p['selection'][suite]['calibration']:
                sample={k:v for k,v in byid[id_].items() if k not in ('gold','answer','tests')}
                pub,_=c.generate(h,worker,a,obs,sample,suite,42);pub.update(candidate=index)
                c.append(leaf/'calibration/records.jsonl',pub);rs.append(pub)
                c.state(root/'private/progress.json',dict(phase='calibration',suite=suite,arm=arm,candidate=index,id=id_,time=time.time()))
            e=sum(r['counts']['eligible_tiles'] for r in rs);k=sum(r['counts']['kept_tiles'] for r in rs);sp=1-k/e
            trial=dict(candidate=index,parameter=a.parameter,log_parameter=x,eligible_tiles=e,kept_tiles=k,sparsity=sp)
            trials.append(trial);print(json.dumps({'calibration':suite,'arm':arm,**trial}),flush=True)
            if .48<=sp<=.52:break
            if sp<.5:lo=x
            else:hi=x
            pairs=[(b,d) for b in trials for d in trials if b['sparsity']<.5<=d['sparsity'] and b['log_parameter']<d['log_parameter']]
            if pairs:
                b,d=min(pairs,key=lambda v:v[1]['log_parameter']-v[0]['log_parameter']);f=min(.8,max(.2,(.5-b['sparsity'])/(d['sparsity']-b['sparsity'])))
                x=b['log_parameter']+f*(d['log_parameter']-b['log_parameter'])
            else:x=(lo+hi)/2
        chosen=min(trials,key=lambda r:abs(r['sparsity']-.5));a.parameter=chosen['parameter']
        c.write(leaf/'calibration.json',dict(status='frozen',chosen=chosen,trials=trials,accuracy_used=False,full_retry=False,
            ids=p['selection'][suite]['calibration'],seed=42,cap=c.CAPS[suite]))
        cells=[(byid[id_],s) for id_ in c.IDS[suite] for s in ([42,43,44] if suite=='aime26' else [42])]
    else:
        approval=c.read(root/'full_panel_decision.json');assert approval['status']=='frozen_before_full_accuracy'
        assert approval['candidate_protocol_sha256']==c.sha(root/'candidate_protocol.json')
        cal=root/'panels'/suite/'focused/attempt001/calibration.json';a.parameter=c.read(cal)['chosen']['parameter']
        c.write(leaf/'calibration.json',dict(status='frozen_reuse_focused_count_only',source_sha256=c.sha(cal),parameter=a.parameter,full_retry=False))
        cells=[(r,s) for r in data for s in r['seeds']]
    rs=[]
    for shard in range(1,9):
        dest=leaf/'runs'/f'shard{shard:03}'/'attempt001';part=[v for i,v in enumerate(cells) if i%8==shard-1]
        cfg=dict(arm=arm,suite=suite,phase=phase,shard=shard,parameter=a.parameter,requests=len(part),
            candidate_protocol_sha256=c.sha(root/'candidate_protocol.json'),panel_protocol_sha256=c.sha(leaf/'protocol.json'),
            model_revision=p['model_revision'],input_sha256=p['inputs'][suite],value_dimension=candidate['candidate_value_dimension'])
        c.write(dest/'config.json',cfg)
        for row,seed in part:
            pub,priv=c.generate(h,worker,a,obs,row,suite,seed)
            pub.update(candidate_protocol_sha256=cfg['candidate_protocol_sha256'],panel_protocol_sha256=cfg['panel_protocol_sha256'],
                value_dimension=candidate['candidate_value_dimension'],phase=phase,model_revision=p['model_revision'])
            priv.update(pub);c.append(dest/'records.jsonl',pub);c.append(dest/'private/generation.private.jsonl',priv);rs.append(pub)
            c.state(root/'private/progress.json',dict(phase=phase,suite=suite,arm=arm,completed=len(rs),requests=len(cells),id=row['id'],seed=seed,time=time.time()))
            print(json.dumps({'completed':len(rs),'suite':suite,'phase':phase,'arm':arm,'N':pub['counts']['denoising_forwards'],'T':pub['output_tokens']}),flush=True)
        if not part:
            (dest/'records.jsonl').touch();(dest/'private').mkdir(exist_ok=True);(dest/'private/generation.private.jsonl').touch()
        c.write(dest/'receipt.json',dict(status='complete',requests=len(part),records_sha256=c.sha(dest/'records.jsonl'),config_sha256=c.sha(dest/'config.json')))
        c.write(dest/'final_complete.json',dict(status='complete',receipt_sha256=c.sha(dest/'receipt.json')))
    c.write(leaf/'final_complete.json',dict(status='complete',requests=len(rs),worker_seconds=time.time()-start,
        panel_protocol_sha256=c.sha(leaf/'protocol.json'),candidate_protocol_sha256=c.sha(root/'candidate_protocol.json')))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','panel']);a.add_argument('root',type=Path)
    a.add_argument('--base',type=Path);a.add_argument('--arm');a.add_argument('--decision',type=Path);a.add_argument('--suite',choices=c.CAPS);a.add_argument('--phase',choices=['focused','full']);x=a.parse_args()
    if x.mode=='prepare':prepare(x.base.resolve(),x.root.resolve(),x.arm,x.decision.resolve())
    else:panel(x.root.resolve(),x.suite,x.phase)
