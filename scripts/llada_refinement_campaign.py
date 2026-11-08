"""Immutable, serial LLaDA refinement study under a task-wide GPU reservation."""
import argparse,datetime,hashlib,importlib.util,json,math,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.longbench_multimodel import BASE,PINS,modules,read,rows,write,append,sha,state
from scripts.gpu_reservation import environment,control,apps
ARMS=('dense_flash','allkept_fa4','v2_cti','blasst_cti','cgate_v2_cti',
      'v2_cti_length','v2_cti_retained','blasst_cti_value','cgate_v2_cti_early2')
CAPS={'humaneval':1024,'aime26':32768}
PREVIOUS=ROOT/'results/current_tile_multimodel_20261103/attempt001'
FOLLOW=ROOT/'results/multimodel_followups_20261105/final_20261107/attempt001'
STARTS={'humaneval':{'v2_cti':.21327096650454075,'cgate_v2_cti':.8732765268338718,
                    'blasst_cti':5.3448736100263865,'v2_cti_length':.3,'v2_cti_retained':.3,
                    'blasst_cti_value':5.6,'cgate_v2_cti_early2':.8732765268338718},
        'aime26':{'v2_cti':.0030248896724032,'cgate_v2_cti':.009062954369008145,
                  'blasst_cti':3.868974948849504,'v2_cti_length':.07,'v2_cti_retained':.006,
                  'blasst_cti_value':4.1,'cgate_v2_cti_early2':.009062954369008145}}


def local(name):
    p=ROOT/'experiments/numerical_qk_reuse'/f'{name}.py'
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m


def sources():
    result={name:ROOT/path for name,path in {
      'campaign':'scripts/llada_refinement_campaign.py','qualification':'scripts/llada_refinement_qualify.py',
      'diagnostic':'scripts/llada_refinement_diagnostic.py','report':'scripts/llada_refinement_report.py',
      'spec':'docs/LLADA_VALUE_REFINEMENT_20261108.md','tests':'tests/test_llada_refinement.py',
      'loader':'scripts/longbench_multimodel.py','reservation':'scripts/gpu_reservation.py',
      'he_scorer':'scripts/v27_humaneval.py','aime_scorer':'scripts/v31_official.py',
      'extraction':'scripts/multi_model_score.py','aggregate':'scripts/current_tile_campaign_report.py',
      'diagnostics_scoring':'scripts/multimodel_followups_report.py'}.items()}
    for n in ('llada_refinement_selectors','llada_refinement_hybrid_kernel','llada_refinement_runtime',
              'v2_current_tile_init','multi_model_followup_selectors','multi_model_followup_runtime','multi_model_blasst'):
        result[n]=ROOT/'experiments/numerical_qk_reuse'/f'{n}.py'
    for n in ('multi_model_attention','multi_model_runtime','v31_value_kernels','v31_value_selectors','v31_value_summary','v27_fa4'):
        result['pinned_'+n]=BASE/'private/execution'/PINS['llada22']/'experiments/numerical_qk_reuse'/f'{n}.py'
    result['worker']=BASE/'private/execution'/PINS['llada22']/'scripts/multi_model_worker.py'
    result['native_sampler']=BASE/'private/models/llada22/modeling_llada2_moe.py'
    return result


def verify(root):
    p=read(root/'protocol.json')
    assert p['sources']=={k:sha(v) for k,v in sources().items()},'source drift'
    for suite,digest in p['inputs'].items():assert sha(root/'private/data/llada22'/f'{suite}.json')==digest
    for n,r in p['model_files'].items():
        st=(root/'private/models/llada22'/n).stat();assert [st.st_size,st.st_mtime_ns]==r['stat'],('model changed',n)
    lease=ROOT/p['reservation'];environment(lease)
    assert sha(lease/'enforcement_receipt.json')==p['reservation_enforcement_sha256']
    return p


def prepare(root,lease):
    root.mkdir(parents=True,exist_ok=False);(root/'private/data/llada22').mkdir(parents=True)
    for name in ('models','source','compat'):(root/'private'/name).symlink_to((BASE/'private'/name).resolve(),target_is_directory=True)
    for s in CAPS:(root/'private/data/llada22'/f'{s}.json').symlink_to((PREVIOUS/'private/data/llada22'/f'{s}.json').resolve())
    identity=read(BASE/'llada22_model_identity.json');files={}
    for name,old in identity['files'].items():
        path=root/'private/models/llada22'/name;st=path.stat();digest=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
        assert digest.hexdigest()==old['sha256'] and st.st_size==old['bytes']
        files[name]={'sha256':digest.hexdigest(),'stat':[st.st_size,st.st_mtime_ns]}
    manifest={};selection={}
    for suite in CAPS:
        data=read(root/'private/data/llada22'/f'{suite}.json')
        historical=rows(PREVIOUS/'analysis001/scored_records.jsonl')
        lengths={r['id']:r['prompt_tokens'] for r in historical if r['model']=='llada22' and r['suite']==suite}
        ordered=sorted(data,key=lambda r:(lengths[r['id']],r['id']))
        selection[suite]={'calibration':[ordered[(2*i+1)*len(ordered)//12]['id'] for i in range(6)],
            'diagnostic':[ordered[(2*i+1)*len(ordered)//6]['id'] for i in range(3)],
            'terciles':{r['id']:min(2,i*3//len(ordered)) for i,r in enumerate(ordered)}}
        manifest[suite]=[{'id':r['id'],'prompt_sha256':hashlib.sha256(r['prompt'].encode()).hexdigest(),
                          'prompt_tokens':lengths[r['id']],'seeds':r['seeds']} for r in data]
    write(root/'public_manifest.json',manifest)
    protected={}
    for filename in ('historical_readonly_inventory.json','completed_followup_inventory.json'):
        protected.update(read(FOLLOW/filename))
    for path in (PREVIOUS/'analysis001/scored_records.jsonl',FOLLOW/'analysis001/scored_records.jsonl',
                 PREVIOUS/'USER_SCOPE_CHANGE_20261104.json'):
        protected[str(path.relative_to(ROOT))]=sha(path)
    for path,digest in protected.items():assert sha(ROOT/path)==digest,('historical drift',path)
    write(root/'historical_inventory.json',protected)
    import importlib.metadata as md
    write(root/'protocol.json',{'status':'frozen','source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'sources':{k:sha(v) for k,v in sources().items()},'model_revision':identity['revision'],'model_files':files,
        'native_snapshot':PINS['llada22'],'inputs':{s:sha(root/'private/data/llada22'/f'{s}.json') for s in CAPS},
        'manifest_sha256':sha(root/'public_manifest.json'),'historical_inventory_sha256':sha(root/'historical_inventory.json'),
        'reservation':str(lease.relative_to(ROOT)),'reservation_enforcement_sha256':sha(lease/'enforcement_receipt.json'),
        'runtime':{n:md.version(n) for n in ('torch','triton','numpy')},'sdpa_backend':'FLASH_ATTENTION',
        'arms':ARMS,'caps':CAPS,'requests':2286,'selection':selection,'calibration_max':8,'target':[.48,.52],
        'starts':STARTS,'count_only':True,'full_panel_recalibrations':0,'monitor_seconds':900,
        'hybrid_beta':1.,'hybrid_cap':2.,'length_p':1.,'length_L0':256,'native_sampler_unchanged':True,
        'exploratory':True,'consumer':'unchanged pinned FA4','all_layers':20,'q_tile':128,'kv_tile':64})
    verify(root)
    print(json.dumps({'prepared':str(root),'protected_files':len(protected)}),flush=True)


def harness(root,arm):
    verify(root)
    os.environ.update(HF_MODULES_CACHE=str(root/'private/hf_modules'),TRITON_CACHE_DIR=str(root/'private/triton_cache'))
    attention,worker,cti=modules('llada22')
    import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    local('llada_refinement_hybrid_kernel')
    refine=local('llada_refinement_selectors');selectors=local('multi_model_followup_selectors')
    followup=local('multi_model_followup_runtime');blasst=local('multi_model_blasst');runtime=local('llada_refinement_runtime')
    h=worker.ModelHarness(root,'llada22').load(install=False)
    adapter=runtime.install(h,attention,cti,selectors,followup,blasst,refine,arm)
    return h,worker,adapter


def generate(h,worker,adapter,row,suite,seed):
    from torch.nn.attention import sdpa_kernel,SDPBackend
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        public,private=worker.run_cell(h,row,CAPS[suite],seed)
    audit=adapter.finish();public['counts']=dict(h.runtime.counts)
    public.update(audit,model='llada22',suite=suite,arm=adapter.arm,parameter=adapter.parameter)
    private.update(public)
    return public,private


def pool(rs):
    e=sum(r['counts']['eligible_tiles'] for r in rs);k=sum(r['counts']['kept_tiles'] for r in rs)
    return dict(requests=len(rs),eligible_tiles=e,kept_tiles=k,skipped_tiles=e-k,sparsity=1-k/e)


def control_gate(root,h,worker,adapter,suite,leaf):
    data=read(root/'private/data/llada22'/f'{suite}.json');row=data[0]
    arm,original_runtime=adapter.arm,h.runtime.arm
    adapter.arm='allkept_fa4';h.runtime.arm='allkept_fa4'
    pub,priv=generate(h,worker,adapter,row,suite,42)
    source=ROOT/'results/multi_model_value_report_20261102/attempt002/scored_records.jsonl'
    old=next(r for r in rows(source) if (r['model'],r['suite'],r['arm'],r['id'],r['seed'])==('llada22',suite,'allkept_fa4',row['id'],42))
    keys=('output_sha256','output_tokens','finished','prompt_sha256','prompt_tokens','generation_cap')
    matches={k:pub[k]==old[k] for k in keys}
    for k in ('denoising_forwards','canvases','eligible_tiles','kept_tiles'):matches[k]=pub['counts'][k]==old['counts'][k]
    write(leaf/'control_receipt.json',{'status':'pass' if all(matches.values()) else 'fail','matches':matches,
        'old_record_sha256':hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest(),
        'current_record':pub,'MPS_runtime':True})
    assert all(matches.values()),('historical all-kept replay',matches)
    adapter.arm=arm;h.runtime.arm=original_runtime
    return pub


def panel(root,arm,suite,attempt):
    p=verify(root);leaf=root/'panels'/suite/arm/f'attempt{attempt:03}';leaf.mkdir(parents=True,exist_ok=False)
    write(leaf/'protocol.json',dict(root_protocol_sha256=sha(root/'protocol.json'),suite=suite,arm=arm,attempt=attempt,
        source_sha256=p['sources'],input_sha256=p['inputs'][suite],cap=CAPS[suite]))
    start=time.time();h,worker,adapter=harness(root,arm);control_gate(root,h,worker,adapter,suite,leaf)
    data=read(root/'private/data/llada22'/f'{suite}.json');byid={r['id']:r for r in data}
    sparse=arm not in ('dense_flash','allkept_fa4');trials=[]
    if sparse:
        blasst=arm.startswith('blasst');lo,hi=(-20.,30.) if blasst else (math.log(1e-8),math.log(64.))
        value=p['starts'][suite][arm];theta=value if blasst else math.log(value)
        for candidate in range(1,p['calibration_max']+1):
            adapter.parameter=theta if blasst else math.exp(theta);records=[]
            for id_ in p['selection'][suite]['calibration']:
                row=byid[id_];sample={k:v for k,v in row.items() if k not in ('gold','answer','tests')}
                pub,_=generate(h,worker,adapter,sample,suite,42)
                pub.update(candidate=candidate)
                append(leaf/'calibration/records.jsonl',pub);records.append(pub)
                state(root/'private/progress.json',{'phase':'calibration','suite':suite,'arm':arm,'candidate':candidate,'id':id_,'time':time.time()})
            point=dict(candidate=candidate,parameter=adapter.parameter,log_parameter=theta,**pool(records))
            trials.append(point);print(json.dumps({'calibration':suite,'arm':arm,**point}),flush=True)
            if .48<=point['sparsity']<=.52:break
            if point['sparsity']<.5:lo=theta
            else:hi=theta
            below=[x for x in trials if x['sparsity']<.5];above=[x for x in trials if x['sparsity']>=.5]
            pairs=[(a,b) for a in below for b in above if a['log_parameter']<b['log_parameter']]
            if pairs:
                a,b=min(pairs,key=lambda x:x[1]['log_parameter']-x[0]['log_parameter'])
                fraction=min(.8,max(.2,(.5-a['sparsity'])/(b['sparsity']-a['sparsity'])))
                theta=a['log_parameter']+fraction*(b['log_parameter']-a['log_parameter'])
            else:theta=(lo+hi)/2
        chosen=min(trials,key=lambda x:abs(x['sparsity']-.5));adapter.parameter=chosen['parameter']
    else:chosen={'parameter':0.,'sparsity':0.}
    write(leaf/'calibration.json',dict(status='frozen',trials=trials,chosen=chosen,accuracy_used=False,
        target=p['target'],calibration_ids=p['selection'][suite]['calibration'] if sparse else [],full_retry=False))
    full=[];cells=[(r,s) for r in data for s in r['seeds']]
    for shard in range(1,9):
        dest=leaf/'runs'/f'shard{shard:03}'/'attempt001';part=[x for i,x in enumerate(cells) if i%8==shard-1]
        config=dict(root_protocol_sha256=sha(root/'protocol.json'),panel_protocol_sha256=sha(leaf/'protocol.json'),
            suite=suite,arm=arm,parameter=adapter.parameter,requests=len(part),shard=shard,seed_policy='frozen manifest',
            input_sha256=p['inputs'][suite],model_revision=p['model_revision'],gpu_uuid=read(ROOT/p['reservation']/'lease.json')['gpu_uuid'])
        write(dest/'config.json',config)
        for row,seed in part:
            pub,priv=generate(h,worker,adapter,row,suite,seed)
            pub.update(root_protocol_sha256=config['root_protocol_sha256'],panel_protocol_sha256=config['panel_protocol_sha256'],
                       model_revision=p['model_revision'],prompt_tercile=p['selection'][suite]['terciles'][row['id']])
            priv.update(pub);append(dest/'private/generation.private.jsonl',priv);append(dest/'records.jsonl',pub);full.append(pub)
            state(root/'private/progress.json',dict(phase='benchmark',suite=suite,arm=arm,completed=len(full),total=len(cells),id=row['id'],seed=seed,time=time.time()))
            print(json.dumps({'suite':suite,'arm':arm,'completed':len(full),'N':pub['counts']['denoising_forwards'],'T':pub['output_tokens']}),flush=True)
        write(dest/'receipt.json',dict(status='complete',requests=len(part),config_sha256=sha(dest/'config.json'),records_sha256=sha(dest/'records.jsonl')))
        write(dest/'final_complete.json',dict(status='complete',requests=len(part),receipt_sha256=sha(dest/'receipt.json')))
    write(leaf/'final_complete.json',dict(status='complete',**pool(full),worker_seconds=time.time()-start,
        protocol_sha256=sha(leaf/'protocol.json'),calibration_sha256=sha(leaf/'calibration.json')))


def qualification(root):
    verify(root)
    from scripts import llada_refinement_qualify
    llada_refinement_qualify.run(root)


def capture(root):
    p=verify(root);leaf=root/'diagnostic/capture/attempt001';leaf.mkdir(parents=True,exist_ok=False)
    h,worker,adapter=harness(root,'cgate_v2_cti')
    adapter.arm='allkept_fa4';h.runtime.arm='allkept_fa4';active={};frames=[]
    def save(a,q,k,v,layer,scale,keep,refresh,out):
        r=a.rt
        if r.counts['canvases'] not in (1,4) or r.call_in_block not in (1,2,3,4) or layer not in (0,9,19):return
        import torch
        path=leaf/'private'/f'frame{len(frames)+1:04}.pt';path.parent.mkdir(exist_ok=True)
        torch.save(dict(q=q.detach().cpu(),k=k.detach().cpu(),v=v.detach().cpu(),weight=a.gate.weights.detach().cpu()),path)
        rec=dict(active,layer=layer,canvas=r.counts['canvases'],call=r.call_in_block,keys=k.shape[2],queries=q.shape[2],
                 frame=path.name,sha256=sha(path),scale=scale)
        append(leaf/'frames.jsonl',rec);frames.append(rec)
        assert len(frames)<=144 and sum(x.stat().st_size for x in (leaf/'private').glob('*.pt'))<6*1024**3
    adapter.snapshots=save
    for suite in CAPS:
        data={r['id']:r for r in read(root/'private/data/llada22'/f'{suite}.json')}
        for id_ in p['selection'][suite]['diagnostic']:
            active.update(suite=suite,id=id_,seed=42)
            pub,priv=generate(h,worker,adapter,data[id_],suite,42)
            append(leaf/'records.jsonl',pub);append(leaf/'private/generation.private.jsonl',priv)
            print(json.dumps({'captured':suite,'id':id_,'frames':len(frames)}),flush=True)
    write(leaf/'final_complete.json',dict(status='complete',requests=6,frames=len(frames),root_protocol_sha256=sha(root/'protocol.json')))


def queue(root):
    p=verify(root);lease=ROOT/p['reservation'];identity=read(lease/'lease.json')
    env=dict(os.environ,**environment(lease),PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1');env.pop('CUDA_VISIBLE_DEVICES',None)
    phases=[('qualification',None,None),('capture',None,None),('diagnostic',None,None)]+[
        ('panel',arm,suite) for suite in CAPS for arm in ARMS]+[('report',None,None)]
    for phase,arm,suite in phases:
        environment(lease)
        clients=[int(x) for x in control('get_client_list '+str(identity['mps_server_pid']),env).split() if x.isdigit()]
        assert not(set(clients)-{identity['keeper_pid']}),('concurrent MPS worker',clients)
        assert not(set(apps(identity['gpu_uuid']))-{identity['mps_server_pid'],identity['keeper_pid']})
        log=root/'private/logs'/f'{phase}_{suite or "none"}_{arm or "none"}.log';log.parent.mkdir(parents=True,exist_ok=True)
        args=[sys.executable,str(Path(__file__).resolve()),phase,str(root)]
        if arm:args+=['--arm',arm,'--suite',suite]
        with log.open('x') as f:
            start=time.time();child=subprocess.Popen(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            state(root/'private/active_worker.json',dict(phase=phase,arm=arm,suite=suite,pid=child.pid,started=start))
            while child.poll() is None:
                time.sleep(30)
            code=child.returncode
        append(root/'worker_receipts.jsonl',dict(phase=phase,arm=arm,suite=suite,exit_code=code,seconds=time.time()-start))
        if code:
            write(root/'failed.json',dict(phase=phase,arm=arm,suite=suite,exit_code=code));raise RuntimeError('worker failed; preserve attempt')
    write(root/'campaign_complete.json',dict(status='complete',requests=p['requests'],protocol_sha256=sha(root/'protocol.json')))
    # Reservation remains held until final independent audit/report review.


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','qualification','capture','diagnostic','panel','queue','report'])
    a.add_argument('root',type=Path);a.add_argument('--lease',type=Path);a.add_argument('--arm',choices=ARMS);a.add_argument('--suite',choices=CAPS);a.add_argument('--attempt',type=int,default=1)
    x=a.parse_args();root=x.root.resolve()
    if x.mode=='prepare':prepare(root,x.lease.resolve())
    elif x.mode=='panel':panel(root,x.arm,x.suite,x.attempt)
    elif x.mode=='diagnostic':
        from scripts.llada_refinement_diagnostic import run
        verify(root);run(root)
    elif x.mode=='report':
        from scripts.llada_refinement_report import run
        verify(root);run(root)
    else:globals()[x.mode](root)
