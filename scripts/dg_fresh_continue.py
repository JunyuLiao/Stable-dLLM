"""Immutable continuation and explicit record provenance for the paused study."""
import argparse,copy,datetime,hashlib,inspect,json,math,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.dg_fresh_count_search import next_log_parameter
from scripts.gpu_reservation import environment,control,apps,start_ticks


def records(path):return [json.loads(line) for line in path.read_text().splitlines()]
def find_records(leaf):return [r for path in sorted(leaf.glob('runs/shard*/attempt001/records.jsonl')) for r in records(path)]


def verify(root):
    p=c.verify(root)
    for relative,digest in p['continuation']['sources'].items():assert c.sha(ROOT/relative)==digest,relative
    old=ROOT/p['continuation']['old_root']
    assert c.sha(old/'protocol.json')==p['continuation']['old_protocol_sha256']
    for relative,digest in c.read(old/'pause/attempt001/public_evidence_inventory.json').items():assert c.sha(old/relative)==digest,relative
    for relative,digest in c.read(old/'pause/attempt001/private/private_generation_inventory.json').items():assert c.sha(old/relative)==digest,relative
    return p


def prepare(root,old,lease):
    assert not root.exists();p=copy.deepcopy(c.read(old/'protocol.json'));assert p['sources']==c.sources()
    environment(lease);root.mkdir(parents=True);(root/'private').mkdir()
    (root/'private/pools').symlink_to((old/'private/pools').resolve(),target_is_directory=True)
    p['reservation']=str(lease.relative_to(ROOT));p['source_commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    source=Path(__file__)
    p['continuation']=dict(old_root=str(old.relative_to(ROOT)),old_protocol_sha256=c.sha(old/'protocol.json'),
        pause_checkpoint_sha256=c.sha(old/'pause/attempt001/resume_checkpoint.json'),
        sources={str(source.relative_to(ROOT)):c.sha(source)},missing_cgate=30,unstarted_cumulative=90,
        new_reservation_identity=c.read(lease/'lease.json'),native_sampler_and_sparse_implementation_unchanged=True,
        replay_gate='fixed first request per task for FULL/PIECEWISE/all-kept/Cgate, output/allcounts exact',
        records_keep_original_protocol_hashes=True,accuracy_used=False)
    p['inherited_panels']=[]
    for cell in c.read(old/'pause/attempt001/panel_resume_manifest.json'):
        if cell['status']!='complete':continue
        leaf=old/'panels'/cell['suite']/cell['arm']/'attempt001'
        target=root/'panels'/cell['suite']/cell['arm']/'attempt001';target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(leaf.resolve(),target_is_directory=True)
        panel=c.read(leaf/'protocol.json')
        p['inherited_panels'].append(dict(suite=cell['suite'],arm=cell['arm'],source=str(leaf.relative_to(ROOT)),
            root_protocol_sha256=panel['root_protocol_sha256'],public_inventory={str(f.relative_to(leaf)):c.sha(f) for f in leaf.rglob('*') if f.is_file() and 'private' not in f.relative_to(leaf).parts}))
    c.write(root/'protocol.json',p)
    binding=copy.deepcopy(c.read(old/'prelaunch_input_binding.json'));binding['protocol_sha256']=c.sha(root/'protocol.json');binding['original_binding_sha256']=c.sha(old/'prelaunch_input_binding.json')
    c.write(root/'prelaunch_input_binding.json',binding);c.write(root/'scorer_preflight.json',c.read(old/'scorer_preflight.json'))
    c.write(root/'resume_scope.json',dict(status='frozen_before_generation',original_requests=2166,new_primary_requests=120,
        parent_pause_sha256=c.sha(old/'pause/attempt001/panel_resume_manifest.json'),calibration_cgate_transfer='exact frozen same cell; no recalibration',cumulative='independent count-only calibration'))


def panel(root,arm,suite,replay=False):
    p=verify(root);old=ROOT/p['continuation']['old_root'];source=inspect.getsource(c.panel);revised=source;edits=[]
    def edit(before,after):
        nonlocal revised
        assert revised.count(before)==1,(before,revised.count(before));revised=revised.replace(before,after);edits.append((before,after))
    mode='replay_panels' if replay else 'segments' if arm=='v2_cti_cgate_r4' else 'panels'
    edit("leaf=root/'panels'/suite/arm/'attempt001'",f"leaf=root/'{mode}'/suite/arm/'attempt001'")
    if replay or arm=='v2_cti_cgate_r4':
        begin=revised.index(" threshold_arm=arm in p['calibration']['initial'];trials=[]")
        end=revised.index(" cells=[(row,s)",begin)
        block=revised[begin:end]
        edit(block," calibration=read(old/'panels'/suite/arm/'attempt001/calibration.json');chosen=calibration['chosen']\n write(leaf/'calibration.json',calibration)\n")
    else:
        edit("initial=p['calibration']['initial'][arm];logparam=initial if arm=='blasst_cti_r4' else math.log(initial);low,high=logparam-12,logparam+12", "initial=p['calibration']['initial'][arm];initial_log=initial if arm=='blasst_cti_r4' else math.log(initial);logparam=initial_log")
        edit("if sp<.5:low=logparam\n   else:high=logparam\n   logparam=(low+high)/2", "if trial<9:logparam=next_log_parameter(initial_log,trials)")
    if replay:
        filter_source=" cells=[(row,s) for row,s in cells if row['id']==rows[0]['id'] and s==42]\n"
    elif arm=='v2_cti_cgate_r4':
        saved={(r['id'],r['seed']) for r in find_records(old/'panels'/suite/arm/'attempt001')};assert len(saved)==60
        filter_source=" cells=[(row,s) for row,s in cells if (row['id'],s) not in saved]\n"
    else:filter_source=''
    edit(' for shard in range(8):\n',filter_source+' for shard in range(8):\n  if not any(i%8==shard for i in range(len(cells))):continue\n')
    undone=revised
    for before,after in reversed(edits):assert undone.count(after)==1;undone=undone.replace(after,before)
    assert undone==source
    c.write(root/'execution_bindings'/f'{mode}_{suite}_{arm}.json',dict(source_sha256=c.sha(Path(__file__)),
        original_panel_source_sha256=hashlib.sha256(source.encode()).hexdigest(),revised_panel_source_sha256=hashlib.sha256(revised.encode()).hexdigest(),
        reversible_edits=[dict(before=a,after=b) for a,b in edits],native_generate_function_unchanged=True,accuracy_used=False))
    ns=dict(c.panel.__globals__,verify=verify,old=old,next_log_parameter=next_log_parameter)
    if arm=='v2_cti_cgate_r4' and not replay:ns['saved']=saved
    exec(compile(revised,'<immutable_fresh_gemma_continuation>','exec'),ns);ns['panel'](root,arm,suite)
    if replay:
        actual=find_records(root/'replay_panels'/suite/arm/'attempt001');reference={ (r['id'],r['seed']):r for r in find_records(old/'panels'/suite/arm/'attempt001')}
        assert len(actual)==1
        r=actual[0];previous=reference[r['id'],r['seed']]
        for key in ('output_sha256','T','counts','canvas_call_histogram','finish_reason','prompt_sha256','rng_seed'):assert r[key]==previous[key],('replay_mismatch',suite,arm,key)
        c.write(root/'replay_panels'/suite/arm/'attempt001/historical_replay_exact.json',dict(status='pass',requests=1,output_allcounts_exact=True,reference_protocol_sha256=previous['protocol_sha256'],new_reservation=p['reservation']))


def assemble(root):
    p=verify(root);old=ROOT/p['continuation']['old_root'];arm='v2_cti_cgate_r4';suite='aime26'
    original=old/'panels'/suite/arm/'attempt001';new=root/'segments'/suite/arm/'attempt001';assert c.read(new/'final_complete.json')['requests']==30
    leaf=root/'panels'/suite/arm/'attempt001';leaf.mkdir(parents=True,exist_ok=False)
    c.write(leaf/'protocol.json',dict(status='assembled_complete_from_immutable_segments',root_protocol_sha256=c.sha(root/'protocol.json'),suite=suite,arm=arm,cap=8192,seeds=[42,43,44],records_keep_original_hashes=True))
    for name in ('calibration.json','import_receipt.json','warmup_receipt.json'):
        (leaf/name).write_bytes((original/name).read_bytes())
    (leaf/'calibration').symlink_to((original/'calibration').resolve(),target_is_directory=True)
    by={};provenance=[]
    for segment in (original,new):
        for file in sorted(segment.glob('runs/shard*/attempt001/records.jsonl')):
            raw=file.parent/'private/generation.private.jsonl';a=file.read_text().splitlines(keepends=True);b=raw.read_text().splitlines(keepends=True);assert len(a)==len(b)
            for public,private in zip(a,b):
                r=json.loads(public);rr=json.loads(private);assert all(rr[k]==v for k,v in r.items());key=(r['id'],r['seed']);assert key not in by
                by[key]=(public,private,r);provenance.append(dict(id=r['id'],seed=r['seed'],source_public=str(file.relative_to(ROOT)),source_private=str(raw.relative_to(ROOT)),
                    source_records_sha256=c.sha(file),source_private_sha256=c.sha(raw),record_sha256=hashlib.sha256(public.encode()).hexdigest(),protocol_sha256=r['protocol_sha256'],panel_protocol_sha256=r['panel_protocol_sha256']))
    rows=c.read(root/'private/pools/aime26/aime26_generation_manifest.json');cells=[(r['id'],s) for r in rows for s in (42,43,44)];assert set(cells)==set(by) and len(by)==90
    for shard in range(8):
        d=leaf/'runs'/f'shard{shard:03}'/'attempt001';(d/'private').mkdir(parents=True,exist_ok=False);subset=[by[key] for i,key in enumerate(cells) if i%8==shard]
        (d/'records.jsonl').write_text(''.join(r[0] for r in subset));(d/'private/generation.private.jsonl').write_text(''.join(r[1] for r in subset))
        c.write(d/'config.json',dict(panel_protocol_sha256=c.sha(leaf/'protocol.json'),input_sha256=p['inputs'][suite],parameter=c.read(leaf/'calibration.json')['chosen']['parameter'],requests=len(subset),assembly_only=True))
        c.write(d/'receipt.json',dict(status='complete',records_sha256=c.sha(d/'records.jsonl'),private_sha256=c.sha(d/'private/generation.private.jsonl'),config_sha256=c.sha(d/'config.json'),immutable_segments=True))
        c.write(d/'final_complete.json',dict(status='complete',receipt_sha256=c.sha(d/'receipt.json')))
    # Recover the pre-pause native snapshots without inventing a new trajectory.
    import torch
    states=[];seen=set();private=leaf/'private/diagnostics';private.mkdir(parents=True)
    for file in sorted((original/'private/diagnostics').glob('state*.pt')):
        r=torch.load(file,weights_only=True);length=r['k'].shape[0];event='first_canvas_call'+str(r['call']) if r['canvas']==1 and r['call']<=5 else 'later_canvas' if r['canvas']==2 and r['call']==1 else None
        for edge in (1024,4096,8192):
            if length>=edge and 'cross'+str(edge) not in seen:event='cross'+str(edge);break
        assert event and event not in seen;seen.add(event);(private/file.name).symlink_to(file.resolve())
        states.append(dict(event=event,layer=5,length=length,call=r['call'],canvas=r['canvas'],file=file.name,source_sha256=c.sha(file)))
    c.write(leaf/'diagnostic_capture_manifest.json',dict(states=states,scope='Recovered immutable pre-pause GLOBAL5 snapshots in file order using frozen event law; no new model forwards'))
    c.write(leaf/'record_provenance.json',provenance)
    c.write(leaf/'final_complete.json',dict(status='complete',requests=90,panel_protocol_sha256=c.sha(leaf/'protocol.json'),calibration_sha256=c.sha(leaf/'calibration.json'),source_verified=True,assembled_only=True,inherited=60,continued=30))


def queue(root):
    p=verify(root);lease=ROOT/p['reservation'];ident=c.read(lease/'lease.json');env=dict(os.environ,**environment(lease),PYTHONPATH='src:.',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8');env.pop('CUDA_VISIBLE_DEVICES',None)
    jobs=[('replay_'+suite+'_'+arm,['replay',str(root),'--arm',arm,'--suite',suite]) for suite in ('humaneval','aime26') for arm in c.ARMS[:3]+('v2_cti_cgate_r4',)]
    jobs += [('cgate_missing30',['panel',str(root),'--arm','v2_cti_cgate_r4','--suite','aime26']),('cumulative_aime90',['panel',str(root),'--arm','cumulative_d512_r4','--suite','aime26'])]
    c.write(root/'queue_binding.json',dict(source_sha256=c.sha(Path(__file__)),jobs=jobs,health_seconds=900,one_computational_worker=True))
    for index,(stage,args) in enumerate(jobs):
        verify(root)
        if index==8:
            assert all(c.read(x)['status']=='pass' for x in (root/'replay_panels').glob('*/*/attempt001/historical_replay_exact.json'))
            assert len(list((root/'replay_panels').glob('*/*/attempt001/historical_replay_exact.json')))==8
            c.write(root/'replay_gate.json',dict(status='pass',requests=8,all_output_N_C_T_physical_counts_exact=True,new_reservation=p['reservation']))
        clients={int(x) for x in control('get_client_list '+str(ident['mps_server_pid']),env).split() if x.isdigit()};assert not clients-{ident['keeper_pid']}
        assert not set(apps(ident['gpu_uuid']))-{ident['keeper_pid'],ident['mps_server_pid']}
        log=root/'private/logs'/(stage+'.log');log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('x') as stream:
            start=time.time();worker=subprocess.Popen([sys.executable,str(Path(__file__)),*args],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            c.state(root/'private/active_worker.json',dict(stage=stage,pid=worker.pid,start_ticks=start_ticks(worker.pid),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()));last=0
            while worker.poll() is None:
                if time.time()-last>=900:
                    c.append(root/'private/health.jsonl',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage=stage,pid=worker.pid,nvidia_smi=subprocess.check_output(['nvidia-smi'],text=True)));last=time.time()
                time.sleep(10)
        c.append(root/'worker_receipts.jsonl',dict(stage=stage,exit_code=worker.returncode,worker_seconds=time.time()-start))
        if worker.returncode:
            c.write(root/'failed.json',dict(stage=stage,exit_code=worker.returncode,immutable_attempt=True,reservation_held=True));raise RuntimeError('preserve failed stage; no next launch')
    assemble(root)
    assert sum(len(find_records(root/'panels'/s/a/'attempt001')) for s in ('humaneval','aime26') for a in c.ARMS)==2286
    c.write(root/'generation_complete.json',dict(status='complete',requests=2286,panels=18,inherited=2166,new_primary_requests=120,new_replay_requests=8,records_not_rewritten=True,official_scoring_pending=True))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','replay','panel','queue','assemble']);a.add_argument('root',type=Path);a.add_argument('--old',type=Path);a.add_argument('--lease',type=Path);a.add_argument('--arm',choices=c.ARMS);a.add_argument('--suite',choices=['humaneval','aime26']);x=a.parse_args()
    root=x.root.resolve()
    if x.mode=='prepare':prepare(root,x.old.resolve(),x.lease.resolve())
    elif x.mode in ('replay','panel'):panel(root,x.arm,x.suite,x.mode=='replay')
    elif x.mode=='assemble':assemble(root)
    else:queue(root)
