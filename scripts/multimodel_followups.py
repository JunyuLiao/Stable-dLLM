"""Serial, immutable BLASST/CTI/native-C-gate follow-up campaign."""
from __future__ import annotations
import argparse
import datetime
import hashlib
import importlib.util
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.longbench_multimodel import BASE, PINS, OFFICIAL, LIMITS, read, rows, sha, write, append, state, modules

PREVIOUS = ROOT/'results/current_tile_multimodel_20261103/attempt001'
LONGBENCH = ROOT/'results/multimodel_longbench_v2_20261104/attempt002'
BLASST = ROOT/'results/multimodel_aggressive_blasst_20261105/attempt003'
ARMS = {'blasst': 'blasst_aggressive_inverse_length_reuse_r4',
        'blasst_cti': 'blasst_aggressive_current_tile_init_inverse_length_reuse_r4',
        'cgate_v2_cti': 'value_v2_current_tile_init_cgate_gaussian32_reuse_r4'}
ORDER = [('blasst', m, 'longbench_v2') for m in PINS] + [
    (v, m, s) for v in ('blasst_cti', 'cgate_v2_cti') for m in PINS
    for s in ('aime26', 'humaneval', 'ruler128k' if m == 'llada22' else 'ruler32k', 'longbench_v2')]
HISTORICAL = [ROOT/'results/multi_model_value_report_20261102/attempt002/scored_records.jsonl',
              PREVIOUS/'analysis001/scored_records.jsonl',
              ROOT/'results/trado_ruler32k_baselines_20261104/attempt002/analysis002/scored_records.jsonl',
              LONGBENCH/'analysis001/scored_records.jsonl', BLASST/'analysis001/scored_records.jsonl']


def load_local(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def sources():
    result = {name: ROOT/path for name, path in {
        'runner': 'scripts/multimodel_followups.py', 'reporter': 'scripts/multimodel_followups_report.py',
        'selectors': 'experiments/numerical_qk_reuse/multi_model_followup_selectors.py',
        'runtime': 'experiments/numerical_qk_reuse/multi_model_followup_runtime.py',
        'blasst': 'experiments/numerical_qk_reuse/multi_model_blasst.py',
        'cti': 'experiments/numerical_qk_reuse/v2_current_tile_init.py',
        'tests': 'tests/test_multi_model_followups.py',
        'spec': 'docs/MULTIMODEL_BLASST_CTI_CGATE_FOLLOWUP_20261105.md',
        'module_loader': 'scripts/longbench_multimodel.py',
        'aime_scorer': 'scripts/v31_official.py', 'he_scorer': 'scripts/v27_humaneval.py',
        'ruler_scorer': 'src/dllm/evaluation/ruler/official.py',
        'text_extraction': 'scripts/multi_model_score.py',
        'aggregate': 'scripts/current_tile_campaign_report.py',
        'lb_extract': 'scripts/longbench_multimodel_report.py'}.items()}
    for name in ('pred.py', 'result.py', 'prompts/0shot.txt'):
        result['official_lb_'+name.replace('/', '_')] = OFFICIAL/name
    result['native_trado_sampler'] = BASE/'private/source/SDAR_generate.py'
    result['native_llada_sampler'] = BASE/'private/models/llada22/modeling_llada2_moe.py'
    for m, pin in PINS.items():
        snapshot = BASE/'private/execution'/pin
        for name in ('multi_model_attention', 'multi_model_runtime', 'v31_value_kernels',
                     'v31_value_selectors', 'v31_value_summary', 'v27_fa4'):
            result[m+'_'+name] = snapshot/'experiments/numerical_qk_reuse'/f'{name}.py'
        result[m+'_worker'] = snapshot/'scripts/multi_model_worker.py'
        result[m+'_model_identity'] = BASE/f'{m}_model_identity.json'
    return result


def verify(root):
    p = read(root/'protocol.json')
    assert p['source_sha256'] == {k: sha(v) for k, v in sources().items()}, 'source drift'
    for key, digest in p['input_sha256'].items():
        m, s = key.split('/'); assert sha(root/'private/data'/m/f'{s}.json') == digest
    for key, digest in p['dependency_sha256'].items(): assert sha(ROOT/key) == digest
    for m,files in read(root/'model_verification.json').items():
        for name,meta in files['files'].items():
            stat=(root/'private/models'/m/name).stat()
            assert (stat.st_size,stat.st_mtime_ns)==(meta['bytes'],meta['mtime_ns']),(m,name,'model changed')
    return p


def prepare(root):
    assert not root.exists(); root.mkdir(parents=True)
    private = root/'private'; private.mkdir()
    for name in ('models', 'source', 'compat'):
        (private/name).symlink_to((BASE/'private'/name).resolve(), target_is_directory=True)
    inputs = {}
    for m in PINS:
        folder = private/'data'/m; folder.mkdir(parents=True)
        suites = ('aime26', 'humaneval', 'ruler128k' if m == 'llada22' else 'ruler32k', 'calibration_ruler', 'longbench_v2')
        for s in suites:
            original = LONGBENCH/'private/data'/f'{m}.json' if s == 'longbench_v2' else PREVIOUS/'private/data'/m/f'{s}.json'
            (folder/f'{s}.json').symlink_to(original.resolve())
            inputs[m+'/'+s] = sha(original)
    model_verification={}
    for m in PINS:
        identity=read(BASE/f'{m}_model_identity.json');files={}
        for name,expected in identity['files'].items():
            path=private/'models'/m/name;digest=hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
            stat=path.stat()
            assert stat.st_size==expected['bytes'] and digest.hexdigest()==expected['sha256'],(m,name,'model identity mismatch')
            files[name]={'bytes':stat.st_size,'sha256':digest.hexdigest(),'mtime_ns':stat.st_mtime_ns}
        model_verification[m]={'revision':identity['revision'],'files':files}
        print(json.dumps({'event':'model_identity_verified','model':m,'files':len(files)}),flush=True)
    write(root/'model_verification.json',model_verification)
    dependencies = {}
    for parent in (LONGBENCH, BLASST):
        assert read(parent/'final_complete.json')['status'] == 'complete'
        assert read(parent/'publication_audit.json')['status'] == 'pass'
        for name in ('protocol.json', 'final_complete.json', 'publication_audit.json'):
            dependencies[str((parent/name).relative_to(ROOT))] = sha(parent/name)
    guard = PREVIOUS/'USER_SCOPE_CHANGE_20261104.json'
    dependencies[str(guard.relative_to(ROOT))] = sha(guard)
    caps = {'llada22': {'aime26':32768, 'humaneval':1024, 'ruler128k':128, 'longbench_v2':128},
            'trado': {'aime26':2000, 'humaneval':2000, 'ruler32k':128, 'longbench_v2':128}}
    p = {'status':'frozen', 'source_commit':subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
         'source_sha256':{k:sha(v) for k,v in sources().items()}, 'input_sha256':inputs,
         'dependency_sha256':dependencies, 'order':ORDER, 'arms':ARMS, 'requests':3261, 'cells':18,
         'native_sources':PINS, 'model_revisions':{m:read(BASE/f'{m}_model_identity.json')['revision'] for m in PINS},
         'caps':caps, 'seeds':{'aime26':[42,43,44], 'others':[42]},
         'calibration':{'accuracy_used':False, 'targets':{'default':[.48,.52], 'longbench_v2':[.975,.985]},
                        'max_candidates':10, 'blasst_bracket':[-20.,30.], 'blasst_initial':0.,
                        'cgate_bracket':[1e-8,64.], 'cgate_initial':.01, 'threshold_transfer':False,
                        'full_panel_target_retries':0},
         'tile_geometry':[128,64], 'all_denoising_layers':True, 'reuse_calls':4, 'cross_canvas_carry':False,
         'consumer':'pinned full-D128 FA4', 'dense_prefill_commit':True, 'samplers_unchanged':True,
         'cgate':{'beta':3., 'tau':2.5, 'gamma_q':.65, 'first_call_weight':4.,
                  'accepted':'previously unmasked OR exact native M2T/transfer decision',
                  'structural_history_reset':True, 'prior_completed_call_only':True},
         'longbench_protocol_sha256':sha(LONGBENCH/'protocol.json'),
         'model_verification_sha256':sha(root/'model_verification.json'),
         'python_version':sys.version,'runtime_versions':{name:importlib.metadata.version(name) for name in ('torch','triton','transformers','numpy')},
         'monitor_seconds':900, 'gpu_hour_limit':None, 'exploratory_previously_examined':True,
         'timing':'instrumented accounting only; no speedup claim'}
    write(root/'protocol.json', p)
    parents = [PREVIOUS, LONGBENCH, BLASST, ROOT/'results/multi_model_value_report_20261102/attempt002',
               ROOT/'results/trado_ruler32k_baselines_20261104/attempt002']
    inventory = {}
    for parent in parents:
        for path in subprocess.check_output(['git','ls-files',str(parent.relative_to(ROOT))], text=True).splitlines():
            inventory[path] = sha(ROOT/path)
    inventory[str(guard.relative_to(ROOT))] = sha(guard)
    for path in HISTORICAL: inventory[str(path.relative_to(ROOT))] = sha(path)
    write(root/'historical_readonly_inventory.json', inventory)
    print(json.dumps({'status':'frozen','cells':18,'requests':3261,'protected_files':len(inventory)}), flush=True)


def pool(records):
    e = sum(r['counts']['eligible_tiles'] for r in records); k = sum(r['counts']['kept_tiles'] for r in records)
    return {'requests':len(records), 'eligible_tiles':e, 'kept_tiles':k, 'skipped_tiles':e-k, 'sparsity':1-k/e}


def qualify(blasst, selectors, attention, leaf):
    import torch
    from experiments.numerical_qk_reuse.v31_value_kernels import statistics_cuda
    from experiments.numerical_qk_reuse.v31_value_selectors import statistics_reference, Stats
    torch.set_num_threads(4)
    g = torch.Generator(device='cuda').manual_seed(20261105); checks = []
    for nk in (224, 511, 32764, 131068):
        q = torch.randn((1,4,4,128), device='cuda', dtype=torch.bfloat16, generator=g)
        k = torch.randn((1,1,nk,128), device='cuda', dtype=q.dtype, generator=g)
        v = torch.randn(k.shape, device='cuda', dtype=q.dtype, generator=g); jt = (nk+63)//64
        scores = (q[0].cpu().float() @ k[0,0].cpu().float().T)*128**-.5
        padded = torch.full((4,128,jt*64), -math.inf); padded[:,:4,:nk] = scores
        cpu_max = padded.reshape(4,128,jt,64).amax(-1).transpose(1,2)
        gpu_max = blasst.block_maxima(q,k,128**-.5)
        mask = torch.isfinite(cpu_max)
        error = float((gpu_max.cpu()[mask]-cpu_max[mask]).abs().max()); assert error < 2e-5
        mandatory = torch.zeros((4,jt), device='cuda', dtype=torch.bool); mandatory[:,-1] = True
        def consumer(keep):
            out = attention.v27_fa4.sparse_lists(q,k,v,attention.v27_fa4.block_sparse_tensors(keep.reshape(1,4,1,jt)),128**-.5)
            legal = keep.cpu().repeat_interleave(64,-1)[:,:nk]
            exact = (scores.masked_fill(~legal[:,None], -math.inf).softmax(-1) @ v[0,0].cpu().float()).transpose(0,1).unsqueeze(0)
            relative = float((out.cpu().float()-exact).norm()/exact.norm()); assert relative < .004
            return relative
        for cti in (False, True):
            selector = selectors.blasst_cti_select if cti else blasst.select_maxima
            oracle = selectors.blasst_cti_reference if cti else blasst.reference
            for log_lambda in (-2., 0., math.log(2.), 4.):
                keep = selector(gpu_max,log_lambda,mandatory)
                assert torch.equal(keep.cpu(), oracle(cpu_max,log_lambda,mandatory.cpu())), (nk,cti,log_lambda)
                checks.append({'method':'blasst_cti' if cti else 'blasst', 'keys':nk, 'log_lambda':log_lambda,
                               'mask_mismatches':0, 'maxima_error':error, 'consumer_relative_l2':consumer(keep)})
        matrix = torch.randn((1,128,32),device='cuda',generator=g)/32**.5
        z = (v[0].float() @ matrix).unsqueeze(0); nu = v[0].float().square().sum(-1).mean(-1).sqrt()
        stats = statistics_cuda(q,k,z,nu,128**-.5,jt)
        cpu = statistics_reference(scores,z[0].cpu(),nu.cpu(),jt)
        for weight in (1.,4.):
            w = torch.full_like(stats.nu,weight)
            keep,state,lm,_ = selectors.current_tile_cgate_cuda(stats,.03,mandatory,torch.zeros_like(mandatory),w)
            oracle = selectors.current_tile_cgate_reference(cpu,.03,mandatory.cpu(),w.cpu())
            assert torch.equal(keep.cpu(),oracle[0])
            torch.testing.assert_close(state.cpu(),oracle[1],rtol=5e-4,atol=3e-5)
            torch.testing.assert_close(lm.cpu(),oracle[2],rtol=5e-5,atol=3e-5)
            checks.append({'method':'cgate_v2_cti','keys':nk,'row_weight':weight,'mask_mismatches':0,
                           'consumer_relative_l2':consumer(keep)})
    # Independent adversarial CPU/CUDA orders: exact ties, support absent in a
    # current row, multiple current tiles, all-padding rows, invalid fail-closed.
    special = torch.tensor([[[0.,-math.inf,-math.inf],[.5,0.,-math.inf],[1.,1.,-math.inf],[0.,-math.inf,-math.inf]]])
    for cti in (False,True):
        for theta in (-1.,0.,.6,math.log(2.),4.):
            for m in (torch.tensor([[False,False,False,True]]),torch.tensor([[False,False,True,True]])):
                sel = selectors.blasst_cti_select if cti else blasst.select_maxima
                ref = selectors.blasst_cti_reference if cti else blasst.reference
                assert torch.equal(sel(special.cuda(),theta,m.cuda()).cpu(),ref(special,theta,m))
    invalid = special.clone(); invalid[0,1,0] = math.nan
    for sel in (selectors.blasst_cti_select,blasst.select_maxima): assert sel(invalid.cuda(),100.,m.cuda()).all()
    write(leaf/'qualification/kernel_receipt.json',{'status':'pass','cases':checks,
          'adversarial_cpu_cuda_order_masks':True,'ties_padding_invalid_and_missing_support':True})


def historical_records(model,suite,arm='allkept_fa4'):
    # Prior supplement supersedes absent TraDo RULER32K cells; LongBench source
    # is unique. Match by identity, never silently combine duplicate cohorts.
    path = HISTORICAL[3] if suite == 'longbench_v2' else HISTORICAL[2] if (model,suite)==('trado','ruler32k') else HISTORICAL[0]
    return [r for r in rows(path) if (r['model'],r['suite'],r['arm'])==(model,suite,arm)]


def panel(root,variant,model,suite,attempt):
    import torch
    p = verify(root); leaf = root/'panels'/variant/model/suite/f'attempt{attempt:03}'
    assert not leaf.exists(); leaf.mkdir(parents=True)
    gpu_started = time.time()
    data = read(root/'private/data'/model/f'{suite}.json'); cap = p['caps'][model][suite]
    cells = [(r,s) for r in data for s in r['seeds']]
    if suite == 'longbench_v2':
        ids = read(LONGBENCH/'protocol.json')['manifests'][model]['calibration_ids']
        byid = {r['id']:r for r in data}; development = [byid[i] for i in ids]; seed=42; transductive=True
    elif suite.startswith('ruler'):
        development = read(root/'private/data'/model/'calibration_ruler.json'); seed=142; transductive=False
    else:
        ordered = sorted(data,key=lambda r:(len(r['prompt']),r['id']))
        development = [ordered[(2*i+1)*len(ordered)//12] for i in range(6)]; seed=42; transductive=True
    target = p['calibration']['targets'].get(suite,p['calibration']['targets']['default']); center=sum(target)/2
    write(leaf/'protocol.json',{'model':model,'suite':suite,'variant':variant,'arm':ARMS[variant],'attempt':attempt,
          'root_protocol_sha256':sha(root/'protocol.json'),'manifest_sha256':p['input_sha256'][model+'/'+suite],
          'source_sha256':p['source_sha256'],'model_revision':p['model_revisions'][model],'cap':cap,
          'calibration_ids':[r['id'] for r in development],'calibration_seed':seed,'transductive':transductive,'target':target})
    os.environ.update(HF_MODULES_CACHE=str(root/'private/hf_modules'),TRITON_CACHE_DIR=str(root/'private/triton_cache'))
    attention,worker,_ = modules(model)
    selectors = load_local('followup_selectors',ROOT/'experiments/numerical_qk_reuse/multi_model_followup_selectors.py')
    runtime = load_local('followup_runtime',ROOT/'experiments/numerical_qk_reuse/multi_model_followup_runtime.py')
    blasst = load_local('followup_blasst',ROOT/'experiments/numerical_qk_reuse/multi_model_blasst.py')
    qualify(blasst,selectors,attention,leaf)
    h = worker.ModelHarness(root,model).load(install=variant!='cgate_v2_cti')
    if variant == 'cgate_v2_cti':
        gate,observer_receipts = runtime.install_cgate(h,attention,selectors)
        write(leaf/'qualification/native_observers.json',observer_receipts)
    if suite == 'longbench_v2':
        expected_inputs = {hashlib.sha256(item['prompt'].encode()).hexdigest():item for item in data}
        encode = h.encode
        def checked(text,**kwargs):
            ids = encode(text,**kwargs); item = expected_inputs[hashlib.sha256(text.encode()).hexdigest()]
            assert len(ids)==item['prompt_tokens'] and hashlib.sha256(json.dumps(ids).encode()).hexdigest()==item['input_sha256']
            assert len(ids)+cap<=LIMITS[model]
            h.runtime.counts['verified_prompt_tokenizations'] += 1
            return ids
        h.encode = checked
    # Full native token trajectory replay, with C-gate observers installed when
    # relevant but all-kept attention. No sampler or output-count differences.
    saved = historical_records(model,suite)
    byid = {r['id']:r for r in data}; reference = sorted(saved,key=lambda r:(r['id'],r['seed']))[0]
    h.runtime.arm = 'allkept_fa4'
    replay,_ = worker.run_cell(h,byid[reference['id']],cap,reference['seed'])
    keys = ('output_sha256','output_tokens','counts','prompt_sha256','prompt_tokens','generation_cap','finished')
    matches = {key:replay[key]==reference[key] for key in keys}
    write(leaf/'qualification/control_receipt.json',{'status':'pass' if all(matches.values()) else 'fail',
          'id':reference['id'],'seed':reference['seed'],'matches':matches,'historical_record_sha256':hashlib.sha256(json.dumps(reference,sort_keys=True).encode()).hexdigest()})
    assert all(matches.values()), ('allkept replay',model,suite,matches)
    if variant.startswith('blasst'):
        runtime.install_blasst(h,type(h.runtime),blasst,selectors,variant=='blasst_cti')
    else:
        h.runtime.arm='value_v2_gaussian32_reuse_r4'
    # Canvas call counts are telemetry only; retain native sampler operations.
    canvas_counts=[]; old_block=h.runtime.block; old_reset=h.runtime.reset
    def reset_counts():
        old_reset(); canvas_counts.clear()
    def block_counts(start,end):
        if h.runtime.call_in_block:
            canvas_counts.append(h.runtime.call_in_block)
        old_block(start,end)
    h.runtime.reset,h.runtime.block=reset_counts,block_counts
    def generate(row,seed):
        public,private=worker.run_cell(h,row,cap,seed)
        counts=[*canvas_counts,h.runtime.call_in_block]
        assert sum(counts)==public['counts']['denoising_forwards']
        assert len(counts)==public['counts']['canvases']
        public['native_safety_cap_canvases'] = sum(n>=1000 for n in counts) if model=='llada22' else 0
        if variant.startswith('blasst'):
            public.update(lambda_min=h.runtime.lambda_min,lambda_max=h.runtime.lambda_max)
        else:
            public['cgate_audit']=dict(gate.audit)
            assert gate.audit['completed_calls']==public['counts']['denoising_forwards']
        return public,private
    cal=p['calibration']; is_blasst=variant.startswith('blasst')
    lo,hi=cal['blasst_bracket'] if is_blasst else map(math.log,cal['cgate_bracket'])
    theta=cal['blasst_initial'] if is_blasst else math.log(cal['cgate_initial']); trials=[]
    calibration_started=time.time()
    for candidate in range(1,cal['max_candidates']+1):
        value=theta if is_blasst else math.exp(theta)
        if is_blasst:h.runtime.log_kappa=value
        else:h.runtime.threshold=value
        records=[]
        for row in development:
            sample={k:row[k] for k in ('id','prompt','answer_prefix') if k in row}
            public,_=generate(sample,seed); public.update(candidate=candidate,parameter=value)
            append(leaf/'calibration/records.jsonl',public); records.append(public)
        point={'candidate':candidate,'parameter':value,'log_parameter':theta,**pool(records),
               'generation_gpu_seconds':sum(r['instrumented_seconds'] for r in records)}
        trials.append(point); print(json.dumps({'event':'calibration','variant':variant,'model':model,'suite':suite,**point}),flush=True)
        if target[0]<=point['sparsity']<=target[1]:break
        if point['sparsity']<center:lo=theta
        else:hi=theta
        below=[x for x in trials if x['sparsity']<center];above=[x for x in trials if x['sparsity']>=center]
        pairs=[(a,b) for a in below for b in above if a['log_parameter']<b['log_parameter']]
        if pairs:
            a,b=min(pairs,key=lambda pair:pair[1]['log_parameter']-pair[0]['log_parameter'])
            fraction=min(.8,max(.2,(center-a['sparsity'])/(b['sparsity']-a['sparsity'])))
            theta=a['log_parameter']+fraction*(b['log_parameter']-a['log_parameter'])
        else:theta=(lo+hi)/2
    chosen=min(trials,key=lambda x:abs(x['sparsity']-center))
    if is_blasst:h.runtime.log_kappa=chosen['parameter']
    else:h.runtime.threshold=chosen['parameter']
    write(leaf/'calibration/selected_threshold.json',{'status':'frozen','target':target,'trials':trials,**chosen,
          'parameter_name':'log_kappa' if is_blasst else 'threshold','accuracy_used':False,'threshold_transfer':False,
          'target_reached':target[0]<=chosen['sparsity']<=target[1],'worker_seconds':time.time()-calibration_started})
    full_started=time.time(); allrows=[]
    gpu_uuid=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    for shard in range(1,9):
        dest=leaf/'runs'/f'shard{shard:03}'/'attempt001';part=[cell for i,cell in enumerate(cells) if i%8==shard-1]
        config={'model':model,'suite':suite,'variant':variant,'arm':ARMS[variant],'parameter':chosen['parameter'],
                'requests':len(part),'shard':shard,'model_revision':p['model_revisions'][model],
                'manifest_sha256':p['input_sha256'][model+'/'+suite], 'root_protocol_sha256':sha(root/'protocol.json'),
                'panel_protocol_sha256':sha(leaf/'protocol.json'),'gpu_uuid':gpu_uuid}
        write(dest/'config.json',config); t=time.time()
        for row,seed in part:
            public,private=generate(row,seed);c=public['counts']
            counter='blasst_selection_layer_calls' if is_blasst else 'cgate_current_tile_selection_layer_calls'
            assert c[counter]==c['selection_layer_calls']>0
            if is_blasst:assert not c.get('projected_value_tokens',0)
            public.update(model=model,suite=suite,variant=variant,arm=ARMS[variant],parameter=chosen['parameter'],
                          panel_protocol_sha256=sha(leaf/'protocol.json'),root_protocol_sha256=sha(root/'protocol.json'),
                          model_revision=p['model_revisions'][model])
            if suite=='longbench_v2':
                public.update({k:row[k] for k in ('length','difficulty','domain','sub_domain','truncated','original_prompt_tokens','input_sha256')})
            append(dest/'records.jsonl',public)
            append(dest/'private/generation.private.jsonl',dict(private,model=model,suite=suite,arm=ARMS[variant]))
            allrows.append(public)
            progress={'event':'cell_complete','variant':variant,'model':model,'suite':suite,'completed':len(allrows),
                      'expected':len(cells),'time':time.time(),'N':c['denoising_forwards'],'T':public['output_tokens']}
            state(root/'private/progress.json',progress); print(json.dumps(progress),flush=True)
        write(dest/'receipt.json',{'status':'pass','requests':len(part),'records_sha256':sha(dest/'records.jsonl'),
              'config_sha256':sha(dest/'config.json'),'worker_seconds':time.time()-t})
        write(dest/'final_complete.json',{'status':'complete','requests':len(part)})
    write(leaf/'generation_complete.json',{'status':'complete','variant':variant,'model':model,'suite':suite,
          'parameter':chosen['parameter'],**pool(allrows),'target':target,
          'target_reached':target[0]<=pool(allrows)['sparsity']<=target[1],
          'worker_seconds':time.time()-full_started,'gpu_ownership_seconds':time.time()-gpu_started,
          'panel_protocol_sha256':sha(leaf/'protocol.json')})


def run(root):
    verify(root); stop=threading.Event(); active={'pid':os.getpid(),'phase':'preflight'}
    def health():
        while True:
            gpu=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=30)
            append(root/'private/health/gpu_health.jsonl',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   **active,'returncode':gpu.returncode,'nvidia_smi':gpu.stdout,'stderr':gpu.stderr})
            if stop.wait(900):return
    monitor=threading.Thread(target=health,daemon=True); monitor.start()
    try:
        for variant,model,suite in ORDER:
            parent=root/'panels'/variant/model/suite
            if list(parent.glob('attempt*/generation_complete.json')):continue
            assert not (root/'STOP_REQUESTED.json').exists(),'explicit stop requested'
            subprocess.run(['nvidia-smi'],check=True,stdout=subprocess.DEVNULL)
            assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU occupied'
            attempt=1+max([int(x.name[-3:]) for x in parent.glob('attempt*')],default=0)
            log=root/'private/logs'/variant/model/suite/f'attempt{attempt:03}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('x') as output:
                child=subprocess.Popen([sys.executable,str(Path(__file__)),'panel',str(root),'--variant',variant,
                      '--model',model,'--suite',suite,'--attempt',str(attempt)],cwd=ROOT,
                      env=dict(os.environ,PYTHONPATH='src:.'),stdout=output,stderr=subprocess.STDOUT)
                active.update(phase='qualification_calibration_generation',variant=variant,model=model,suite=suite,
                              attempt=attempt,worker_pid=child.pid)
                state(root/'private/active_worker.json',active); code=child.wait()
            if code:
                write(parent/f'attempt{attempt:03}'/'failure_receipt.json',{'status':'failed','exit_code':code,'log':str(log.relative_to(root))})
                raise RuntimeError(f'worker failed: {log.relative_to(root)}')
        active['phase']='scoring';state(root/'private/active_worker.json',active)
        with (root/'private/scoring.log').open('x') as log:
            subprocess.run([sys.executable,str(ROOT/'scripts/multimodel_followups_report.py'),str(root)],check=True,cwd=ROOT,
                           env=dict(os.environ,PYTHONPATH='src:.'),stdout=log,stderr=subprocess.STDOUT)
    finally:
        stop.set();monitor.join(timeout=35)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','panel']);parser.add_argument('root',type=Path)
    parser.add_argument('--variant',choices=list(ARMS));parser.add_argument('--model',choices=list(PINS));parser.add_argument('--suite')
    parser.add_argument('--attempt',type=int,default=1);args=parser.parse_args();root=args.root.resolve()
    if args.mode=='panel':panel(root,args.variant,args.model,args.suite,args.attempt)
    else:(prepare if args.mode=='prepare' else run)(root)
