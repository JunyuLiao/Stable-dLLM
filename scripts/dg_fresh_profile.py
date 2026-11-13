"""Unscored native-state collection and measured schedule profiling."""
import os
os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='fork',TOKENIZERS_PARALLELISM='false')
import argparse,json,hashlib,sys,time,random,statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment

def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')

def main(base,out):
 os.environ.update(environment(base.parent/'reservation/attempt001'));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 import torch
 from experiments.diffusiongemma_fresh_20261113 import native,runtime,kernels
 from vllm import SamplingParams
 out.mkdir(parents=True,exist_ok=False);(out/'private').mkdir()
 write(out/'binding.json',dict(status='frozen_before_generation',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
     kernel_sha256=hashlib.sha256(Path(kernels.__file__).read_bytes()).hexdigest(),
     requests=[['aime26','aime26/29'],['humaneval','humaneval/127']],seed=42,cap=8192,accuracy_used=False,
     captures='first/history/later canvas and first1K/4K/8K, GLOBALlayers5/17/29; native states only, no output-based choice',
     schedule_candidates=[16,32],iterations=25,numerical_gate=.004))
 rt=runtime.Runtime('allkept_global_sparse_consumer');runtime.install(rt);llm=native.build('PIECEWISE')
 captures=[];seen=set();current={}
 def snapshot(state,q,k,v,layer,scale):
  if layer not in (5,17,29):return
  labels=[]
  if state.canvas==1 and state.call in (1,5):labels.append('first' if state.call==1 else 'history')
  if state.canvas==2 and state.call==1:labels.append('later')
  for edge in [1024,4096,8192]:
   if k.shape[0]>=edge:labels.append('cross'+str(edge))
  for event in labels:
   key=(current['id'],event,layer)
   if key in seen:continue
   seen.add(key);name=f'state{len(captures):03}.pt';path=out/'private'/name
   torch.save(dict(q=q.detach().cpu(),k=k.detach().cpu(),v=v.detach().cpu(),scale=scale,current_start=state.current_start,current_end=state.current_end),path)
   captures.append(dict(id=current['id'],event=event,layer=layer,length=k.shape[0],queries=q.shape[0],private_state=name))
 rt.snapshot=snapshot
 for suite,id_ in [('aime26','aime26/29'),('humaneval','humaneval/127')]:
  rows=json.loads((ROOT/'results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma'/suite/(suite+'_generation_manifest.json')).read_text());row=next(r for r in rows if r['id']==id_);current['id']=id_
  rt.reset(len(row['prompt_tokens']));random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);native.STATE.update(active=True,calls=[])
  start=time.time();result=llm.generate([{'prompt_token_ids':row['prompt_tokens']}],SamplingParams(max_tokens=8192,temperature=1.),use_tqdm=False)[0].outputs[0]
  torch.cuda.synchronize();native.STATE['active']=False
  write(out/('request_'+suite+'.json'),dict(id=id_,T=len(result.token_ids),output_sha256=hashlib.sha256(json.dumps(list(result.token_ids)).encode()).hexdigest(),wall_seconds=time.time()-start,**rt.finish()))
  write(out/'private'/('generation_'+suite+'.json'),dict(tokens=list(result.token_ids),text=result.text))
 write(out/'capture_manifest.json',captures);measurements=[]
 def timed(fn):
  for _ in range(3):fn()
  torch.cuda.synchronize();times=[]
  for _ in range(25):
   a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record();fn();b.record();b.synchronize();times.append(a.elapsed_time(b))
  return dict(p50_ms=statistics.median(times),p95_ms=float(np.quantile(times,.95)),min_ms=min(times))
 # Bound measurement states prospectively: each distinct length event/layer first occurrence.
 selected=[];geometry=set()
 for c in captures:
  key=(c['event'],c['layer'],c['length'])
  if key not in geometry:geometry.add(key);selected.append(c)
 for capture in selected:
  raw=torch.load(out/'private'/capture['private_state'],weights_only=True);q,k,v=[raw[x].cuda() for x in ['q','k','v']];scale=raw['scale'];length=k.shape[0]
  mandatory=(torch.arange((length+63)//64,device='cuda')*64<raw['current_end'])&((torch.arange((length+63)//64,device='cuda')+1)*64>raw['current_start'])
  gen=torch.Generator().manual_seed(1729+capture['layer']);bank=(torch.randn(2,512,32,generator=gen)/32**.5).cuda()
  projection=lambda:torch.einsum('khd,hdr->khr',v.float(),bank)
  z=projection();s=kernels.statistics(q,k,None,scale);keep=kernels.mass_rank(s,mandatory);baseline=kernels.consume(q,k,v,keep,scale)
  for label,fn in [('projection32',projection),('statistics_qk',lambda:kernels.statistics(q,k,None,scale)),('statistics32',lambda:kernels.statistics(q,k,z,scale)),('statistics512',lambda:kernels.statistics(q,k,v.float(),scale))]:
   try:record=dict(capture,component=label,status='pass',**timed(fn))
   except Exception as e:record=dict(capture,component=label,status='failed_schedule',error=str(e))
   measurements.append(record)
  for rows in [16,32]:
   try:
    other=kernels.consume(q,k,v,keep,scale,rows=rows);rel=float((other.float()-baseline.float()).norm()/baseline.float().norm())
    assert rel<.004
    rec=dict(capture,component='consumer',rows=rows,status='pass',exact=torch.equal(other,baseline),relative_l2=rel,**timed(lambda:kernels.consume(q,k,v,keep,scale,rows=rows)))
   except Exception as e:rec=dict(capture,component='consumer',rows=rows,status='failed_schedule',error=str(e))
   measurements.append(rec)
  for rec in measurements[-6:]:
   with (out/'measurements.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
  print(json.dumps(dict(profiled=capture['private_state'],length=length)),flush=True)
 write(out/'final_complete.json',dict(status='complete_profile',native_requests=2,captured_states=len(captures),measurement_states=len(selected),accuracy_used=False,
     source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),limitations='CUDA-event operator timing with allocated model; not clean request latency; new schedules require native replay before final freeze'))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.base.resolve(),x.out.resolve())
