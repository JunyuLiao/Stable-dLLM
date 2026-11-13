"""Separate clean request timing; native sampler/gates stay active, audit reductions off."""
import os
os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='fork',TOKENIZERS_PARALLELISM='false')
import argparse,json,hashlib,sys,time,random
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.gpu_reservation import environment

def main(root,arm,suite,out):
 p=c.verify(root);os.environ.update(environment(ROOT/p['reservation']));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 import torch
 from experiments.diffusiongemma_fresh_20261113 import native,runtime
 from vllm import SamplingParams
 from vllm.utils import jit_monitor
 out.mkdir(parents=True,exist_ok=False);c.write(out/'protocol.json',dict(status='frozen_before_generation',root_protocol_sha256=c.sha(root/'protocol.json'),source_sha256=c.sha(Path(__file__)),arm=arm,suite=suite,id='aime26/29' if suite=='aime26' else 'humaneval/127',seed=42,cap=8192,warm_repeats=2,timed_repeats=3,audit_reductions_disabled=True))
 rt=runtime.Runtime(arm);rt.audit=False;runtime.install(rt);captures=[0];compiles=[0];original_capture=torch.cuda.CUDAGraph.capture_begin
 def capture(self,*a,**kw):captures[0]+=1;return original_capture(self,*a,**kw)
 torch.cuda.CUDAGraph.capture_begin=capture;event=jit_monitor._handle_jit_event
 def compile_event(**kwargs):compiles[0]+=1;return event(**kwargs)
 jit_monitor._handle_jit_event=compile_event
 llm=native.build('FULL' if arm=='dense_full_native_fix51994' else 'PIECEWISE')
 row=next(r for r in c.read(root/'private/pools'/suite/(suite+'_generation_manifest.json')) if r['id']==('aime26/29' if suite=='aime26' else 'humaneval/127'))
 parameter=c.read(root/'panels'/suite/arm/'attempt001/calibration.json')['chosen']['parameter'];records=[]
 for repeat in range(5):
  rng=c.actual_seed(suite,row['id'],42);random.seed(rng);np.random.seed(rng);torch.manual_seed(rng);torch.cuda.manual_seed_all(rng)
  rt.parameter=parameter;rt.reset(len(row['prompt_tokens']));native.STATE.update(active=True,calls=[]);before=(captures[0],compiles[0]);torch.cuda.synchronize();start=time.perf_counter()
  result=llm.generate([{'prompt_token_ids':row['prompt_tokens']}],SamplingParams(max_tokens=8192,temperature=1.),use_tqdm=False)[0].outputs[0]
  torch.cuda.synchronize();seconds=time.perf_counter()-start;native.STATE['active']=False
  record=dict(repeat=repeat,timed=repeat>=2,W_seconds=seconds,N=rt.counts['N'],C=rt.canvas,T=len(result.token_ids),output_sha256=hashlib.sha256(json.dumps(list(result.token_ids)).encode()).hexdigest(),captures_inside=captures[0]-before[0],compiles_inside=compiles[0]-before[1])
  c.append(out/'records.jsonl',record);records.append(record)
  if repeat>=2:assert record['captures_inside']==record['compiles_inside']==0,'clean region contains new capture/compile; retain failed timing attempt'
 assert len({r['output_sha256'] for r in records})==1 and len({r['N'] for r in records})==1
 c.write(out/'final_complete.json',dict(status='complete_clean_timing',timed_requests=3,median_W_seconds=float(np.median([r['W_seconds'] for r in records if r['timed']])),
   scope='three repeats of one previously examined fixed request per model/task/arm; clean request wall, not GPUbusy or whole-panel latency',audit_reductions_off=True,no_capture_compile_inside=True))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('arm',choices=c.ARMS);a.add_argument('suite',choices=['aime26','humaneval']);a.add_argument('out',type=Path);x=a.parse_args();main(x.root.resolve(),x.arm,x.suite,x.out.resolve())
