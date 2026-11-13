"""Corrected native FULL graph dynamic-mask and repeatability qualification."""
import os
os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='fork',TOKENIZERS_PARALLELISM='false')
import argparse,json,hashlib,sys,time,random
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment

def main(base,out):
 os.environ.update(environment(base.parent/'reservation/attempt001'));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 import torch
 from experiments.diffusiongemma_fresh_20261113 import native,runtime
 from vllm import SamplingParams
 out.mkdir(parents=True,exist_ok=False);(out/'private').mkdir()
 sources=[* (ROOT/'experiments/diffusiongemma_fresh_20261113').glob('*.py'),Path(__file__)]
 (out/'binding.json').write_text(json.dumps(dict(status='frozen_before_model_load',
     sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
     cap=256,final_cap=8192,accuracy_used=False),indent=2)+'\n')
 rt=runtime.Runtime('dense_full_native_fix51994');receipt=runtime.install(rt)
 # Actual causal-buffer pointer must be reused across native phase transitions.
 from vllm.model_executor.models import diffusion_gemma as dg
 prepare=dg.DiffusionGemmaModelState.prepare_attn;flags=[]
 def attn(self,*args,**kwargs):
  result=prepare(self,*args,**kwargs)
  if native.STATE.get('active'):flags.append(dict(pointer=self._causal_buf.data_ptr(),dtype=str(self._causal_buf.dtype),value=int(self._causal_buf[0])))
  return result
 dg.DiffusionGemmaModelState.prepare_attn=attn
 captures=[0];capture=torch.cuda.CUDAGraph.capture_begin
 def begin(self,*a,**kw):captures[0]+=1;return capture(self,*a,**kw)
 torch.cuda.CUDAGraph.capture_begin=begin
 llm=native.build('FULL');pool=ROOT/'results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma/aime26/aime26_generation_manifest.json';row=json.loads(pool.read_text())[0]
 records=[]
 for repeat in range(2):
  random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);rt.reset(len(row['prompt_tokens']));native.STATE.update(active=True,calls=[])
  before=captures[0];start=time.time();result=llm.generate([{'prompt_token_ids':row['prompt_tokens']}],SamplingParams(max_tokens=256,temperature=1.),use_tqdm=False)[0].outputs[0]
  torch.cuda.synchronize();native.STATE['active']=False
  record=dict(repeat=repeat,output_sha256=hashlib.sha256(json.dumps(list(result.token_ids)).encode()).hexdigest(),T=len(result.token_ids),wall_seconds=time.time()-start,captures_inside=captures[0]-before,**rt.finish())
  records.append(record);(out/f'repeat{repeat:03}.json').write_text(json.dumps(record,indent=2)+'\n');(out/'private'/f'generation{repeat:03}.json').write_text(json.dumps(dict(tokens=list(result.token_ids),text=result.text)))
 assert records[0]['output_sha256']==records[1]['output_sha256'] and records[0]['counts']==records[1]['counts']
 assert len({r['pointer'] for r in flags})==1 and {r['value'] for r in flags}=={0,1} and all(r['dtype']=='torch.int32' for r in flags)
 assert records[1]['captures_inside']==0
 (out/'receipt.json').write_text(json.dumps(dict(integration=receipt,mode='FULL',flags=flags,capture_counter=captures[0],replays_exact=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
 (out/'final_complete.json').write_text(json.dumps(dict(status='pass',requests=2,accuracy_used=False,cold_warm_exact=True,mask_pointer_persistent=True))+'\n')

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.base.resolve(),x.out.resolve())
