"""Native observer, all-kept and fresh r4 adapter gates; no accuracy scoring."""
import os
os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='fork',TOKENIZERS_PARALLELISM='false')
import argparse,json,hashlib,time,sys,random,subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')

def main(base,out):
 os.environ.update(environment(base.parent/'reservation/attempt001'));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 import torch
 from experiments.diffusiongemma_fresh_20261113 import native,runtime,kernels
 from vllm import SamplingParams
 protocol=json.loads((out/'protocol.json').read_text())
 for f,d in protocol['sources'].items():assert sha(ROOT/f)==d
 from vllm.model_executor.models import diffusion_gemma as dg
 from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
 original_sampler=dg._compiled_sample_step;original_attention=FlashAttentionImpl.forward
 rt=runtime.Runtime('dense_piecewise_native');receipt=runtime.install(rt);observed_sampler=dg._compiled_sample_step
 llm=native.build('PIECEWISE');pool=ROOT/'results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma'
 rows=json.loads((pool/'aime26/aime26_generation_manifest.json').read_text());row=rows[0]
 records=[];parity=[];captured=set()
 def snapshot(state,q,k,v,layer,scale):
  event=('first' if state.canvas==1 and state.call==1 else 'history' if state.canvas==1 and state.call==5 else 'later' if state.canvas==2 and state.call==1 else None)
  key=(rt.arm,event,layer)
  if event is not None and layer==5 and key not in captured:
   captured.add(key);torch.save(dict(q=q.detach().cpu(),k=k.detach().cpu(),v=v.detach().cpu(),scale=scale,
        current_start=state.current_start,current_end=state.current_end,call=state.call,canvas=state.canvas),out/'private'/f'{rt.arm}_{event}_layer{layer}.pt')
 rt.snapshot=snapshot
 # Check current paged values match passed native current V, and consumer all-kept vs native.
 patched=FlashAttentionImpl.forward
 def checked(self,layer,q,k,v,cache,md,output,*args,**kwargs):
  result=patched(self,layer,q,k,v,cache,md,output,*args,**kwargs)
  if native.STATE.get('active') and rt.arm=='allkept_global_sparse_consumer' and rt.call==1 and layer.layer_name.endswith('layers.5.self_attn.attn') and not parity:
   other=torch.empty_like(output);original_attention(self,layer,q,k,v,cache,md,other,*args,**kwargs)
   n=md.num_actual_tokens;diff=result[:n].float()-other[:n].float();rel=float(diff.norm()/other[:n].float().norm())
   tails=diff.norm(dim=-1)/other[:n].float().norm(dim=-1).clamp_min(1e-8)
   parity.append(dict(relative_l2=rel,row_p95=float(tails.quantile(.95)),row_max=float(tails.max()),tolerance=.004))
   assert rel<.004,parity
  return result
 FlashAttentionImpl.forward=checked
 consumer=kernels.consume_lists
 for arm,cap in [('native_unobserved',256),('dense_piecewise_native',256),('allkept_global_sparse_consumer',256),('mass_top_half_r4',512),('v2_cti_r4',512),('blasst_cti_r4',512),('v2_cti_length_r4',512),('v2_cti_cgate_r4',512),('cumulative_d512_r4',512)]:
  for repeat in range(2):
   kernels.consume_lists=lambda *a,**kw:consumer(*a,**kw,rows=16 if repeat==0 else 32)
   dg._compiled_sample_step=original_sampler if arm=='native_unobserved' else observed_sampler
   rt.arm='dense_piecewise_native' if arm=='native_unobserved' else arm
   rt.parameter=3. if arm=='blasst_cti_r4' else .01
   rt.reset(len(row['prompt_tokens']));native.STATE.update(active=True,calls=[])
   random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
   start=time.time();response=llm.generate([{'prompt_token_ids':row['prompt_tokens']}],SamplingParams(max_tokens=cap,temperature=1.),use_tqdm=False)[0].outputs[0]
   torch.cuda.synchronize();native.STATE['active']=False;metrics=rt.finish()
   rec=dict(arm=arm,repeat=repeat,cap=cap,output_tokens=len(response.token_ids),output_sha256=hashlib.sha256(json.dumps(list(response.token_ids)).encode()).hexdigest(),wall_seconds=time.time()-start,**metrics)
   records.append(rec);write(out/f'{arm}_repeat{repeat:03}.json',rec)
   write(out/'private'/f'{arm}_repeat{repeat:03}.json',dict(tokens=list(response.token_ids),text=response.text))
   print(json.dumps(dict(arm=arm,repeat=repeat,N=rec['counts']['N'],C=rec['counts']['C'],T=rec['output_tokens'])),flush=True)
  assert records[-1]['output_sha256']==records[-2]['output_sha256'] and records[-1]['counts']==records[-2]['counts'],('repeat failure',arm)
  if arm=='dense_piecewise_native':
   assert records[0]['output_sha256']==records[-1]['output_sha256'], 'observer changes native output'
   for field in ['N','C']:assert records[0]['counts'][field]==records[-1]['counts'][field]
 write(out/'receipt.json',dict(integration=receipt,allkept_native=parity,repeated_arms=9,
    native_observer_output_counts_exact=True,consumer_schedule16vs32_native_exact=True,
    cache_bytes=6*1024**3,uniform_r4=True,GLOBAL_only=True,private_states=len(captured),sources=protocol['sources']))
 write(out/'final_complete.json',dict(status='pass',requests=len(records),protocol_sha256=sha(out/'protocol.json'),accuracy_used=False))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.base.resolve(),x.out.resolve())
