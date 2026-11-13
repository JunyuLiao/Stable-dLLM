"""Locate native cross-process numerical divergence without sparse imports."""
import argparse,json,hashlib,os,re
from pathlib import Path
from scripts import dg_fresh_rng_probe as probe

def main(base,out):
 os.environ.update(probe.environment(base.parent/'reservation/attempt001'));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 import torch
 from experiments.diffusiongemma_fresh_20261113 import native
 from vllm.model_executor.models import diffusion_gemma as dg
 from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
 original_install=native.install;original_build=native.build;seen=set();generation=[-1];last=[None]
 def digest(x):return hashlib.sha256(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
 def install(*args,**kwargs):
  receipt=original_install(*args,**kwargs)
  (out/'model_probe_binding.json').write_text(json.dumps(dict(status='frozen_before_model_load',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python_hash_seed=os.environ.get('PYTHONHASHSEED'),hash_sentinel=hash('dg_fresh'),no_sparse_imports=True),indent=2)+'\n')
  prepare=dg.DiffusionGemmaModelState.prepare_inputs
  def inputs(self,batch,req):
   result=prepare(self,batch,req)
   if native.STATE.get('active'):
    marker=id(native.STATE['calls'])
    if marker!=last[0]:generation[0]+=1;last[0]=marker
    phase=native.STATE['phase'];key=(generation[0],phase,'embeds')
    if phase in ('prefill','denoise') and key not in seen:
     seen.add(key);tensor=result['inputs_embeds'][:batch.num_tokens].detach().cpu();torch.save(tensor,out/'private'/f'r{generation[0]}_{phase}_embeds.pt')
     with (out/'model_trace.jsonl').open('a') as f:f.write(json.dumps(dict(repeat=generation[0],phase=phase,component='inputs_embeds',sha256=digest(tensor),shape=list(tensor.shape)))+'\n')
   return result
  dg.DiffusionGemmaModelState.prepare_inputs=inputs
  forward=FlashAttentionImpl.forward
  def attention(self,layer,q,k,v,cache,md,output,*args,**kwargs):
   phase=native.STATE['phase'];index=int(re.search(r'layers\.(\d+)\.',layer.layer_name).group(1));key=(generation[0],phase,index)
   capture=native.STATE.get('active') and phase in ('prefill','denoise') and key not in seen and md is not None
   if capture:
    seen.add(key);n=md.num_actual_tokens;values={name:t[:n].detach().cpu() for name,t in [('q',q),('k',k),('v',v)]}
   result=forward(self,layer,q,k,v,cache,md,output,*args,**kwargs)
   if capture:
    values['output']=result[:n].detach().cpu();torch.save(values,out/'private'/f'r{generation[0]}_{phase}_layer{index:02}.pt')
    with (out/'model_trace.jsonl').open('a') as f:
     f.write(json.dumps(dict(repeat=generation[0],phase=phase,component='attention',layer=index,hashes={name:digest(x) for name,x in values.items()}))+'\n')
   return result
  FlashAttentionImpl.forward=attention;return receipt
 def build(*args,**kwargs):
  llm=original_build(*args,**kwargs)
  def fingerprint(model):
   records=[]
   for name,t in model.named_parameters():
    flat=t.detach().reshape(-1);head=flat[:min(4096,flat.numel())];tail=flat[-min(4096,flat.numel()):]
    # Numeric moments supplement edge hashes; BF16 values accumulated in FP64.
    sums=torch.stack((flat.double().sum(),flat.double().square().sum())).cpu().tolist()
    records.append(dict(name=name,shape=list(t.shape),dtype=str(t.dtype),head_sha256=digest(head),tail_sha256=digest(tail),sum=sums[0],sum_squares=sums[1]))
   return records
  (out/'parameter_fingerprints.json').write_text(json.dumps(llm.apply_model(fingerprint)[0],indent=2)+'\n')
  return llm
 native.install=install;native.build=build;probe.main(base,out)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.base.resolve(),x.out.resolve())
