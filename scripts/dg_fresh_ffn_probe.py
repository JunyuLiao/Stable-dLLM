"""Observe layer0 feedforward submodule boundaries on native requests."""
import argparse,json,hashlib,os
from pathlib import Path
from scripts import dg_fresh_rng_probe as probe

def main(base,out):
 os.environ.update(probe.environment(base.parent/'reservation/attempt001'));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 import torch
 from experiments.diffusiongemma_fresh_20261113 import native
 from vllm.model_executor.models import gemma4
 original_install=native.install;original_build=native.build;seen=set()
 eager=os.environ.get('DG_FRESH_FFN_EAGER')=='1'
 if eager:
  native.build=lambda *args,**kwargs:original_build(*args,**kwargs,eager_diagnostic=True)
 def digest(t):return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
 def install(*args,**kwargs):
  receipt=original_install(*args,**kwargs)
  (out/'ffn_binding.json').write_text(json.dumps(dict(status='frozen_before_model_load',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sampler_changes=False,python_hash_seed=os.environ.get('PYTHONHASHSEED'),eager_diagnostic=eager,final_runtime=False),indent=2)+'\n')
  original=gemma4.Gemma4DecoderLayer.forward
  def forward(self,*args,**kwargs):
   active=native.STATE.get('active') and self.layer_idx==0;phase=native.STATE['phase'];key=(id(native.STATE['calls']),phase)
   hooks=[];capture=active and phase in ('prefill','denoise') and key not in seen
   if capture:
    seen.add(key)
    names=['input_layernorm','self_attn.o_proj','post_attention_layernorm','pre_feedforward_layernorm','mlp.gate_up_proj','mlp.act_fn','mlp.down_proj','post_feedforward_layernorm_1','pre_feedforward_layernorm_2','router','moe','post_feedforward_layernorm_2','post_feedforward_layernorm']
    for name in names:
     obj=self
     for part in name.split('.'):obj=getattr(obj,part)
     def hook(module,ins,output,label=name):
      ts={};
      for i,x in enumerate(ins):
       if isinstance(x,torch.Tensor):ts['in'+str(i)]=x.detach().cpu()
      outputs=output if isinstance(output,tuple) else (output,)
      for i,x in enumerate(outputs):
       if isinstance(x,torch.Tensor):ts['out'+str(i)]=x.detach().cpu()
      fname=f'{len(seen):02}_{phase}_{label}.pt';torch.save(ts,out/'private'/fname)
      with (out/'ffn_trace.jsonl').open('a') as f:f.write(json.dumps(dict(phase=phase,request=len(seen),module=label,hashes={k:digest(v) for k,v in ts.items()},file=fname))+'\n')
     hooks.append(obj.register_forward_hook(hook))
   result=original(self,*args,**kwargs)
   for h in hooks:h.remove()
   return result
  gemma4.Gemma4DecoderLayer.forward=forward;return receipt
 native.install=install;probe.main(base,out)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.base.resolve(),x.out.resolve())
