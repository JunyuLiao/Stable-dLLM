"""Component timings on frozen native states; no new generation or accuracy."""
import argparse,os,json,sys,math,time,statistics,importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment

def main(base,out):
 os.environ.update(environment(base.parent/'reservation/attempt001'));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 import torch
 from experiments.diffusiongemma_fresh_20261113 import kernels as k
 spec=importlib.util.spec_from_file_location('fresh_reference_kernel',base/'private/reference/kernels.py');reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
 out.mkdir(parents=True,exist_ok=False);results=[]
 states=json.loads((base/'profiling/attempt001/capture_manifest.json').read_text());seen=set()
 def measure(fn):
  for _ in range(3):fn()
  torch.cuda.synchronize();times=[]
  for _ in range(40):
   a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record();fn();b.record();b.synchronize();times.append(a.elapsed_time(b))
  return dict(p50_ms=statistics.median(times),p95_ms=float(np.quantile(times,.95)))
 for entry in states:
  if entry['layer']!=5 or entry['length'] in seen:continue
  seen.add(entry['length']);raw=torch.load(base/'profiling/attempt001/private'/entry['private_state'],weights_only=True);q,key,v=[raw[x].cuda() for x in ['q','k','v']];length=key.shape[0];jt=math.ceil(length/64)
  mandatory=(torch.arange(jt,device='cuda')*64<raw['current_end'])&((torch.arange(jt,device='cuda')+1)*64>raw['current_start'])
  gen=torch.Generator().manual_seed(1734);matrix=(torch.randn(2,512,32,generator=gen)/32**.5).cuda();z=torch.einsum('khd,hdr->khr',v.float(),matrix)
  nu=v.float().square().sum(-1).mean(0).sqrt()[torch.arange(16,device='cuda')//8].repeat_interleave(2)
  a=reference.statistics(q,key,z,1.);b=k.statistics(q,key,z,1.);full=k.statistics(q,key,v.float(),1.)
  assert torch.equal(a.lm,b.lm) and torch.equal(a.mean,b.mean)
  for threshold in [0.,1e-4,.001,.01,.1,1.,10.]:
   assert torch.equal(reference.online(a,nu,mandatory,threshold),k.online(b,nu,mandatory,threshold))
  keep=k.mass_rank(b,mandatory);lists=k.make_lists(keep);old=reference.consume(q,key,v,keep,1.);new=k.consume_lists(q,key,v,lists,1.)
  assert torch.equal(old,new)
  functions={'reference_consumer16_with_compaction':lambda:reference.consume(q,key,v,keep,1.),
    'optimized_consumer32_with_compaction':lambda:k.consume(q,key,v,keep,1.),
    'optimized_consumer32_reuse_lists':lambda:k.consume_lists(q,key,v,lists,1.),
    'reference_statistics32':lambda:reference.statistics(q,key,z,1.),'optimized_statistics32':lambda:k.statistics(q,key,z,1.),
    'online_scan32':lambda:k.online(b,nu,mandatory,.01),'blasst_scan':lambda:k.online(b,nu,mandatory,6-math.log(length),value=False),
    'mass_ranking':lambda:k.mass_rank(b,mandatory),'cumulative_sort_scan512':lambda:k.cumulative(full,nu,mandatory,.05),
    'list_compaction':lambda:k.make_lists(keep)}
  for component,fn in functions.items():
   rec=dict(length=length,component=component,mask_and_output_reference_exact=True,**measure(fn));results.append(rec)
   with (out/'measurements.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
  print(json.dumps(dict(component_profile_length=length)),flush=True)
 (out/'final_complete.json').write_text(json.dumps(dict(status='pass',native_geometries=len(seen),measurements=len(results),no_model_calls=True,accuracy_used=False),indent=2)+'\n')

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.base.resolve(),x.out.resolve())
