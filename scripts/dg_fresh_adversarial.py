"""Additional independently constructed edge states; no model calls or scoring."""
import argparse,json,hashlib,os,sys,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment

def main(base,out):
 os.environ.update(environment(base.parent/'reservation/attempt001'));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 import torch
 from types import SimpleNamespace
 from experiments.diffusiongemma_fresh_20261113 import reference as r,kernels as k
 out.mkdir(parents=True,exist_ok=False);(out/'binding.json').write_text(json.dumps({'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'kernel_sha256':hashlib.sha256(Path(k.__file__).read_bytes()).hexdigest(),'status':'frozen_before_execution'})+'\n')
 results=[]
 for name in ['missing_current','invalid_optional_mean','invalid_current_mass','zero_scale','ties_above_one','chunk_boundary','empty_current_tile']:
  jt=131 if name=='chunk_boundary' else 7;lm=torch.zeros(2,jt,128);lm[:,:,64:]=-math.inf;mu=torch.zeros(2,jt,128,32);mx=lm.clone();mandatory=torch.zeros(jt,dtype=torch.bool);mandatory[-3:]=True;nu=torch.ones(2)
  if name=='empty_current_tile':lm[:,-1,:]=-math.inf;mx[:,-1,:]=-math.inf
  if name=='missing_current':lm[:,-3:,0]=-math.inf;mx[:,-3:,0]=-math.inf
  if name=='invalid_optional_mean':mu[0,0,0,0]=math.nan
  if name=='invalid_current_mass':lm[0,-1,0]=math.inf
  if name=='zero_scale':nu[:]=0.
  if name=='ties_above_one':mx[:,0,:64]=1.;mx[:,1,:64]=2.
  s=SimpleNamespace(lm=lm.cuda(),mean=mu.cuda(),maximum=mx.cuda(),rank=32)
  for method,tau in [('v2',.01),('v2',0.),('blasst',0.),('blasst',1.),('bound',.1),('mass',0.)]:
   actual=(k.mass_rank(s,mandatory.cuda()) if method=='mass' else k.cumulative(s,nu.cuda(),mandatory.cuda(),tau) if method=='bound' else k.online(s,nu.cuda(),mandatory.cuda(),tau,value=method=='v2')).cpu();expected=r.select(lm,mu,mx,nu,mandatory,method,tau)
   match=torch.equal(actual,expected);rec=dict(case=name,method=method,parameter=tau,exact=match)
   if not match:rec['different_tiles']=int((actual!=expected).sum())
   results.append(rec)
   with (out/'records.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
 (out/'final_complete.json').write_text(json.dumps({'status':'pass' if all(x['exact'] for x in results) else 'failed_masks','cases':len(results),'accuracy_used':False},indent=2)+'\n')
 assert all(x['exact'] for x in results),'retain failed mask attempt and repair in a new source binding'

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.base.resolve(),x.out.resolve())
