"""Bounded common-native-state quality comparisons, count matching without accuracy."""
import argparse,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.gpu_reservation import environment

def main(root,out):
 p=c.verify(root);os.environ.update(environment(ROOT/p['reservation']));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 import torch
 from experiments.diffusiongemma_fresh_20261113 import kernels as k
 out.mkdir(parents=True,exist_ok=False);c.write(out/'protocol.json',dict(status='frozen_before_diagnostics',root_protocol_sha256=c.sha(root/'protocol.json'),source_sha256=c.sha(Path(__file__)),scope='GLOBAL5 on first full requestseed42, first/history/held/contextcrossings; all paths; no accuracy-based state selection',count_match='mass arm per-head Q128 cardinality; seven factors; unreachable excluded; diagnostic thresholds not deployed'))
 states=0;selected={}
 for suite in ['aime26','humaneval']:
  parameters={arm:c.read(root/'panels'/suite/arm/'attempt001/calibration.json')['chosen']['parameter'] for arm in c.ARMS}
  for arm in c.ARMS:
   leaf=root/'panels'/suite/arm/'attempt001';manifest=c.read(leaf/'diagnostic_capture_manifest.json')
   # Native dense routes do not invoke sparse snapshot; mark absence explicitly.
   if not manifest['states']:c.append(out/'coverage.jsonl',dict(suite=suite,arm=arm,states=0,reason='native dense route has no sparse-adapter QKV snapshot'));continue
   for entry in manifest['states']:
    raw=torch.load(leaf/'private/diagnostics'/entry['file'],weights_only=True);q,key,v=[raw[x].cuda() for x in ['q','k','v']];n,h,d=q.shape;length=key.shape[0];qb=math.ceil(n/128);jt=math.ceil(length/64);u=h*qb
    mandatory=(torch.arange(jt,device=q.device)*64<raw['current_end'])&((torch.arange(jt,device=q.device)+1)*64>raw['current_start'])
    full=k.statistics(q,key,v.float(),raw['scale']);gen=torch.Generator().manual_seed(1734);bank=(torch.randn(2,512,32,generator=gen)/32**.5).cuda();z=torch.einsum('khd,hdr->khr',v.float(),bank);sketch=k.statistics(q,key,z,raw['scale'])
    nu=v.float().square().sum(-1).mean(0).sqrt()[torch.arange(h,device=q.device)//8].repeat_interleave(qb)
    w=torch.ones((h,qb*128),device=q.device);w[:,:n]=raw['weights'].cuda();w=w.reshape(u,128)
    probability=(full.lm-torch.logsumexp(full.lm,1,keepdim=True)).exp().masked_fill(~torch.isfinite(full.lm),0.)
    dense=(probability[...,None]*full.mean).sum(1);valid=torch.isfinite(full.lm).any(1)
    target=k.mass_rank(full,mandatory);targetcounts=target.sum(-1)
    def metrics(mask):
     kept=probability*mask[...,None];mass=kept.sum(1);output=(kept[...,None]*full.mean).sum(1)/mass.clamp_min(1e-30)[...,None]
     error=(output-dense).norm(dim=-1)/nu[:,None].clamp_min(1e-12)
     return error,mass
    targeterror,targetmass=metrics(target)
    def proposal(method,factor):
     if method=='v2_cti_r4':return k.online(sketch,nu,mandatory,parameters[method]*factor)
     if method=='v2_cti_length_r4':return k.online(sketch,nu,mandatory,parameters[method]*256/length*factor)
     if method=='v2_cti_cgate_r4':return k.online(sketch,nu,mandatory,parameters[method]*factor,w)
     if method=='blasst_cti_r4':return k.online(full,nu,mandatory,parameters[method]+math.log(factor)-math.log(length),value=False)
     if method=='cumulative_d512_r4':return k.cumulative(full,nu,mandatory,parameters[method]*factor)
    for method in c.ARMS[4:]:
     masks=[proposal(method,f) for f in [.125,.25,.5,1.,2.,4.,8.]];counts=torch.stack([mask.sum(-1) for mask in masks]);choice=(counts-targetcounts).abs().argmin(0)
     match=torch.stack([masks[int(choice[i])][i] for i in range(u)]);exact=match.sum(-1)==targetcounts;nontrivial=exact&(targetcounts>mandatory.sum())&(targetcounts<jt)
     error,mass=metrics(match);naturalerror,naturalmass=metrics(masks[3]);selectedrows=valid&nontrivial[:,None]
     rec=dict(suite=suite,path_arm=arm,event=entry['event'],method=method,length=length,units=u,exact_units=int(exact.sum()),nontrivial_exact_units=int(nontrivial.sum()),
        current_is_refresh=raw['current_is_refresh'],mask_age=raw['mask_age'],
        natural_kept=int(masks[3].sum()),mass_reference_kept=int(target.sum()),natural_error_mean=float(naturalerror[valid].mean()),natural_mass_mean=float(naturalmass[valid].mean()),
        reference_error_mean=float(targeterror[valid].mean()),reference_mass_mean=float(targetmass[valid].mean()))
     if selectedrows.any():rec.update(matched_error=float(error[selectedrows].mean()),matched_reference_error=float(targeterror[selectedrows].mean()),matched_error_p95=float(error[selectedrows].quantile(.95)),matched_error_max=float(error[selectedrows].max()),matched_mass=float(mass[selectedrows].mean()),matched_reference_mass=float(targetmass[selectedrows].mean()),matched_iou=float(((match&target).sum(-1)[nontrivial]/(match|target).sum(-1)[nontrivial]).float().mean()))
     if raw['held_mask'] is not None:
      held=raw['held_mask'].cuda();he,hm=metrics(held);rec.update(actual_held_error=float(he[valid].mean()),actual_held_kept=int(held.sum()))
     c.append(out/'records.jsonl',rec)
    states+=1
 c.write(out/'final_complete.json',dict(status='complete_operator_diagnostic',native_states=states,source_sha256=c.sha(Path(__file__)),no_model_forwards=True,accuracy_used=False,limitations='Count-match coverage conditional; thresholds diagnostic only; dense routes lack QKV captures; no inference to task accuracy'))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.root.resolve(),x.out.resolve())
