"""Count-only same-state comparisons and actual weighted-risk voting rows."""
import argparse, math, time, types, os
from pathlib import Path
from scripts import llada_online_study as c


def prepare(base,out):
    out.mkdir(parents=True,exist_ok=False)
    cells=[dict(suite='aime26',arm='v2_cti_length',id='aime26/02')]
    cells += [dict(suite=s,arm='cgate_v2_cti',id=i) for s,ids in
              [('aime26',['aime26/06','aime26/16']),('humaneval',['humaneval/99','humaneval/110'])] for i in ids]
    c.write(out/'protocol.json',dict(status='frozen',source_sha256=c.sha(Path(__file__)),
        root_protocol_sha256=c.sha(base/'protocol.json'),cells=cells,seed=42,
        rules='first canvas calls1-4, first1K/4K/8K crossings, first nonuniform-history refresh >=256 keys; layers0/9/19',
        matched_target='BLASST per-head count; seven multiplicative thresholds; unmatched excluded from conditional comparison',
        held_target='actual held mask per-head count; same limited grid',
        accuracy_used=False,no_candidate_or_threshold_changes=True))


class Probe:
    def __init__(self,base,out,h,a,obs,kernels,suite):
        self.base,self.out,self.h,self.a,self.obs,self.kernels,self.suite=base,out,h,a,obs,kernels,suite
        self.cross=set();self.history=False;self.event=None;self.id=None

    def capture(self,a,q,k,v,layer,scale,actual,refresh,consumed):
        import torch
        n,nk=q.shape[2],k.shape[2];h=q.shape[1];jt=(nk+63)//64
        w=torch.ones((h,128),device=q.device)
        if self.obs.gate is not None:w[:,:n]=self.obs.gate.weights
        if layer==0:
            event=None
            if a.rt.counts['canvases']==1 and a.rt.call_in_block<=4:event='first'+str(a.rt.call_in_block)
            for boundary in [1024,4096,8192]:
                if nk>=boundary and boundary not in self.cross:
                    self.cross.add(boundary);event='cross'+str(boundary);break
            if refresh and nk>=256 and not self.history and float(w[:,:n].max()-w[:,:n].min())>1e-5:
                self.history=True;event='nonuniform_history'
            self.event=event
        if self.event is None or layer not in (0,9,19):return
        full=self.kernels.statistics(q,k,v.float(),scale)
        z,nu=a.rt.project(v,layer);sketch=a.attention.statistics_cuda(q,k,z,nu,scale,jt)
        mandatory=torch.zeros((h,jt),device=q.device,dtype=torch.bool);mandatory[:,-1]=True
        held=torch.zeros_like(mandatory);t=c.read(self.base/'protocol.json')['thresholds']
        bm=a.blasst.block_maxima(q,k,scale)
        target=a.selectors.blasst_cti_select(bm,t[self.suite+'/blasst_cti']-math.log(nk),mandatory)
        def propose(method,f):
            tau=t[self.suite+'/v2_cti']
            if method in ('length','retained','full128_length'):tau=t[self.suite+'/v2_cti_length']*256/nk
            if method=='retained':return a.refine.retained_cuda(sketch,tau*f,mandatory)[0]
            if method=='full128_length':return self.kernels.online(full,tau*f)[0]
            if method.startswith('gate'):
                weight=w if method=='gate_true' else (w[:,:n].mean(-1,keepdim=True).expand_as(w).contiguous() if method=='gate_scalar' else torch.cat((w[:,:n].roll(1,-1),w[:,n:]),-1))
                return a.selectors.current_tile_cgate_cuda(sketch,t[self.suite+'/cgate_v2_cti']*f,mandatory,held,weight)[0]
            return a.cti.current_tile_cuda(sketch,tau*f,True,mandatory,held,0.)[0]
        p=(full.log_mass-torch.logsumexp(full.log_mass,1,keepdim=True)).exp().masked_fill(~full.valid,0.)
        dense=(p[...,None]*full.mean).sum(1)
        def metrics(mask):
            mass=(p*mask[...,None]).sum(1)
            output=(p[...,None]*mask[...,None,None]*full.mean).sum(1)/mass.clamp_min(1e-30)[...,None]
            err=(output[:,:n]-dense[:,:n]).norm(dim=-1)/full.nu[:,:n].clamp_min(1e-12)
            return err,mass[:,:n]
        targeterr,targetmass=metrics(target)
        methods=['plain','length','retained','full128_length']+(['gate_true','gate_scalar','gate_permuted'] if self.obs.gate else [])
        for method in methods:
            masks=[propose(method,f) for f in (.125,.25,.5,1.,2.,4.,8.)]
            counts=torch.stack([m.sum(-1) for m in masks]);chosen=(counts-target.sum(-1)).abs().argmin(0)
            matched=torch.stack([masks[int(chosen[i])][i] for i in range(h)])
            exact=matched.sum(-1)==target.sum(-1);nontrivial=exact&(target.sum(-1)>1)&(target.sum(-1)<jt)
            err,mass=metrics(matched);rawerr,rawmass=metrics(masks[3])
            r=dict(id=self.id,suite=self.suite,arm=a.method_name,method=method,event=self.event,layer=layer,nk=nk,
                refresh=refresh,age=(a.rt.call_in_block-1)%4,heads=h,matched_heads=int(exact.sum()),nontrivial_matched_heads=int(nontrivial.sum()),
                raw_kept=int(masks[3].sum()),blasst_kept=int(target.sum()),raw_error=float(rawerr.mean()),raw_mass=float(rawmass.mean()),
                blasst_error=float(targeterr.mean()),blasst_mass=float(targetmass.mean()))
            if nontrivial.any():
                x,y=err[nontrivial],targeterr[nontrivial]
                r.update(matched_error=float(x.mean()),matched_blasst_error=float(y.mean()),matched_mass=float(mass[nontrivial].mean()),
                    matched_blasst_mass=float(targetmass[nontrivial].mean()),matched_error_p95=float(x.quantile(.95)),
                    matched_blasst_error_p95=float(y.quantile(.95)),better_heads=int((x.mean(-1)<y.mean(-1)-1e-9).sum()),
                    worse_heads=int((x.mean(-1)>y.mean(-1)+1e-9).sum()),nontrivial_iou=float(((matched&target).sum(-1)[nontrivial]/(matched|target).sum(-1)[nontrivial]).float().mean()))
            if actual is not None and not refresh and method in ('plain','length','gate_true'):
                idx=(counts-actual.sum(-1)).abs().argmin(0);fresh=torch.stack([masks[int(idx[i])][i] for i in range(h)])
                ok=(fresh.sum(-1)==actual.sum(-1))&(actual.sum(-1)>1)&(actual.sum(-1)<jt)
                fe,_=metrics(fresh);ae,_=metrics(actual)
                r.update(held_matched_heads=int(ok.sum()),held_error=float(ae[ok].mean()) if ok.any() else None,
                         fresh_matched_error=float(fe[ok].mean()) if ok.any() else None)
            c.append(self.out/'metrics.jsonl',r)
        if self.obs.gate is not None:
            # Reconstruct the very same sequential row-risk max, not max(weight).
            lm=sketch.log_mass[:,-1].clone();state=sketch.mean[:,-1].clone();vote=torch.zeros(n,device=q.device,dtype=torch.int64)
            keep=torch.zeros_like(mandatory);keep[:,-1]=True;changed_voter=0;valid_votes=0
            for j in range(jt-1):
                combined=torch.logaddexp(lm,sketch.log_mass[:,j]);eta=(sketch.log_mass[:,j]-combined).exp().masked_fill(~sketch.valid[:,j],0.)
                risk=eta*(sketch.mean[:,j]-state).norm(dim=-1)/sketch.nu.clamp_min(1e-12)
                risk=risk[:,:n];weighted=risk*w[:,:n];voter=weighted.argmax(-1);unweighted=risk.argmax(-1)
                active=weighted.max(-1).values>0
                vote.scatter_add_(0,voter[active],torch.ones_like(voter[active]));valid_votes+=int(active.sum())
                changed_voter+=int(((voter!=unweighted)&active).sum())
                take=weighted.max(-1).values>=t[self.suite+'/cgate_v2_cti'];keep[:,j]=take
                state=torch.where(take[:,None,None],(1-eta[...,None])*state+eta[...,None]*sketch.mean[:,j],state);lm=combined
            native=propose('gate_true',1.)
            assert torch.equal(keep,native),'independent row-vote recurrence must reproduce native mask'
            c.append(self.out/'voting.jsonl',dict(id=self.id,suite=self.suite,event=self.event,layer=layer,nk=nk,
                valid_votes=valid_votes,weighted_voter_changed=changed_voter,votes_per_row=vote.cpu().tolist(),
                weights_min=float(w[:,:n].min()),weights_max=float(w[:,:n].max()),mask_parity=True))


def run(base,out):
    import torch
    from scripts.gpu_reservation import environment
    p=c.verify(base);protocol=c.read(out/'protocol.json');assert protocol['source_sha256']==c.sha(Path(__file__))
    os.environ.update(environment(c.ROOT/p['reservation']));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    old=c.rows(c.REVIEW/'scored_records.jsonl');started=time.time()
    for arm in ['v2_cti_length','cgate_v2_cti']:
        h,worker,a,obs,receipt,kernels=c.harness(base,arm,False)
        for cell in [x for x in protocol['cells'] if x['arm']==arm]:
            suite=cell['suite'];probe=Probe(base,out,h,a,obs,kernels,suite);probe.id=cell['id'];a.snapshots=probe.capture
            row=next(r for r in c.read(base/'private/data/llada22'/f'{suite}.json') if r['id']==cell['id'])
            a.parameter=p['thresholds'][suite+'/'+arm];pub,private=c.generate(h,worker,a,obs,row,suite,42)
            ref=next(r for r in old if (r['suite'],r['arm'],r['id'],r['seed'])==(suite,arm,cell['id'],42))
            assert pub['output_sha256']==ref['output_sha256'] and pub['output_tokens']==ref['output_tokens']
            for f in ('denoising_forwards','canvases','eligible_tiles','kept_tiles'):assert pub['counts'][f]==ref['counts'][f]
            positions={x:dict(eligible=0,kept=0) for x in ('current','prompt_only','mixed_prompt_generated','generated_prefix')}
            for entry in a.entries:
                keep=entry['keep'];calls=sum(entry[x+'_calls'] for x in ('first','history','held'))
                for j in range(keep.shape[1]):
                    end=min((j+1)*64,entry['nk']);start=j*64
                    label=('current' if j==keep.shape[1]-1 else 'prompt_only' if end<=pub['prompt_tokens']
                           else 'mixed_prompt_generated' if start<pub['prompt_tokens'] else 'generated_prefix')
                    positions[label]['eligible']+=keep.shape[0]*calls;positions[label]['kept']+=int(keep[:,j].sum())*calls
            assert sum(x['eligible'] for x in positions.values())==pub['counts']['eligible_tiles']
            assert sum(x['kept'] for x in positions.values())==pub['counts']['kept_tiles']
            c.append(out/'positions.jsonl',dict(cell,positions=positions,scope='five replay requests only; not the full benchmark'))
            c.append(out/'replays.jsonl',dict(cell,output_sha256=pub['output_sha256'],historical_output_counts_exact=True))
        del h,a,obs,probe;import gc;gc.collect();torch.cuda.empty_cache()
    c.write(out/'final_complete.json',dict(status='complete',requests=len(protocol['cells']),protocol_sha256=c.sha(out/'protocol.json'),
        historical_replays_exact=True,worker_seconds=time.time()-started,accuracy_or_threshold_selection=False))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','run']);a.add_argument('base',type=Path);a.add_argument('out',type=Path)
    x=a.parse_args();(prepare if x.mode=='prepare' else run)(x.base.resolve(),x.out.resolve())
