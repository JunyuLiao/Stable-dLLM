"""Read-only native event observations; legacy C-gate arithmetic is preserved."""
import hashlib,json,types
from collections import Counter
import torch


class Observer:
    def __init__(self,gate=None,execution_reset=False):
        self.gate=gate;self.execution_reset=execution_reset;self.events=[];self.counts=Counter();self.enabled=True
        self.current={};self.prediction={};self.audit=[];self.first_difference=None

    def hook(self,site,x):
        if site=='pre':
            self.current=dict(old=x['old_block'].clone(),prompt=x['prompt_mask_block'].clone(),mask=x['mask_index'].clone(),
                              block_start=x['block_start'],step=x['step_id'])
        elif site=='prediction':
            self.prediction=dict(top=x['x0'].detach().clone(),p=x['p0'].detach().clone())
            if self.enabled:
                prob=x['block_logits'].float().softmax(-1);top2=prob.topk(2,dim=-1).values
                self.current['margin']=(top2[:,0]-top2[:,1]).detach()
        elif site=='planned':
            self.current['pre_loop']=x['old_block'].clone()
            self.current['planned']=x['old_block'].clone()
            self.current['planned'][x['mt2_index']]=x['x_s'][x['mt2_index']]
            self.current['planned'][x['t2t_index']]=x['x0'][x['t2t_index']]
        elif site=='executed':
            accepted=(~x['mask_index'])|x['mt2_index'];top=self.prediction['top'];p=self.prediction['p']
            executed=x['blk'].detach().clone();t2t=x['t2t_index'];loop=executed!=self.current['planned']
            old=self.current['old'];rewritten=t2t | loop
            if self.gate is not None:
                self.gate.observe(top,p,accepted)
                would_stable=rewritten.reshape(1,-1)&(self.gate.r>0)
                self.counts['rewritten_with_legacy_positive_stable_run']+=int(would_stable.sum())
                if self.execution_reset:self.gate.r.masked_fill_(would_stable,0.)
            self.counts.update(calls=1,live_rows=old.numel(),t2t=int(t2t.sum()),loop_replacements=int(loop.sum()),
                predicted_executed_disagreement=int(((executed!=top)&~self.current['prompt']).sum()),
                final_round=int(bool(x['final_round'])),m2t=int(x['mt2_index'].sum()),
                forced_m2t=int((x['mt2_index']&(p<=x['threshold'])).sum()))
            if self.enabled:
                event=dict(block_start=x['block_start'],step=x['step_id'],old=old.cpu().tolist(),
                    prompt=self.current['prompt'].cpu().tolist(),mask=x['mask_index'].cpu().tolist(),top=top.cpu().tolist(),
                    probability=p.cpu().tolist(),margin=self.current['margin'].cpu().tolist(),
                    m2t=x['mt2_index'].cpu().tolist(),t2t=t2t.cpu().tolist(),loop=loop.cpu().tolist(),
                    executed=executed.cpu().tolist(),final_round=bool(x['final_round']),
                    gate_weight=self.gate.weights.cpu().tolist() if self.gate is not None else None,
                    rng_sha256=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest())
                self.events.append(event)
        elif site=='post':
            if self.enabled:
                self.events[-1]['post']=x['x'][0,x['block_start']:x['block_end']].cpu().tolist()
                self.events[-1]['structural_changed']=self.events[-1]['post']!=self.events[-1]['executed']


def install(h,followup,gate=None,execution_reset=False):
    obs=Observer(gate,execution_reset)
    native=h.model._joint_decode_block.__func__
    observed,receipt=followup.add_observers(native,[
        ('new_mask_count = mask_index.sum().item() - original_mask_count','_native_observe("pre",locals())'),
        ('neg_inf = torch.full_like(p0, -float("inf"))','_native_observe("prediction",locals())'),
        ('is_original_mask_snapshot = list(is_original_mask)','_native_observe("planned",locals())'),
        ('seen_block_results.add(tuple(blk.tolist()))','_native_observe("executed",locals())'),
        ('x[0, block_start:block_end] = torch.tensor(edited_block, device=device, dtype=x.dtype)','_native_observe("post",locals())')],
        {'_native_observe':obs.hook})
    h.model._joint_decode_block=types.MethodType(observed,h.model)
    h.install();r=h.runtime
    reset,block,invalidate,begin=r.reset,r.block,r.invalidate,r.begin_forward
    def reset_request():
        reset();obs.events.clear();obs.counts.clear()
        if gate is not None:gate.audit={k:0 for k in gate.audit};gate.clear()
    def canvas(a,b):
        block(a,b)
        if gate is not None:gate.clear()
    def edited():
        invalidate()
        if gate is not None:gate.audit['structural_resets']+=1;gate.clear()
    def before():
        begin()
        if gate is not None:gate.begin(r.block_end-r.block_start,next(h.model.parameters()).device)
    r.reset,r.block,r.invalidate,r.begin_forward=reset_request,canvas,edited,before
    return obs,receipt
