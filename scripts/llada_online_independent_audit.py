"""Independent mathematical/semantic audit of new selectors; CPU only."""
import argparse,json,math,hashlib
from pathlib import Path
from types import SimpleNamespace
import torch


def run(out):
    from scripts import llada_online_study as c
    k=c.local('llada_online_investigation');torch.set_num_threads(4)
    out.mkdir(parents=True,exist_ok=False);torch.manual_seed(20261110);checks=[]
    for case in range(40):
        h,jt,n,d=2,7,5,128
        mu=torch.randn(h,jt,n,d);lm=torch.randn(h,jt,n)
        if case%4==0:lm[:,:,4]=-math.inf
        if case%5==0:lm[:,-1,2]=-math.inf
        if case%6==0:mu[:]=2.
        if case%7==0:lm[:,0,:3]+=20.
        nu=torch.ones(h,n)
        s=SimpleNamespace(log_mass=lm,mean=mu,nu=nu,invalid=torch.zeros_like(lm,dtype=torch.bool))
        epsilon=(0.,.01,.2,2.)[case%4];keep,a=k.cumulative_reference(s,epsilon)
        # Independent softmax of concatenated constant-score tiles is equal to
        # softmax of tile log masses; no reuse of selector helper reductions.
        active=torch.isfinite(lm);p=torch.zeros_like(lm)
        for head in range(h):
            for row in range(n):
                good=active[head,:,row]
                if good.any():p[head,good,row]=lm[head,good,row].softmax(0)
        # Evaluate the algebraic identity in independent FP64. FP32 near-unit
        # omitted mass can amplify cancellation even on constant-valued rows.
        p32=p.clone();p=p.double();mu=mu.double()
        p=p/p.sum(1,keepdim=True).clamp_min(1e-30)
        dense=(p[...,None]*mu).sum(1);mass=(p*~keep[...,None]).sum(1)
        kept_mass=(p*keep[...,None]).sum(1);valid=active.any(1)
        masked=(p[...,None]*keep[...,None,None]*mu).sum(1)/kept_mass.clamp_min(1e-30)[...,None]
        residual=(p[...,None]*(mu-dense[:,None])*~keep[...,None,None]).sum(1)
        exact=-residual/(1-mass).clamp_min(1e-30)[...,None]
        cost=(p*(mu-dense[:,None]).norm(dim=-1)*~keep[...,None]).sum(1)
        bound=cost/(1-mass).clamp_min(1e-30)
        diff=(masked-dense).norm(dim=-1)
        torch.testing.assert_close((masked-dense)[valid],exact[valid],rtol=1e-8,atol=1e-9)
        assert (diff[valid]<=bound[valid]+1e-9).all()
        assert ((kept_mass>0)|~valid).all()
        # Constant-valued rows: every keep set should preserve output, including
        # near-unit omitted mass; roundoff tolerance audited rather than hidden.
        checks.append(dict(case=case,epsilon=epsilon,valid_rows=int(valid.sum()),
            signed_identity_max_abs=float(((masked-dense)-exact)[valid].abs().max()),
            bound_violation_max=float((diff-bound)[valid].clamp_min(0).max()),
            skipped=int((~keep).sum())))
    # Nonmonotone online masks and centered normalization have no optimality claim.
    text=Path('results/multi_model_value_20261030/attempt001/private/models/llada22/modeling_llada2_moe.py').read_text()
    assert 'blk[t2t_index] = x0[t2t_index]' in text and '_resample_to_escape_loop(' in text
    receipt=dict(status='pass',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cases=checks,value_dimensions=128,CPU_only=True,
        no_model_accuracy_inference=True,zero_and_near_unit_mass_padding_missing_current=True,
        independent_identity_reference='FP64 normalized tile probabilities; FP32 selector retained unchanged; native consumer gate still0.004',
        native_sampler_description='M2T plus T2T rewrites, loop escape, structural edits; not monotone unmasking only')
    with (out/'receipt.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);x=a.parse_args();run(x.out.resolve())
