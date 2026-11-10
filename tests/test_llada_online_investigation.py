import math
from types import SimpleNamespace
import torch
from experiments.numerical_qk_reuse.llada_online_investigation import online_reference,cumulative_reference


def make(mu,lm=None):
    mu=torch.as_tensor(mu,dtype=torch.float32)
    if mu.ndim==2:mu=mu[None,:,None,:]
    lm=torch.zeros(mu.shape[:3]) if lm is None else lm
    return SimpleNamespace(mean=mu,log_mass=lm,nu=torch.ones(mu.shape[0],mu.shape[2]),invalid=torch.zeros_like(lm,dtype=torch.bool))


def test_full128_online_sees_direction_outside_sketch():
    mu=torch.zeros(3,128);mu[0,127]=3
    a=online_reference(make(mu),.2)[0]
    b=online_reference(make(mu[:,:32]),.2)[0]
    assert a[0,0] and not b[0,0]


def test_bound_matches_signed_identity_and_conservatively_bounds_error():
    torch.manual_seed(5)
    for epsilon in (.01,.2,1.,10.):
        s=make(torch.randn(2,8,3,128));s.log_mass=torch.randn(2,8,3)
        keep,a=cumulative_reference(s,epsilon);p=a['probability'];o=a['output']
        kept=(p*keep[...,None]);actual=(kept[...,None]*s.mean).sum(1)/kept.sum(1)[...,None]
        mass=(p*~keep[...,None]).sum(1)
        residual=(p[...,None]*(s.mean-o[:,None])*~keep[...,None,None]).sum(1)
        torch.testing.assert_close(actual-o,-residual/(1-mass)[...,None],rtol=2e-5,atol=2e-6)
        bound=(p*(s.mean-o[:,None]).norm(dim=-1)*~keep[...,None]).sum(1)/(1-mass)
        assert ((actual-o).norm(dim=-1)<=bound+2e-5).all()
        assert keep[:,-1].all()


def test_zero_residual_and_ties_and_padding():
    s=make(torch.zeros(1,3,2,128));s.log_mass[:,:,1]=-math.inf
    k,_=cumulative_reference(s,.1)
    assert k.tolist()==[[False,False,True]]
    assert cumulative_reference(s,0.)[0].all()
    s.invalid[0,0,0]=True
    assert cumulative_reference(s,1e6)[0].all()


def test_translation_invariance_of_difference_and_centered_scale():
    torch.manual_seed(8);v=torch.randn(20,128);shift=torch.ones(128)*10
    a=(v-v.mean(0)).square().sum(-1).mean().sqrt()
    b=(v+shift-(v+shift).mean(0)).square().sum(-1).mean().sqrt()
    torch.testing.assert_close(a,b)
    assert (v+shift).square().sum(-1).mean().sqrt()>v.square().sum(-1).mean().sqrt()
