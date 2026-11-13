"""Independent tests from the new mathematical contract, CPU only."""
import math
import torch
from experiments.diffusiongemma_fresh_20261113.reference import mandatory_tiles,statistics,select,Gate


def test_current_support_geometry():
    assert mandatory_tiles(512,256,512).nonzero().flatten().tolist()==[4,5,6,7]
    assert mandatory_tiles(443,187,443).nonzero().flatten().tolist()==[2,3,4,5,6]
    assert mandatory_tiles(69,65,69).tolist()==[False,True]


def test_all_mandatory_initialized_before_prefix():
    lm=torch.zeros(1,4,2);mu=torch.tensor([[[[0.],[0.]],[[5.],[5.]],[[1.],[1.]],[[3.],[3.]]]])
    maximum=lm.clone();mandatory=torch.tensor([False,False,True,True])
    # Current state is2, so zero-valued first prefix rho=2/3. Threshold.7 skips it.
    got=select(lm,mu,maximum,torch.ones(1),mandatory,'v2',.7)
    assert got.tolist()==[[False,True,True,True]]


def test_ordered_max_ties_and_aggressive_lambda():
    mx=torch.tensor([[[0.,0.],[2.,2.],[1.,1.],[0.,0.]]]);lm=mx.clone();mu=torch.zeros(1,4,2,1);m=torch.tensor([False,False,False,True])
    assert select(lm,mu,mx,torch.ones(1),m,'blasst',0.).tolist()==[[True,True,False,True]]
    assert select(lm,mu,mx,torch.ones(1),m,'blasst',1.).tolist()==[[False,True,False,True]]
    assert select(lm,mu,mx,torch.ones(1),m,'blasst',-2.).all()


def test_mass_ties_and_mandatory_budget_floor():
    lm=torch.zeros(2,5,3);mu=torch.zeros(2,5,3,1);m=torch.tensor([False,False,False,True,True])
    assert select(lm,mu,lm,torch.ones(2),m,'mass').tolist()==[[True,False,False,True,True]]*2
    m[:]=True;assert select(lm,mu,lm,torch.ones(2),m,'mass').all()


def test_cumulative_identity_bound_and_future_counterexample():
    g=torch.Generator().manual_seed(193)
    for case in range(12):
        q=torch.randn(5,4,512,generator=g);k=torch.randn(193,2,512,generator=g);v=torch.randn(193,2,512,generator=g)
        lm,mu,mx,nu=statistics(q,k,v,.04);m=mandatory_tiles(193,170,193)
        keep=select(lm,mu,mx,nu,m,'bound',.5)
        p=(lm-torch.logsumexp(lm,1,keepdim=True)).exp();dense=(p[...,None]*mu).sum(1)
        mass=(p*keep[...,None]).sum(1);out=(p[...,None]*keep[...,None,None]*mu).sum(1)/mass[...,None]
        signed=-(p[...,None]*(~keep)[...,None,None]*(mu-dense[:,None])).sum(1)/mass[...,None]
        assert torch.allclose(out-dense,signed,atol=2e-12,rtol=2e-12)
        bound=(p*(~keep)[...,None]*(mu-dense[:,None]).norm(dim=-1)).sum(1)/mass
        assert ((out-dense).norm(dim=-1)<=bound+2e-12).all()
    assert (torch.tensor([0.,0.,3.]).mean()-torch.tensor([0.,3.]).mean()).abs()==.5


def test_missing_current_support_padding_and_bad_values():
    lm=torch.zeros(1,3,2);lm[:,-1,0]=-math.inf;lm[:,:,1]=-math.inf
    mu=torch.zeros(1,3,2,2);m=torch.tensor([False,False,True])
    got=select(lm,mu,lm,torch.ones(1),m,'v2',100.)
    assert got[0,0] # first valid prefix required for row0.
    mu[0,0,0,0]=math.nan
    assert select(lm,mu,lm,torch.ones(1),m,'v2',100.).tolist()==[[True,True,False]]


def test_prior_gate_history_reset_and_flip():
    gate=Gate();assert torch.equal(gate.weights(3),torch.full((3,),4.))
    gate.observe(torch.tensor([1,2,3]),torch.tensor([1.,.5,.9]),torch.tensor([True,False,True]))
    w=gate.weights(3);assert w[0]<w[2]<w[1] and w[1]==4.
    gate.observe(torch.tensor([9,2,3]),torch.tensor([1.,1.,1.]),torch.ones(3,dtype=torch.bool))
    assert gate.r[0]==0 and gate.weights(3)[0]==4.
    gate.clear();assert (gate.weights(3)==4).all()
