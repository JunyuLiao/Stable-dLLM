"""Independent semantic gates for online CTI and conditional full PV."""
import math
import torch

from experiments.numerical_qk_reuse.v31_value_selectors import Stats
from experiments.numerical_qk_reuse.v2_current_tile_init import current_tile_reference
from experiments.numerical_qk_reuse.multi_model_followup_selectors import current_tile_cgate_reference


def stats(mass,means,valid=None):
    lm=torch.tensor(mass,dtype=torch.float32).log().reshape(1,-1,1)
    mu=torch.tensor(means,dtype=torch.float32).reshape(1,len(mass),1,-1)
    if valid is not None:lm[:,~torch.tensor(valid),:]=-math.inf
    return Stats(lm,mu,torch.ones((1,1)),torch.zeros_like(lm,dtype=torch.bool),len(mass),1,1)


def test_selector_surrogate_and_output_denominator_are_distinct():
    s=stats([1,1,1],[[0],[3],[0]])
    mandatory=torch.tensor([[False,False,True]])
    keep,state,lm,_=current_tile_reference(s,.5,mandatory)
    assert keep.tolist()==[[False,True,True]]
    assert math.isclose(state.item(),1,rel_tol=1e-6) and math.isclose(lm.exp().item(),3,rel_tol=1e-6)
    # Sparse full-dimensional output must normalize retained mass (two tiles).
    assert float((s.mean[0,:,0,0]*keep[0]).sum()/keep.sum())==1.5


def test_current_first_is_not_first_prefix_protection():
    s=stats([1,1],[[0],[0]])
    keep,*_=current_tile_reference(s,1.,torch.tensor([[False,True]]))
    assert keep.tolist()==[[False,True]]


def test_cgate_weight_applies_before_tile_admission_and_keeps_ties():
    s=stats([1,1],[[2],[0]]);mandatory=torch.tensor([[False,True]])
    plain=current_tile_cgate_reference(s,2.,mandatory,torch.ones((1,1)))[0]
    weighted=current_tile_cgate_reference(s,2.,mandatory,torch.full((1,1),2.))[0]
    assert plain.tolist()==[[False,True]] and weighted.tolist()==[[True,True]]


def test_convex_state_bound_certifies_only_safe_skips():
    g=torch.Generator().manual_seed(20261107)
    s=Stats(torch.randn((1,31,4),generator=g),torch.randn((1,31,4,32),generator=g),
            torch.ones((1,4)),torch.zeros((1,31,4),dtype=torch.bool),31,1,1)
    mandatory=torch.zeros((1,31),dtype=torch.bool);mandatory[:,-1]=True
    keep,*_=current_tile_reference(s,.25,mandatory)
    previous=torch.full((4,),-math.inf);normmax=torch.zeros(4)
    for j in [30,*range(30)]:
        combined=torch.logaddexp(previous,s.log_mass[0,j]);eta=(s.log_mass[0,j]-combined).exp()
        norm=s.mean[0,j].norm(dim=-1);normmax=torch.maximum(normmax,norm)
        if j!=30 and bool((eta*(norm+normmax)*1.0001<.25).all()):assert not keep[0,j]
        previous=combined
