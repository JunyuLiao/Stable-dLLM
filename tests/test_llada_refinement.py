import math
from types import SimpleNamespace
import torch
from experiments.numerical_qk_reuse.llada_refinement_selectors import reference,length_threshold,needs_refresh
from experiments.numerical_qk_reuse.multi_model_followup_selectors import blasst_cti_reference


def stats(means,masses=None):
    mu=torch.tensor(means,dtype=torch.float32).reshape(1,-1,1,1)
    lm=torch.zeros(mu.shape[:3]) if masses is None else torch.tensor(masses).log().reshape(mu.shape[:3])
    return SimpleNamespace(log_mass=lm,mean=mu,nu=torch.ones(1,1),invalid=torch.zeros_like(lm,dtype=torch.bool))


def test_retained_state_equals_final_masked_output_and_original_differs():
    s=stats([0,3,0]);m=torch.tensor([[False,False,True]])
    old=reference(s,.1,m,preserve=True)
    kept=reference(s,.1,m,preserve=False)
    assert old[0].tolist()==kept[0].tolist()==[[False,True,True]]
    assert abs(old[1].item()-1.)<1e-6
    assert abs(kept[1].item()-1.5)<1e-6
    assert abs(kept[2].exp().item()-2)<1e-6


def test_hybrid_zero_beta_recovers_blasst_and_tracks_retained_values():
    torch.manual_seed(14)
    s=stats([1,-1,3,2,0]);mx=torch.randn(1,5,1)
    m=torch.tensor([[False,False,False,False,True]])
    for theta in [-3.,0.,1.,4.]:
        out=reference(s,math.exp(theta),m,maxima=mx,hybrid_beta=0)
        assert torch.equal(out[0],blasst_cti_reference(mx,theta,m))
        weights=s.log_mass.exp()*out[0][...,None]
        expected=(weights[...,None]*s.mean).sum(1)/weights.sum(1)[...,None]
        torch.testing.assert_close(out[1],expected)


def test_hybrid_monotone_value_protection_for_same_preceding_state():
    m=torch.tensor([[False,True]]);mx=torch.tensor([[[-1.],[0.]]])
    a=reference(stats([0,0]),.5,m,maxima=mx)
    b=reference(stats([2,0]),.5,m,maxima=mx)
    assert not a[0][0,0] and b[0][0,0]


def test_retained_ties_and_missing_current_support_and_padding():
    s=stats([1,0]);m=torch.tensor([[False,True]])
    assert reference(s,.5,m,preserve=False)[0].all()
    s.log_mass[:,-1]=-math.inf
    assert reference(s,1e6,m,preserve=False)[0][0,0]
    s.log_mass[:]= -math.inf
    assert not reference(s,.1,m,preserve=False)[0].any()


def test_nonfinite_fail_closed():
    s=stats([1,0,2]);s.invalid[:,0]=True;m=torch.tensor([[False,False,True]])
    assert reference(s,1e6,m,preserve=False)[0].all()
    mx=torch.zeros_like(s.log_mass);mx[:,1]=math.nan
    assert reference(s,1e6,m,maxima=mx)[0].all()


def test_length_adaptation_and_early_history_refresh_reset():
    assert length_threshold(.2,512)==.1
    assert length_threshold(.2,128)==.4
    assert [i for i in range(1,10) if needs_refresh(i,i,i==1)]==[1,5,9]
    assert [i for i in range(1,10) if needs_refresh(i,i,i==1,True)]==[1,2,5,9]
    assert needs_refresh(7,1,True,True)
    assert needs_refresh(8,2,False,True)
