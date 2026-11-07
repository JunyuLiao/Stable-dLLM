"""Properties enabling producer/consumer overlap, independent of CUDA code."""
import math
import torch
from experiments.numerical_qk_reuse.v31_value_selectors import Stats
from experiments.numerical_qk_reuse.v2_current_tile_init import current_tile_reference

def test_all_seen_mass_is_independent_of_admission_at_every_prefix():
    g=torch.Generator().manual_seed(20261107)
    lm=torch.randn(2,13,5,generator=g);mu=torch.randn(2,13,5,7,generator=g)
    lm[:,12,0]=-math.inf;lm[:,3,2]=-math.inf
    changed=False
    for length in range(1,13):
        index=[*range(length),12]
        s=Stats(lm[:,index],mu[:,index],torch.ones(2,5),torch.zeros(2,length+1,5,dtype=torch.bool),length+1,2,1)
        mandatory=torch.zeros(2,length+1,dtype=torch.bool);mandatory[:,-1]=True
        a=current_tile_reference(s,0.,mandatory);b=current_tile_reference(s,math.inf,mandatory)
        assert torch.equal(a[2],b[2])
        changed|=not torch.equal(a[0],b[0])
    assert changed

def test_future_statistics_cannot_change_an_earlier_admission():
    g=torch.Generator().manual_seed(20261107)
    lm=torch.randn(1,17,4,generator=g);mu=torch.randn(1,17,4,32,generator=g)
    s=Stats(lm,mu,torch.ones(1,4),torch.zeros(1,17,4,dtype=torch.bool),17,1,1)
    mandatory=torch.zeros(1,17,dtype=torch.bool);mandatory[:,-1]=True
    expected=current_tile_reference(s,.2,mandatory)[0]
    lm2=lm.clone();mu2=mu.clone();lm2[:,8:16]+=10;mu2[:,8:16]*=100
    altered=Stats(lm2,mu2,s.nu,s.invalid,s.prefix_tiles,s.heads,s.blocks)
    actual=current_tile_reference(altered,.2,mandatory)[0]
    assert torch.equal(expected[:,:8],actual[:,:8])
