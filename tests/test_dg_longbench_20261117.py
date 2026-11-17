"""Independent boundary/coordinate/budget checks for revision002."""
import math
from types import SimpleNamespace
import pytest
import torch
from experiments.diffusiongemma_longbench_20261117.sampler import Gate
from experiments.diffusiongemma_longbench_20261117.inputs import fit_prompt


@pytest.mark.parametrize('n',[1,65,128,255,256])
def test_partial_observer_excludes_padding(n):
    gate=Gate();gate.bind(187,n)
    accepted=torch.arange(256)%2==0;top=torch.arange(256);prob=torch.linspace(.1,.99,256)
    original=[x.clone() for x in (accepted,top,prob)]
    for _ in range(5):
        counts=gate.observe(accepted,top,prob)
        assert counts['accepted']+counts['renoised']==n
        assert gate.q.numel()==gate.r.numel()==gate.u.numel()==gate.top.numel()==n
        assert gate.weights(n,'cpu').shape==(n,)
    assert all(torch.equal(a,b) for a,b in zip((accepted,top,prob),original))
    gate.bind(188,n);assert (gate.weights(n,'cpu')==4).all()


def test_gate_matches_equations_and_resets_coordinates():
    g=Gate();g.bind(64,2)
    a=torch.tensor([True,False]);p=torch.tensor([1.,.75]);t=torch.tensor([9,8])
    g.observe(a,t,p)
    expected=1+3*(1-(1-torch.exp(-torch.tensor([1.,0.])/2.5))*(1-torch.tensor([.65,1.]))*(1-torch.tensor([0.,.5])))
    assert torch.equal(g.weights(2,'cpu'),expected)
    g.bind(64,2);assert g.q is not None
    g.bind(64,1);assert (g.weights(1,'cpu')==4).all()
    with pytest.raises(ValueError):g.observe(a[:0],t,p)


class Tokenizer:
    def apply_chat_template(self,messages,**kw):
        assert kw['enable_thinking'] is True and kw['add_generation_prompt'] is True
        return [999]+list(messages[0]['content'].encode())+[998]
    def encode(self,text,**kw):return list(text.encode())
    def decode(self,ids,**kw):return bytes(ids).decode()


def test_middle_truncation_intact_wrapper_and_reserve():
    ids,old,truncated=fit_prompt(Tokenizer(),'abcdefghijklmnopqrstuvwxyz',limit=25,cap=5,reserve=2)
    assert truncated and old==28 and len(ids)<=18
    assert ids[0]==999 and ids[-1]==998
    assert bytes(ids[1:-1]).decode().startswith('abcd')
    assert bytes(ids[1:-1]).decode().endswith('wxyz')


@pytest.mark.parametrize('jt,mandatory',[(1,[0]),(129,[127,128]),(140,[135,136,137,138,139]),(2048,[2043,2044,2045,2046,2047])])
def test_additional_mandatory_mass_ties(jt,mandatory):
    from experiments.diffusiongemma_longbench_20261117.kernels import mass_rank
    lm=torch.zeros(2,jt,128);lm[1,:,7:]=-math.inf
    m=torch.zeros(jt,dtype=torch.bool);m[mandatory]=True
    actual=mass_rank(SimpleNamespace(lm=lm),m)
    optional=[j for j in range(jt) if j not in mandatory]
    expected=torch.zeros_like(actual);expected[:,mandatory+optional[:128]]=True
    assert torch.equal(actual,expected)


def test_count_only_weighting_and_nonmonotone_search():
    from experiments.diffusiongemma_longbench_20261117.calibration import weighted_work,next_log_parameter,choose
    rows=[dict(length=category,eligible=100,kept=kept) for category,kept in [('short',10),('medium',20),('long',30)] for _ in range(2)]
    got=weighted_work(rows)
    assert got['weighted_eligible']==50300
    assert got['weighted_kept']==(180*10+215*20+108*30)
    rows[0]['accuracy']=1.
    with pytest.raises(ValueError):weighted_work(rows)
    values=[.2,.9,.8,.1,.7,.95,.3]
    points=[]
    for v in values:
        x=next_log_parameter(points,0.,.85);points.append(dict(log_parameter=x,sparsity=v))
    x=next_log_parameter(points,0.,.85)
    assert x not in {p['log_parameter'] for p in points}
    tied=[dict(sparsity=.75),dict(sparsity=1.)]
    assert choose(tied,.875) is tied[0] # deterministic equal-distance tie.


def test_clean_gate_math_and_native_lifecycle_match_audit():
    from experiments.diffusiongemma_longbench_20261117.runtime import Runtime
    audit=Runtime('v2_cti_cgate_r4');clean=Runtime('v2_cti_cgate_r4');clean.audit=False
    for phase,length,start,n in [('prefill',187,0,187),('denoise',315,187,128),('denoise',315,187,128),('commit',315,187,128),('denoise',443,315,128)]:
        audit.before(phase,length,start,n);clean.before(phase,length,start,n)
        assert (audit.canvas,audit.call,audit.phase)==(clean.canvas,clean.call,clean.phase)
        if phase=='denoise':
            a=torch.arange(256)%3==0;t=torch.arange(256);p=torch.linspace(.1,.99,256)
            audit.gate.observe(a,t,p);assert clean.gate.observe(a,t,p,count=False)=={}
            assert torch.equal(audit.gate.weights(n,'cpu'),clean.gate.weights(n,'cpu'))
    metrics=clean.finish()['counts']
    assert metrics==dict(N=3,C=2,committed_canvases=1)
