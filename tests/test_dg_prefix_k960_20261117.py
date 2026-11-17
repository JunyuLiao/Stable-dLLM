import math
from types import SimpleNamespace
import torch
from experiments.diffusiongemma_prefix_k960_20261117.runtime import prefix_rank, Runtime, kernels


def oracle(lm, start, end, budget):
    # Scalar implementation: normalize independently per valid row, then rank.
    result = torch.zeros(lm.shape[:2], dtype=torch.bool)
    for u in range(len(lm)):
        scores = [0.] * lm.shape[1]
        valid = [bool(torch.isfinite(x).any()) for x in lm[u]]
        bad = bool((~torch.isfinite(lm[u]) & ~torch.isneginf(lm[u])).any())
        for row in range(lm.shape[-1]):
            xs = lm[u, :, row].double().tolist()
            xs_valid = [x for x in xs if math.isfinite(x)]
            if not xs_valid: continue
            peak = max(xs_valid)
            weights = [math.exp(x-peak) if math.isfinite(x) else 0. for x in xs]
            total = sum(weights)
            for j, w in enumerate(weights): scores[j] = max(scores[j], w / total)
        optional = [j for j in range(lm.shape[1]) if valid[j] and (j+1)*64 <= start]
        chosen = sorted(optional, key=lambda j: (-scores[j], j))[:budget//64]
        for j in range(lm.shape[1]):
            result[u,j] = valid[j] and (bad or j in chosen or (j*64 < end and (j+1)*64 > start))
    return result


def test_budgets_ties_geometry_padding():
    for budget in (128,960,1920):
        for start,n in ((0,256),(64,256),(128,256),(187,256),(2304,256),(2341,255),(65,4)):
            j=math.ceil((start+n)/64)
            lm=torch.zeros(3,j,128);lm[1,:,57:]=-math.inf;lm[2,:,:]=-math.inf
            s=SimpleNamespace(lm=lm)
            a=prefix_rank(s,start,start+n,budget)
            assert torch.equal(a,oracle(lm,start,start+n,budget))
            assert int(a[0].sum())==min(budget//64,start//64)+j-start//64


def test_invalid_statistics_fallback():
    lm=torch.zeros(3,40,128);lm[:,:,12:]=-math.inf;lm[0,1,1]=math.nan
    lm[1,3,0]=math.inf;lm[2,:,:]=-math.inf
    s=SimpleNamespace(lm=lm)
    assert torch.equal(prefix_rank(s,2304,2560,128),oracle(lm,2304,2560,128))
    assert s.fallback_units.tolist()==[True,True,False]


def test_lifecycle_accounting_and_geometry(monkeypatch):
    observed=[]
    monkeypatch.setattr(kernels,'gather',lambda cache,table,length,d:(torch.zeros(length,2,d),torch.zeros(length,2,d)))
    monkeypatch.setattr(kernels,'statistics',lambda q,k,v,scale:SimpleNamespace(lm=torch.zeros(32,math.ceil(len(k)/64),128)))
    monkeypatch.setattr(kernels,'make_lists',lambda mask:mask)
    def consume(q,k,v,mask,scale):
        observed.append(mask.clone());return torch.zeros_like(q)
    monkeypatch.setattr(kernels,'consume_lists',consume)
    for budget in (128,960,1920):
        observed.clear();rt=Runtime(f'mass_prefix_k{budget}_dense_refresh_r4');rt.reset(2304)
        impl=SimpleNamespace(head_size=512,num_heads=16,num_kv_heads=2,scale=1.,logits_soft_cap=None)
        meta=SimpleNamespace(num_actual_tokens=256,block_table=torch.zeros(1,1))
        q=torch.zeros(256,16,512);out=q.clone()
        for call in range(1,10):
            rt.before('denoise',2560,2304,256)
            for layer in (5,11,17,23,29):
                rt.attention(impl,SimpleNamespace(layer_name=f'model.layers.{layer}.attn'),q,None,None,None,meta,out)
        for call in range(9):
            for mask in observed[call*5:(call+1)*5]:
                assert int(mask.sum())==32*(40 if call%4==0 else budget//64+4)
        r=rt.finish();w=r['consumer_work']
        assert w['refresh']['kept']==3*5*32*40
        assert w['held']['kept']==6*5*32*(budget//64+4)
        assert w['selected_on_refresh']['kept']==3*5*32*(budget//64+4)
        assert r['fixed_prefix_budget']['normal_quota_violations']==0
        # Removing geometry on an otherwise held call forces full refresh.
        rt.maps.clear();rt.before('denoise',2560,2304,256)
        for layer in (5,11,17,23,29):
            rt.attention(impl,SimpleNamespace(layer_name=f'model.layers.{layer}.attn'),q,None,None,None,meta,out)
        assert rt.counts['geometry_refresh_layer_calls']==5
        rt.before('commit',2560,2304,256);rt.before('denoise',2816,2560,256)
        assert rt.call==1 and rt.canvas==2 and not rt.maps
        rt.reset(100);assert not rt.entries and not rt.selected_entries and not rt.maps
