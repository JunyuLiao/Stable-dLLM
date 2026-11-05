from collections import Counter
from types import SimpleNamespace
import torch
from scripts.multimodel_followups import load_local,ROOT
from scripts.multimodel_followups_recovery import install_prefill_delegation


def test_cti_prefill_commit_delegate_to_pinned_base_without_super_closure():
    from experiments.numerical_qk_reuse.multi_model_attention import AttentionRuntime
    module=load_local('runtime_recovery_test',ROOT/'experiments/numerical_qk_reuse/multi_model_followup_runtime.py')
    blasst=load_local('blasst_recovery_test',ROOT/'experiments/numerical_qk_reuse/multi_model_blasst.py')
    selectors=load_local('selectors_recovery_test',ROOT/'experiments/numerical_qk_reuse/multi_model_followup_selectors.py')
    class Base:
        def __init__(self,arm):self.arm=arm;self.phase='prefill';self.maps={};self.counts=Counter()
        def attention(self,*args,**kwargs):return 'dense_'+self.phase
    Base.__module__=AttentionRuntime.__module__
    h=SimpleNamespace(runtime=Base('dense_native'));install_prefill_delegation(module)
    r=module.install_blasst(h,Base,blasst,selectors,True)
    assert r.attention(None,None,None,0,1.)=='dense_prefill'
    r.phase='commit';assert r.attention(None,None,None,0,1.)=='dense_commit'
