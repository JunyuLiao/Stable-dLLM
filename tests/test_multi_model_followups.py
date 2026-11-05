import math
import ast
import types
import importlib.util
from pathlib import Path
import torch
from experiments.numerical_qk_reuse.multi_model_followup_selectors import (
    blasst_cti_reference, blasst_cti_select, current_tile_cgate_reference)
from experiments.numerical_qk_reuse.multi_model_followup_runtime import NativeCgate, add_observer, add_observers
from experiments.numerical_qk_reuse.v31_value_selectors import Stats
from experiments.numerical_qk_reuse.v2_current_tile_init import current_tile_reference


def test_cti_can_skip_first_and_keeps_strict_tie():
    x = torch.tensor([[[0.], [1.], [1.]]])
    m = torch.tensor([[False, False, True]])
    assert blasst_cti_select(x, 0., m).tolist() == [[False, True, True]]
    assert blasst_cti_select(x, math.log(2.), m).tolist() == [[False, False, True]]
    assert blasst_cti_select(x, math.log(.25), m).all()


def test_cti_all_seen_maximum_updates_after_skip():
    x = torch.tensor([[[.5], [1.], [0.]]])
    m = torch.tensor([[False, False, True]])
    assert blasst_cti_select(x, .6, m).tolist() == [[False, False, True]]


def test_missing_current_row_support_keeps_first_prefix_for_that_row():
    x = torch.tensor([[[-math.inf, -math.inf], [0., 0.], [-math.inf, 1.]]])
    m = torch.tensor([[False, False, True]])
    assert blasst_cti_select(x, 100., m).tolist() == [[False, True, True]]


def test_multiple_current_tiles_padding_and_invalid_fail_closed():
    x = torch.tensor([[[1., -math.inf], [0., -math.inf], [2., -math.inf], [3., -math.inf]]])
    m = torch.tensor([[False, False, True, True]])
    assert blasst_cti_select(x, 10., m).tolist() == [[False, False, True, True]]
    x[0, 1, 0] = math.nan
    assert blasst_cti_select(x, 10., m).all()
    assert blasst_cti_reference(x, 10., m).all()


def test_cti_vectorized_and_independent_scan_agree():
    torch.manual_seed(42)
    x = torch.randn(4, 29, 128); x[:, :, 7:] = -math.inf
    x[0, -1, 2] = -math.inf; x[0, -2, 2] = -math.inf
    m = torch.zeros(4, 29, dtype=torch.bool); m[:, -2:] = True
    for theta in (-3., -1., 0., math.log(2.), 4.):
        assert torch.equal(blasst_cti_select(x, theta, m), blasst_cti_reference(x, theta, m))


def test_cgate_first_call_exact_native_recurrence_and_flip():
    g = NativeCgate()
    assert g.begin(3, 'cpu').eq(4).all()
    top = torch.tensor([[1, 2, 3]]); p = torch.tensor([[1., .75, .36]])
    accepted = torch.tensor([[True, False, True]])
    g.observe(top, p, accepted)
    torch.testing.assert_close(g.q, torch.tensor([[.65, 1., .65]]))
    torch.testing.assert_close(g.r, torch.tensor([[1., 0., 1.]]))
    expected = 1 + 3 * (1 - (1 - torch.exp(-g.r/2.5)) * (1-g.q) * (1-torch.sqrt(1-p)))
    torch.testing.assert_close(g.begin(3, 'cpu'), expected)
    g.observe(torch.tensor([[0, 2, 3]]), p, torch.ones_like(accepted))
    assert g.r.tolist() == [[0., 1., 2.]]
    g.clear(); assert g.begin(3, 'cpu').eq(4).all()


def test_weight_applies_per_row_before_query_aggregation_and_preserves_mass():
    lm = torch.zeros(1, 3, 2)
    mean = torch.tensor([[[[1.], [.1]], [[0.], [0.]], [[0.], [0.]]]])
    s = Stats(lm, mean, torch.ones(1, 2), torch.zeros_like(lm, dtype=torch.bool), 3, 1, 1)
    m = torch.tensor([[False, False, True]])
    a = current_tile_cgate_reference(s, .7, m, torch.tensor([[1., 4.]]))
    b = current_tile_cgate_reference(s, .7, m, torch.tensor([[4., 1.]]))
    assert not a[0][0, 0] and b[0][0, 0]
    torch.testing.assert_close(a[2], torch.full((1, 2), math.log(3)))
    plain = current_tile_cgate_reference(s, .1, m, torch.ones(1, 2))
    old = current_tile_reference(s, .1, m)
    for x, y in zip(plain[:3], old[:3]):
        torch.testing.assert_close(x, y)


def native_toy(x):
    y = torch.multinomial(x.softmax(-1), 1)
    return y


def test_observer_ast_and_rng_parity():
    observed = []
    f, receipt = add_observer(native_toy, 'y = torch.multinomial(x.softmax(-1), 1)',
                              '_observe(y)', {'_observe': lambda y: observed.append(y.clone())})
    x = torch.randn(4, 19)
    torch.manual_seed(42); a = native_toy(x); rng = torch.get_rng_state()
    torch.manual_seed(42); b = f(x)
    assert torch.equal(a, b) and torch.equal(rng, torch.get_rng_state())
    assert torch.equal(observed[0], a) and receipt['stripped_ast_identical']


def test_pinned_llada_native_observation_replay_cpu():
    """Exercise native M2T/T2T/loop-escape/edit code without loading weights."""
    path=Path('results/multi_model_value_20261030/attempt001/private/models/llada22/modeling_llada2_moe.py')
    tree=ast.parse(path.read_text()); cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and
        any(isinstance(n,ast.FunctionDef) and n.name=='_joint_decode_block' for n in x.body))
    names={'_get_num_transfer_tokens','_top_k_logits','_top_p_logits','_diffusion_sample',
           '_apply_edit_operations_with_tracking','_resample_to_escape_loop','_joint_decode_block'}
    body=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in names]
    assert {x.name for x in body}==names
    namespace={'torch':torch,'F':torch.nn.functional,'logger':types.SimpleNamespace(debug=lambda *a,**k:None,warning_once=lambda *a,**k:None)}
    toy=ast.ClassDef(name='NativeToy',bases=[],keywords=[],body=body,decorator_list=[])
    module=ast.fix_missing_locations(ast.Module(body=[toy],type_ignores=[]))
    exec(compile(module,str(path),'exec'),namespace); Toy=namespace['NativeToy']
    gate=NativeCgate();pending={}
    def capture(top,p):pending.update(top=top.clone(),p=p.clone())
    def observe(accepted):gate.observe(pending['top'],pending['p'],accepted)
    observed,receipt=add_observers(Toy._joint_decode_block,[
        ('neg_inf = torch.full_like(p0, -float("inf"))','_capture(x0,p0)'),
        ('seen_block_results.add(tuple(blk.tolist()))','_observe((~mask_index)|mt2_index)')],
        {'_capture':capture,'_observe':observe})
    def execute(function):
        model=Toy();calls=[]
        def forward(x,**kw):
            calls.append(x.clone());return types.SimpleNamespace(logits=torch.randn(1,x.shape[1],8))
        model.forward=forward;x=torch.zeros(1,4,dtype=torch.long)
        torch.manual_seed(31)
        function(model,x,0,4,None,None,0.,None,None,4,.5,0.,2,0,7,6,10)
        return x,calls,torch.get_rng_state()
    plain=execute(Toy._joint_decode_block);watched=execute(observed)
    assert torch.equal(plain[0],watched[0]) and torch.equal(plain[2],watched[2])
    assert len(plain[1])==len(watched[1])==gate.audit['completed_calls']
    assert all(torch.equal(a,b) for a,b in zip(plain[1],watched[1]))
    assert receipt['callbacks']==2 and receipt['stripped_ast_identical']


def test_pinned_trado_transfer_distribution_observation_replay_cpu():
    path=Path('results/multi_model_value_20261030/attempt001/private/source/SDAR_generate.py')
    spec=importlib.util.spec_from_file_location('native_sdar_cpu',path)
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    gate=NativeCgate();pending={}
    def capture(p,logits):
        top=logits.argmax(-1);probability=p.gather(-1,top[...,None]).squeeze(-1)
        pending.update(top=top.clone(),p=probability.clone())
    def observe(accepted):gate.observe(pending['top'],pending['p'],accepted)
    sampling,a=add_observer(native.sample_with_temperature_topk_topp,'assert probs.dim() == 2',
        '_capture(probs.reshape(*orig_shape,vocab_size),logits.reshape(*orig_shape,vocab_size))',{'_capture':capture})
    generation,b=add_observer(native.block_diffusion_generate,'cur_x[transfer_index] = x0[transfer_index]',
        '_observe((~mask_index)|transfer_index)',{'_observe':observe,'sample_with_temperature_topk_topp':sampling})
    class Model:
        device='cpu'
        def eval(self):return self
        def __call__(self,x,**kwargs):
            calls.append((x.clone(),kwargs['store_kv']))
            logits=torch.randn(*x.shape,8);logits[...,0]=-math.inf
            return types.SimpleNamespace(logits=logits)
    def execute(function):
        calls.clear();torch.manual_seed(29)
        result=function(Model(),{'input_ids':torch.tensor([[1,2,3]])},0,gen_length=8,
                        block_length=4,denoising_steps=4,confidence_threshold=.9)
        return result,[(a.clone(),b) for a,b in calls],torch.get_rng_state()
    calls=[];plain=execute(native.block_diffusion_generate);watched=execute(generation)
    assert torch.equal(plain[0],watched[0]) and torch.equal(plain[2],watched[2])
    assert len(plain[1])==len(watched[1])
    assert all(torch.equal(x[0],y[0]) and x[1]==y[1] for x,y in zip(plain[1],watched[1]))
    assert gate.audit['completed_calls']==sum(not store for x,store in calls)
    assert a['stripped_ast_identical'] and b['stripped_ast_identical']
