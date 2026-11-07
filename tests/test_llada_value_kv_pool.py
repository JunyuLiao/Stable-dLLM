"""Byte identity and lifecycle contracts for staging the native cache."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch

path=Path(__file__).resolve().parents[1]/'experiments/numerical_qk_reuse/llada_value_kv_pool.py'
spec=importlib.util.spec_from_file_location('test_owned_pool',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def pair(n):
    return torch.randn(1,2,n,4),torch.randn(1,2,n,4)

def test_active_edit_commit_and_new_canvas_are_byte_exact():
    pool=module.Pool(64);h=SimpleNamespace(cache={},store_cache=True)
    initial=pair(5);pool(h,0,*initial)
    committed=tuple(x.clone() for x in initial);h.store_cache=False
    for length in (3,3,1,4):
        active=pair(length);actual=pool(h,0,*active)
        for got,old,new in zip(actual,committed,active):assert torch.equal(got,torch.cat((old,new),2))
        for got,old in zip(h.cache[0],committed):assert torch.equal(got,old)
    final=pair(2);h.store_cache=True;pool(h,0,*final)
    committed=tuple(torch.cat((a,b),2) for a,b in zip(committed,final))
    h.store_cache=False;active=pair(3)
    for got,old,new in zip(pool(h,0,*active),committed,active):assert torch.equal(got,torch.cat((old,new),2))
    assert pool.audit['prefix_resync_tokens']==0

def test_request_reset_hides_prior_request_storage():
    pool=module.Pool(64);h=SimpleNamespace(cache={},store_cache=True)
    pool(h,0,*pair(20));h.cache.clear();pool.reset_audit()
    prompt=pair(4);pool(h,0,*prompt);h.store_cache=False;active=pair(3)
    for got,old,new in zip(pool(h,0,*active),prompt,active):assert torch.equal(got,torch.cat((old,new),2))

def test_attaching_existing_prefix_resynchronizes_once():
    old=pair(5);h=SimpleNamespace(cache={0:old},store_cache=False);pool=module.Pool(64)
    active=pair(2)
    for got,a,b in zip(pool(h,0,*active),old,active):assert torch.equal(got,torch.cat((a,b),2))
    pool(h,0,*pair(3))
    assert pool.audit['prefix_resync_tokens']==5

def test_capacity_failure_does_not_change_committed_values():
    pool=module.Pool(8);h=SimpleNamespace(cache={},store_cache=True);initial=pair(5);pool(h,0,*initial)
    with pytest.raises(ValueError,match='capacity'):pool(h,0,*pair(4))
    for got,old in zip(h.cache[0],initial):assert torch.equal(got,old)
