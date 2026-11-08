"""Matched KV staging plus qualified refresh/FA4 reuse/C-gate schedule pilot."""
import argparse,json,os,subprocess,sys,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import llada_value_native as base
from scripts import llada_value_native_v2 as runner
from scripts import llada_value_reserved as reserved
from scripts.gpu_reservation import environment
from scripts.llada_value_native import local,read,rows,write,append,sha,modules
ARMS=['allkept_fa4','dense_flash','online_allkept','online_v2_cti','online_cgate']
def sources():
    p=reserved.sources();p['fast_native']=Path(__file__)
    for n in ('llada_value_runtime_fast','llada_value_fa4_split','llada_value_cgate','llada_value_kv_pool'):
        p[n]=ROOT/'experiments/numerical_qk_reuse'/f'{n}.py'
    p['fast_gate']=ROOT/'scripts/llada_value_fast_gate.py';p['fast_queue']=ROOT/'scripts/llada_value_fast_queue.py'
    return p
def verify(root):
    p=read(root/'protocol.json');assert p['source_sha256']=={k:sha(v) for k,v in sources().items()},'source drift'
    for s,d in p['inputs'].items():assert sha(root/'private/data'/f'{s}.json')==d
    for n,r in p['model_files'].items():
        t=(root/'private/models/llada22'/n).stat();assert [t.st_size,t.st_mtime_ns]==r['stat']
    for path,digest in p['operator_qualification'].items():assert sha(ROOT/path)==digest
    environment(ROOT/p['reservation']['root']);return p
def prepare(root,previous):
    old=reserved.verify(previous);root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir()
    for n in ('models','compat','source','data'):(root/'private'/n).symlink_to((previous/'private'/n).resolve(),target_is_directory=True)
    for n in ('capture','native_states'):
        (root/n).mkdir();(root/n/'attempt001').symlink_to((previous/n/'attempt001').resolve(),target_is_directory=True)
    records=['results/llada_value_kernel_20261107/followups/attempt001/cgate_bitwise/attempt001/receipt.json','results/llada_value_kernel_20261107/followups/attempt001/fa4_held/attempt001/receipt.json','results/llada_value_kernel_20261107/qualification/attempt006/receipt.json']
    assert all(read(ROOT/r)['status']=='pass' for r in records)
    p=dict(old,arms=ARMS,source_sha256={k:sha(v) for k,v in sources().items()},source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),operator_qualification={n:sha(ROOT/n) for n in records},runtime='all arms byte-preserving KV pool; original dense prefill/commit; value arms exact refresh, compact FA4 split held, fused native C-gate observations',optimized_allkept_arm='online_allkept uses the new refresh/held consumers at threshold0; exposes output reduction changes',quality_scope='six previously examined questions, seed42, official original caps, no full benchmark claim',promotion_gate='CUDA KV byte-identity then exact all-kept native replay against capture before remaining arms',parent_family=str(previous.relative_to(ROOT)))
    write(root/'protocol.json',p);verify(root)
class Audits:
    def __init__(self,parts):self.parts=parts
    def finish_audit(self):return {k:p.finish_audit() if hasattr(p,'finish_audit') else dict(p.audit) for k,p in self.parts.items()}
def harness(root,arm):
    p=verify(root);os.environ.update(HF_MODULES_CACHE=str(root/'private/hf_modules'),TRITON_CACHE_DIR=str(root/'private/triton_cache'))
    attention,worker,cti=modules('llada22');import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    gated='cgate' in arm;h=worker.ModelHarness(root,'llada22').load(install=not gated)
    if gated:local('multi_model_followup_runtime').install_cgate(h,attention,local('multi_model_followup_selectors'))
    else:attention.online_cuda=cti.current_tile_cuda
    h.runtime.arm='dense_native' if arm=='dense_flash' else 'allkept_fa4' if arm=='allkept_fa4' else 'value_v2_gaussian32_reuse_r4'
    pool=local('llada_value_kv_pool').install(h)
    opt=local('llada_value_runtime_fast').OnlineRuntime(h,root/'private/owned_source',attention.v27_fa4,pool=pool) if arm.startswith('online') else Audits({'kv_pool':pool})
    if arm=='online_allkept':h.runtime.threshold=0.
    return h,worker,attention,opt
def benchmark(root,arm):
    verify(root);runner.verify=verify;base.verify=verify;base.harness=harness
    runner.benchmark(root,arm)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','benchmark']);a.add_argument('root',type=Path);a.add_argument('--previous',type=Path);a.add_argument('--arm',choices=ARMS);x=a.parse_args();root=x.root.resolve()
    if x.mode=='prepare':prepare(root,x.previous.resolve())
    else:benchmark(root,x.arm)
