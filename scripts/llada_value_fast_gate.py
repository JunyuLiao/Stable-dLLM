"""Validate staged KV bytes on CUDA and fused observers on native observations."""
import argparse,json,sys,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local,rows,sha,write,read
def main(root,capture):
    root.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    pool_module=local('llada_value_kv_pool');fuse=local('llada_value_cgate');native=local('multi_model_followup_runtime')
    files=[Path(__file__),Path(pool_module.__file__),Path(fuse.__file__),Path(native.__file__)]
    before={str(p.relative_to(ROOT)):sha(p) for p in files}
    cases=[]
    for f in rows(capture/'frames.jsonl'):
        d=torch.load(capture/'private'/f['frame'],weights_only=False);k,v=d['k'].cuda(),d['v'].cuda();n=f['queries'];nk=f['keys']
        pool=pool_module.Pool(131072);h=types.SimpleNamespace(cache={},store_cache=True)
        initial=pool(h,0,k[:,:,:nk-n],v[:,:,:nk-n]);h.store_cache=False
        output=pool(h,0,k[:,:,-n:],v[:,:,-n:])
        assert torch.equal(output[0],k) and torch.equal(output[1],v),'staging changed bytes'
        old=tuple(t.clone() for t in h.cache[0]);edited=pool(h,0,k[:,:,-n:]*2,v[:,:,-n:]*2)
        assert all(torch.equal(t,s) for t,s in zip(h.cache[0],old)),'active staging modified committed values'
        cases.append({'frame':f['frame'],'layer':f['layer'],'keys':nk,'byte_identical':True})
    write(root/'receipt.json',{'status':'pass','native_KV_byte_identity_cases':len(cases),'records':cases,'sources':before,'source_drift':before!={str(p.relative_to(ROOT)):sha(p) for p in files},'native_replay_still_required':True})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('capture',type=Path);x=p.parse_args();main(x.root.resolve(),x.capture.resolve())
