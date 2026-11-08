"""Exact-summary prefetch sweep; no model generation or threshold choices."""
import argparse,json,os,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local,read,write,sha,append,THRESHOLDS
def main(root,capture):
    root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir();os.environ['TRITON_CACHE_DIR']=str(root/'private/cache')
    import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    new=local('llada_value_mass_prefetch');old=local('llada_value_eta')
    pins={str(p.relative_to(ROOT)):sha(p) for p in [Path(new.__file__),Path(old.__file__),Path(__file__),ROOT/'experiments/numerical_qk_reuse/llada_value_window.py']}
    write(root/'protocol.json',{'sources':pins,'scope':'exact sequential mass recurrence IO sweep; fixed private native tensors','capture_sha256':sha(capture/'private/frame0013.pt'),'prefetch':[1,4,8,16,32],'mass_rows':[4,16,32]})
    d=torch.load(capture/'private/frame0013.pt',weights_only=False);q,k,v,w=[d[n].cuda() for n in ('q','k','v','weight')]
    hk=k.shape[1];nk=k.shape[2];jt=(nk+63)//64
    matrix=(torch.randn(hk,128,32,generator=torch.Generator().manual_seed(1729))/32**.5).cuda()
    z=(v[0].float()@matrix)[None];nu=v[0].float().square().sum(-1).mean(-1).sqrt();tau=THRESHOLDS['cgate']['ruler128k']
    baseline=old.Window(q,k);expected=baseline(q,k,v,z,nu,128**-.5,tau,w);mask=expected[1].clone();state=expected[2].clone();mass=expected[3].clone()
    def timing(fn):
        fn();g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):fn()
        times=[]
        for repeat in range(3):
            b,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);b.record()
            for i in range(10):g.replay()
            e.record();e.synchronize();times.append(b.elapsed_time(e)*100)
        return statistics.median(times)
    records=[]
    try:
        for rows in (4,16,32):
            for prefetch in (1,4,8,16,32):
                engine=new.window(q,k,prefetch=prefetch,mass_rows=rows)
                def call():return engine(q,k,v,z,nu,128**-.5,tau,w)
                r=call();assert torch.equal(r[1],mask) and torch.equal(r[3],mass) and torch.equal(r[2],state),('arithmetic changed',rows,prefetch)
                us=timing(call);record={'mass_rows':rows,'prefetch':prefetch,'keys':nk,'core_graph_us':us,'mask_state_mass_exact':True};records.append(record);append(root/'records.jsonl',record);print(json.dumps(record),flush=True)
        assert pins=={p:sha(ROOT/p) for p in pins},'source drift'
        write(root/'receipt.json',{'status':'pass','records':records,'baseline_graph_us':timing(lambda:baseline(q,k,v,z,nu,128**-.5,tau,w))})
    except BaseException as e:write(root/'failed.json',{'error':str(e),'completed':len(records)});raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('capture',type=Path);x=p.parse_args();main(x.root.resolve(),x.capture.resolve())
