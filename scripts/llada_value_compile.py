"""Compile new SM90 probes offline without opening a GPU context."""
import argparse,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import local,write,sha
def main(root):
    root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir();os.environ['TRITON_CACHE_DIR']=str(root/'private/cache')
    import torch,triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    eta=local('llada_value_eta');cg=local('llada_value_cgate');records=[]
    identities={'eta':sha(Path(eta.__file__)),'cgate':sha(Path(cg.__file__)),'runner':sha(Path(__file__))}
    def build(fn,pointers,constants,warps,types=None,**options):
        signature={n:'*fp32' if n in pointers else 'i32' for n in fn.arg_names}
        if types:signature.update(types)
        for name in constants:signature[name]='constexpr'
        code=triton.compile(ASTSource(fn,signature,constexprs=constants),target=GPUTarget('cuda',90,32),options={'num_warps':warps,**options})
        records.append({'kernel':fn.__name__,'shared':code.metadata.shared,'warps':warps,'constants':constants})
    build(eta._prepare,['Z','LM','MU','P','NORM'],{'N':32,'H':16,'HK':4,'QS0':128,'QS1':2048,'KS1':128,'WINDOW':256,'SCALE':128**-.5,'ROWMAJOR':True,'GROUP':4},8,{'Q':'*bf16','K':'*bf16','BAD':'*i1','TILEBAD':'*i1'})
    build(eta._mass,['LM','ETA','PREVIOUS'],{'N':32,'WINDOW':256,'ROWS':4},1)
    build(eta._admit,['MU','LM','ETA','NU','W','STATE'],{'N':32,'H':16,'HK':4,'WINDOW':256,'WEIGHTED':True,'ROWMAJOR':True},2,{'LOG_TAU':'fp32','BAD':'*i1','SUPPORT':'*i1','KEEP':'*i1'})
    for first in (False,True):
        build(cg._observe,['P','Q','R','U'],{'N':32,'B':32,'FIRST':first},1,{'TOP':'*i64','ACCEPT':'*i1','PREVIOUS':'*i64','COUNTERS':'*i32'},enable_fp_fusion=False)
    assert not torch.cuda.is_initialized(),'offline compile opened CUDA'
    assert identities=={'eta':sha(Path(eta.__file__)),'cgate':sha(Path(cg.__file__)),'runner':sha(Path(__file__))},'source drift'
    write(root/'receipt.json',{'status':'compiled_only','cuda_initialized':False,'not_runtime_correctness_evidence':True,'sources':identities,'records':records})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root)
