"""Verify native prefix cache contents and derived statistics during unscored smoke."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def instrument(runtime,root):
    import torch
    import re
    from experiments.diffusiongemma_longbench_20261117.derived_cache import LayerCache
    from experiments.diffusiongemma_longbench_20261117 import kernels
    original=LayerCache.update;records=[]
    def update(self,cache,table,length,current_start,canvas,bank=None):
        result=original(self,cache,table,length,current_start,canvas,bank)
        # First and later canvases, at two refreshes per canvas, all GLOBALs.
        if canvas<=3 and runtime.call in (1,5):
            kg,vg=kernels.gather(cache,table,length,512,with_value=self.v is not None)
            actual_k,actual_v,nu,start=result
            assert torch.equal(actual_k,kg),'cached native K mismatch'
            if self.v is not None:
                assert torch.equal(actual_v,vg),'cached native V mismatch'
                norm=vg.float().square().sum(-1).mean(0).sqrt()
                error=float(((norm-nu).abs()/norm.clamp_min(1e-12)).max())
                assert error<1.e-6,('native norm error',error)
            else:error=None
            if self.projected is not None:
                projected=torch.einsum('khd,hdr->khr',vg.float(),bank)
                projection_error=float((self.projected[:length]-projected).norm()/projected.norm().clamp_min(1e-12))
                assert projection_error<2.e-6,('native projection error',projection_error)
            else:projection_error=None
            r=dict(arm=runtime.arm,canvas=canvas,call=runtime.call,length=length,current_start=current_start,
                updated_from=start,native_K_exact=True,native_V_exact=self.v is not None,
                norm_relative_max=error,projection_relative_l2=projection_error)
            records.append(r)
            with (root/'cache_checks.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        return result
    LayerCache.update=update
    attention=runtime.attention;captured=set()
    def capture_attention(impl,layer,q,key,value,cache,metadata,output,*a,**kw):
        result=attention(impl,layer,q,key,value,cache,metadata,output,*a,**kw)
        index=int(re.search(r'layers\.(\d+)\.',layer.layer_name).group(1))
        if runtime.phase=='denoise' and runtime.canvas==1 and runtime.call==1 and index in runtime.derived_caches and index not in captured:
            derived=runtime.derived_caches[index];length=runtime.length;n=metadata.num_actual_tokens
            target=root/'private'/f'layer{index:02}_state.pt';target.parent.mkdir(exist_ok=True)
            torch.save(dict(q=q[:n].detach().cpu(),k=derived.k[:length].detach().cpu(),v=derived.v[:length].detach().cpu(),
                layer=index,scale=impl.scale,current_start=runtime.current_start,current_end=runtime.current_end),target)
            captured.add(index)
        return result
    runtime.attention=capture_attention
    return records


def main(root,reservation,binding):
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='fork',TOKENIZERS_PARALLELISM='false')
    from scripts.gpu_reservation import environment
    os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    from experiments.diffusiongemma_longbench_20261117 import runtime
    init=runtime.Runtime.__init__
    def constructor(self,*a,**kw):init(self,*a,**kw);instrument(self,root)
    runtime.Runtime.__init__=constructor
    from scripts.dg_longbench_methods_probe import main as smoke,PARAMETERS
    PARAMETERS.clear();PARAMETERS.update(v2_cti_r4=.003)
    smoke(root,reservation,binding)


if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())
