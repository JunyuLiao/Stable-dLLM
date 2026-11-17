"""Native partial-canvas sampler/observer output and RNG invariance gate."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment
from scripts.dg_longbench_qualify import sha,write


def main(root,reservation):
    root.mkdir(parents=True,exist_ok=False);os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import torch
    from vllm.model_executor.models import diffusion_gemma as dg
    from experiments.diffusiongemma_longbench_20261117.sampler import Gate,install
    native=dg._compiled_sample_step;gate=Gate();observations=[]
    def callback(a,t,p):
        values=gate.observe(a,t,p);observations.append({k:int(v) for k,v in values.items()})
    receipt=install(callback);observed=dg._compiled_sample_step;records=[]
    def state(n):
        device='cuda';zero=lambda shape,dtype=torch.int64:torch.zeros(shape,device=device,dtype=dtype)
        logits=torch.randn((256,32),device=device)*2;logits[n:]=0.
        return dict(logits=logits,decode_slots=zero((1,)),decode_idx=zero((1,)),all_slots=zero((1,)),valid_canvas_len=torch.tensor([n],device=device),
            canvas=zero((1,256)),argmax_canvas=zero((1,256)),step_tensor=zero((1,),torch.int32),is_encoder_phase=zero((1,),torch.bool),
            confident_tensor=zero((1,),torch.bool),sc_embeds=zero((1,256,16),torch.float32),embed_weight=torch.randn((32,16),device=device),
            normalizer=torch.tensor(4.,device=device),history=zero((1,1,256)),history_len_tensor=zero((1,),torch.int32),
            sampled=zero((1,256)),num_sampled=zero((1,),torch.int32),draft_tokens=zero((1,256)),
            max_denoising_steps=48.,t_min=.4,t_max=.8,confidence_threshold=.005,vocab_size=32,CL=256,ST=1,
            entropy_bound=.1,sc_vocab_start=0,sc_vocab_end=32,tp_size=1,tp_group_name='')
    try:
        for n in [1,65,128,255,256]:
            torch.manual_seed(738);a=state(n);b={k:v.clone() if isinstance(v,torch.Tensor) else v for k,v in a.items()}
            gate.clear();gate.bind(130000,n)
            for call in range(6):
                torch.manual_seed(830+call);out_a=native(**a);rng_a=torch.cuda.get_rng_state().clone()
                torch.manual_seed(830+call);out_b=observed(**b);rng_b=torch.cuda.get_rng_state().clone()
                torch.cuda.synchronize()
                assert torch.equal(out_a,out_b) and torch.equal(rng_a,rng_b)
                assert all(torch.equal(a[k],b[k]) for k in a if isinstance(a[k],torch.Tensor))
                assert gate.weights(n,'cuda').numel()==n
                assert observations[-1]['accepted']+observations[-1]['renoised']==n
            r=dict(real_rows=n,padded_rows=256,calls=6,native_outputs_all_state_tensors_and_RNG_exact=True,
                observer_history_rows=n,padding_excluded_from_counts=True,native_entropy_unchanged=True)
            records.append(r);print(json.dumps(r),flush=True)
        write(root/'receipt.json',dict(status='pass',cases=records,observer_ast_receipt=receipt,source_sha256=sha(Path(__file__))))
        write(root/'final_complete.json',dict(status='pass_native_partial_sampler_invariance',receipt_sha256=sha(root/'receipt.json')))
    except BaseException as e:
        write(root/'failure.json',dict(type=type(e).__name__,error=str(e)));raise


if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
