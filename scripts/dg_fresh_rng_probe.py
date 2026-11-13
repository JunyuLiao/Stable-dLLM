"""Native-only cross-process RNG/tensor fingerprints. No selector imports."""
import os
os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='fork',TOKENIZERS_PARALLELISM='false')
import sys,argparse,json,hashlib,time,random
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment

def main(base,out):
 os.environ.update(environment(base.parent/'reservation/attempt001'));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 import torch
 from experiments.diffusiongemma_fresh_20261113 import native
 from vllm.model_executor.models import diffusion_gemma as dg
 from vllm import SamplingParams
 out.mkdir(parents=True,exist_ok=False);(out/'private').mkdir()
 def digest(t):return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
 binding={'status':'frozen_before_model_load','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'native_source_sha256':hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),'mode':'PIECEWISE','cache_bytes':6*1024**3,'seed':42,'cap':256,'no_sparse_imports':True,'accuracy_used':False}
 (out/'binding.json').write_text(json.dumps(binding,indent=2)+'\n');native.install(False);traces=[];repeat=[-1]
 sample=dg._compiled_sample_step
 def sampled(*args,**kwargs):
  record=None
  if native.STATE.get('active') and not bool(args[8][args[1]][0]):
   record=dict(repeat=repeat[0],step=int(args[7][args[1]][0]),rng_before=digest(torch.cuda.get_rng_state()),
      input_canvas=digest(args[5][args[1]]),logits=digest(args[0]))
   if record['step']==0:
    torch.save(dict(logits=args[0].detach().cpu(),canvas=args[5][args[1]].detach().cpu(),rng=torch.cuda.get_rng_state().cpu()),out/'private'/f'r{repeat[0]}_step{len(traces):03}.pt')
  result=sample(*args,**kwargs)
  if record is not None:
   record.update(rng_after=digest(torch.cuda.get_rng_state()),output_canvas=digest(args[5][args[1]]),scaled_logits=digest(result))
   traces.append(record)
   with (out/'trace.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
  return result
 dg._compiled_sample_step=sampled
 llm=native.build('PIECEWISE');row=json.loads((ROOT/'results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma/aime26/aime26_generation_manifest.json').read_text())[0]
 for i in range(2):
  random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);repeat[0]=i;native.STATE.update(active=True,calls=[])
  initial=digest(torch.cuda.get_rng_state());result=llm.generate([{'prompt_token_ids':row['prompt_tokens']}],SamplingParams(max_tokens=256,temperature=1.),use_tqdm=False)[0].outputs[0]
  torch.cuda.synchronize();native.STATE['active']=False
  (out/f'repeat{i:03}.json').write_text(json.dumps(dict(output_sha256=hashlib.sha256(json.dumps(list(result.token_ids)).encode()).hexdigest(),T=len(result.token_ids),rng_initial=initial,calls=native.STATE['calls']),indent=2)+'\n')
  (out/'private'/f'generation{i:03}.json').write_text(json.dumps(dict(tokens=list(result.token_ids),text=result.text)))
 (out/'final_complete.json').write_text(json.dumps(dict(status='complete_native_rng_probe',requests=2,events=len(traces),accuracy_used=False))+'\n')

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.base.resolve(),x.out.resolve())
