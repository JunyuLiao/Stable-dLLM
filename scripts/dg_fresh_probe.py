"""Fresh native-only source/input binding and unscored qualification probe."""
import os
os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='fork',TOKENIZERS_PARALLELISM='false')
import argparse,hashlib,json,sys,time,random
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.gpu_reservation import environment

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')

def main(root,mode):
 os.environ.update(environment(root.parent/'reservation/attempt001'));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
 from experiments.diffusiongemma_fresh_20261113 import native
 import torch
 from vllm import SamplingParams
 leaf=root/'qualification'/('native_'+mode.lower())/'attempt001';leaf.mkdir(parents=True,exist_ok=False);(leaf/'private').mkdir()
 native.STATE['private']=leaf/'private';receipt=native.install(True)
 llm=native.build(mode);pool=ROOT/'results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma/aime26/aime26_generation_manifest.json'
 rows=json.loads(pool.read_text());tokens=rows[0]['prompt_tokens']
 for repeat in range(2):
  random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
  native.STATE.update(active=True,calls=[],capture=False)
  start=time.time();out=llm.generate([{'prompt_token_ids':tokens}],SamplingParams(max_tokens=256,temperature=1.),use_tqdm=False)[0]
  torch.cuda.synchronize();native.STATE['active']=False
  raw=out.outputs[0];record=dict(repeat=repeat,output_sha256=hashlib.sha256(json.dumps(list(raw.token_ids)).encode()).hexdigest(),output_tokens=len(raw.token_ids),finish_reason=raw.finish_reason,calls=native.STATE['calls'],wall_seconds=time.time()-start)
  write(leaf/f'repeat{repeat:03}.json',record)
  write(leaf/'private'/f'generation{repeat:03}.json',dict(tokens=list(raw.token_ids),text=raw.text))
 write(leaf/'receipt.json',dict(receipt,geometry=native.STATE['geometry'],model_config=llm.llm_engine.vllm_config.to_json_string() if hasattr(llm.llm_engine.vllm_config,'to_json_string') else str(llm.llm_engine.vllm_config)))
 write(leaf/'final_complete.json',dict(status='complete',mode=mode,native_probe_only=True,accuracy_used=False))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('--mode',default='PIECEWISE');x=a.parse_args();main(x.root.resolve(),x.mode)
