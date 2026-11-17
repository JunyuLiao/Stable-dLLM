"""Original frozen short-control replays under the new owned MPS lease."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.update(VLLM_USE_V2_MODEL_RUNNER='1',VLLM_ENABLE_V1_MULTIPROCESSING='0',VLLM_WORKER_MULTIPROC_METHOD='fork',TOKENIZERS_PARALLELISM='false')
from scripts.gpu_reservation import environment
from scripts.dg_longbench_qualify import sha,write


def main(root,reservation,arm):
    root.mkdir(parents=True,exist_ok=False);os.environ.update(environment(reservation));os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    import numpy as np
    import torch
    from vllm import SamplingParams
    from experiments.diffusiongemma_fresh_20261113 import runtime,native
    old=ROOT/'results/diffusiongemma_fresh_methods_20261113/attempt004';p=json.loads((old/'protocol.json').read_text())
    for name,digest in p['sources'].items():assert sha(ROOT/name)==digest,('frozen source drift',name)
    expected=[r for path in (old/'panels/aime26'/arm/'attempt001').glob('runs/*/attempt001/records.jsonl')
        for r in [json.loads(l) for l in path.read_text().splitlines()] if r['id']=='aime26/01' and r['seed']==42]
    assert len(expected)==1;expected=expected[0]
    pool=ROOT/'results/current_tile_multimodel_20261103/attempt001/private/pools/diffusiongemma/aime26/aime26_generation_manifest.json'
    row=next(r for r in json.loads(pool.read_text()) if r['id']=='aime26/01')
    rt=runtime.Runtime(arm);integration=runtime.install(rt);write(root/'integration.json',integration)
    model=native.build('FULL' if arm=='dense_full_native_fix51994' else 'PIECEWISE')
    seed=int.from_bytes(hashlib.sha256(b'dg_fresh|aime26|aime26/01|42').digest()[:4],'big')%(2**31)
    try:
        for repeat in range(2):
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            rt.reset(len(row['prompt_tokens']));native.STATE.update(active=True,calls=[])
            result=model.generate([{'prompt_token_ids':row['prompt_tokens']}],SamplingParams(max_tokens=8192,temperature=1.),use_tqdm=False)[0].outputs[0]
            torch.cuda.synchronize();native.STATE['active']=False;metrics=rt.finish()
            output_sha=hashlib.sha256(json.dumps(list(result.token_ids)).encode()).hexdigest()
            assert output_sha==expected['output_sha256'] and len(result.token_ids)==expected['T'] and result.finish_reason==expected['finish_reason']
            assert metrics['counts']==expected['counts'],'historical count mismatch'
            write(root/f'repeat{repeat:03}.json',dict(arm=arm,id='aime26/01',seed=42,repeat=repeat,output_sha256=output_sha,T=len(result.token_ids),
                counts=metrics['counts'],historical_source_sha256=p['sources'],max_model_len=12288,thinking=True,cap=8192))
        write(root/'final_complete.json',dict(status='pass_original_frozen_control_output_and_all_counts',arm=arm,requests=2,
            source_protocol_sha256=sha(old/'protocol.json'),primary_requests=0))
    except BaseException as e:
        write(root/'failure.json',dict(type=type(e).__name__,error=str(e),primary_requests=0));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('reservation',type=Path);p.add_argument('arm',choices=['dense_full_native_fix51994','dense_piecewise_native','allkept_global_sparse_consumer']);a=p.parse_args()
    main(a.root.resolve(),a.reservation.resolve(),a.arm)
