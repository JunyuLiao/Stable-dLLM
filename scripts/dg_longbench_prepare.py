"""Prepare all503 frozen private inputs and prespecified development IDs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.diffusiongemma_longbench_20261117.inputs import fit_prompt,LIMIT,CAP,RESERVE
from experiments.diffusiongemma_longbench_20261117.native import MODEL

DATA=Path('/home/exouser/.cache/huggingface/hub/datasets--THUDM--LongBench-v2/snapshots/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9/data.json')
OFFICIAL=ROOT/'reference/LongBench'
PIN='2e00731f8d0bff23dc4325161044d0ed8af94c1e'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(data,f,indent=2);f.write('\n')


def main(root):
    root.mkdir(parents=True,exist_ok=False)
    assert sha(DATA)=='15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2'
    assert subprocess.check_output(['git','-C',str(OFFICIAL),'rev-parse','HEAD'],text=True).strip()==PIN
    for name in ['pred.py','result.py','prompts/0shot.txt']:
        assert (OFFICIAL/name).read_bytes()==subprocess.check_output(['git','-C',str(OFFICIAL),'show',f'{PIN}:{name}'])
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    data=json.loads(DATA.read_text());assert len(data)==503
    assert Counter(x['length'] for x in data)=={'short':180,'medium':215,'long':108}
    template=(OFFICIAL/'prompts/0shot.txt').read_text();manifest=[]
    for i,item in enumerate(data):
        text=template
        for key,field in [('DOC','context'),('Q','question'),('C_A','choice_A'),('C_B','choice_B'),('C_C','choice_C'),('C_D','choice_D')]:
            text=text.replace('$'+key+'$',item[field].strip())
        tokens,original,truncated=fit_prompt(tokenizer,text)
        row=dict(id=item['_id'],length=item['length'],difficulty=item['difficulty'],domain=item['domain'],
            sub_domain=item['sub_domain'],prompt_tokens=len(tokens),original_prompt_tokens=original,truncated=truncated,
            input_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),seed=42)
        write(root/'private/inputs'/f'{i:03}.json',dict(row,prompt_token_ids=tokens))
        manifest.append(dict(row,input_file=f'private/inputs/{i:03}.json'))
        if i%20==0:print(json.dumps(dict(prepared=i+1,truncated=sum(x['truncated'] for x in manifest))),flush=True)
    write(root/'private/gold.json',{x['_id']:x['answer'] for x in data})
    write(root/'manifest.json',manifest)
    calibration=[];latency=[]
    for category in ['short','medium','long']:
        rows=sorted([x for x in manifest if x['length']==category],key=lambda r:(r['original_prompt_tokens'],r['id']))
        calibration.extend(rows[(len(rows)*j)//3]['id'] for j in [1,2])
        latency.extend(rows[min(len(rows)-1,int((j+.5)*len(rows)/6))]['id'] for j in range(6))
    write(root/'development_ids.json',dict(calibration=calibration,latency=latency,
        selection='ordered original Gemma prompt token length then ID; floor n/3,2n/3; latency stratum mid-quantiles',
        count_only=True,accuracy_used=False,previously_examined_transductive=True))
    write(root/'receipt.json',dict(status='inputs_prepared_not_generation_qualified',requests=503,
        manifest_sha256=sha(root/'manifest.json'),development_ids_sha256=sha(root/'development_ids.json'),
        dataset_sha256=sha(DATA),official_pin=PIN,official_sources={f:sha(OFFICIAL/f) for f in ['pred.py','result.py','prompts/0shot.txt']},
        tokenizer_sha256=sha(Path(MODEL)/'tokenizer.json'),thinking=True,output_cap=CAP,context_limit=LIMIT,
        extra_headroom=RESERVE,prompt_ceiling=LIMIT-CAP-RESERVE,truncated=sum(x['truncated'] for x in manifest)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();main(a.root.resolve())
