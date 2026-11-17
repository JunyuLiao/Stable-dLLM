"""Second scorer: independent joins/decoding/final-channel extraction, pinned official rule."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main(root,arm,out):
    out.mkdir(parents=True,exist_ok=False)
    load=lambda p:json.loads(p.read_text())
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    def save(name,data):
        with (out/name).open('x') as f:json.dump(data,f,indent=2);f.write('\n')
    protocol=load(root/'protocol.json');inputs=root/protocol['inputs'];manifest=load(inputs/'manifest.json')
    expected={r['id']:r for r in manifest};assert len(expected)==503
    gold=load(inputs/'private/gold.json');assert set(gold)==set(expected)
    from tokenizers import Tokenizer
    tokenizer_path=Path(protocol['model_path'])/'tokenizer.json';assert digest(tokenizer_path)==protocol['tokenizer_sha256']
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    official=ROOT/'reference/LongBench/pred.py';parsed=ast.parse(official.read_text())
    node=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='extract_answer')
    ns={'re':re};exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(official),'exec'),ns)
    verdict={};unparsed=missing_final=0
    for shard in range(protocol['shards']):
        leaf=root/'panels'/arm/'audit'/f'shard{shard+1:03}'/'attempt001'
        marker=load(leaf/'final_complete.json');assert digest(leaf/'records.jsonl')==marker['records_sha256']
        records={}
        for line in (leaf/'records.jsonl').read_text().splitlines():
            r=json.loads(line);assert r['id'] not in records;records[r['id']]=r
        found=set()
        for line in (leaf/'private/generations.jsonl').read_text().splitlines():
            r=json.loads(line);id_=r['id'];assert id_ in expected and id_ not in verdict and id_ in records
            assert records[id_]['input_sha256']==expected[id_]['input_sha256']
            assert hashlib.sha256(json.dumps(r['tokens']).encode()).hexdigest()==records[id_]['output_sha256']==r['output_sha256']
            assert len(r['tokens'])==records[id_]['T']
            canonical=tokenizer.decode(r['tokens'],skip_special_tokens=False)
            if '<channel|>' in canonical:
                final=canonical.rsplit('<channel|>',1)[1]
                cuts=[final.index(s) for s in ['<turn|>','<|endoftext|>','<eos>'] if s in final]
                if cuts:final=final[:min(cuts)]
                final=final.strip()
            else:final=''
            answer=ns['extract_answer'](final);verdict[id_]=answer==gold[id_]
            unparsed+=answer is None;missing_final+=not bool(final);found.add(id_)
        assert found==set(records)
    assert set(verdict)==set(expected)
    primary=load(root/'scoring'/arm/'attempt001/correctness.json')
    differences=[id_ for id_ in expected if primary[id_]!=verdict[id_]]
    save('correctness.json',verdict)
    save('receipt.json',dict(status='pass' if not differences else 'fail',arm=arm,requests=503,
        correct=sum(verdict.values()),differences=differences,unparsed=unparsed,no_final=missing_final,
        official_sha256=digest(official),tokenizer_sha256=digest(tokenizer_path),independent_join_and_final_channel_extraction=True))
    assert not differences,differences
    save('final_complete.json',dict(status='independent_all503_scores_agree',receipt_sha256=digest(out/'receipt.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('arm');p.add_argument('out',type=Path);a=p.parse_args()
    main(a.root.resolve(),a.arm,a.out.resolve())
