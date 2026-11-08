"""Score completed HumanEval panels while frozen AIME generation continues."""
import argparse,hashlib,json
from pathlib import Path
from scripts import llada_refinement_campaign as c


def run(root,out):
    from scripts import v27_humaneval as he
    from scripts.multi_model_score import final_text
    from scripts.multimodel_followups_report import code_diagnostics,summarize
    from scripts.current_tile_campaign_report import contrasts
    p=c.verify(root);he.sandbox_preflight();out.mkdir(parents=True,exist_ok=False)
    data={r['id']:r for r in c.read(root/'private/data/llada22/humaneval.json')}
    scored={};summary={};inventory={}
    for arm in c.ARMS:
        leaf=root/'panels/humaneval'/arm/'attempt001'
        assert c.read(leaf/'final_complete.json')['status']=='complete'
        assert c.read(leaf/'protocol.json')['root_protocol_sha256']==c.sha(root/'protocol.json')
        records=[]
        for shard in sorted((leaf/'runs').glob('shard*/attempt001')):
            receipt=c.read(shard/'receipt.json');assert receipt['records_sha256']==c.sha(shard/'records.jsonl')
            inventory[str(shard.relative_to(root))]=c.sha(shard/'records.jsonl')
            public=c.rows(shard/'records.jsonl');raw=c.rows(shard/'private/generation.private.jsonl')
            assert len(public)==len(raw)==receipt['requests']
            for r,pr in zip(public,raw):
                for key in ('id','seed','output_sha256','counts','output_tokens','prompt_sha256','generation_cap'):assert r[key]==pr[key]
                assert hashlib.sha256(json.dumps(pr['tokens']).encode()).hexdigest()==r['output_sha256']
                row=data[r['id']];assert hashlib.sha256(row['prompt'].encode()).hexdigest()==r['prompt_sha256']
                assert r['seed']==42 and r['generation_cap']==1024
                code,detail=he.extract_code('<channel|>'+final_text(pr['text']),row['gold']['entry_point'])
                quality=float(he.run_test(he.program_for(row['gold'],code))[0]) if code else 0.
                record=dict(r,quality=quality,score_detail=detail,code_diagnostics=code_diagnostics(code,detail,row['gold']['entry_point']))
                records.append(record);c.append(out/'scored_records.jsonl',record)
        assert len(records)==164 and {r['id'] for r in records}==set(data)
        scored[arm]=records;summary[arm]=summarize(records)
        print(json.dumps({'arm':arm,'correct':summary[arm]['full_credit'],'sparsity':summary[arm]['consumer_sparsity']}),flush=True)
    paired={a:{b:contrasts(scored[a],scored[b]) for b in ('v2_cti','blasst_cti','cgate_v2_cti') if a!=b} for a in c.ARMS}
    strata={a:{str(t):summarize([r for r in rs if r['prompt_tercile']==t]) for t in range(3)} for a,rs in scored.items()}
    c.write(out/'summary.json',summary);c.write(out/'paired.json',paired);c.write(out/'prompt_terciles.json',strata)
    c.write(out/'final_complete.json',dict(status='complete_humaneval_only_AIME_pending',requests=1476,
        source_sha256=c.sha(Path(__file__)),root_protocol_sha256=c.sha(root/'protocol.json'),scorer_sha256=p['sources']['he_scorer'],
        protected_inputs=inventory,summary_sha256=c.sha(out/'summary.json'),scored_records_sha256=c.sha(out/'scored_records.jsonl'),
        generation_policy_unchanged=True,no_accuracy_directed_parameter_change=True))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);x=a.parse_args()
    run(x.root.resolve(),x.out.resolve())
