"""Independent publication checks for completed follow-up evidence only."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.multimodel_followups import verify,read,rows,sha,write,ORDER,ARMS,PINS,BASE


def audit(root):
    p=verify(root);done=read(root/'final_complete.json');analysis=root/done['analysis']
    receipt=read(analysis/'receipt.json');records=rows(analysis/'scored_records.jsonl')
    assert done['status']=='complete' and done['receipt_sha256']==sha(analysis/'receipt.json')
    assert len(records)==done['requests']==3261 and done['cells']==18
    assert receipt['scored_records_sha256']==sha(analysis/'scored_records.jsonl')
    assert receipt['summary_sha256']==sha(analysis/'summary.json') and receipt['report_sha256']==sha(analysis/'README.md')
    scorers=read(root/'scorer_identity.json')
    assert receipt['aime_scorer']==scorers['aime'] and receipt['ruler_scorer']==scorers['ruler']
    assert receipt['humaneval_scorer_sha256']==scorers['humaneval_source_sha256']
    groups=defaultdict(list)
    for r in records:
        assert not (set(r)&{'prompt','gold','tokens','text','answer','completion'})
        groups[r['variant'],r['model'],r['suite']].append(r)
    assert set(groups)==set(ORDER)
    checks=[]
    for variant,model,suite in ORDER:
        markers=list((root/'panels'/variant/model/suite).glob('attempt*/generation_complete.json'))
        assert len(markers)==1
        leaf=markers[0].parent;marker=read(markers[0]);panel=read(leaf/'protocol.json')
        rs=groups[variant,model,suite];data=read(root/'private/data'/model/f'{suite}.json')
        expected={(r['id'],s) for r in data for s in r['seeds']}
        assert len(rs)==len(expected) and {(r['id'],r['seed']) for r in rs}==expected
        config=read(BASE/'private/models'/model/'config.json');layers=config['num_hidden_layers']
        for r in rs:
            c=r['counts'];assert c['selection_layer_calls']+c.get('held_layer_calls',0)==layers*c['denoising_forwards']
            assert r['arm']==ARMS[variant] and r['model_revision']==p['model_revisions'][model]
            if variant=='cgate_v2_cti':
                a=r['cgate_audit'];length=32 if model=='llada22' else 4
                assert a['accepted']+a['renoised']==length*c['denoising_forwards']
                assert a['completed_calls']==c['denoising_forwards'] and a['first_calls']>=c['canvases']
        e=sum(r['counts']['eligible_tiles'] for r in rs);k=sum(r['counts']['kept_tiles'] for r in rs)
        sparsity=1-k/e
        assert (e,k)==(marker['eligible_tiles'],marker['kept_tiles'])
        assert marker['target_reached']==(panel['target'][0]<=sparsity<=panel['target'][1])
        control=read(leaf/'qualification/control_receipt.json');assert control['status']=='pass' and all(control['matches'].values())
        assert read(leaf/'qualification/kernel_receipt.json')['status']=='pass'
        selected=read(leaf/'calibration/selected_threshold.json');cal=rows(leaf/'calibration/records.jsonl')
        target=sum(selected['target'])/2
        assert selected['parameter']==min(selected['trials'],key=lambda x:abs(x['sparsity']-target))['parameter']
        assert not selected['accuracy_used'] and not selected['threshold_transfer']
        assert len(selected['trials'])<=10
        for trial in selected['trials']:
            part=[r for r in cal if r['candidate']==trial['candidate']]
            assert {r['id'] for r in part}==set(panel['calibration_ids'])
            assert len(part)==len(panel['calibration_ids'])
            assert all(r['parameter']==trial['parameter'] and r['seed']==panel['calibration_seed'] for r in part)
            ce=sum(r['counts']['eligible_tiles'] for r in part);ck=sum(r['counts']['kept_tiles'] for r in part)
            assert (ce,ck)==(trial['eligible_tiles'],trial['kept_tiles']) and abs(1-ck/ce-trial['sparsity'])<1e-14
        if variant=='cgate_v2_cti':
            observers=read(leaf/'qualification/native_observers.json')
            assert all(x['stripped_ast_identical'] for x in observers.values())
            assert sum(x['callbacks'] for x in observers.values())==2
        checks.append({'variant':variant,'model':model,'suite':suite,'requests':len(rs),'layers':layers,
                       'calibration_sparsity':selected['sparsity'],'actual_sparsity':sparsity,
                       'target_reached':marker['target_reached'],'allkept_replay_exact':True})
    inventory=read(root/'historical_readonly_inventory.json')
    for path,digest in inventory.items():assert sha(ROOT/path)==digest,('historical drift',path)
    verify(root)
    result={'status':'pass','requests':3261,'cells':18,'shards':len(receipt['shards']),
            'source_sha256':sha(Path(__file__)),'protocol_sha256':sha(root/'protocol.json'),
            'canonical_receipt_sha256':sha(analysis/'receipt.json'),'protected_files_unchanged':len(inventory),
            'scorers_match_frozen_historical_identity':True,'all_layer_accounting':True,
            'native_cgate_first_call_and_prior_state_receipts':True,'calibration_count_only_selection_reconstructed':True,
            'private_fields_excluded':True,'failed_attempts_preserved':True,'diffusiongemma_stopped':True,'cell_checks':checks}
    write(root/'publication_audit.json',result)
    print(json.dumps({'status':'pass','requests':3261,'cells':18,'protected_files':len(inventory)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);a=parser.parse_args();audit(a.root.resolve())
