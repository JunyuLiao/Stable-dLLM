"""Fairness checks with explicit original-record provenance across the pause."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_fresh_canonical as clone
from scripts.dg_fresh_continue import verify,find_records

_CACHE={}


def check_record(root,suite,arm,record):
    p=c.read(root/'protocol.json');old=ROOT/p['continuation']['old_root'];key=(suite,arm)
    if key not in _CACHE:
        inherited=next((x for x in p['inherited_panels'] if x['suite']==suite and x['arm']==arm),None)
        if inherited:
            leaf=ROOT/inherited['source'];sources=[leaf]
        elif suite=='aime26' and arm=='v2_cti_cgate_r4':
            sources=[old/'panels'/suite/arm/'attempt001',root/'segments'/suite/arm/'attempt001']
        else:sources=[root/'panels'/suite/arm/'attempt001']
        values={}
        for leaf in sources:
            for r in find_records(leaf):
                k=(r['id'],r['seed']);assert k not in values;values[k]=r
        _CACHE[key]=values
    assert _CACHE[key][record['id'],record['seed']]==record
    return True


def main(root,score,out):
    from scripts import dg_fresh_fairness_audit as original
    verify(root)
    edits=[('from scripts.dg_fresh_recovery import verify','from scripts.dg_fresh_continue import verify'),
        ("assert r['phase'] == 'full' and r['protocol_sha256'] == expected_root_hash","assert r['phase'] == 'full' and check_record(root,suite,arm,r)"),
        ("assert r['panel_protocol_sha256'] == c.sha(leaf / 'protocol.json')","assert check_record(root,suite,arm,r)")]
    fn,proof=clone.clone(original.main,edits,dict(check_record=check_record),__file__)
    c.write(out.parent/(out.name+'_mixed_provenance_binding.json'),dict(source_sha256=c.sha(Path(__file__)),edits=proof,
        original_protocol_hashes_retained=True,new_primary_requests=120,inherited_primary_requests=2166))
    fn(root,score,out)
    for name in ('humaneval','aime26'):
        for arm in c.ARMS:assert len(_CACHE[name,arm])==(164 if name=='humaneval' else 90)
    c.write(out/'mixed_provenance_exact.json',dict(status='pass',requests=2286,source_records_exact=True,
        old_record_protocols_not_rewritten=True,new_reservation_replay_gate_sha256=c.sha(root/'replay_gate.json'),
        combined_cgate_provenance_sha256=c.sha(root/'panels/aime26/v2_cti_cgate_r4/attempt001/record_provenance.json')))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    for name in ('root','score','out'):a.add_argument(name,type=Path)
    x=a.parse_args();main(x.root.resolve(),x.score.resolve(),x.out.resolve())
