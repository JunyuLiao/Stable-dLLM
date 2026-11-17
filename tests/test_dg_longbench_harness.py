"""Fail closed on corrupt cohort joins and premature calibration/final freeze."""
import hashlib
import json
from pathlib import Path
import pytest
from scripts.dg_longbench_report import collect
from scripts.dg_longbench_freeze import main as freeze
from experiments.diffusiongemma_longbench_20261117.calibration import sample_interval,weighted_work


def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data))


def panel(tmp_path,corruption=None):
    dump(tmp_path/'protocol.json',dict(inputs='inputs',shards=2))
    ph=hashlib.sha256((tmp_path/'protocol.json').read_bytes()).hexdigest()
    manifest=[dict(id=f'id{i:03}') for i in range(503)];dump(tmp_path/'inputs/manifest.json',manifest)
    for shard in range(2):
        rows=[dict(id=r['id'],arm='mass_prefix_k8192_r4',seed=42,protocol_sha256=ph,captures_inside=0) for i,r in enumerate(manifest) if i%2==shard]
        if shard==1:
            if corruption=='duplicate':rows.append(rows[0])
            if corruption=='missing':rows.pop()
            if corruption=='seed':rows[0]['seed']=43
            if corruption=='protocol':rows[0]['protocol_sha256']='different'
            if corruption=='capture':rows[0]['captures_inside']=1
        leaf=tmp_path/'panels/mass_prefix_k8192_r4/audit'/f'shard{shard+1:03}'/'attempt001';leaf.mkdir(parents=True)
        path=leaf/'records.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        dump(leaf/'final_complete.json',dict(status='complete',records_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))


def test_complete_cohort_join(tmp_path):
    panel(tmp_path);manifest,records,leaves=collect(tmp_path,'mass_prefix_k8192_r4','audit')
    assert len(manifest)==len(records)==503 and len(leaves)==2


@pytest.mark.parametrize('corruption',['duplicate','missing','seed','protocol','capture'])
def test_reject_corrupt_complete_cohort(tmp_path,corruption):
    panel(tmp_path,corruption)
    with pytest.raises(AssertionError):collect(tmp_path,'mass_prefix_k8192_r4','audit')


def test_premature_freeze_cannot_create_final_run(tmp_path):
    q=tmp_path/'qualification';dump(q/'final_complete.json',dict(status='pass_operator_only'))
    target=tmp_path/'primary'
    with pytest.raises(AssertionError):freeze(tmp_path/'development',target,tmp_path/'reservation',q)
    assert not target.exists()


def test_count_uncertainty_and_private_fields_rejected():
    rows=[dict(length=c,eligible=100,kept=k) for c in ['short','medium','long'] for k in [10,30]]
    result=sample_interval(rows);estimate=weighted_work(rows)['sparsity']
    assert result['lower']<=estimate<=result['upper'] and result['resamples']==64
    for key in ['accuracy','correct','gold','output_length','latency']:
        contaminated=[dict(r,**{key:1}) for r in rows]
        with pytest.raises(ValueError):weighted_work(contaminated)
