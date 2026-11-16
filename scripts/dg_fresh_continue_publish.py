"""Portable sanitized evidence for the completed mixed-provenance campaign."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.dg_fresh_continue import verify
from scripts.dg_fresh_publication import privacy


def main(root,post,superseded,out):
    p=verify(root);assert c.read(post/'final_complete.json')['status']=='complete_postprocessing'
    assert c.read(superseded/'final_complete.json')['status']=='complete_superseded_independent_scoring'
    out.mkdir(parents=True,exist_ok=False);inventory=[]
    def copy(source,target):
        assert source.is_file() and source.suffix in ('.json','.jsonl','.csv','.md')
        if source.suffix=='.json':privacy(c.read(source))
        elif source.suffix=='.jsonl':
            for line in source.read_text().splitlines():privacy(json.loads(line))
        dest=out/target;dest.parent.mkdir(parents=True,exist_ok=True)
        data=source.read_bytes();sanitized=data.replace(str(ROOT).encode(),b'${REPO_ROOT}')
        assert b'/home/' not in sanitized and b'/data/' not in sanitized,('private host path',source)
        with dest.open('xb') as stream:stream.write(sanitized)
        if data==sanitized:assert c.sha(source)==c.sha(dest)
        inventory.append(dict(path=str(target),source=str(source.relative_to(ROOT)),sha256=c.sha(dest),source_sha256=c.sha(source),
            private_host_path_redacted=data!=sanitized))
    def tree(source,target):
        if not source.exists():return
        for directory,dirs,files in os.walk(source,followlinks=True):
            dirs[:]=sorted(d for d in dirs if d!='private')
            for name in sorted(files):
                f=Path(directory)/name
                if f.suffix in ('.json','.jsonl','.csv','.md'):copy(f,target/f.relative_to(source))
    for name in ('protocol.json','prelaunch_input_binding.json','scorer_preflight.json','preflight.json','gold_template_identity.json',
                 'resume_scope.json','queue_binding.json','replay_gate.json','worker_receipts.jsonl','generation_complete.json'):
        copy(root/name,Path('frozen')/name)
    tree(root/'execution_bindings',Path('execution_bindings'))
    for section in ('diagnostic_summary','resource_accounting','cgate_diagnostics'):
        tree(root/section,Path('supplemental')/section)
    for suite in ('humaneval','aime26'):
        for arm in c.ARMS:tree(root/'panels'/suite/arm/'attempt001',Path('panels')/suite/arm/'attempt001')
    for source in sorted((root/'replay_panels').glob('*/*/attempt001/historical_replay_exact.json')):
        copy(source,Path('replay')/source.relative_to(root/'replay_panels'))
    tree(post,Path('postprocessing'));tree(superseded,Path('superseded_v2'))
    old=ROOT/p['continuation']['old_root'];older=ROOT/p['calibration_amendment']['old_root'];development=ROOT/p['development']
    for prior in (old,older):
        for name in ('protocol.json','prelaunch_input_binding.json','scorer_preflight.json'):
            copy(prior/name,Path('inherited_bindings')/prior.name/name)
    for section in ('scoring_decoding_qualification','mandatory_geometry','warm_capture_parity','humaneval_generation_accounting','gold_join','native_observer_accounting'):
        tree(old/section,Path('supplemental')/section)
    for relative in ('final_implementation/attempt001/decision.json','final_implementation/attempt001/independence_manifest.json',
        'qualification/kernels/attempt010/final_complete.json','qualification/adversarial/attempt004/final_complete.json',
        'qualification/native_adapter/cross_process_requalified.json','qualification/native_adapter/final_source_replay.json',
        'qualification/native_full/attempt002/final_complete.json','profiling/attempt002/measurements.jsonl','profiling/attempt002/final_complete.json'):
        copy(development/relative,Path('qualification')/relative)
    study=development.parent
    for name in ('IMPLEMENTATION.md','CALIBRATION_AMENDMENT_1304.json','preserved_attempts_inventory001.json'):
        copy(study/name,Path('study')/name)
    for relative,digest in c.read(development/'historical_inventory.json').items():assert c.sha(ROOT/relative)==digest
    for relative,digest in c.read(study/'preserved_attempts_inventory001.json')['files'].items():assert c.sha(study/relative)==digest
    c.write(out/'manifest.json',dict(source_sha256=c.sha(Path(__file__)),root_protocol_sha256=c.sha(root/'protocol.json'),files=inventory,
        copied_files=len(inventory),private_payloads_included=False,regular_files_only=True,
        source_bytes_preserved_except_explicit_host_path_redaction=True,
        host_path_redacted_files=[r['path'] for r in inventory if r['private_host_path_redacted']],
        primary_requests=2286,inherited=2166,continued=120,additional_superseded_HE_panel=164,
        original_per_record_protocol_hashes_retained=True,exploratory_previously_examined=True))
    c.write(out/'final_complete.json',dict(status='complete_sanitized_evidence_package',files=len(inventory),manifest_sha256=c.sha(out/'manifest.json'),supervisor_independent_review_pending=True))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    for name in ('root','post','superseded','out'):a.add_argument(name,type=Path)
    x=a.parse_args();main(x.root.resolve(),x.post.resolve(),x.superseded.resolve(),x.out.resolve())
