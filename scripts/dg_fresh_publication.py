"""Copy only sanitized evidence into a portable, immutable review package."""
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.dg_fresh_recovery import verify

FORBIDDEN={'text','tokens','input_ids','token_ids','prompt','gold','completion','completions','api_key','password','credential'}


def privacy(value):
    if isinstance(value,dict):
        assert not set(value)&FORBIDDEN,set(value)&FORBIDDEN
        for child in value.values():privacy(child)
    elif isinstance(value,list):
        for child in value:privacy(child)


def main(root,post,superseded,out):
    p=verify(root)
    assert c.read(post/'final_complete.json')['status']=='complete_postprocessing'
    assert c.read(post/'independent_audit/attempt001/final_complete.json')['status']=='complete_independent_audit'
    assert c.read(post/'fairness_audit/attempt001/final_complete.json')['status']=='complete_fairness_audit'
    out.mkdir(parents=True,exist_ok=False);inventory=[]
    def copy(source,destination):
        assert source.is_file() and source.suffix in ('.json','.jsonl','.csv','.md')
        if source.suffix=='.json':privacy(c.read(source))
        if source.suffix=='.jsonl':
            for line in source.read_text().splitlines():privacy(json.loads(line))
        target=out/destination;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as stream:stream.write(source.read_bytes())
        assert c.sha(target)==c.sha(source)
        inventory.append(dict(path=str(target.relative_to(out)),source=str(source.relative_to(ROOT)),sha256=c.sha(target)))
    for name in ('protocol.json','prelaunch_input_binding.json','scorer_preflight.json','generation_complete.json','queue_binding.json','worker_receipts.jsonl'):
        copy(root/name,Path('frozen')/name)
    for name in ('protocol.json','worker_receipts.jsonl','final_complete.json'):
        copy(post/name,Path('postprocessing')/name)
    for source in sorted(post.rglob('*_canonical_binding.json')):
        if 'private' not in source.relative_to(post).parts:
            copy(source,Path('postprocessing_bindings')/source.relative_to(post))
    copy(post.parent/(post.name+'_canonical_binding.json'),Path('postprocessing_bindings/coordinator_canonical_binding.json'))
    for source in (root/'scoring_decoding_qualification/attempt001').glob('*.json'):
        copy(source,Path('qualification/scoring_decoding')/source.name)
    for section in ('mandatory_geometry','warm_capture_parity','humaneval_generation_accounting','gold_join','native_observer_accounting'):
        for source in sorted((root/section).rglob('*.json')):
            if 'private' not in source.relative_to(root/section).parts:
                copy(source,Path('supplemental')/section/source.relative_to(root/section))
    copy(root/'postprocessing/attempt001/stopped_for_canonical_decoding.json',Path('study/stopped_before_canonical_scoring.json'))
    old=ROOT/p['calibration_amendment']['old_root']
    copy(old/'stopped_for_calibration_amendment.json',Path('study/stopped_before_count_search_amendment.json'))
    for name in ('protocol.json','prelaunch_input_binding.json','scorer_preflight.json'):
        copy(old/name,Path('inherited_original_binding')/name)
    for source in sorted((root/'private').glob('*_calibration_source_receipt.json')):
        copy(source,Path('calibration_source_receipts')/source.name)
    for suite in ('humaneval','aime26'):
        for arm in c.ARMS:
            leaf=root/'panels'/suite/arm/'attempt001'
            for source in sorted(leaf.rglob('*')):
                relative=source.relative_to(leaf)
                if not source.is_file() or source.is_symlink() or 'private' in relative.parts:continue
                if source.suffix not in ('.json','.jsonl'):continue
                copy(source,Path('panels')/suite/arm/'attempt001'/relative)
    for name in ('official_scoring','common_state','adapter_timing','tables','fairness_audit'):
        leaf=post/name/'attempt001'
        for source in sorted(leaf.rglob('*')):
            relative=source.relative_to(leaf)
            if not source.is_file() or source.is_symlink() or 'private' in relative.parts:continue
            if source.suffix not in ('.json','.jsonl','.csv','.md'):continue
            copy(source,Path(name)/relative)
    for source in sorted((post/'clean_timing').glob('*/*/attempt001/*')):
        if source.is_file() and source.suffix in ('.json','.jsonl'):
            copy(source,Path('clean_timing')/source.relative_to(post/'clean_timing'))
    for relative in ('preflight.json','audit.json','final_complete.json'):
        copy(post/'independent_audit/attempt001'/relative,Path('independent_audit')/relative)
    for relative in ('summary.json','paired.json','audit.json','final_complete.json'):
        copy(post/'independent_audit/attempt001/independent_scoring'/relative,Path('independent_audit/independent_scoring')/relative)
    for source in superseded.glob('*.json*'):copy(source,Path('superseded_v2')/source.name)
    copy(superseded.parent/(superseded.name+'_canonical_binding.json'),Path('superseded_v2/canonical_binding.json'))
    development=ROOT/p['development'];study=development.parent
    for relative in ('historical_inventory.json','final_implementation/attempt001/decision.json'):
        copy(development/relative,Path('qualification')/relative)
    for relative in ('qualification/kernels/attempt010/final_complete.json',
                     'qualification/adversarial/attempt004/final_complete.json',
                     'qualification/native_adapter/cross_process_requalified.json',
                     'qualification/native_adapter/final_source_replay.json',
                     'qualification/native_full/attempt002/final_complete.json',
                     'profiling/attempt002/measurements.jsonl','profiling/attempt002/final_complete.json'):
        copy(development/relative,Path('qualification/receipts')/relative)
    for relative in ('CALIBRATION_AMENDMENT_1304.json','preserved_attempts_inventory001.json','IMPLEMENTATION.md'):
        copy(study/relative,Path('study')/relative)
    protected=c.read(study/'preserved_attempts_inventory001.json')['files']
    for relative,digest in protected.items():assert c.sha(study/relative)==digest,relative
    c.write(out/'manifest.json',dict(source_sha256=c.sha(Path(__file__)),root_protocol_sha256=c.sha(root/'protocol.json'),files=inventory,
        all_copies_byte_identical=True,public_symlinks=False,private_payloads_included=False,
        preserved_attempt_public_files_verified=len(protected),
        retry_disclosure='Final-attempt full_retry=false is per-attempt; one superseded full164request V2 HE panel was generated before count-only search amendment and independently scored after primary generation',
        final_worker_report_release_receipt_pending=True))
    c.write(out/'final_complete.json',dict(status='complete_sanitized_evidence_package',files=len(inventory),
        manifest_sha256=c.sha(out/'manifest.json'),main_agent_independent_review_pending=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('root','post','superseded','out'):parser.add_argument(name,type=Path)
    a=parser.parse_args();main(a.root.resolve(),a.post.resolve(),a.superseded.resolve(),a.out.resolve())
