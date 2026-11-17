"""Export sanitized immutable follow-up evidence, never private payloads."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c

def main(root,out):
    assert c.read(root/'postprocessing/audit/attempt001/final_complete.json')['status']=='pass'
    selection=c.read(root/'report_selection.json')
    assert c.read(root/selection['descriptive_report']/'final_complete.json')['status']=='complete_descriptive_report'
    assert c.read(root/selection['comprehensive_report']/'final_complete.json')['status']=='complete_followup_report'
    out.mkdir(parents=True,exist_ok=False);manifest=[]
    for parent,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if d not in ('private','publication','publication_audit','__pycache__') and not Path(parent,d).is_symlink()]
        for name in sorted(files):
            src=Path(parent,name)
            if src.suffix not in ('.json','.jsonl','.csv','.md') or src.is_symlink():continue
            rel=src.relative_to(root);data=src.read_text();clean=data.replace(str(ROOT),'${REPO_ROOT}')
            assert '/home/exouser/' not in clean and '/tmp/dllm-mps-' not in clean,('private host path',rel)
            dst=out/'artifacts'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            with dst.open('x') as f:f.write(clean)
            manifest.append(dict(path=str(rel),source_sha256=c.sha(src),published_sha256=c.sha(dst),
                                 source_bytes=src.stat().st_size,published_bytes=dst.stat().st_size,
                                 path_redacted=data!=clean))
    c.write(out/'manifest.json',dict(status='complete_sanitized_export',files=manifest,
        source_sha256=c.sha(Path(__file__)),protocol_sha256=c.sha(root/'protocol.json'),
        raw_generations_and_inputs_excluded=True,
        note='Original receipts bind original source hashes; published copies may redact the project root path only. Manifest binds both byte identities.'))
    for row in manifest:
        assert c.sha(root/row['path'])==row['source_sha256']
        assert c.sha(out/'artifacts'/row['path'])==row['published_sha256']
    c.write(out/'final_complete.json',dict(status='pass',files=len(manifest),
        path_redactions=sum(r['path_redacted'] for r in manifest),manifest_sha256=c.sha(out/'manifest.json')))
    print('published',len(manifest),'redactions',sum(r['path_redacted'] for r in manifest))

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
