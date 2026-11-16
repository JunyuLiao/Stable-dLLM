"""CPU-only canonical official scoring for an immutable released old attempt."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_fresh_canonical as decode,dg_fresh_superseded_score as original


def verify_cpu(root):
    p=c.read(root/'protocol.json');assert p['sources']==c.sources()
    for suite,digest in p['inputs'].items():assert c.sha(root/'private/pools'/suite/(suite+'_generation_manifest.json'))==digest
    return p


def main(root,out):
    fn,proof=decode.clone(original.main,[('p=c.verify(old);','p=verify_cpu(old);'),
        ("official.extract_code(raw['text'],problem['entry_point'])","official.extract_code(canonical_text(raw),problem['entry_point'])")],dict(verify_cpu=verify_cpu,canonical_text=decode.canonical_text),__file__)
    c.write(out.parent/(out.name+'_canonical_binding.json'),dict(decode.binding(root),source_sha256=c.sha(Path(__file__)),edits=proof,CPU_only=True,no_reservation_needed_for_official_scoring=True))
    decode.AUDIT=out/'canonical_decode_audit.jsonl';fn(root,out);decode.AUDIT=None


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.root.resolve(),x.out.resolve())
