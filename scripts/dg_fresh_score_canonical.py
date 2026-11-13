"""Frozen official scoring with canonical, markup-preserving output decoding."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_fresh_score as base,dg_fresh_canonical as decode


def score(root,out):
    fn,proof=decode.clone(base.score,[
        ("he.final_text(raw['text'])","he.final_text(canonical_text(raw))"),
        ("he.extract_code(raw['text'],problem['entry_point'])","he.extract_code(canonical_text(raw),problem['entry_point'])")],
        dict(canonical_text=decode.canonical_text),__file__)
    c.write(out.parent/(out.name+'_canonical_binding.json'),dict(decode.binding(root),panel_scoring_edit=proof,
        wrapper_source_sha256=c.sha(Path(__file__)),frozen_before_official_scoring=True))
    decode.AUDIT=out/'canonical_decode_audit.jsonl'
    fn(root,out)
    c.write(out/'canonical_decoding_receipt.json',dict(decode.binding(root),decode_audit_sha256=c.sha(decode.AUDIT),
        effective_official_scorer_source_sha256=c.sha(Path(__file__)),original_scorer_source_sha256=c.sha(Path(base.__file__))))
    decode.AUDIT=None


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);x=a.parse_args();score(x.root.resolve(),x.out.resolve())
