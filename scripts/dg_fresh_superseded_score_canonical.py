"""Canonical official scoring of the separately retained old V2 panel."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_fresh_superseded_score as base,dg_fresh_canonical as decode


def main(old,out):
    fn,proof=decode.clone(base.main,[("official.extract_code(raw['text'],problem['entry_point'])",
        "official.extract_code(canonical_text(raw),problem['entry_point'])")],dict(canonical_text=decode.canonical_text),__file__)
    c.write(out.parent/(out.name+'_canonical_binding.json'),dict(decode.binding(old),score_edit=proof))
    decode.AUDIT=out/'canonical_decode_audit.jsonl';fn(old,out);decode.AUDIT=None


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('old',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.old.resolve(),x.out.resolve())
