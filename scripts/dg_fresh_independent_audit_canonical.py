"""Independent official rescore with the same canonical decoding identity."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_fresh_independent_audit as base,dg_fresh_canonical as decode


def main(root,first_score,out):
    fn,proof=decode.clone(base.main,[("from scripts import dg_fresh_score as scorer","from scripts import dg_fresh_score_canonical as scorer")],file=__file__)
    c.write(out.parent/(out.name+'_canonical_binding.json'),dict(decode.binding(root),audit_edit=proof))
    fn(root,first_score,out)
    c.write(out/'canonical_audit_receipt.json',dict(decode.binding(root),source_sha256=c.sha(Path(__file__)),
        independent_official_rescoring=True,immutable_display_text_not_used_as_final_channel_text=True))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    for name in ('root','first_score','out'):a.add_argument(name,type=Path)
    x=a.parse_args();main(x.root.resolve(),x.first_score.resolve(),x.out.resolve())
