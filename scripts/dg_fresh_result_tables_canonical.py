"""Reason-aware code diagnostics on canonical decoded text; scoring unchanged."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_fresh_result_tables as base,dg_fresh_canonical as decode


def main(root,post,out):
    fn,proof=decode.clone(base.main,[("extraction_diagnostic(raw['text'], gold[raw['id']]['entry_point'])",
        "extraction_diagnostic(canonical_text(raw), gold[raw['id']]['entry_point'])")],dict(canonical_text=decode.canonical_text),__file__)
    c.write(out.parent/(out.name+'_canonical_binding.json'),dict(decode.binding(root),diagnostic_edit=proof))
    fn(root,post,out)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    for name in ('root','post','out'):a.add_argument(name,type=Path)
    x=a.parse_args();main(x.root.resolve(),x.post.resolve(),x.out.resolve())
