"""Recover an audit-only Python import-scope error without changing results."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_prefix_final_checks as original
from scripts.dg_fresh_canonical import clone

def main(root,out):
    function,proof=clone(original.main,[('importlib.metadata.version(k)',
        "__import__('importlib.metadata',fromlist=['version']).version(k)")],file=__file__)
    c.write(out.parent/(out.name+'_recovery_binding.json'),dict(source_sha256=c.sha(Path(__file__)),
        original_source_sha256=c.sha(Path(original.__file__)),edit=proof,
        failed_attempt='final_checks/attempt001',failed_binding_sha256=c.sha(root/'final_checks/attempt001/binding.json'),
        cause='A later local import importlib.util shadowed importlib before package-version lookup.',
        scope='supplemental audit helper only; generation, official scoring and primary scientific audit unchanged'))
    function(root,out)

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
