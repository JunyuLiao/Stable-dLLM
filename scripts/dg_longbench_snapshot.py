"""Create an immutable task-owned execution snapshot; live worktree stays free."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def main(target,binding):
    protocol=json.loads(binding.read_text());sources=protocol['sources']
    target.mkdir(parents=True,exist_ok=False)
    for name,digest in sources.items():
        path=ROOT/name;data=path.read_bytes();assert hashlib.sha256(data).hexdigest()==digest,('source drift',name)
        out=target/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(data)
    # Package markers and neutral AST-read scorer references. No older sparse
    # module is imported by copying these individual source files.
    extras=['experiments/__init__.py','scripts/__init__.py','scripts/gpu_reservation.py','scripts/v31_official.py',
            'experiments/diffusion_gemma_aime26_modes/protocol.py']
    fresh=json.loads((ROOT/'results/diffusiongemma_fresh_methods_20261113/attempt004/protocol.json').read_text())
    for path in (ROOT/'experiments/diffusiongemma_fresh_20261113').glob('*.py'):
        name=str(path.relative_to(ROOT))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==fresh['sources'][name]
        extras.append(name)
    for name in extras:
        source=ROOT/name
        if source.exists() and not (target/name).exists():
            out=target/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(source.read_bytes())
    for name in ['results','reference','src']:(target/name).symlink_to(ROOT/name,target_is_directory=True)
    with (target/'snapshot_receipt.json').open('x') as f:json.dump(dict(source_binding_sha256=hashlib.sha256(binding.read_bytes()).hexdigest(),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),sources=sources,
        execution='invoke copied scripts with this snapshot first on sys.path; result/reference links access existing task-owned evidence; sparse code files are copied'),f,indent=2)
    print(str(target))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('target',type=Path);p.add_argument('binding',type=Path);a=p.parse_args()
    main(a.target.resolve(),a.binding.resolve())
