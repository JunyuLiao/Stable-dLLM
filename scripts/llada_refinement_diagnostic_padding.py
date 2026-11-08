"""Correct one CPU-only mass-ranking control without changing frozen generation."""
import argparse,hashlib,inspect
from pathlib import Path
from scripts import llada_refinement_campaign as c
from scripts import llada_refinement_diagnostic as original


def run(root,attempt):
    import torch
    # Padded queries have no probability distribution and must not vote.
    lm=torch.tensor([[[0.,-torch.inf],[1.,-torch.inf]]])
    old=(lm-torch.logsumexp(lm,1,keepdim=True)).exp()
    assert torch.isnan(old.amax(-1)).all()
    fixed=torch.where(torch.isfinite(lm),old,0.)
    torch.testing.assert_close(fixed.amax(-1),torch.tensor([[1/(1+torch.e),torch.e/(1+torch.e)]]))
    source=inspect.getsource(original.run)
    needle='masses=(s.log_mass-torch.logsumexp(s.log_mass,1,keepdim=True)).exp()'
    replacement='masses=torch.where(s.valid,(s.log_mass-torch.logsumexp(s.log_mass,1,keepdim=True)).exp(),0.)'
    assert source.count(needle)==1
    leaf="leaf=root/'diagnostic/analysis/attempt001'";assert source.count(leaf)==1
    code=source.replace(needle,replacement).replace(leaf,f"leaf=root/'diagnostic/analysis/attempt{attempt:03}'")
    namespace=dict(original.__dict__);exec(compile(code,'<padding-corrected-CPU-diagnostic>','exec'),namespace)
    c.write(root/f'diagnostic/padding_correction_binding{attempt:03}.json',dict(status='frozen',
        source_sha256=c.sha(Path(__file__)),original_diagnostic_sha256=c.sha(Path(original.__file__)),
        corrected_function_sha256=hashlib.sha256(code.encode()).hexdigest(),
        changed_only='padded query rows excluded from mass-ranking control; new output leaf',
        original_evidence_preserved=True,no_generation_source_change=True,CPU_padding_case_pass=True))
    namespace['run'](root)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('--attempt',type=int,default=3);x=a.parse_args();run(x.root.resolve(),x.attempt)
