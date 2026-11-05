"""Attempt002 execution binding: repair prefill delegation, preserve attempt001."""
from __future__ import annotations
import argparse
import datetime
import os
from pathlib import Path
import subprocess
import sys
import threading
import types

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import multimodel_followups as campaign


def install_prefill_delegation(runtime_module):
    original=runtime_module.install_blasst
    def install(harness,base_runtime,blasst,selectors,cti):
        runtime=original(harness,base_runtime,blasst,selectors,cti)
        if cti:
            denoise=runtime.attention
            def attention(self,q,k,v,layer,scale,**kwargs):
                if self.phase!='denoise':
                    return base_runtime.attention(self,q,k,v,layer,scale,**kwargs)
                return denoise(q,k,v,layer,scale,**kwargs)
            runtime.attention=types.MethodType(attention,runtime)
        return runtime
    runtime_module.install_blasst=install


def patch_loader():
    original=campaign.load_local
    def load(name,path):
        module=original(name,path)
        if name=='followup_runtime':install_prefill_delegation(module)
        return module
    campaign.load_local=load


def prepare(root,previous):
    assert not root.exists();root.mkdir(parents=True)
    for name in ('protocol.json','model_verification.json','historical_readonly_inventory.json',
                 'cpu_test_receipt.json','scorer_identity.json','pre_generation_identity_audit.json'):
        (root/name).write_bytes((previous/name).read_bytes())
    private=root/'private';private.mkdir()
    for name in ('models','source','compat','data'):
        (private/name).symlink_to((previous/'private'/name).resolve(),target_is_directory=True)
    for model in campaign.PINS:
        source=previous/'panels/blasst'/model/'longbench_v2/attempt001'
        assert campaign.read(source/'generation_complete.json')['status']=='complete'
        target=root/'panels/blasst'/model/'longbench_v2/attempt001';target.parent.mkdir(parents=True)
        target.symlink_to(source.resolve(),target_is_directory=True)
    campaign.write(root/'execution_amendment001.json',{'status':'frozen','source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'recovery_source_sha256':campaign.sha(Path(__file__)),'original_protocol_sha256':campaign.sha(previous/'protocol.json'),
        'original_root':str(previous.relative_to(ROOT)),'original_failed_attempt_preserved':True,
        'correction':'Explicit base-runtime prefill/commit delegation avoids missing zero-argument super class closure; denoising selector unchanged.',
        'reused_complete_panels':['blasst/llada22/longbench_v2','blasst/trado/longbench_v2'],
        'new_generation_cells':16,'historical_file_inventory_sha256':campaign.sha(previous/'historical_readonly_inventory.json')})
    campaign.verify(root)


def verify(root):
    campaign.verify(root);a=campaign.read(root/'execution_amendment001.json')
    assert a['recovery_source_sha256']==campaign.sha(Path(__file__))
    assert a['original_protocol_sha256']==campaign.sha(root/'protocol.json')


def run(root):
    verify(root);stop=threading.Event();active={'pid':os.getpid(),'phase':'preflight'}
    def health():
        while True:
            r=subprocess.run(['nvidia-smi'],capture_output=True,text=True,timeout=30)
            campaign.append(root/'private/health/gpu_health.jsonl',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                **active,'returncode':r.returncode,'nvidia_smi':r.stdout,'stderr':r.stderr})
            if stop.wait(900):return
    monitor=threading.Thread(target=health,daemon=True);monitor.start()
    try:
        for variant,model,suite in campaign.ORDER:
            parent=root/'panels'/variant/model/suite
            if list(parent.glob('attempt*/generation_complete.json')):continue
            assert not (root/'STOP_REQUESTED.json').exists()
            subprocess.run(['nvidia-smi'],check=True,stdout=subprocess.DEVNULL)
            assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU occupied'
            attempt=1+max([int(p.name[-3:]) for p in parent.glob('attempt*')],default=0)
            log=root/'private/logs'/variant/model/suite/f'attempt{attempt:03}.log';log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('x') as output:
                child=subprocess.Popen([sys.executable,str(Path(__file__)),'panel',str(root),'--variant',variant,'--model',model,
                    '--suite',suite,'--attempt',str(attempt)],cwd=ROOT,env=dict(os.environ,PYTHONPATH='src:.'),stdout=output,stderr=subprocess.STDOUT)
                active.update(phase='qualification_calibration_generation',variant=variant,model=model,suite=suite,worker_pid=child.pid)
                campaign.state(root/'private/active_worker.json',active);code=child.wait()
            if code:
                campaign.write(parent/f'attempt{attempt:03}'/'failure_receipt.json',{'status':'failed','exit_code':code,'log':str(log.relative_to(root))})
                raise RuntimeError(f'worker failed: {log.relative_to(root)}')
        active['phase']='scoring';campaign.state(root/'private/active_worker.json',active)
        with (root/'private/scoring.log').open('x') as log:
            subprocess.run([sys.executable,str(ROOT/'scripts/multimodel_followups_report.py'),str(root)],cwd=ROOT,check=True,
                env=dict(os.environ,PYTHONPATH='src:.'),stdout=log,stderr=subprocess.STDOUT)
        subprocess.run([sys.executable,str(ROOT/'scripts/multimodel_followups_audit.py'),str(root)],cwd=ROOT,check=True,env=dict(os.environ,PYTHONPATH='src:.'))
    finally:stop.set();monitor.join(timeout=35)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','panel','run']);p.add_argument('root',type=Path)
    p.add_argument('--previous',type=Path);p.add_argument('--variant');p.add_argument('--model');p.add_argument('--suite');p.add_argument('--attempt',type=int,default=1)
    a=p.parse_args();root=a.root.resolve()
    if a.mode=='prepare':prepare(root,a.previous.resolve())
    elif a.mode=='panel':verify(root);patch_loader();campaign.panel(root,a.variant,a.model,a.suite,a.attempt)
    else:run(root)
