"""Predeclared later-boundary coverage; no threshold or full-panel changes."""
import argparse, os, time
from pathlib import Path
from scripts import llada_online_study as c
from scripts import llada_online_continuations as branch


def prepare(root, out):
    out.mkdir(parents=True, exist_ok=False)
    cells, missing, locators = [], [], []
    selected = ['aime26/02', 'aime26/04', 'aime26/06', 'aime26/08', 'aime26/16']
    def add(suite, id_, arm, call, label, detail):
        cells.append(dict(suite=suite, id=id_, seed=42, original=arm,
                          intervention=label, call=call, layer=-1, site_rule=detail))
    for arm, alternate in [('v2_cti_length', 'blasst_cti'), ('blasst_cti', 'v2_cti_length')]:
        path = root/'traces/aime26'/arm/'attempt001/private/events.private.jsonl'
        locators.append(dict(path=str(path.relative_to(c.ROOT)), sha256=c.sha(path)))
        for r in c.rows(path):
            if r['id'] not in selected: continue
            call = next((i+1 for i,e in enumerate(r['events']) if e['block_start']+32 >= 4096), None)
            if call is None:
                missing.append(dict(id=r['id'], original=arm, reason='native trajectory never reaches 4096 keys'))
                continue
            for label in ['sham', alternate, 'matched_'+alternate]:
                add('aime26',r['id'],arm,call,label,'first native 4096-key crossing; first different mask layer')
    for suite, ids in [('aime26',['aime26/06','aime26/16']),('humaneval',['humaneval/99','humaneval/110'])]:
        path = root/'traces'/suite/'cgate_v2_cti/attempt001/private/events.private.jsonl'
        locators.append(dict(path=str(path.relative_to(c.ROOT)), sha256=c.sha(path)))
        for r in c.rows(path):
            if r['id'] not in ids: continue
            es=r['events']; call=None
            for i,e in enumerate(es[:-1]):
                w=e['gate_weight'][0]; nxt=es[i+1]
                if (nxt['step']%4==0 and nxt['block_start']==e['block_start']
                    and nxt['block_start']+32>=256 and max(w)-min(w)>1e-5):
                    call=i+2;break
            if call is None:
                missing.append(dict(id=r['id'],original='cgate_v2_cti',reason='no nonuniform prior-weight refresh at >=256 keys'))
                continue
            for label in ['sham','scalar','permute']:
                add(suite,r['id'],'cgate_v2_cti',call,label,
                    'first >=256-key refresh with nonuniform prior-completed-call weights; first different mask layer')
    c.write(out/'protocol.json',dict(status='frozen',source_sha256=c.sha(Path(branch.__file__)),
        later_coordinator_sha256=c.sha(Path(__file__)),root_protocol_sha256=c.sha(root/'protocol.json'),
        cells=cells,unreached_sites=missing,locators=locators,no_gold_site_selection=True,
        one_layer_one_call=True,subsequent_original_policy=True,no_added_model_forwards=True,
        checkpoint='deterministic request-start replay',
        amendment='Close planned length-boundary and nonuniform-history coverage after fixed full panels; no candidate retuning.',
        interpretation='Natural counts differ; seven-point count-only matches may be unattainable. No final superiority claims.'))


def run(root,out):
    p=c.read(out/'protocol.json')
    assert p['later_coordinator_sha256']==c.sha(Path(__file__))
    from scripts.gpu_reservation import environment,control,apps,start_ticks
    lease=c.ROOT/c.read(root/'protocol.json')['reservation'];identity=c.read(lease/'lease.json')
    env=environment(lease);os.environ.update(env);os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    clients={int(x) for x in control('get_client_list '+str(identity['mps_server_pid']),env).split() if x.isdigit()}
    assert not clients-{identity['keeper_pid']}
    assert not set(apps(identity['gpu_uuid']))-{identity['keeper_pid'],identity['mps_server_pid']}
    c.write(out/'worker_binding.json',dict(pid=os.getpid(),start_ticks=start_ticks(os.getpid()),
        protocol_sha256=c.sha(out/'protocol.json'),reservation_held=True))
    started=time.time();branch.run(root,out)
    c.write(out/'resource_receipt.json',dict(worker_seconds=time.time()-started,
        instrumented_not_clean_gpu_busy_time=True,reservation_held=True))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','run']);a.add_argument('root',type=Path);a.add_argument('out',type=Path)
    x=a.parse_args();(prepare if x.mode=='prepare' else run)(x.root.resolve(),x.out.resolve())
