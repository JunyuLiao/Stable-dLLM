"""Read-only process/GPU-device ownership accounting; no GPU queries or writes."""
import argparse,datetime,hashlib,json,os,time
from pathlib import Path

def identity(pid):
    p=Path('/proc')/str(pid)
    try:
        stat=(p/'stat').read_text();tail=stat[stat.rindex(')')+2:].split()
        return int(tail[1]),int(tail[19]),(p/'cmdline').read_bytes()
    except (OSError,ValueError):return None

def gpu_descriptor(pid):
    try:
        for f in (Path('/proc')/str(pid)/'fd').iterdir():
            try:
                if os.readlink(f)=='/dev/nvidia0':return True
            except OSError:pass
    except OSError:pass
    return False

def main(root,coordinator):
    leaf=root/'resource_accounting/attempt001';leaf.mkdir(parents=True,exist_ok=False)
    parent=identity(coordinator);assert parent is not None
    started=time.time();active={};complete=[]
    def append(r):
        with (leaf/'records.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    while True:
        now=time.time()
        try:record=json.loads((root/'private/active_worker.json').read_text());pid=record.get('worker_pid')
        except (OSError,ValueError):record={};pid=None
        own=identity(pid) if pid else None
        if own and own[0]==coordinator and any(x in own[2] for x in (b'llada_value_native.py',b'llada_value_qualify.py',b'llada_value_native_operators.py')):
            key=pid,own[1]
            if key not in active:
                active[key]={'pid':pid,'process_start_ticks':own[1],'phase':record.get('phase'),'arm':record.get('arm'),'first_observed':now,'command_sha256':hashlib.sha256(own[2]).hexdigest(),'first_gpu_descriptor':None}
            if active[key]['first_gpu_descriptor'] is None and gpu_descriptor(pid):active[key]['first_gpu_descriptor']=now
        for key,item in list(active.items()):
            still=identity(item['pid'])
            if still is None or still[1]!=key[1]:
                item.update(last_observed=now,process_observed_seconds=now-item['first_observed'],gpu_device_ownership_seconds=now-item['first_gpu_descriptor'] if item['first_gpu_descriptor'] else 0.)
                append(item);complete.append(item);del active[key]
        current=identity(coordinator)
        if current is None or current[1]!=parent[1]:break
        if (root/'generation_complete.json').exists() or (root/'failed.json').exists():
            if not active:break
        time.sleep(1)
    summary={'status':'complete','scope':'read-only process and nvidia0-device-descriptor ownership; not kernel busy time','sampling_seconds':1,'gpu_queries':0,'coordinator_pid':coordinator,'elapsed_seconds':time.time()-started,'workers':len(complete),'gpu_device_ownership_seconds':sum(r['gpu_device_ownership_seconds'] for r in complete),'active_at_exit':len(active),'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    (leaf/'receipt.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('coordinator_pid',type=int);a=p.parse_args();main(a.root,a.coordinator_pid)
