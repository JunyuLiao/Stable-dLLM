"""Additional physical budget/runtime/scorer checks after the frozen pipeline."""
import importlib.metadata
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_prefix_campaign as campaign
from scripts.dg_prefix_report import joined,lines

def main(root,out):
    p=campaign.verify(root)
    assert c.read(root/'postprocessing/audit/attempt001/audit.json')['status']=='pass'
    out.mkdir(parents=True,exist_ok=False)
    c.write(out/'binding.json',dict(source_sha256=c.sha(Path(__file__)),
        root_protocol_sha256=c.sha(root/'protocol.json'),frozen_before_checks=True))
    groups,shards=joined(root);n=0;fallback=0;geometry=0
    review=c.read(ROOT/'results/diffusiongemma_supervisor_review_20261117/attempt001/audit.json')
    identity=review['numeric_scorer_identity']
    assert c.sha(ROOT/identity['file'])==identity['sha256']
    packages={k:importlib.metadata.version(k) for k in p['packages']};assert packages==p['packages']
    import importlib.util
    site=Path(importlib.util.find_spec('vllm').origin).parent
    for path,digest in p['upstream_sources'].items():assert c.sha(site/path)==digest
    for (suite,arm),rs in groups.items():
        for r,raw,row in rs:
            count=r['counts'];work=r['consumer_work'];budget=r['fixed_prefix_budget']
            assert len(raw['tokens'])==r['T']<=8192
            assert max(map(int,r['canvas_call_histogram']))<=48
            assert r['canvas_call_histogram'].get('48',0)==count['native_denoising_cap_canvases']
            assert count['N']>=count['C']>=count['committed_canvases']
            assert count['refresh_layer_calls']+count['held_layer_calls']==5*count['N']
            assert count['discovery_qk_passes']==count['refresh_layer_calls']
            assert count['discovery_qk_pairs']==work['refresh']['eligible_qk_pairs']
            assert count['global_eligible_pairs']==work['pooled']['eligible_qk_pairs']
            assert count['global_kept_pairs']==work['pooled']['kept_qk_pairs']
            assert work['selected_on_refresh']['eligible']==work['refresh']['eligible']
            assert work['selected_on_refresh']['mandatory_kept']==work['refresh']['mandatory_kept']
            for scope,w in work.items():
                assert w['mandatory_kept']+w['optional_kept']==w['kept']
                assert w['mandatory_valid_keys']+w['optional_valid_keys']==w['kept_valid_keys']
                assert w['optional_valid_keys']==64*w['optional_kept']
                assert w['skipped']+w['kept']==w['eligible']
            if budget['exceptional_fallback_refresh_units']==0:
                assert work['selected_on_refresh']['optional_kept']<=budget['optional_tiles']*budget['selected_refresh_units']
            fallback+=budget['exceptional_fallback_refresh_units'];geometry+=count['geometry_refresh_layer_calls'];n+=1
        imported=c.read(root/'panels'/suite/arm/'attempt001/import_receipt.json')['project_modules']
        assert 'experiments.diffusiongemma_prefix_20261117.runtime' in imported
        assert not [x for x in imported if x.startswith('experiments.') and not x.startswith(('experiments.diffusiongemma_fresh_20261113','experiments.diffusiongemma_prefix_20261117'))]
    timings=[]
    for path in sorted((root/'timing').glob('*/*/attempt001/final_complete.json')):
        receipt=c.read(path);records=lines(path.parent/'records.jsonl')
        assert receipt['status']=='complete_clean_timing' and len(records)==5
        assert sum(x['timed'] for x in records)==3
        assert all(x['captures_inside']==x['compiles_inside']==0 for x in records if x['timed'])
        assert len({(x['output_sha256'],x['N'],x['C'],x['T']) for x in records})==1
        timings.append(str(path.relative_to(root)))
    assert len(timings)==8 and n==254 and len(shards)==16
    replay=list((root/'replay').glob('*/*/attempt001/final_complete.json'));assert len(replay)==6
    assert all(c.read(x)['requests']==3 for x in replay)
    health=lines(ROOT/p['reservation']/'private/health.jsonl')
    lease=c.read(ROOT/p['reservation']/'lease.json')
    known={lease['keeper_pid']} | {x['pid'] for x in lines(root/'worker_receipts.jsonl')} | {x['pid'] for x in lines(root/'postprocessing/worker_receipts.jsonl')}
    for item in health:
        clients={int(x) for x in item['clients'].split() if x.isdigit()}
        assert clients <= known and len(clients-{lease['keeper_pid']})<=1,('unidentified or concurrent MPS clients',clients)
    from datetime import datetime
    gaps=[(datetime.fromisoformat(b['utc'])-datetime.fromisoformat(a['utc'])).total_seconds() for a,b in zip(health,health[1:])]
    assert not gaps or max(gaps)<910
    c.write(out/'audit.json',dict(status='pass',requests=n,logical_shards=16,matched_replay_requests=18,
        timing_cells=8,timed_requests=24,warm_timing_requests=16,
        numeric_scorer_identity=identity,packages=packages,upstream_hashes_exact=True,
        actual_token_counts_and_native48_cap_verified=True,
        five_global_attention_outputs_per_denoising_call=True,
        selected_and_consumed_support_accounting_exact=True,
        discovery_equals_full_refresh_qk_scan=True,optional_tiles_are_full64_key_prefix=True,
        exceptional_fallback_refresh_units=fallback,geometry_invalidation_refresh_layer_calls=geometry,
        health_checks=len(health),max_health_gap_seconds=max(gaps) if gaps else None,
        health_clients_all_identified=True,one_computational_worker_verified=True,
        source_sha256=c.sha(Path(__file__)),root_protocol_sha256=c.sha(root/'protocol.json')))
    c.write(out/'final_complete.json',dict(status='pass',audit_sha256=c.sha(out/'audit.json')))

if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
