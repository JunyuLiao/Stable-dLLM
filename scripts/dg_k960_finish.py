"""Official score, matched timing, independent audit and report for AIME K960."""
import argparse
from collections import Counter,defaultdict
import csv
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import types
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c,dg_k960_campaign as campaign,dg_prefix_report as original
from scripts import dg_fresh_clean_timing_strict as strict
from scripts.dg_fresh_score import paired
from scripts.dg_fresh_result_tables import LABELS
from scripts.gpu_reservation import environment

def joined(root):
    source=inspect.getsource(original.joined)
    assert "(1920 if suite=='aime26' else 128)" in source
    source=source.replace("(1920 if suite=='aime26' else 128)",'960').replace("['requests']==254","['requests']==90")
    namespace=dict(vars(original),campaign=campaign,__file__=__file__)
    exec(compile(source,__file__+':count_join','exec'),namespace)
    return namespace['joined'](root)

def score(root,out):
    source=inspect.getsource(original.score).replace('records=254','records=90').replace('requests=254','requests=90')
    namespace=dict(vars(original),campaign=campaign,joined=joined,__file__=__file__)
    exec(compile(source,__file__+':official_score','exec'),namespace)
    namespace['score'](root,out)

def timing(root,arm,out):
    source=inspect.getsource(strict.main)
    source=source.replace('from experiments.diffusiongemma_fresh_20261113 import native,runtime,sampler',
        'from experiments.diffusiongemma_fresh_20261113 import native,sampler\n from experiments.diffusiongemma_prefix_k960_20261117 import runtime')
    source=source.replace("leaf=root/'panels'/suite/arm/'attempt001'",
        "leaf=(root if arm=='mass_prefix_k960_dense_refresh_r4' else PREFIX if arm=='mass_prefix_k1920_dense_refresh_r4' else OLD)/'panels'/suite/arm/'attempt001'")
    source=source.replace("strip_audit(runtime.Runtime.attention,'route')",
        "strip_audit(runtime.Runtime.attention if arm in PREFIX_ARMS else runtime.FreshRuntime.attention,'route')")
    namespace=dict(vars(strict),c=types.SimpleNamespace(**dict(vars(c),verify=campaign.verify)),
        PREFIX=campaign.PREFIX,OLD=campaign.OLD,PREFIX_ARMS=('mass_prefix_k960_dense_refresh_r4','mass_prefix_k1920_dense_refresh_r4'),__file__=__file__)
    exec(compile(source,__file__+':clean_timing','exec'),namespace)
    c.write(out.parent/(out.name+'_binding.json'),dict(source_sha256=c.sha(Path(__file__)),
        original_source_sha256=c.sha(Path(strict.__file__)),transformed_source_sha256=c.hashlib.sha256(source.encode()).hexdigest(),
        changes=['new runtime namespace','matched original record path','appropriate route audit-removal method'],
        sampler_kernel_runtime_unchanged=True))
    namespace['main'](root,arm,'aime26',out)

def audit_report(root,out):
    p=campaign.verify(root);groups,shards=joined(root);out.mkdir(parents=True,exist_ok=False)
    c.write(out/'binding.json',dict(source_sha256=c.sha(Path(__file__)),protocol_sha256=c.sha(root/'protocol.json'),frozen_before_report=True))
    a=original.lines(root/'postprocessing/official_scoring/attempt001/scored_records.jsonl')
    b=original.lines(root/'postprocessing/independent_scoring/attempt001/scored_records.jsonl')
    assert len(a)==len(b)==90 and a==b,'independent official rescore mismatch'
    inventory=c.read(root/'historical_inventory.json')
    for path,digest in inventory.items():assert c.sha(ROOT/path)==digest,('historical mutation',path)
    prior=c.read(campaign.PREFIX/'protocol.json');fresh=c.read(campaign.OLD/'protocol.json')
    for key in ('model_revision','model_files','inputs','packages','upstream_sources','scorers','numerical_runtime','cap','thinking','canvas','Q','KV','global_layers','dimension'):
        assert p[key]==prior[key]==fresh[key],('fairness mismatch',key)
    for path,d in fresh['sources'].items():assert c.sha(ROOT/path)==d
    for path,d in prior['sources'].items():assert c.sha(ROOT/path)==d
    for path,d in p['model_files'].items():assert c.sha(c.MODEL/path)==d['sha256']
    import importlib.metadata,importlib.util
    assert {n:importlib.metadata.version(n) for n in p['packages']}==p['packages']
    site=Path(importlib.util.find_spec('vllm').origin).parent
    for path,d in p['upstream_sources'].items():assert c.sha(site/path)==d
    official=c.read(root/'postprocessing/official_scoring/attempt001/scorer_receipt.json')
    numeric=official['official_numeric_identity'];assert c.sha(ROOT/numeric['file'])==numeric['sha256']
    totals=Counter();work=defaultdict(Counter);fallback=0
    for r,raw,row in groups['aime26',campaign.ARM['aime26']]:
        k=r['counts'];w=r['consumer_work'];totals.update(k)
        assert k['N']>=k['C']>=k['committed_canvases']
        assert len(raw['tokens'])==r['T']<=8192
        assert max(map(int,r['canvas_call_histogram']))<=48
        assert r['canvas_call_histogram'].get('48',0)==k['native_denoising_cap_canvases']
        assert k['refresh_layer_calls']+k['held_layer_calls']==5*k['N']
        assert k['discovery_qk_pairs']==w['refresh']['eligible_qk_pairs']
        assert k['discovery_qk_passes']==k['refresh_layer_calls']
        assert k['global_kept_pairs']==w['pooled']['kept_qk_pairs']
        assert w['selected_on_refresh']['eligible']==w['refresh']['eligible']
        for scope,values in w.items():
            assert values['mandatory_kept']+values['optional_kept']==values['kept']
            assert values['optional_valid_keys']==64*values['optional_kept']
            work[scope].update({x:y for x,y in values.items() if x!='sparsity'})
        fallback+=r['fixed_prefix_budget']['exceptional_fallback_refresh_units']
    for w in work.values():w['sparsity']=w['skipped']/w['eligible']
    imported=c.read(root/'panels/aime26'/campaign.ARM['aime26']/'attempt001/import_receipt.json')['project_modules']
    assert not [m for m in imported if m.startswith('experiments.') and not m.startswith(('experiments.diffusiongemma_fresh_20261113','experiments.diffusiongemma_prefix_k960_20261117'))]
    timings=[]
    for path in sorted((root/'timing/aime26').glob('*/attempt001/final_complete.json')):
        records=original.lines(path.parent/'records.jsonl');done=c.read(path)
        assert len(records)==5 and sum(x['timed'] for x in records)==3
        assert all(x['captures_inside']==x['compiles_inside']==0 for x in records if x['timed'])
        assert len({(x['output_sha256'],x['N'],x['C'],x['T']) for x in records})==1
        t=records[-1];timings.append(dict(arm=path.parent.parent.name,median_W_seconds=done['median_W_seconds'],N=t['N'],C=t['C'],T=t['T']))
    assert len(timings)==5
    labels=dict(LABELS,mass_prefix_k1920_dense_refresh_r4='Prefix K1920 + dense refresh',mass_prefix_k960_dense_refresh_r4='Prefix K960 + dense refresh')
    old=original.lines(campaign.OLD/'postprocessing/attempt001/official_scoring/attempt001/scored_records.jsonl')
    previous=original.lines(campaign.PREFIX/'postprocessing/official_scoring/attempt001/scored_records.jsonl')
    comparisons=defaultdict(list)
    for r in old+previous+a:
        if r['suite']=='aime26':comparisons[r['arm']].append(r)
    for records in comparisons.values():assert len(records)==90
    summary={arm:original.aggregate(records) for arm,records in comparisons.items()}
    pairs={arm:paired(a,records) for arm,records in comparisons.items() if arm!=campaign.ARM['aime26']}
    for arm,records in comparisons.items():
        if arm.startswith('mass_prefix_'):
            allocated=defaultdict(Counter)
            for r in records:
                for scope,w in r['consumer_work'].items():allocated[scope].update({k:v for k,v in w.items() if k!='sparsity'})
            for w in allocated.values():w['sparsity']=w['skipped']/w['eligible']
            summary[arm]['consumer_work']=dict(allocated)
    c.write(out/'summary.json',summary);c.write(out/'paired.json',pairs);c.write(out/'timing_summary.json',timings)
    c.write(out/'consumer_work.json',dict(work))
    rows=[];workrows=[];text=['# AIME26 mass ranking: K960 prefix budget with dense refresh','',
        'Previously examined exploratory cohort:30questions x seeds42/43/44,90requests. K960 was fixed from count-only prior trajectory analysis. No new threshold calibration or accuracy-directed adjustment. Native sampler/model/prompts/caps/runtime/consumer remain unchanged.','',
        '| Arm | Correct /90 | Accuracy | GLOBAL sparsity | N/request | Started C/request | Committed C/request | N/C | T/request | Stop / output cap | 48-cap canvases |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in (*c.ARMS,'mass_prefix_k1920_dense_refresh_r4',campaign.ARM['aime26']):
        s=summary[arm];k=s['counts']
        text.append(f"| {labels[arm]} | {s['correct']} | {100*s['accuracy']:.2f}% | {100*s['global_sparsity']:.2f}% | {s['N_per_request']:.2f} | {s['C_per_request']:.2f} | {s['committed_C_per_request']:.2f} | {s['N_per_C']:.2f} | {s['T_per_request']:.1f} | {s['EOS']} / {s['output_caps']} | {s['cap48_canvases']} |")
        row=dict(suite='aime26',arm=arm,**{x:y for x,y in s.items() if not isinstance(y,dict)});row.update(k);rows.append(row)
    text+=['','C counts native started canvases including lookahead; committed C counts commit forwards. N/C is pooled. GLOBAL tile sparsity includes mandatory support and dense refresh, while LOCAL/prefill/commit remain dense.','',
        '| New K960 work scope | Eligible tiles | Kept | Skipped | Sparsity | Mandatory kept | Optional kept | Kept valid keys | Kept QK pairs |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for scope,w in work.items():
        text.append(f"| {scope} | {w['eligible']} | {w['kept']} | {w['skipped']} | {100*w['sparsity']:.2f}% | {w['mandatory_kept']} | {w['optional_kept']} | {w['kept_valid_keys']} | {w['kept_qk_pairs']} |")
        workrows.append(dict(scope=scope,**w))
    text+=['','The selected-on-refresh budget mask is saved for later held calls; it is never charged as refresh consumer work. Refresh actually consumes full support through the unchanged fresh D512 Triton consumer. K960 means15optional wholly-prefix tiles plus4/5mandatory canvas/boundary tiles when available, with short-prefix saturation. Discovery QK is counted separately; tile sparsity does not represent total FLOPs or speedup.','',
        '| Paired reference | Accuracy delta pp | Question-clustered95% interval pp | Gains / losses |','|---|---:|---:|---:|']
    for arm in (*c.ARMS,'mass_prefix_k1920_dense_refresh_r4'):
        v=pairs[arm];text.append(f"| {labels[arm]} | {100*v['delta']:+.2f} | [{100*v['ci95'][0]:+.2f}, {100*v['ci95'][1]:+.2f}] | {v['gains']} / {v['losses']} |")
    text+=['','Intervals use10000bootstrap draws,seed738,three seeds clustered byquestion, exploratory/unadjusted. Neither nonsignificance nor a matching pooled tile percentage establishes noninferiority or equal per-request allocation. K960 versusK1920 changes only budget; versus original half-mass also changes refresh support.','',
        '| Clean AIME29 seed42 timing | Median request W seconds | N | Started C | T |','|---|---:|---:|---:|---:|']
    for t in timings:text.append(f"| {labels[t['arm']]} | {t['median_W_seconds']:.6f} | {t['N']} | {t['C']} | {t['T']} |")
    text+=['','All five timing cells are measured under the new task MPS owner with two warmups and three timed repeats, exact benchmark output/N/C/T/physical-work replay, and zero timed captures/JIT. These are one predetermined request per arm, not clean full-cohort latency; trajectories differ. W includes prefill/commit and host scheduling. Isolated denoising S, attention-module timing and actualGPUbusy seconds are unavailable.','',
        'The exact pinned setup is DiffusionGemma-26B-A4B-it revisionf7f5b7f5fa82ffc52addd066915886d497f5517b,BF16,batch1,H100,MPS; graph-preserving eager compilerbackend/custom_opsall, vLLM0.30,context12288,cache6GiB; thinkingON/output8192; nativecanvas256,max48. Only GLOBAL layers5/11/17/23/29,Q128/KV64,D512. Ranking remains full-softmax tile mass max over valid Q128rows, deterministic tile-ID ties; dense refresh1/5/9 and3heldcalls, resetcanvas/request,no sticky/carry. Native FA4 dense and all-kept consumer are separate numerical paths. Historical default-Inductor drift remains unresolved. No October selector implementation is used.','',
        'Full totals, per-seed correctness, GLOBAL/LOCAL/prefill/commit counts, mandatory/optional and actual-key/pair work, discovery counts, instrumented request/CUDA spans and peak allocation are in summary.json and CSV. Instrumented spans include audits and diagnostics; CUDA spans include scheduling gaps, notGPUbusy seconds. Source/model/input/scorer/coverage/shard/budget/privacy/fairness/history audits and independent official rescore must pass before final completion.']
    for name,data in (('accuracy_denoising_work',rows),('consumer_work',workrows)):
        columns=list(dict.fromkeys(k for row in data for k in row))
        with (out/(name+'.csv')).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(data)
    (out/'README.md').write_text('\n'.join(text)+'\n')
    # Public privacy audit, including new scored records and execution receipts.
    forbidden={'tokens','text','expected','gold','answer','completion','prompt','raw_text'};files=0
    def check(v):
        if isinstance(v,dict):
            for k,y in v.items():
                assert k not in forbidden,('private payload',k)
                assert k!='prompt_tokens' or isinstance(y,int)
                check(y)
        elif isinstance(v,list):
            for y in v:check(y)
    for parentpath,dirs,names in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if d!='private' and not Path(parentpath,d).is_symlink()]
        for name in names:
            path=Path(parentpath,name)
            if path.suffix=='.json':check(c.read(path));files+=1
            elif path.suffix=='.jsonl':
                for v in original.lines(path):check(v)
                files+=1
    tracked=subprocess.check_output(['git','ls-files'],text=True).splitlines()
    assert not [f for f in tracked if f.startswith(str(root.relative_to(ROOT))) and ('/private/' in f or f.endswith('.pt'))]
    c.write(out/'audit.json',dict(status='pass',official_rescored_requests=90,score_differences=0,logical_shards=len(shards),
        protected_historical_files_unchanged=len(inventory),checkpoint_files_full_hash_verified=len(p['model_files']),
        model_source_runtime_input_scorer_identity=True,normal_budget_violations=0,exceptional_fallback_refresh_units=fallback,
        new_arm_and_layer_scope_verified=True,discovery_full_refresh_work_exact=True,public_json_privacy_files=files,
        private_inputs_raw_generations_untracked=True,timing_cells=5,timed_capture_and_JIT=0,
        protocol_sha256=c.sha(root/'protocol.json'),source_sha256=c.sha(Path(__file__))))
    c.write(out/'final_complete.json',dict(status='complete_official_results_audited',requests=90,
        report_sha256=c.sha(out/'README.md'),audit_sha256=c.sha(out/'audit.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['score','timing','audit_report']);p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--arm');a=p.parse_args()
    if a.mode=='score':score(a.root.resolve(),a.out.resolve())
    elif a.mode=='timing':timing(a.root.resolve(),a.arm,a.out.resolve())
    else:audit_report(a.root.resolve(),a.out.resolve())
