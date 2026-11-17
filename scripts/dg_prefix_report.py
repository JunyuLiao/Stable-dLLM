"""Canonical official scoring, physical-work joins, paired tables and audits.

Analysis only: never imported by selector, sampler or generation workers.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts import dg_prefix_campaign as campaign
from scripts.dg_fresh_canonical import canonical_text, binding
from scripts.dg_fresh_score import code_quality, paired
from scripts.dg_fresh_result_tables import extraction_diagnostic, LABELS

def lines(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def joined(root):
    p=campaign.verify(root);groups={};shards=[]
    assert c.read(root/'generation_complete.json')['requests']==254
    for suite,arm in campaign.ARM.items():
        leaf=root/'panels'/suite/arm/'attempt001'
        done=c.read(leaf/'final_complete.json');panel=c.read(leaf/'protocol.json');cal=c.read(leaf/'calibration.json')
        assert done['status']=='complete' and done['panel_protocol_sha256']==c.sha(leaf/'protocol.json')
        assert panel['root_protocol_sha256']==c.sha(root/'protocol.json')
        assert cal['trials']==[] and not cal['accuracy_used'] and not cal['full_retry']
        inputs=c.read(root/'private/pools'/suite/(suite+'_generation_manifest.json'));data={x['id']:x for x in inputs}
        expected={(x['id'],s) for x in inputs for s in ([42,43,44] if suite=='aime26' else [42])}
        records=[]
        for shard in range(8):
            d=leaf/'runs'/f'shard{shard:03}'/'attempt001'
            receipt=c.read(d/'receipt.json');config=c.read(d/'config.json')
            assert c.read(d/'final_complete.json')['receipt_sha256']==c.sha(d/'receipt.json')
            assert receipt['records_sha256']==c.sha(d/'records.jsonl') and receipt['private_sha256']==c.sha(d/'private/generation.private.jsonl')
            public=lines(d/'records.jsonl');private=lines(d/'private/generation.private.jsonl')
            assert len(public)==len(private)==config['requests']
            for r,raw in zip(public,private):
                assert all(raw[k]==v for k,v in r.items())
                assert c.hashlib.sha256(json.dumps(raw['tokens']).encode()).hexdigest()==r['output_sha256']
                assert c.hashlib.sha256(json.dumps(data[r['id']]['prompt_tokens']).encode()).hexdigest()==r['prompt_sha256']
                assert r['arm']==arm and r['suite']==suite and r['parameter']==0. and r['cap']==8192
                assert r['rng_seed']==c.actual_seed(suite,r['id'],r['seed'])
                assert r['protocol_sha256']==c.sha(root/'protocol.json') and r['panel_protocol_sha256']==c.sha(leaf/'protocol.json')
                counts=r['counts'];w=r['consumer_work'];b=r['fixed_prefix_budget']
                assert b['prefix_tokens']==(1920 if suite=='aime26' else 128) and b['normal_quota_violations']==0
                assert w['refresh']['kept']==w['refresh']['eligible'] and w['refresh']['skipped']==0
                for key in ('eligible','kept','skipped','eligible_qk_pairs','kept_qk_pairs'):
                    assert w['pooled'][key]==w['refresh'][key]+w.get('held',{}).get(key,0)
                    assert w['pooled'][key]==w['first_canvas'][key]+w.get('subsequent_canvases',{}).get(key,0)
                assert counts['global_eligible']==w['pooled']['eligible'] and counts['global_kept']==w['pooled']['kept']
                assert counts['global_skipped']==w['pooled']['skipped']
                assert counts['N']==sum(int(k)*v for k,v in r['canvas_call_histogram'].items())
                assert counts['C']==sum(r['canvas_call_histogram'].values())
                assert counts['local_eligible']==counts['local_kept'] and counts['N']==counts['denoise_forwards']
                for prefix in ('layer/','head/','qblock/','phase/','length/','position/','support/'):
                    a=[v for k,v in r['allocation'].items() if k.startswith(prefix)]
                    assert sum(x['eligible'] for x in a)==counts['global_eligible'] and sum(x['kept'] for x in a)==counts['global_kept']
                assert {k for k in r['allocation'] if k.startswith('layer/')}=={'layer/05','layer/11','layer/17','layer/23','layer/29'}
                assert w['pooled']['mandatory_kept']==w['pooled']['mandatory_eligible']==counts['global_mandatory']
                records.append((r,raw,data[r['id']]))
            shards.append(dict(suite=suite,arm=arm,shard=shard,requests=len(public),records_sha256=c.sha(d/'records.jsonl'),private_sha256=c.sha(d/'private/generation.private.jsonl')))
        assert len(records)==len(expected)==done['requests']
        assert {(r['id'],r['seed']) for r,_,_ in records}==expected
        groups[suite,arm]=records
    return groups,shards

def score(root,out):
    groups,shards=joined(root)
    from scripts import v31_official as official,v27_humaneval as he
    numeric,identity=official.aime_numeric_score();he.sandbox_preflight()
    p=c.read(root/'protocol.json');out.mkdir(parents=True,exist_ok=False)
    c.write(out/'binding.json',dict(source_sha256=c.sha(Path(__file__)),decode=binding(root),numeric_identity=identity,
        official_scorer_hashes=p['scorers'],protocol_sha256=c.sha(root/'protocol.json'),frozen_before_scoring=True))
    gold=c.read(root/'private/pools/humaneval/gold.json');summary={}
    for (suite,arm),records in groups.items():
        rs=[]
        for r,raw,row in records:
            text=canonical_text(raw)
            if suite=='aime26':correct=float(numeric(he.final_text(text),row['expected'])['correct']);extra={}
            else:
                problem=gold[r['id']];code,reason=he.extract_code(text,problem['entry_point'])
                correct=float(he.run_test(he.program_for(problem,code))[0]) if code else 0.
                extra=dict(code_diagnostics=code_quality(code,problem['entry_point']),extraction_diagnostics=extraction_diagnostic(text,problem['entry_point']))
            record=dict(r,correct=correct,scorer_sha256=p['scorers'][suite],
                canonical_text_sha256=hashlib.sha256(text.encode()).hexdigest(),**extra)
            c.append(out/'scored_records.jsonl',record);rs.append(record)
        summary[suite+'/'+arm]=aggregate(rs)
    c.write(out/'summary.json',summary)
    c.write(out/'scorer_receipt.json',dict(status='pass',source_sha256=c.sha(Path(__file__)),shards=shards,records=254,
        canonical_markup_preserved=True,private_raw_generations_not_published=True,official_numeric_identity=identity))
    c.write(out/'final_complete.json',dict(status='complete_official_scoring',requests=254,
        scored_records_sha256=c.sha(out/'scored_records.jsonl'),summary_sha256=c.sha(out/'summary.json')))

def aggregate(rs):
    counts=Counter();work=defaultdict(Counter);diag=Counter();reasons=Counter()
    for r in rs:
        counts.update(r['counts'])
        for label,values in r.get('consumer_work',{}).items():work[label].update({k:v for k,v in values.items() if k!='sparsity'})
        d=r.get('extraction_diagnostics')
        if d:
            reasons[d['reason']]+=1;diag.update({k:int(v) for k,v in d.items() if k!='reason'})
    for values in work.values():values['sparsity']=values['skipped']/values['eligible']
    n=len(rs);N,C,T=counts['N'],counts['C'],sum(r['T'] for r in rs)
    return dict(requests=n,correct=int(sum(r['correct'] for r in rs)),accuracy=statistics.mean(r['correct'] for r in rs),
        N=N,C=C,committed_C=counts['committed_canvases'],T=T,N_per_request=N/n,C_per_request=C/n,
        committed_C_per_request=counts['committed_canvases']/n,N_per_C=N/C,T_per_request=T/n,
        EOS=sum(r['finish_reason'] in ('stop','eos') for r in rs),output_caps=sum(r['finish_reason']=='length' for r in rs),
        cap48_canvases=counts['native_denoising_cap_canvases'],global_sparsity=counts['global_skipped']/counts['global_eligible'],
        counts=dict(counts),consumer_work=dict(work),code_diagnostics=dict(diag),extraction_reasons=dict(reasons),
        per_seed_correct={str(s):sum(r['correct'] for r in rs if r['seed']==s) for s in sorted({r['seed'] for r in rs})},
        instrumented_request_seconds=sum(r['instrumented_generation_seconds'] for r in rs),
        cuda_request_span_seconds=sum(r['cuda_request_span_seconds'] for r in rs),
        full_generation_capture_count=sum(r['captures_inside'] for r in rs),
        peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rs),
        exceptional_fallback_refresh_units=sum(r.get('fixed_prefix_budget',{}).get('exceptional_fallback_refresh_units',0) for r in rs),
        normal_quota_violations=sum(r.get('fixed_prefix_budget',{}).get('normal_quota_violations',0) for r in rs))

def audit(root,out,score_a,score_b):
    p=campaign.verify(root);groups,shards=joined(root);out.mkdir(parents=True,exist_ok=False)
    a=lines(score_a/'scored_records.jsonl');b=lines(score_b/'scored_records.jsonl')
    assert len(a)==len(b)==254
    ref={(r['suite'],r['arm'],r['id'],r['seed']):r for r in b}
    for r in a:
        s=ref[r['suite'],r['arm'],r['id'],r['seed']]
        assert r==s,('independent rescore difference',r['suite'],r['id'],r['seed'])
    inventory=c.read(root/'historical_inventory.json')
    for name,d in inventory.items():assert c.sha(ROOT/name)==d,('historical mutation',name)
    for f,d in p['model_files'].items():assert c.sha(c.MODEL/f)==d['sha256']
    old=c.read(campaign.OLD/'protocol.json')
    for key in ('model_revision','model_files','inputs','packages','upstream_sources','scorers','numerical_runtime','cap','thinking','canvas','Q','KV','global_layers','dimension'):
        assert p[key]==old[key],('fairness drift',key)
    for name,d in old['sources'].items():assert c.sha(ROOT/name)==d
    publication=[];forbidden={'tokens','prompt_tokens','text','expected','gold','answer','completion','prompt','raw_text'}
    def privacy(value):
        if isinstance(value,dict):
            for k,v in value.items():
                assert k not in forbidden,('private payload field',k)
                privacy(v)
        elif isinstance(value,list):
            for v in value:privacy(v)
    for parent,dirs,files in __import__('os').walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if d!='private' and not Path(parent,d).is_symlink()]
        for name in files:
            path=Path(parent,name)
            if path.suffix in ('.json','.jsonl'):
                # prompt_tokens is a sanitized integer count in inherited
                # generation records, unlike private token-ID arrays.
                def check(value):
                    if isinstance(value,dict):
                        for k,v in value.items():
                            if k=='prompt_tokens' and isinstance(v,int):continue
                            assert k not in forbidden,('private payload',path,k)
                            check(v)
                    elif isinstance(value,list):
                        for x in value:check(x)
                for value in (lines(path) if path.suffix=='.jsonl' else [c.read(path)]):check(value)
                publication.append(str(path.relative_to(root)))
    tracked=subprocess_output(['git','ls-files','-z']).split('\0')
    assert not [x for x in tracked if x.startswith(str(root.relative_to(ROOT))) and ('/private/' in x or x.endswith('.pt'))]
    c.write(out/'audit.json',dict(status='pass',records=254,independent_official_rescore_differences=0,
        logical_shards=len(shards),historical_files_unchanged=len(inventory),checkpoint_files_full_hash_verified=len(p['model_files']),
        source_model_input_scorer_runtime_identities_match=True,quota_and_consumed_work_checks=True,
        public_json_privacy_files=len(publication),raw_inputs_and_generations_untracked=True,
        accuracy_directed_adjustments=False,protocol_sha256=c.sha(root/'protocol.json'),source_sha256=c.sha(Path(__file__))))
    c.write(out/'final_complete.json',dict(status='pass',audit_sha256=c.sha(out/'audit.json')))

def subprocess_output(cmd):
    import subprocess
    return subprocess.check_output(cmd,text=True)

def report(root,out,scored):
    out.mkdir(parents=True,exist_ok=False)
    new=lines(scored/'scored_records.jsonl')
    old_score=campaign.OLD/'postprocessing/attempt001/official_scoring/attempt001'
    old=lines(old_score/'scored_records.jsonl')
    rows=old+new;groups=defaultdict(list)
    for r in rows:groups[r['suite'],r['arm']].append(r)
    summary={s+'/'+a:aggregate(rs) for (s,a),rs in groups.items()}
    contrasts={}
    for suite,new_arm in campaign.ARM.items():
        for arm in c.ARMS:
            contrasts[suite+'/'+new_arm+'/'+arm]=paired(groups[suite,new_arm],groups[suite,arm])
    c.write(out/'summary.json',summary);c.write(out/'paired.json',contrasts)
    flat=[];work=[];text=['# Fixed prefix budgets with dense refresh', '',
        'Previously examined exploratory cohorts. This jointly changes prefix allocation and refresh output support; neither effect is isolated.', '',
        'Native model, sampler, prompts, seeds, 8192-token thinking-enabled caps, D512 consumer, graph-preserving eager compiler backend and MPS configuration match the completed fresh campaign. Refresh consumes full GLOBAL support; held calls use the saved mask. No thresholds or calibration.', '']
    labels=dict(LABELS,**{a:f'Prefix K{1920 if s=="aime26" else 128} + dense refresh' for s,a in campaign.ARM.items()})
    for suite in campaign.ARM:
        text += [f'## {suite}', '', '| Arm | Correct | Accuracy | GLOBAL sparsity | N/req | Started C/req | Committed C/req | N/C | T/req | Stop / cap | 48-cap canvases |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm in (*c.ARMS,campaign.ARM[suite]):
            s=summary[suite+'/'+arm];counts=s['counts']
            text.append(f"| {labels[arm]} | {s['correct']}/{s['requests']} | {100*s['accuracy']:.2f}% | {100*s['global_sparsity']:.2f}% | {s['N_per_request']:.2f} | {s['C_per_request']:.2f} | {s['committed_C_per_request']:.2f} | {s['N_per_C']:.2f} | {s['T_per_request']:.1f} | {s['EOS']} / {s['output_caps']} | {s['cap48_canvases']} |")
            flat.append(dict(suite=suite,arm=arm,**{k:v for k,v in s.items() if not isinstance(v,dict)},**counts))
        arm=campaign.ARM[suite];s=summary[suite+'/'+arm]
        text += ['', '| New-arm consumer support | Eligible tiles | Kept tiles | Skipped tiles | Sparsity | Kept valid keys | Kept QK pairs |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for scope,w in s['consumer_work'].items():
            text.append(f"| {scope} | {w['eligible']} | {w['kept']} | {w['skipped']} | {100*w['sparsity']:.2f}% | {w['kept_valid_keys']} | {w['kept_qk_pairs']} |")
            work.append(dict(suite=suite,arm=arm,scope=scope,**w))
        text += ['', '| Support accounting | Mandatory kept tiles | Optional prefix kept tiles | Mandatory valid keys | Optional valid keys | Prefix keys inside mandatory boundary |',
                 '|---|---:|---:|---:|---:|---:|']
        for scope in ('selected_on_refresh','refresh','held','pooled'):
            w=s['consumer_work'].get(scope)
            if w:text.append(f"| {scope} | {w['mandatory_kept']} | {w['optional_kept']} | {w['mandatory_valid_keys']} | {w['optional_valid_keys']} | {w['mandatory_prefix_valid_keys']} |")
        text += ['', 'Selected-on-refresh describes the saved budget mask; refresh consumer work is dense. Valid keys sum keys per head/Q128 unit; QK pairs also weight valid query rows. Mandatory boundary support is additional to the optional quota.', '',
                 '| Paired reference | Accuracy delta (pp) | Question-clustered 95% interval | Wins / losses |', '|---|---:|---:|---:|']
        for ref in ('dense_full_native_fix51994','allkept_global_sparse_consumer','mass_top_half_r4','v2_cti_r4','v2_cti_length_r4'):
            pair=contrasts[suite+'/'+arm+'/'+ref]
            text.append(f"| {labels[ref]} | {100*pair['delta']:+.2f} | [{100*pair['ci95'][0]:+.2f}, {100*pair['ci95'][1]:+.2f}] | {pair['gains']} / {pair['losses']} |")
        if suite=='humaneval':
            text+=['', '| HumanEval extraction | Extracted/parsed | Syntax failure | Missing entry | Substantive |', '|---|---:|---:|---:|---:|']
            for a in (*c.ARMS,arm):
                # Historical detailed diagnostics come from canonical saved
                # report; new diagnostics are independently reproduced twice.
                rs=groups[suite,a];d=Counter()
                if 'extraction_diagnostics' in rs[0]:
                    for r in rs:d.update({k:int(v) for k,v in r['extraction_diagnostics'].items() if k!='reason'})
                else:
                    historical=c.read(campaign.OLD/'final_report/attempt003/humaneval_code_diagnostics.json')
                    d.update(next(x for x in historical if x['arm']==a))
                text.append(f"| {labels[a]} | {d.get('parsed_function',0)} | {d.get('extraction_syntax_failure',0)} | {d.get('missing_entry',0)} | {d.get('substantive',0)} |")
        text+=['']
    for name,records in (('accuracy_denoising_work',flat),('consumer_work',work)):
        columns=list(dict.fromkeys(k for r in records for k in r))
        with (out/(name+'.csv')).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(records)
    text += ['## Timing and limits','',
        'C is actual started native canvases including lookahead; committed C is native commit forwards. N/C is pooled, never ceil(T/256). Stop means native stop/EOS finish reason. LOCAL, prefill and commit remain dense.', '',
        'Tile sparsity excludes full discovery QK and dense layers. Discovery pairs/passes, physical GLOBAL/LOCAL/prefill/commit work, audit request spans and peak allocation are in summary.json and the CSV. Instrumented request and CUDA-event spans are not clean latency or GPU busy time.', '',
        'Clean timing is a separate fixed-request check (AIME29 and HumanEval127 seed42, two warmups and three timed repeats), not cohort-average latency. Each timed trajectory must match saved output/N/C/T/work and capture/JIT counters must be zero. Clean timing receipts and reservation/health/release accounting are linked in the handoff.', '',
        'Paired bootstrap: 10000 draws, seed738; AIME seeds cluster by question. Intervals are exploratory and unadjusted. Neither nonsignificance nor local masks establish noninferiority, superiority or speedup. Native FA4 and fresh all-kept are distinct numerical paths. The qualified eager compiler backend is required; historical default-Inductor drift remains unresolved. October results are separate and are not reproduced by this lifecycle.']
    timing=[]
    text += ['', '| Current-reservation clean fixed-request latency | Arm | Median W (s) | N | Started C | T | Captures / JIT |',
             '|---|---|---:|---:|---:|---:|---:|']
    for done in sorted((root/'timing').glob('*/*/attempt001/final_complete.json')):
        suite,arm=done.relative_to(root/'timing').parts[:2]
        receipt=c.read(done);rs=[r for r in lines(done.parent/'records.jsonl') if r['timed']]
        assert len(rs)==3 and all(r['captures_inside']==r['compiles_inside']==0 for r in rs)
        r=rs[0];record=dict(suite=suite,arm=arm,median_W_seconds=receipt['median_W_seconds'],N=r['N'],C=r['C'],T=r['T'],timed_repeats=3)
        timing.append(record)
        text.append(f"| {suite} ({'29' if suite=='aime26' else '127'}, seed42) | {labels[arm]} | {record['median_W_seconds']:.6f} | {r['N']} | {r['C']} | {r['T']} | 0 / 0 |")
    c.write(out/'timing_summary.json',timing)
    text += ['', 'These are newly measured under the follow-up reservation, not pooled with prior-owner timings. Different output lengths and denoising trajectories limit latency comparisons; W includes prefill/commit and scheduling. Isolated attention-module and denoising-only S are unavailable.']
    (out/'README.md').write_text('\n'.join(text)+'\n')
    c.write(out/'final_complete.json',dict(status='complete_descriptive_report',source_sha256=c.sha(Path(__file__)),
        protocol_sha256=c.sha(root/'protocol.json'),report_sha256=c.sha(out/'README.md'),paired_cluster='question'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['score','audit','report']);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--score-a',type=Path);p.add_argument('--score-b',type=Path);a=p.parse_args()
    if a.mode=='score':score(a.root.resolve(),a.out.resolve())
    elif a.mode=='audit':audit(a.root.resolve(),a.out.resolve(),a.score_a.resolve(),a.score_b.resolve())
    else:report(a.root.resolve(),a.out.resolve(),a.score_a.resolve())
