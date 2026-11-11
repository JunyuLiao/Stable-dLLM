"""Closing diagnostic rescore, privacy, source and immutable-history audit."""
import argparse, hashlib, json, statistics, subprocess, datetime
from pathlib import Path
from collections import defaultdict
from scripts import llada_online_study as c


def run(base,pub,out):
    from scripts import v31_official as official,v27_humaneval as he
    from scripts.multi_model_score import final_text
    c.verify(base);out.mkdir(parents=True,exist_ok=False);he.sandbox_preflight();numeric,_=official.aime_numeric_score()
    old=c.rows(c.REVIEW/'scored_records.jsonl');continuations=[];shams=0
    initial=(base/'initial_worker_handoff.md').read_text().split('\n## 13.')[0]
    assert (base.parent/'WORKER_HANDOFF.md').read_text().split('\n## 13.')[0]==initial
    source_versions={}
    for rev in subprocess.check_output(['git','log','--format=%H','--','scripts/llada_online_continuations.py'],text=True).splitlines():
        body=subprocess.check_output(['git','show',rev+':scripts/llada_online_continuations.py'])
        source_versions[hashlib.sha256(body).hexdigest()]=rev
    for attempt,expected in [('attempt001',55),('attempt002',55),('attempt003',24)]:
        leaf=base/'continuations'/attempt;protocol=c.read(leaf/'protocol.json');done=c.read(leaf/'final_complete.json')
        assert done['protocol_sha256']==c.sha(leaf/'protocol.json')
        assert protocol['source_sha256'] in source_versions
        public=c.rows(leaf/'records.jsonl');private=c.rows(leaf/'private/generation.private.jsonl')
        assert len(public)==len(private)==done['requests']==expected
        unique=set()
        for r,pr in zip(public,private):
            key=(r['suite'],r['id'],r['original'],r['intervention']);assert key not in unique;unique.add(key)
            assert hashlib.sha256(json.dumps(pr['tokens']).encode()).hexdigest()==r['output_sha256']==pr['output_sha256']
            row=next(x for x in c.read(base/'private/data/llada22'/f'{r["suite"]}.json') if x['id']==r['id'])
            if r['suite']=='aime26':score=float(numeric(final_text(pr['text']),row['gold'])['correct'])
            else:
                code,_=he.extract_code('<channel|>'+final_text(pr['text']),row['gold']['entry_point'])
                score=float(he.run_test(he.program_for(row['gold'],code))[0]) if code else 0.
            assert score==r['quality']
            if r['intervention']=='sham':
                ref=next(x for x in old if (x['suite'],x['arm'],x['id'],x['seed'])==(r['suite'],r['original'],r['id'],42))
                assert ref['output_sha256']==r['output_sha256'] and ref['quality']==score
                assert r['sham_replay_exact'];shams+=1
            continuations.append(r)
    probe=base/'matched_probe/attempt002';assert c.read(probe/'final_complete.json')['historical_replays_exact']
    assert c.read(probe/'protocol.json')['source_sha256']==c.sha(c.ROOT/'scripts/llada_online_matched_probe.py')
    assert len(c.rows(probe/'replays.jsonl'))==5
    assert all(x['mask_parity'] for x in c.rows(probe/'voting.jsonl'))
    grouped=defaultdict(list)
    for r in c.rows(probe/'metrics.jsonl'):grouped[r['suite'],r['method']].append(r)
    matched={}
    for (suite,method),rs in grouped.items():
        subset=[r for r in rs if r['nontrivial_matched_heads']]
        n=sum(r['nontrivial_matched_heads'] for r in subset)
        weighted=lambda field:sum(r[field]*r['nontrivial_matched_heads'] for r in subset)/n if n else None
        matched[suite+'/'+method]=dict(states=len(rs),heads=sum(r['heads'] for r in rs),
            exact_heads=sum(r['matched_heads'] for r in rs),nontrivial_exact_heads=n,
            error=weighted('matched_error'),blasst_error=weighted('matched_blasst_error'),
            retained_mass=weighted('matched_mass'),blasst_mass=weighted('matched_blasst_mass'),
            better_heads=sum(r.get('better_heads',0) for r in rs),worse_heads=sum(r.get('worse_heads',0) for r in rs),
            interpretation='Conditional on exact nontrivial per-head counts; excludes unattainable matches; selected states, no accuracy inference')
    vote=c.rows(probe/'voting.jsonl')
    votes=dict(states=len(vote),valid_votes=sum(r['valid_votes'] for r in vote),
        weighted_voter_changed=sum(r['weighted_voter_changed'] for r in vote),
        nonuniform_states=sum(r['weights_max']-r['weights_min']>1e-5 for r in vote),all_native_mask_parity=True)
    protected=c.read(base/'historical_inventory.json')
    for k,d in protected.items():assert c.sha(c.ROOT/k)==d,k
    blocked={'text','tokens','prompt','gold','completion','completions','token_ids','input_ids','password','api_key','credential'}
    def check(x):
        if isinstance(x,dict):
            assert not(set(x)&blocked),set(x)&blocked
            for v in x.values():check(v)
        elif isinstance(x,list):
            for v in x:check(v)
    files=[];private=[]
    roots=[base.parent,c.ROOT/'results/llada_full128_omission_20261110']
    for root in roots:
        for path in root.rglob('*'):
            if not path.is_file() or path.is_symlink():continue
            if 'private' in path.parts:
                private.append(path);continue
            if path.suffix not in ('.json','.jsonl'):continue
            if path.suffix=='.json':check(c.read(path))
            else:
                for r in c.rows(path):check(r)
            files.append(dict(path=str(path.relative_to(c.ROOT)),sha256=c.sha(path)))
    assert not subprocess.check_output(['git','ls-files',*[str(root/'**/private/**') for root in roots]],text=True).strip()
    for root in roots:
        candidates=[p for p in private if root in p.parents]
        if candidates:assert subprocess.run(['git','check-ignore','-q',str(candidates[0])]).returncode==0
    table=c.read(pub/'summary.json');full_seconds=sum(x['instrumented_seconds'] for x in table if x['scope']=='new_full_exploratory')
    health=c.rows(base.parent/'reservation/attempt001/private/health.jsonl')
    ts=[datetime.datetime.fromisoformat(x['utc']) for x in health]
    report=dict(status='pass',source_sha256=c.sha(Path(__file__)),
        original_independent_audit_sha256=c.sha(base/'final_audit/attempt001/audit.json'),
        newly_scored_continuations=len(continuations),exact_shams=shams,probe_exact_replays=5,
        continuation_source_commits=source_versions,protected_historical_files_unchanged=len(protected),
        initial_handoff_sections_1_through_12_unchanged=True,
        public_json_files_privacy_checked=len(files),private_files_not_tracked=True,
        full_generation_instrumented_seconds=full_seconds,
        health_checks=len(health),max_health_gap_seconds=max((b-a).total_seconds() for a,b in zip(ts,ts[1:])),
        claims='Exploratory; no speedup, noninferiority, general query-identity equivalence or root-cause claim')
    c.write(out/'audit.json',report);c.write(out/'matched_errors.json',matched);c.write(out/'voting.json',votes)
    c.write(out/'continuation_results.json',continuations);c.write(out/'public_json_inventory.json',files)
    c.write(out/'final_complete.json',dict(status='complete',audit_sha256=c.sha(out/'audit.json'),
        paired_full_results_unchanged=True,reservation_still_held_for_final_report=True))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('base',type=Path);a.add_argument('publication',type=Path);a.add_argument('out',type=Path)
    x=a.parse_args();run(x.base.resolve(),x.publication.resolve(),x.out.resolve())
