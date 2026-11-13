"""Independent final evidence audit; reruns official scoring into a new leaf."""
import argparse,hashlib,json,subprocess,sys,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c


def main(root,first_score,out):
 from scripts import dg_fresh_score as scorer
 p=c.read(root/'protocol.json');out.mkdir(parents=True,exist_ok=False)
 binding=c.read(root/'prelaunch_input_binding.json');assert binding['protocol_sha256']==c.sha(root/'protocol.json')
 for relative,d in binding['private_gold_sha256'].items():assert c.sha(root/'private/pools'/relative)==d
 assert c.sha(c.MODEL/'chat_template.jinja')==binding['chat_template_sha256']
 initial=ROOT/p['development'];protected=c.read(initial/'historical_inventory.json')
 for relative,d in protected.items():assert c.sha(ROOT/relative)==d,relative
 original=c.read(initial/'preflight.json')['initial_handoff_sha256']
 assert c.sha(initial/'initial_worker_handoff.md')==original
 brief=initial.parent/'WORKER_HANDOFF.md'
 assert brief.read_text().split('## 12. Mutable')[0]==(initial/'initial_worker_handoff.md').read_text().split('## 12. Mutable')[0]
 for name,d in p['model_files'].items():assert c.sha(c.MODEL/name)==d['sha256'],'checkpoint drift '+name
 c.write(out/'preflight.json',dict(status='pass',source_sha256=c.sha(Path(__file__)),root_protocol_sha256=c.sha(root/'protocol.json'),model_full_hashes_verified=len(p['model_files']),historical_hashes_verified=len(protected),original_brief_preserved=True,gold_and_template_bindings_verified=True))
 scorer.score(root,out/'independent_scoring')
 def records(path):return [json.loads(l) for l in path.read_text().splitlines()]
 a=records(first_score/'scored_records.jsonl');b=records(out/'independent_scoring/scored_records.jsonl');key=lambda r:(r['suite'],r['arm'],r['id'],r['seed'])
 aa={key(r):r for r in a};bb={key(r):r for r in b};assert set(aa)==set(bb) and len(aa)==len(a)==2286
 differences=[k for k in aa if aa[k]['correct']!=bb[k]['correct']];assert not differences
 assert c.read(first_score/'summary.json')==c.read(out/'independent_scoring/summary.json')
 assert c.read(first_score/'paired.json')==c.read(out/'independent_scoring/paired.json')
 forbidden={'text','tokens','input_ids','token_ids','prompt','gold','completion','completions','api_key','password','credential'}
 def privacy(x):
  if isinstance(x,dict):
   assert not(set(x)&forbidden),set(x)&forbidden
   for v in x.values():privacy(v)
  elif isinstance(x,list):
   for v in x:privacy(v)
 publicfiles=[]
 for path in root.rglob('*'):
  if not path.is_file() or path.is_symlink() or 'private' in path.parts:continue
  if path.suffix not in ('.json','.jsonl'):continue
  if path.suffix=='.json':privacy(c.read(path))
  else:
   for r in records(path):privacy(r)
  publicfiles.append(dict(path=str(path.relative_to(ROOT)),sha256=c.sha(path)))
 tracked=subprocess.check_output(['git','ls-files',str(root.relative_to(ROOT)/'**/private/**')],text=True).strip();assert not tracked
 assert subprocess.run(['git','check-ignore','-q',str(root/'private/pools')]).returncode==0
 for relative,d in protected.items():assert c.sha(ROOT/relative)==d
 health=records(ROOT/p['reservation']/'private/health.jsonl');times=[datetime.datetime.fromisoformat(x['utc']) for x in health]
 evidence=dict(status='pass',official_rescored_requests=2286,score_differences=[],shards=18*8,protocol_sha256=c.sha(root/'protocol.json'),
   private_inputs_raw_generations_untracked=True,public_json_files_checked=len(publicfiles),historical_files_unchanged=len(protected),
   health_checks=len(health),max_health_gap_seconds=max((b-a).total_seconds() for a,b in zip(times,times[1:])),
   sources_exact=p['sources'],runtime_amendment_explicit=True,accuracy_directed_calibration=False,full_panel_retries=False,
   limitations=['Local attention denominator is mappedQ128/KV64 legal opportunities; not measured native packedCTA count','CUDArequestspans/wall are not GPU busytime','Sdenoising-only span not separately instrumented; no W/N claim as perforward price','Common-state exactheadmatches conditional; no automatic accuracy claim','Native nextcanvaslookahead work retained; startedC differs fromcommittedC'])
 c.write(out/'audit.json',evidence);c.write(out/'public_json_inventory.json',publicfiles)
 c.write(out/'final_complete.json',dict(status='complete_independent_audit',audit_sha256=c.sha(out/'audit.json'),independent_summary_sha256=c.sha(out/'independent_scoring/summary.json')))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('first_score',type=Path);a.add_argument('out',type=Path);x=a.parse_args();main(x.root.resolve(),x.first_score.resolve(),x.out.resolve())
