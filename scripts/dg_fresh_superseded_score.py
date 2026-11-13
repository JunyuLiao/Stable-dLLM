"""Disclose the completed superseded V2 panel; never used for threshold choice."""
import argparse, json, sys, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c


def main(old, out):
    from scripts import v27_humaneval as official
    p=c.verify(old);out.mkdir(parents=True,exist_ok=False)
    official.sandbox_preflight()
    gold=c.read(old/'private/pools/humaneval/gold.json')
    leaf=old/'panels/humaneval/v2_cti_r4/attempt001'
    assert c.read(leaf/'final_complete.json')['status']=='complete'
    assert c.sha(ROOT/'scripts/v27_humaneval.py')==p['scorers']['humaneval']
    records=[]
    for shard in range(8):
        d=leaf/'runs'/f'shard{shard:03}'/'attempt001';receipt=c.read(d/'receipt.json')
        assert c.sha(d/'records.jsonl')==receipt['records_sha256']
        assert c.sha(d/'private/generation.private.jsonl')==receipt['private_sha256']
        public=[json.loads(line) for line in (d/'records.jsonl').read_text().splitlines()]
        private=[json.loads(line) for line in (d/'private/generation.private.jsonl').read_text().splitlines()]
        assert len(public)==len(private)
        for record,raw in zip(public,private):
            assert all(raw[k]==value for k,value in record.items())
            problem=gold[record['id']]
            code,reason=official.extract_code(raw['text'],problem['entry_point'])
            passed=bool(code and official.run_test(official.program_for(problem,code))[0])
            result=dict(record,correct=int(passed),extraction_reason=reason,
                status='superseded_count_search_panel_not_primary',scorer_sha256=p['scorers']['humaneval'])
            records.append(result);c.append(out/'scored_records.jsonl',result)
    assert len(records)==len({(r['id'],r['seed']) for r in records})==164
    eligible=sum(r['counts']['global_eligible'] for r in records);kept=sum(r['counts']['global_kept'] for r in records)
    c.write(out/'summary.json',dict(status='superseded_count_search_panel_not_primary',
        requests=164,correct=sum(r['correct'] for r in records),accuracy=statistics.mean(r['correct'] for r in records),
        calibration=c.read(leaf/'calibration.json'),global_sparsity=1-kept/eligible,
        N=sum(r['counts']['N'] for r in records),C=sum(r['counts']['C'] for r in records),T=sum(r['T'] for r in records),
        original_protocol_sha256=c.sha(old/'protocol.json'),source_sha256=c.sha(Path(__file__)),
        scorer_sha256=p['scorers']['humaneval'],
        disclosure='Extra full164request panel preserved across a prospective calibration-source amendment before any benchmark scoring; final-root full_retry=false is per-attempt, not absence of this superseded panel',
        accuracy_used_for_threshold_choice=False))
    c.write(out/'final_complete.json',dict(status='complete_superseded_official_scoring',records_sha256=c.sha(out/'scored_records.jsonl'),summary_sha256=c.sha(out/'summary.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('old',type=Path);parser.add_argument('out',type=Path)
    a=parser.parse_args();main(a.old.resolve(),a.out.resolve())
