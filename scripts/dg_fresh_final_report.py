"""Reviewable report from completed official results and independently audited work."""
import argparse,json,re,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.dg_fresh_result_tables import LABELS


def main(root,post,diagnostic,superseded,out):
    assert c.read(post/'final_complete.json')['status']=='complete_postprocessing'
    assert c.read(post/'independent_audit/attempt001/final_complete.json')['status']=='complete_independent_audit'
    assert c.read(superseded/'final_complete.json')['score_differences']==0
    out.mkdir(parents=True,exist_ok=False)
    summary=c.read(post/'official_scoring/attempt001/summary.json');paired=c.read(post/'tables/attempt001/paired_all.json')
    tables=(post/'tables/attempt001/tables.md').read_text()
    lines=['# Fresh DiffusionGemma sparse attention: completed exploratory evaluation','',
        'All 2,286 primary generations are complete and officially scored, with independent rescoring and mixed-provenance/source/fairness/shard/privacy/historical-integrity audits. The study implements six fresh GLOBAL selectors, uniform four-call reuse, and three fresh dense/all-kept controls. These are previously examined exploratory cohorts; calibration uses benchmark-derived prompts for tile counts only.','',
        'Length-adapted V2 has the highest observed AIME score (54/90), followed by cumulative D512 (53/90), against corrected dense 47/90. V2 and BLASST each score48/90. HumanEval scores are157/164 for V2,158/164 for BLASST/dense, and159/164 for length-V2/C-gate/cumulative. These small quality differences and unmatched full-panel work do not establish universal method superiority or noninferiority.','',
        '## Setup and controls','',
        '`DiffusionGemma-26B-A4B-it` revision `f7f5b7f5fa82ffc52addd066915886d497f5517b`, BF16, batch1, one H100. GLOBAL layers5/11/17/23/29 have16query heads,2KV heads,D512; only GLOBAL denoising is sparse. The other 25 LOCAL layers, prefill and commit remain native dense. Decisions are per-query-head Q128/KV64; the rows32 consumer physically skips retained-list QK/PV tiles. All four or five KV64 tiles overlapping the256-token current canvas are mandatory. Refresh calls1/5/9/... use current Q/K/V; hold three calls; reset at each canvas/request. No sticky retention, cross-canvas carry, extra model forward or sampler/EOS/stopping change.','',
        'AIME26:30problems × panel seeds42/43/44 (90requests), official numeric final-response scoring. HumanEval:164problems × seed42, official sandboxed functional tests on extracted complete functions. Both retain thinking and8192new-token caps, native48-call canvas limit, and native proposal/acceptance/re-noising/confidence/stability/entropy/temperature rules. Exact prompt, tokenizer, checkpoint, scorer and SHA-derived per-question RNG identities are frozen. Returned token length includes thinking.','',
        'Numerical runtime is explicitly amended: mode3/backend=eager/native custom_ops=all with actual FULL or PIECEWISE CUDA graphs and native FA4,6GiBKV cache,max context12288,private MPS. This is not enforce_eager. Default Inductor failed pre-sampling cross-process native-logit reproducibility; its precise offending operation remains unresolved. No old Inductor timing or accuracy is pooled. All compared arms share the qualified runtime, and eight full-request replays verified exact outputs/N/C/T/work after reservation reacquisition.','',
        'FULL and PIECEWISE native controls have identical output hashes and N/C/T for254/254requests. All-kept uses the fresh D512 consumer and changes output hashes for254/254, despite operator qualification; its accuracy is50/90 AIME and157/164 HumanEval. It remains a separate matched-consumer control, rather than being treated as numerically identical to native dense.','',
        '## Accuracy, trajectory and actual tile sparsity','',tables,'',
        'EOS/stop means the native finish-reason category. N counts every actual denoising call; C counts started canvases including native lookahead before completion. Committed canvases are reported separately in the machine-readable table. Pooled N/C does not by itself measure convergence quality. Mass ranking uses fewer calls and returns much shorter output, while requiring more calls per canvas: AIME17.21 versus dense12.73, and HumanEval15.64 versus7.59. Its fewer calls therefore do not show faster canvas convergence. This trajectory observation does not establish the specific attention perturbation causing any answer failure.','',
        'Tile sparsity is actual GLOBAL denoising Q128/KV64 physical consumer work including mandatory tiles, not model FLOPs, KV-read savings or speedup. LOCAL work is a mapped legal Q128/KV64 denominator, not a measurement of native packed CTAs. Approximately50%GLOBAL tile sparsity corresponds to roughly17–19%of the combined mapped denoising-tile denominator on AIME, and about7–17%on HumanEval across these arms. See `accuracy_denoising_work.csv` for totalN/C/T, committedC, cap hits, eligible/kept/skipped tiles, token-pair counts and overall mapped denominators.','',
        '## Calibration and fairness','',
        '| Task | Method | Threshold | Calibration sparsity | Full sparsity | Candidates |','|---|---|---:|---:|---:|---:|']
    for suite in ('aime26','humaneval'):
        for arm in c.ARMS[4:]:
            s=summary[suite+'/'+arm];cal=s['calibration'];ch=cal['chosen']
            lines.append(f"| {suite} | {LABELS[arm]} | {ch['parameter']:.8g} | {100*ch['sparsity']:.2f}% | {100*s['global_sparsity']:.2f}% | {len(cal['trials'])} |")
    lines += ['',
        'Thresholds are independently calibrated per method/task on six fixed prompt-length-stratified prompts, seed42, at most ten candidates. Selection minimizes distance of pooled actual GLOBAL tile sparsity to50%; no gold, correctness, parseability or output length is used. C-gate tau, length-V2 theta, cumulative epsilon and BLASST log_kappa are distinct parameters. Dynamic lambda/theta ranges appear in `calibration.json`. Full-panel misses are retained without retuning. HumanEval mass ranking reaches39.53%, C-gate67.84%; these are not comparisons at matched50%. AIME BLASST and length-V2 reach about45%, unlike V2/C-gate/cumulative near49–50%.','',
        'For fixed mass ranking, half-budget includes mandatory support. The first canvas leaves no optional half-budget tile in162/164HumanEval prompts and30/30AIME prompts; mandatory floor exceeds rounded half for138/164 and28/30 respectively. Native captures and mandatory counters agree. Aggregate equality cannot establish equal per-request/head/layer/step allocation.','',
        'The old one-sided count search missed an intermediate V2 point before any accuracy scoring. The separately preserved extra HumanEval panel scores147/164 at69.58% full sparsity, with meanT324.0; its calibration point was34.72%. The prospective two-sided search found50.13% calibration, yielding the primary V2 result157/164 at58.73% full sparsity. This extra164request panel is disclosed separately; per-attempt full_retry=false does not mean no superseded panel existed. The amendment was decided from counts before benchmark scoring.','',
        'The pause retained2166requests. Continuation generated only120missing primary requests after exact8request replay gates under a new MPS owner. Original record/root hashes remain unchanged; C-gate is an explicit byte-identical60+30assembly with source provenance. No failed or partial attempts are overwritten.','',
        '## Paired quality uncertainty','',
        'Unadjusted10,000draw percentile bootstrap intervals cluster AIME’s three seeds by question (30clusters); HumanEval uses164question clusters. Deltas are percentage points against corrected FULL dense. These exploratory intervals do not establish equivalence or noninferiority.','',
        '| Task | Method | Delta vs dense | Paired95% interval | Gains / losses |','|---|---|---:|---:|---:|']
    for suite in ('aime26','humaneval'):
        for arm in c.ARMS[4:]:
            x=paired[suite+'/'+arm+'/dense_full_native_fix51994'];lo,hi=[100*v for v in x['ci95']]
            if abs(lo)<1e-10:lo=0.
            lines.append(f"| {suite} | {LABELS[arm]} | {100*x['delta']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {x['gains']} / {x['losses']} |")
    lines += ['','## HumanEval validity and local mask evidence','',
        'All extracted entry functions have substantive bodies; no docstring-only/stub-only extracted functions occur. FULL extracts160functions with3syntax failures and1missing-final response; V2 extracts160 with2syntax failures and2missing-final responses; BLASST extracts162 with2syntax failures; length-V2 extracts161 with3syntax failures; C-gate extracts160 with2syntax failures/2missing-final; cumulative extracts160 with4syntax failures. Mass ranking has158extracted functions and6missing-entry failures, alongside much shorter returned output. Counts describe failure modes; they do not prove the attention perturbation causing an individual failure.','',
        'The common-state diagnostic covers97GLOBAL5native states on fixed first-request trajectories, with no extra model forward or accuracy-based state selection. It measures ordinary retained-support full-D512 attention error normalized by value RMS and retained mass. Seven diagnostic threshold factors attempt per-head/Q128 count matching against mass ranking. Nontrivial exact-match coverage is conditional and differs by method; only compare each method with its mass reference on those same units. The matched errors are close and not uniformly improved by value information. No conclusion about final accuracy follows from these local errors, and pre-refresh old-mask statistics are not the newly consumed refresh mask. `matched_mask.json` reports coverage and comparable-unit errors.','',
        'Native C-gate observation and reset accounting pass. First/reset weight remains4; observed minimum weights approach1. AIME has10105uniform-four refresh-layer calls and26085history refresh-layer calls; HumanEval has5375and7945. Per-request native accepted/re-noised totals and actual max-risk voting rows are recorded. The primary result changes both routing threshold/work allocation and weighting; it is not a matched-mask causal ablation of query protection. In particular, HumanEval67.84%full sparsity must accompany its159/164accuracy.','',
        '## Measured efficiency','',
        '| Task | Method | Fixed-request median wall(s) | N | C | T |','|---|---|---:|---:|---:|---:|']
    timing=[]
    for suite in ('humaneval','aime26'):
        for arm in c.ARMS:
            leaf=post/'clean_timing'/suite/arm/'attempt001';done=c.read(leaf/'final_complete.json');rs=[json.loads(l) for l in (leaf/'records.jsonl').read_text().splitlines()];r=rs[-1]
            assert done['audit_benchmark_output_N_C_T_exact'] and done['no_capture_compile_inside']
            lines.append(f"| {suite} | {LABELS[arm]} | {done['median_W_seconds']:.4f} | {r['N']} | {r['C']} | {r['T']} |")
            timing.append(dict(suite=suite,arm=arm,median_W_seconds=done['median_W_seconds'],N=r['N'],C=r['C'],T=r['T']))
    lines += ['',
        'These are three warmed repeats of one prespecified request per task/arm (HumanEval127 and AIME29), not a clean full-panel latency study. Every repeat matches saved benchmark outputs/N/C/T and physical tile counts; timed repeats have zero new CUDA captures/JIT events. Observer-statistic reductions and audit weight/voter stores are removed, but fused kernel auxiliary outputs and lightweight routing bookkeeping remain measured. CUDA request-event spans include host scheduling gaps and are not GPU busytime. Isolated denoisingS and complete native attention-module latency were not separately measured, so no W/N per-forward price is claimed.','',
        'The isolated GLOBAL adapter measures gather+discovery+list construction+consumer on common captured tensors, excluding native QKV projections/cache update/other layers. Its refresh versus held results and native-state component profiles are supplemental, not request speedup estimates. Rows32 reduced median consumer time from.11299 to.09430ms on30qualified native states with bitwise parity; cached lists avoid held-call compaction. The adapter still gathers all visibleKV every call. Refresh adds fullQK plus Gaussian projection/projectedPV or fullD512PV; mass/BLASST also incur an unused shared VRMS reduction in this frozen implementation. FullD512 memory pressure logged recovered allocator retries during calibration and timing warm-up. These costs prevent inferring end-to-end gain from sparsity.','',
        '## Reproducibility, failures and evidence','',
        'Fresh sources were derived from the mathematical brief; no previous project sparse implementations were read/copied/imported during the campaign. Native model/runtime, upstream primitives, prompts/scorers and reservation infrastructure were reused. This is not a formal personnel clean-room claim. Yuhan’s mass/reuse lineage and Junyu’s value/query protection remain attributed separately. The requested attention-mass method is named V3 in the user request and V31 in the handoff; the implemented port is `mass_top_half_r4`, with its exact budget law frozen.','',
        'Operator qualification passed53checks and42adversarial cases, plus repeated cross-process native method/control gates. The upstream D512 sparse-list integration failed a partial-mask test and was not used; the fresh common-softmax D512 consumer passed the unchanged tolerance. Default Inductor replay failure, allocator retry, failed/superseded attempts and auxiliary parent malloc-on-exit incidents remain preserved. No sampler, EOS, output cap, value rank or threshold was silently changed to repair them.','',
        'Official scoring decodes immutable token IDs with the checkpoint tokenizer while retaining thought/final special tokens. vLLM display text strips these delimiters and was not fed to the frozen final-channel extractor. All1476HumanEval decodes matched native HF decoding; the issue was caught before any benchmark score. Independent rescoring reproduces2286primary+164superseded correctness values exactly; source/model/scorer/input identities,144primarylogicalshards, privacy and historical checks are separate receipts. Private inputs, gold, generated text, token IDs and tensors remain outside Git.','',
        'The resource release receipt and final worker handoff are separate finalization evidence. A supervisor’s independent scientific review remains pending; the worker’s independent rescore/audit is not represented as that external review.','']
    resources=root/'resource_accounting/attempt001/summary.json'
    if resources.exists():
        r=c.read(resources);position=lines.index('## Reproducibility, failures and evidence')
        lines[position:position]=['## Resource accounting','',
            f"The 2,286 primary audited requests accumulated {r['primary_audit_request_wall_seconds']:,.2f} request-wall seconds; CUDA request-event spans total {r['primary_audit_CUDA_request_span_seconds']:,.2f} seconds. Recorded generation-worker elapsed time totals {r['recorded_generation_worker_wall_seconds']:,.2f} seconds, including model loading, warm-up and calibration. Postprocessing-worker elapsed time totals {r['recorded_postprocessing_worker_wall_seconds']:,.2f} seconds and includes CPU scoring. These overlapping totals must not be added. Exact total GPU busy seconds are unavailable; two interrupted historical workers lack complete wall-time receipts. H100 reservation intervals include coding/idle gaps and the briefly released second preflight; the final release receipt provides their endpoint. See `resource_accounting.json` for scope and limitations.",'']
    def readable(line):
        if line.startswith(('#','|')):return line
        parts=re.split(r'(`[^`]*`)',line)
        for i,part in enumerate(parts):
            if i%2:continue
            part=re.sub(r'(?<=[a-z])(?=\d)', ' ',part)
            part=re.sub(r'(?<=\d)(?=[A-Za-z])', ' ',part)
            part=re.sub(r'(?<=%)(?=[A-Za-z])', ' ',part)
            part=re.sub(r',(?=[A-Za-z])', ', ',part)
            part=re.sub(r',(?=\d{1,3}/)', ', ',part)
            part=re.sub(r'(?<=[A-Za-z]),(?=\d)', ', ',part)
            for a,b in [('GiBKV','GiB KV'),('GLOBAL5 native states','native states from GLOBAL layer 5'),
                        ('fullQK','full QK'),('projectedPV','projected PV'),('VRMS','V RMS'),
                        ('visibleKV','visible KV'),('fullD512','full D512'),('primarylogicalshards','primary logical shards'),
                        ('denoisingS','denoising S')]:part=part.replace(a,b)
            parts[i]=part
        return ''.join(parts)
    (out/'README.md').write_text('\n'.join(readable(line) for line in lines));c.write(out/'timing_summary.json',timing)
    copies=[]
    for source in sorted((post/'tables/attempt001').iterdir()):
        if source.suffix not in ('.csv','.json') or source.name=='final_complete.json':continue
        with (out/source.name).open('xb') as stream:stream.write(source.read_bytes())
        copies.append(dict(file=source.name,source_sha256=c.sha(source)))
    for name in ('matched_mask.json','adapter_timing.json'):
        source=diagnostic/name
        with (out/name).open('xb') as stream:stream.write(source.read_bytes())
        copies.append(dict(file=name,source_sha256=c.sha(source)))
    if resources.exists():
        with (out/'resource_accounting.json').open('xb') as stream:stream.write(resources.read_bytes())
        copies.append(dict(file='resource_accounting.json',source_sha256=c.sha(resources)))
    c.write(out/'report_receipt.json',dict(status='complete_reviewable_worker_report',source_sha256=c.sha(Path(__file__)),
        summary_sha256=c.sha(post/'official_scoring/attempt001/summary.json'),independent_audit_sha256=c.sha(post/'independent_audit/attempt001/audit.json'),
        report_sha256=c.sha(out/'README.md'),primary_requests=2286,previously_examined_exploratory=True,table_copies=copies,
        no_speedup_from_sparsity=True,no_noninferiority_from_nonsignificance=True,supervisor_review_pending=True))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','post','diagnostic','superseded','out'):p.add_argument(name,type=Path)
    x=p.parse_args();main(x.root.resolve(),x.post.resolve(),x.diagnostic.resolve(),x.superseded.resolve(),x.out.resolve())
