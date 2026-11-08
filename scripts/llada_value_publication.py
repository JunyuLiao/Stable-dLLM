"""Compact final publication from immutable scored/operator/arithmetic reports."""
import argparse,csv,json,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import read,rows,write,sha
def main(out):
    study=ROOT/'results/llada_value_kernel_20261108';report=study/'report/attempt002'
    assert read(report/'final_complete.json')['status']=='complete'
    fp=read(study/'fp32_audit/attempt002/receipt.json');assert fp['status']=='pass'
    out.mkdir(parents=True,exist_ok=False);summary=read(report/'summary.json')
    labels={'dense_flash':'Dense Flash','online_v2_cti':'V2-CTI optimized','online_cgate':'C-gate optimized'}
    order=['aime26','humaneval','ruler128k','longbench_v2'];names={'aime26':'AIME26','humaneval':'HumanEval','ruler128k':'RULER128K','longbench_v2':'LongBench v2'}
    table=[]
    for suite in order:
        for arm in labels:
            r=summary[f'optimized_io_reuse/{arm}/{suite}'];table.append(dict(benchmark=names[suite],method=labels[arm],**r))
    with (out/'results.csv').open('w') as f:
        columns=[k for k in table[0] if k!='counts'];writer=csv.DictWriter(f,columns,extrasaction='ignore');writer.writeheader();writer.writerows(table)
    lines=['# LLaDA2.2-mini value-aware kernel optimization','','The best tested implementation improves the earlier value-aware pipeline. It does **not** meet the faster-than-dense refresh target. Native request gains are mixed and sometimes include changed denoising trajectories. The implementation remains an opt-in research variant.','',
    'Implemented: exact current-first online QK/softmax/Gaussian32 PZ, conditional full-D128 PV, cached committed-prefix projections with reference FP32 CUBLAS, packed GQA discovery, producer/consumer overlap, warp-local admission, once-per-refresh compact masks, split FA4 held attention, fused native C-gate observations and byte-preserving KV staging. Four-call reuse, canvas/edit resets, thresholds, sampling and stopping are unchanged. KV staging is applied to the matched dense controls too.','',
    'Setup: model revision e4f77d25ab5ca86f2223c6cdc6a72b887e20c8a5; numerical snapshot224f8f11; one H10080GB; all denoising layers; Q128/KV64 decisions with32 live queries,16 Q/4 KV heads,D128; no cross-canvas map carry. Native dense prefill/commit use the established Triton block-causal kernel; Dense Flash names the denoising SDPA path. All compared arms use the same private MPS reservation.','',
    '**Pilot only:** six previously examined questions, seed42: first AIME26, first/longest-prompt HumanEval, first balanced RULER128K, and median-token Short/Medium LongBench questions. Caps32768/1024/128/128. Official scorers and prompts are unchanged. Two clean timing repeats after one full-request warmup; quality repeats are deduplicated. Historical benchmark accuracy tables are not replaced.','',
    '| Benchmark | Pilot requests | Method | Official score / full credit | Sparsity | N | C | N/C | T | Request seconds, summed | EOS / cap |','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        lines.append(f"| {r['benchmark']} | {r['requests']} | {r['method']} | {100*r['official_score']:.1f}% / {r['full_credit']}/{r['requests']} | {100*r['sparsity']:.2f}% | {r['N']} | {r['C']} | {r['N_per_C']:.2f} | {r['T']} | {r['median_repeat_wall_seconds_total']:.3f} | {r['eos']}/{r['cap_hits']} |")
    lines+=['','N=denoising calls,C=canvases,T=output tokens, all summed over the listed pilot requests. Request seconds sum each question\'s median of two repeats. Full physical tile counts, discovery QK, N/request,C/request, output/parse diagnostics, source pins and per-question timings are in the linked report. The pilot sparsities are achieved values under the existing frozen thresholds; they are not recalibrated or claimed representative of the full cohorts.','',
    'The long-refresh core improved14–35% over the prior qualified window schedule on identical native states. It still took about0.63–3.33ms on the selected long contexts, versus0.063–0.241ms for dense Flash attention. Those core measurements exclude projection/list setup, so they cannot establish a full refresh win. Held attention can beat dense: the synthetic130720-key,50%-sparse FA4 split test measured137us versus236us dense (1.72x), with actual timings rather than a sparsity-derived estimate.','',
    f"Correctness:60 native mask decisions matched exactly; the independent144-case suite,4 cache-lifecycle cases,6 nonfinite cases,30 native KV byte checks and120 bitwise C-gate history/weight checks passed. Full-FP32 consumer audit over60 native cases: max relative L2={fp['max_relative_l2']:.6f}, max absolute error={fp['max_absolute_error']:.6f}, worst-case p99 absolute error={fp['max_p99_absolute_error']:.6f}. Existing FA4 on the same masks: max relative L2={fp['fa4_max_relative_l2']:.6f}, max absolute error={fp['fa4_max_absolute_error']:.6f}. All optimized cases passed the predeclared relative-L2 limit0.004. These are numerical error checks, not bitwise output equivalence. The all-kept new-consumer control changes some native trajectories; matching a few official scores does not prove general accuracy preservation.",'',
    'The remaining refresh cost comes from exact serial state/mass dependencies, limited head-level parallelism, and FP32 projected-value work on every tile. A Gaussian32 PZ product uses three TF32 products; it is not simply one quarter of the hardware work of BF16 full-D128 PV. No universal impossibility or optimality claim is made.','',
    'Timing/audits:168 fresh timed requests across three immutable native families, plus a separately preserved12-request direct-CUDA control before MPS. The final report includes72 earlier pipeline requests,36 final candidate requests and24 explicitly reused matched control requests. Timed Triton/CuTe compilation and CUDA-capture counts are zero. Worker elapsed times include model load/warmup and must not be called kernel busy time. Earlier failed numerical gates, unsuccessful schedules and the rejected overlapping diagnostic timing attempt remain preserved. All13 canonical historical input hashes remain unchanged; no tracked historical result file was modified.','',
    'The H100 was held through iterative coding/run/report gaps by driver exclusive-process mode plus a private persistent MPS owner. An unrelated direct CUDA client was denied; authorized clients and idle ownership were verified. Final release and restored-mode evidence are in final_resource_receipt.json at the study root. Future tasks use the same reservation tool and the rule in AGENTS.md.','',
    '- [Full native tables and official scorer/source audits](../../report/attempt002/README.md).',
    '- [Same-input refresh and held operator measurements](../../operator_report/attempt001/README.md).',
    '- [Numerical audit](../../fp32_audit/attempt002/receipt.json).',
    '- [Method/data-flow analysis](../../../llada_value_kernel_20261107/dataflow_analysis/README.md).',
    '- [Selected native source/protocol binding](../../warp_native/attempt001/protocol.json).',
    '- [GPU reservation instructions](../../../../docs/GPU_RESERVATION.md).']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    write(out/'receipt.json',{'status':'complete','report_sha256':sha(report/'final_complete.json'),'arithmetic_sha256':sha(study/'fp32_audit/attempt002/receipt.json'),'operator_report_sha256':sha(study/'operator_report/attempt001/receipt.json'),'summary_sha256':sha(out/'README.md'),'csv_sha256':sha(out/'results.csv'),'publication_source_sha256':sha(Path(__file__)),'dense_refresh_target_met':False,'accuracy_scope':'six previously examined pilot questions; no full benchmark or noninferiority claim'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();main(a.output.resolve())
