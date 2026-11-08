"""Compare measured refresh/held paths; never infer latency from tile counts."""
import argparse,json,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.llada_value_native import read,rows,write,sha
def main(root):
    root.mkdir(parents=True,exist_ok=False)
    base=ROOT/'results/llada_value_kernel_20261108/native/attempt002/operators/attempt001'
    warp=ROOT/'results/llada_value_kernel_20261108/warp_admit/attempt002'
    held=ROOT/'results/llada_value_kernel_20261107/followups/attempt001/fa4_held/attempt001'
    mass=ROOT/'results/llada_value_kernel_20261108/mass_tune/attempt002'
    assert all(read(p/('final_complete.json' if p==base else 'receipt.json'))['status'] in ('complete','pass') for p in (base,warp,held,mass))
    b=rows(base/'records.jsonl');w=[r for r in rows(warp/'records.jsonl') if 'eta_graph_us' in r];h=rows(held/'records.jsonl')
    lines=['# Same-input operator results','','CUDA graph replay times are microseconds; capture/warmup is excluded. Reference refresh below is eager, so it is shown separately from graph replay and must not be divided directly to claim a kernel speedup. First-call native Q/K/V states are identical within each row. Thresholds are historical and unchanged.','',
           '| Native cell | Method | Achieved sparsity | Dense Flash, graph | Prior refresh core, graph | Warp refresh core, graph | Full cached prior refresh, graph | Original refresh, eager |','|---|---|---:|---:|---:|---:|---:|---:|']
    records=[]
    for r in w:
        old=next(t for t in b if (t['suite'],t['id'],t['gated'])==(r['suite'],r['id'],r['gated']))
        lines.append(f"| {r['suite']} / {r['keys']} keys | {'C-gate' if r['gated'] else 'V2-CTI'} | {100*r['sparsity']:.2f}% | {r['dense_graph_us']:.1f} | {r['old_graph_us']:.1f} | {r['eta_graph_us']:.1f} | {old['refresh_cached_graph']['cuda_us']:.1f} | {old['reference_refresh']['cuda_us']:.1f} |")
        records.append({'suite':r['suite'],'keys':r['keys'],'gated':r['gated'],'sparsity':r['sparsity'],'core_vs_prior':r['old_graph_us']/r['eta_graph_us'],'core_vs_dense':r['dense_graph_us']/r['eta_graph_us'],'mask_mismatches':r['mask_mismatches'],'output_l2':r['output_l2']})
    lines+=['','Warp refresh core excludes projection and once-per-refresh map/list setup. Full cached refresh includes them. The core alone remains slower than dense, so adding setup cannot establish a dense refresh win. Short native contexts retain the earlier fused streaming refresh in the selected runtime; the warp short-context rows above are diagnostic.','',
            '| Synthetic keys | Achieved sparsity | FA4 held splits | Held, graph us | Dense, graph us | Measured ratio |','|---|---:|---:|---:|---:|---:|']
    for nk in (4096,32768,130720):
        groups={round(r['sparsity'],3) for r in h if r['keys']==nk and r['sparsity']>0}
        for sparsity in sorted(groups):
            rs=[r for r in h if r['keys']==nk and round(r['sparsity'],3)==sparsity]
            # Production uses16 long-context splits; expose that exact setting.
            r=next((r for r in rs if r['splits']==16),min(rs,key=lambda r:r['graph_cuda_us']))
            lines.append(f"| {nk} | {100*r['sparsity']:.2f}% | {r['splits']} | {r['graph_cuda_us']:.1f} | {r['dense_graph_us']:.1f} | {r['dense_graph_us']/r['graph_cuda_us']:.2f}x |")
    mr=read(mass/'receipt.json');best=min(mr['records'],key=lambda r:r['core_graph_us'])
    lines+=['',f"The serial register-prefetch sweep retained exact masks/state/mass in all15 configurations. Best core time was{best['core_graph_us']:.1f}us versus{mr['baseline_graph_us']:.1f}us baseline; that small gain was not integrated. The first overlapping timing attempt is explicitly rejected and preserved. Warp admission passed60 native-state cases with exact masks/log-masses and the independent144-case finite suite,4 cache cases and6 nonfinite cases.",'',
            'The remaining cost combines mandatory QK/FP32 Gaussian32 PZ on all tiles, the exact serial mass/state dependencies, and limited head-level occupancy. FP32 PZ uses three TF32 products rather than a single BF16 product; a rank32 sketch is not simply one-quarter of the hardware work of D128 PV. Static instruction-shape analysis is not a latency lower bound.','',
            'Preserved negative probes include fully serial fused scanning, several window sizes/layouts, scaled mass (rejected for a native threshold flip), CUDA warp/cluster/shared scans, causal norm certificates, separate producer mass, register prefetch and warp-local admission. Only independently qualified paths remain opt-in; no historical result is overwritten.']
    (root/'README.md').write_text('\n'.join(lines)+'\n');write(root/'comparison.json',records)
    write(root/'receipt.json',{'status':'complete','sources':{str(p.relative_to(ROOT)):sha(p/'records.jsonl') for p in (base,warp,held,mass)},'report_source_sha256':sha(Path(__file__)),'summary_sha256':sha(root/'README.md'),'dense_refresh_gate_passed':False,'historical_results_modified':False})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();main(a.output.resolve())
