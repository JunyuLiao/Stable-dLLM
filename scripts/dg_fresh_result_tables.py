"""Sanitized descriptive tables; never used for calibration or arm selection."""
import argparse, ast, csv, json, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import dg_fresh_campaign as c
from scripts.dg_fresh_score import paired

LABELS = dict(zip(c.ARMS, ('FULL dense', 'PIECEWISE dense', 'All-kept', 'Mass ranking',
    'V2-CTI', 'BLASST-CTI', 'Length V2-CTI', 'C-gated V2-CTI', 'Cumulative D512')))


def extraction_diagnostic(text, entry):
    from scripts import v27_humaneval as he
    code, reason = he.extract_code(text, entry)
    result = dict(extracted=code is not None, reason=reason,
        extraction_syntax_failure=reason == 'syntax_error',
        missing_entry=reason == 'missing_entry_point', no_final=reason == 'no_final_response',
        no_python_fence=reason == 'no_python_fence', parsed_function=False,
        substantive=False, docstring_only=False, stub_only=False)
    if code is None: return result
    tree = ast.parse(code)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == entry)
    result['parsed_function'] = True
    body = list(function.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str): body = body[1:]
    result['docstring_only'] = not body
    result['stub_only'] = bool(body) and all(isinstance(node, ast.Pass) or
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and node.value.value is Ellipsis or
        isinstance(node, ast.Raise) and 'NotImplementedError' in ast.unparse(node) for node in body)
    result['substantive'] = bool(body) and not result['stub_only']
    return result


def main(root, post, out):
    score = post / 'official_scoring/attempt001'
    assert c.read(score / 'final_complete.json')['status'] == 'complete_official_scoring'
    out.mkdir(parents=True, exist_ok=False)
    summary = c.read(score / 'summary.json')
    records = [json.loads(line) for line in (score / 'scored_records.jsonl').read_text().splitlines()]
    grouped = defaultdict(list)
    for record in records: grouped[record['suite'], record['arm']].append(record)
    lines, flat, diagnostic, calibration, work = [], [], [], [], []
    for suite in ('aime26', 'humaneval'):
        lines += [f'## {suite}', '', '| Method | Correct | Accuracy | N/req | C/req | N/C | T/req | GLOBAL sparsity | EOS / cap |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm in c.ARMS:
            s = summary[suite + '/' + arm]; counts = s['counts']; n = s['requests']
            correct = int(s['correct'])
            lines.append(f"| {LABELS[arm]} | {correct}/{n} | {100*s['accuracy']:.2f}% | {s['N_per_request']:.2f} | {s['C_per_request']:.2f} | {s['N_per_C']:.2f} | {s['T_per_request']:.1f} | {100*s['global_sparsity']:.2f}% | {s['EOS']} / {s['caps']} |")
            flat.append(dict(suite=suite, arm=arm, requests=n, correct=correct, accuracy=s['accuracy'],
                N=s['N'], C=s['C'], T=s['T'], N_per_request=s['N_per_request'], C_per_request=s['C_per_request'],
                N_per_C=s['N_per_C'], T_per_request=s['T_per_request'], EOS=s['EOS'], output_caps=s['caps'],
                native_denoising_cap_canvases=counts.get('native_denoising_cap_canvases', 0),
                committed_canvases=counts.get('committed_canvases', 0), global_sparsity=s['global_sparsity'],
                overall_denoising_tile_sparsity=s['overall_denoising_tile_sparsity'],
                mean_request_sparsity=s['mean_request_sparsity'], **{k: counts.get(k, 0) for k in
                    ('global_eligible','global_kept','global_skipped','global_mandatory','global_optional_eligible',
                     'global_optional_kept','global_eligible_pairs','global_kept_pairs','local_eligible','local_kept',
                     'prefill_global_eligible','prefill_local_eligible','commit_global_eligible','commit_local_eligible')}))
            cal = s['calibration']; chosen = cal['chosen']; trial = cal['trials']
            rs = grouped[suite, arm]
            ranges = {key: [min(r[key][0] for r in rs if key in r), max(r[key][1] for r in rs if key in r)]
                for key in ('lambda_range', 'threshold_range') if any(key in r for r in rs)}
            calibration.append(dict(suite=suite, arm=arm, parameter=chosen['parameter'],
                parameter_kind='log_kappa' if arm == 'blasst_cti_r4' else 'epsilon' if arm == 'cumulative_d512_r4' else 'theta' if arm == 'v2_cti_length_r4' else 'tau' if trial else 'fixed_allkept_or_top_half',
                calibration_sparsity=chosen['sparsity'], candidates=len(trial),
                calibration_requests=6*len(trial), full_sparsity=s['global_sparsity'],
                matched_calibration=bool(trial and .48 <= chosen['sparsity'] <= .52),
                accuracy_used=False, full_retry=False, **ranges))
            work.append(dict(suite=suite, arm=arm, **{k: counts.get(k, 0) for k in
                ('discovery_qk_pairs','discovery_qk_passes','projected_value_tokens','full_pv_tokens',
                 'refresh_layer_calls','held_layer_calls','global_invalid_full_support_units',
                 'accepted','renoised','top1_flips','gate_uniform_four_refresh_layers','gate_history_refresh_layers')},
                instrumented_request_seconds=s['instrumented_seconds'],
                cuda_request_span_seconds=sum(r['cuda_request_span_seconds'] for r in rs),
                peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rs),
                full_capture_count=sum(r['captures_inside'] for r in rs),
                requests_with_diagnostic_capture=sum(r['diagnostic_capture_enabled'] for r in rs)))
            if suite == 'humaneval':
                gold = c.read(root / 'private/pools/humaneval/gold.json')
                details, totals, reasons = [], Counter(), Counter()
                for path in (root / 'panels' / suite / arm / 'attempt001').glob('runs/shard*/attempt001/private/generation.private.jsonl'):
                    for line in path.read_text().splitlines():
                        raw = json.loads(line)
                        detail = extraction_diagnostic(raw['text'], gold[raw['id']]['entry_point'])
                        details.append(dict(arm=arm, id=raw['id'], seed=raw['seed'], **detail))
                        reasons[detail['reason']] += 1
                        totals.update({k: int(v) for k,v in detail.items() if k != 'reason'})
                assert len(details) == 164
                diagnostic.append(dict(arm=arm, **totals, extraction_reasons=dict(reasons)))
                for detail in details: c.append(out / 'humaneval_extraction_records.jsonl', detail)
        lines += ['', 'N counts actual denoising calls; C counts started canvases including native lookahead; T counts returned tokens. N/C is pooled. Sparsity counts physical GLOBAL Q128/KV64 denoising tiles, including mandatory support. LOCAL/prefill/commit stay dense.', '']
    pairs = {}
    for suite in ('aime26', 'humaneval'):
        for arm in c.ARMS:
            for reference in c.ARMS:
                if arm == reference: continue
                pairs[suite + '/' + arm + '/' + reference] = paired(grouped[suite, arm], grouped[suite, reference])
    c.write(out / 'paired_all.json', pairs)
    c.write(out / 'calibration.json', calibration); c.write(out / 'work.json', work)
    c.write(out / 'humaneval_code_diagnostics.json', diagnostic)
    for name, rows in [('accuracy_denoising_work', flat), ('calibration', calibration), ('discovery_efficiency', work), ('humaneval_code_diagnostics', diagnostic)]:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with (out / (name + '.csv')).open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    allocation = []
    for (suite, arm), rs in grouped.items():
        totals = defaultdict(Counter)
        for r in rs:
            for label, values in r['allocation'].items(): totals[label].update(values)
        for label, values in totals.items(): allocation.append(dict(suite=suite, arm=arm, label=label,
            **values, sparsity=1-values['kept']/values['eligible']))
    c.write(out / 'allocation.json', allocation)
    (out / 'tables.md').write_text('\n'.join(lines))
    c.write(out / 'final_complete.json', dict(status='complete_descriptive_tables',
        source_sha256=c.sha(Path(__file__)), scorer_summary_sha256=c.sha(score / 'summary.json'),
        paired_unit='question cluster; AIME three seeds kept within each problem',
        exploratory_previously_examined=True, accuracy_used_for_calibration=False,
        limitations='No superiority claim is made by table generation; no speedup inferred from sparsity; nonsignificance is not noninferiority'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('root', 'post', 'out'): parser.add_argument(name, type=Path)
    a = parser.parse_args(); main(a.root.resolve(), a.post.resolve(), a.out.resolve())
