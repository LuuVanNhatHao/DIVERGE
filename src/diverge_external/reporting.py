"""Test consent, complete raw verification, paired reporting and checkpoint-free exports."""
import html
import json
import os
from pathlib import Path
import statistics as stats
import zipfile
import numpy as np
import yaml

from tools.diverge_core.common import (ROOT, sealed, file_hash, read_sealed, write_json, write_immutable, regular_path)
from diverge_v2.provenance import root_of, write_csv, read_csv
from . import protocol as p
from .training import verify_training, verify_run, run_root
from .evaluation import conditions
from . import metrics


def request(values):
    spec, cfg, base, doc, reg = values; root = root_of(cfg)
    training = read_sealed(root/'training_verification.json')
    development = p.receipt(root/'development', reg)
    validation = [p.receipt(root/name, reg) for name in ('validation_audit', 'validation')]
    numerical = p.receipt(root/'numerical', reg)
    iterative = {r['run_id'] for r in reg['runs'] if r['variant']['kind'] in ('geometry', 'legacy_independent')}
    rows = read_csv(root/'numerical/summary.csv')
    actual = {r['run_id'] for r in rows if int(r['cases']) > 0}
    roles = read_sealed(root/'data_roles.json')
    expected_cases = min(cfg['diagnostics']['reference_samples'], 2*len(roles['roles']['development']))
    if (numerical['development_receipt_sha256'] != development['sha256']
            or numerical['training_verification_sha256'] != training['sha256']
            or numerical['derivative_failures'] or actual != iterative or numerical['iterative_models'] != 25
            or numerical['acceptance_criteria_weakened'] is not False
            or any(int(r['cases']) != expected_cases for r in rows if r['run_id'] in iterative)):
        raise ValueError('Current external derivative/reference coverage incomplete; test remains closed')
    if {r['run_id'] for r in training['models']} != {r['run_id'] for r in reg['runs']}:
        raise ValueError('All fifty exact training snapshots required for official test authorization')
    matching = []
    for item in reg['runs']:
        complete = verify_run(values, item)
        if complete is None: raise ValueError('Unfinished model before test consent')
        selection = p.receipt(root/'development'/item['run_id'], reg)
        if (selection['sha256'] != development['snapshots'][item['run_id']]
                or selection['source_completion_sha256'] != complete['sha256']
                or selection['native_state_sha256'] != complete['state_sha256']):
            raise ValueError('Selection model binding changed before test consent')
        info = read_sealed(root/'development'/item['run_id']/'matching.json')
        if item['arm'] != 'PR' and len(conditions(item)) == 2:
            matching.append({'run_id': item['run_id'], 'qualified': info['qualified'], 'status': info['status'],
                'scope': info.get('scope'), 'criteria': info['criteria']})
    return sealed({'kind': 'mm_health_external_official_test_request', 'registration_sha256': reg['sha256'],
        'recipe_lock_sha256': reg['recipe_lock_sha256'], 'training_verification_sha256': training['sha256'],
        'development_receipt_sha256': development['sha256'], 'validation_receipts_sha256': [r['sha256'] for r in validation],
        'numerical_receipt_sha256': numerical['sha256'], 'models': training['models'],
        'test_data_inputs': reg['data_inputs'], 'matching': matching,
        'matching_qualified': sum(r['qualified'] for r in matching), 'matching_required': len(matching),
        'unqualified_reference_cases_retained': numerical['cases']-numerical['qualified_references'],
        'reference_failures_limit_reference_claims': True, 'matching_failures_limit_strict_matched_claims': True,
        'test_split': 'test', 'primary_view': 'clean', 'secondary_view': 'stress',
        'all_thresholds_and_amplitudes_frozen': True, 'no_test_fitting': True,
        'scientific_superiority_claimed': False, 'test_exposure': reg['test_exposure'],
        'automatic_approval': False})


def prepare_evaluation(path):
    values = p.registered(path); verify_training(path)
    result = request(values); root = root_of(values[1])
    write_immutable(root/'evaluation_request.json', result)
    job = {'action': 'approve_evaluation', 'specification': str(path),
        'request_sha256': result['sha256'], 'accept': False, 'researcher': 'luuvannhathao',
        'rationale': 'Approve only the locked MM-Health test inference/diagnostics; no fitting, recipe changes or failed-qualification overrides.'}
    target = root/'approve_evaluation.yaml'
    if not target.exists(): target.write_bytes(yaml.safe_dump(job, sort_keys=False).encode('utf-8'))
    return {'request_sha256': result['sha256'], 'models': 50, 'approval_yaml': str(target),
        'matching_qualified': result['matching_qualified'], 'matching_required': result['matching_required'],
        'unqualified_references_preserved': result['unqualified_reference_cases_retained'], 'official_test_opened': False}


def approve_evaluation(path, job):
    values = p.registered(path); current = request(values)
    stored = read_sealed(root_of(values[1])/'evaluation_request.json')
    if current != stored: raise ValueError('Official test request/evidence changed')
    consent = p._consent(job, current['sha256'], 'mm_health_external_test_consent')
    write_immutable(root_of(values[1])/'evaluation_approval.json', consent)
    return {'approval_sha256': consent['sha256'], 'official_test_authorized': True, 'official_test_inference_executed': False}


def require_test_authorization(values):
    root = root_of(values[1]); current = request(values)
    stored = read_sealed(root/'evaluation_request.json'); consent = read_sealed(root/'evaluation_approval.json')
    if (current != stored or consent['request_sha256'] != current['sha256'] or consent['approved'] is not True
            or consent['kind'] != 'mm_health_external_test_consent' or consent['official_test_authorized'] is not True):
        raise ValueError('Explicit exact-snapshot official test consent required; test remains closed')
    return consent


def verify(path):
    values = p.registered(path); spec, cfg, base, doc, reg = values; root = root_of(cfg)
    consent = require_test_authorization(values); verify_training(path)
    if (root/'verification/receipt.json').exists():
        result = p.receipt(root/'verification', reg)
        for phase in ('development', 'validation_audit', 'validation', 'test'): p.receipt(root/phase, reg)
        if result['test_authorization_sha256'] != consent['sha256']: raise ValueError('Final verification test consent changed')
        return result
    rows = []; matching = []; solver_rows = []
    for mode in ('development', 'validation_audit', 'validation', 'test'):
        parent = p.receipt(root/mode, reg); panel = read_sealed(root/mode/'panel_manifest.json')
        for item in reg['runs']:
            complete = verify_run(values, item)
            folder = root/mode/item['run_id']; done = p.receipt(folder, reg)
            if (done['sha256'] != parent['snapshots'][item['run_id']] or done['source_completion_sha256'] != complete['sha256']
                    or done['panel_sha256'] != panel['sha256'] or done['native_and_matched_parity'] != 'passed'
                    or done['native_state_sha256'] != complete['state_sha256']):
                raise ValueError('External raw result/bundle/panel parity evidence differs')
            if mode == 'test' and done['test_authorization_sha256'] != consent['sha256']:
                raise ValueError('Test result authority changed')
            selected = root/'development'/item['run_id']; settings = read_sealed(selected/'thresholds.json')
            if (folder/'solver_diagnostics.csv').exists():
                solver_rows.extend([{**v, 'run_id': item['run_id'], 'arm': item['arm'], 'seed': item['seed'], 'role': mode}
                                    for v in read_csv(folder/'solver_diagnostics.csv')])
            ref = read_csv(root/mode/f'PR__seed_{item["seed"]}'/'native_predictions.csv')
            info = read_sealed(selected/'matching.json')
            if mode == 'development':
                matching.append({'run_id': item['run_id'], 'arm': item['arm'], 'seed': item['seed'],
                    'qualified': info['qualified'], 'status': info['status'], 'criteria': info['criteria'],
                    'scope': info.get('scope', info['status']), 'scales': info['scales'], 'capacity_matched': False,
                    'test_fitting': False})
            for condition in conditions(item):
                raw = read_csv(folder/(condition+'_predictions.csv'))
                metrics.check(raw, cfg, role=mode, threshold=settings['conditions'][condition]['selection_refit'])
                rows.extend(metrics.measure(raw, ref, settings['conditions'][condition], item=item, condition=condition, role=mode))
            raw = read_csv(folder/'native_predictions.csv')
            base_rows = [{**r, **{f'{prefix}_{c}': r[f'base_{prefix}_{c}'] for prefix in ('logit', 'prob') for c in (0, 1)}} for r in raw]
            base_settings = {'selection_refit': settings['base_threshold'], 'PR_shared': settings['conditions']['native']['PR_shared'], 'fixed_05': .5}
            rows.extend(metrics.measure(base_rows, ref, base_settings, item=item, condition='base', role=mode))
    write_csv(root/'verification/metrics.csv', rows); write_csv(root/'verification/matching.csv', matching)
    write_csv(root/'verification/solver_diagnostics.csv', solver_rows or [{'status': 'not_present_in_mocked_metadata_fixture'}])
    numerical = p.receipt(root/'numerical', reg)
    selected_controls = [r for r in matching if r['arm'] != 'PR' and r['status'] != 'not_applicable_reference_scope']
    return p.save_receipt(root/'verification', reg, status='raw_outputs_verified', test_authorization_sha256=consent['sha256'],
        models=50, metrics_rows=len(rows), matching_qualified=sum(r['qualified'] for r in selected_controls), matching_required=30,
        numerical_cases=numerical['cases'], numerical_qualified=numerical['qualified_references'], derivative_failures=numerical['derivative_failures'],
        native_cohort_outputs_verified=True, acceptance_criteria_weakened=False, test_used_for_fitting=False)


def bootstrap(path):
    values = p.registered(path); cfg, base, doc, reg = values[1:]
    root = root_of(cfg); verified = verify(path); target = root/'bootstrap'
    if (target/'receipt.json').exists(): return p.receipt(target, reg)
    from bmrga.utils.runtime import progress
    items = reg['runs']; records = {}
    for item in items:
        raw = [r for r in read_csv(root/'test'/item['run_id']/'native_predictions.csv') if r['view'] == 'clean']
        records[item['run_id']] = {r['id']: r for r in raw}
    first = records[items[0]['run_id']]; groups = sorted({r['group_id'] for r in first.values()})
    lookup = {g: i for i, g in enumerate(groups)}
    matrix = np.zeros((len(groups), len(items), 4), dtype=np.float64)
    for j, item in enumerate(items):
        current = records[item['run_id']]
        if current.keys() != first.keys(): raise ValueError('Bootstrap native model coverage differs')
        for key, row in current.items():
            if row['group_id'] != first[key]['group_id'] or row['target'] != first[key]['target']:
                raise ValueError('Bootstrap labels/groups changed across paired models')
            cell = 2*int(row['target'])+int(row['prediction'])
            matrix[lookup[row['group_id']], j, cell] += 1
    contrasts = doc['primary_contrasts']+doc['secondary_contrasts']; draws = {a+'-'+b: [] for a, b in contrasts}
    if len(groups) >= 2:
        rng = np.random.default_rng(doc['statistics']['bootstrap_seed']); total = doc['statistics']['bootstrap_iterations']
        flat = matrix.reshape(len(groups), -1)
        for start in progress(range(0, total, 32), base, desc='Paired source/input-group bootstrap (conditional)', unit='block'):
            n = min(32, total-start); weights = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=n).astype(np.float64)
            counts = (weights@flat).reshape(n, len(items), 4)
            tn, fp, fn, tp = [counts[..., i] for i in range(4)]
            f1 = .5*(np.divide(2*tp, 2*tp+fp+fn, out=np.zeros_like(tp), where=(2*tp+fp+fn)>0)
                +np.divide(2*tn, 2*tn+fp+fn, out=np.zeros_like(tn), where=(2*tn+fp+fn)>0))
            for a, b in contrasts:
                left = [j for j, item in enumerate(items) if item['arm'] == a]
                right = [j for j, item in enumerate(items) if item['arm'] == b]
                draws[a+'-'+b].extend((f1[:, left].mean(1)-f1[:, right].mean(1)).tolist())
    tail = (1-doc['statistics']['confidence'])/2; output = []
    for contrast, result in draws.items():
        output.append({'contrast': contrast, 'groups': len(groups), 'draws': len(result),
            'ci_low': float(np.quantile(result, tail)) if result else None,
            'ci_high': float(np.quantile(result, 1-tail)) if result else None,
            'status': 'conditional_on_locked_trained_models' if result else 'unqualified_fewer_than_two_groups',
            'grouping': 'same image, normalized text or authoritative article ID; publisher-wide dependence not established',
            'shared_group_resampling_across_all_50_models': True, 'not_training_seed_uncertainty': True})
    write_csv(target/'contrasts.csv', output)
    return p.save_receipt(target, reg, verification_sha256=verified['sha256'], primary_clean_native_only=True,
        iterations=doc['statistics']['bootstrap_iterations'], seed=doc['statistics']['bootstrap_seed'], groups=len(groups))


def report(path):
    values = p.registered(path); spec, cfg, base, doc, reg = values; root = root_of(cfg)
    verified = verify(path); boot = bootstrap(path); rows = read_csv(root/'verification/metrics.csv')
    matching = read_csv(root/'verification/matching.csv')
    def scores(role, arm, condition, view='clean'):
        chosen = [r for r in rows if r['role'] == role and r['arm'] == arm and r['condition'] == condition
                  and r['view'] == view and r['threshold_mode'] == 'selection_refit']
        if len(chosen) != 5 or {int(r['seed']) for r in chosen} != set(reg['seeds']):
            raise ValueError('Every complete-cohort table requires all five registered seeds')
        return {int(r['seed']): float(r['macro_f1']) for r in chosen}
    summaries = []
    for role in ('development', 'validation_audit', 'validation', 'test'):
        for arm in spec['arms']:
            item = next(r for r in reg['runs'] if r['arm'] == arm)
            for condition in [*conditions(item), 'base']:
                for view in ('clean', 'stress', 'mean_views'):
                    values_by_seed = scores(role, arm, condition, view)
                    summaries.append({'role': role, 'arm': arm, 'condition': condition, 'view': view,
                        'mean_macro_f1': stats.mean(values_by_seed.values()), 'sample_sd': stats.stdev(values_by_seed.values()),
                        'median': stats.median(values_by_seed.values()), 'min': min(values_by_seed.values()), 'max': max(values_by_seed.values()),
                        'per_seed': values_by_seed, 'seeds_complete': 5, 'primary_estimand': role == 'test' and condition == 'native' and view == 'clean'})
    from diverge_v2.statistics import paired, holm
    contrasts = []
    for family, pairs in [('primary', doc['primary_contrasts']), ('secondary', doc['secondary_contrasts'])]:
        for condition in ('native', 'matched'):
            family_rows = []
            for a, b in pairs:
                match = [r for r in matching if r['arm'] == b]
                qualified = len(match) == 5 and all(r['qualified'] == 'True' for r in match)
                available = condition == 'native' or b not in ('V1_INDEPENDENT', 'STATIC', 'EVIDENCE_ONLY')
                row = {'control': b, 'contrast': a+'-'+b, 'family': family, 'condition': condition,
                    'view': 'clean', 'all_magnitude_matches_qualified': qualified, 'capacity_matched': False,
                    'strict_matched_claim_eligible': qualified and available, 'scientific_superiority_claimed': False}
                if available:
                    left, right = scores('test', a, condition), scores('test', b, condition)
                    row.update(paired([left[s]-right[s] for s in reg['seeds']], doc['statistics']['confidence']))
                    row['eligible_for_holm'] = (condition == 'native' or qualified) and row['paired_t_p'] is not None
                    row['study_status'] = 'prospective_locked_external_test; seed statistics conditional on this dataset'
                else: row.update(status='not_applicable_no_declared_magnitude_match', paired_t_p=None, eligible_for_holm=False)
                family_rows.append(row)
            for row in holm(family_rows, [b for a, b in pairs], doc['statistics']['alpha']):
                row['holm_reject_with_t_test_assumptions'] = row.pop('holm_reject_exploratory')
                contrasts.append(row)
    write_csv(root/'reports/scores.csv', summaries); write_csv(root/'reports/contrasts.csv', contrasts)
    summary = sealed({'kind': 'mm_health_locked_external_results', 'registration_sha256': reg['sha256'],
        'verification_sha256': verified['sha256'], 'bootstrap_sha256': boot['sha256'], 'models_complete': 50,
        'candidate': 'PR', 'candidate_reselected_on_test': False, 'recipe_lock_sha256': reg['recipe_lock_sha256'],
        'test_exposure': reg['test_exposure'], 'test_fitting_executed': False, 'historical_weights_reused': False,
        'matching_qualified': verified['matching_qualified'], 'matching_required': verified['matching_required'],
        'numerical_cases': verified['numerical_cases'], 'numerical_qualified': verified['numerical_qualified'],
        'derivative_failures': verified['derivative_failures'], 'scientific_superiority_claimed': False,
        'REMOTE_NATIVE_COHORT_OUTPUTS_VERIFIED': True,
        'REMOTE_EXPERIMENT_VERIFIED': verified['matching_qualified'] == verified['matching_required'] and verified['numerical_cases'] == verified['numerical_qualified'] and not verified['derivative_failures'],
        'classification_scope': 'target-benchmark retraining; no zero-shot cross-domain claim',
        'parent_qualification_limits_preserved': reg['parent_qualification_limits'],
        'five_seed_exact_two_sided_minimum_p': .0625, 'no_automatic_architecture_or_recipe_change': True})
    if 'membership_resolution' in reg:
        summary = sealed({**{k: v for k, v in summary.items() if k != 'sha256'},
            'membership_resolution': reg['membership_resolution'],
            'training_data_scope': 'reviewed modality-disjoint subset of original clean train',
            'validation_data_scope': 'reviewed filtered diagnostic subset; no recipe selection',
            'test_data_scope': 'every original clean test ID, order and label preserved'})
    write_immutable(root/'reports/summary.json', summary)
    primary = [r for r in summaries if r['primary_estimand']]
    page = '<!doctype html><meta charset="utf-8"><title>DIVERGE MM-Health</title><h1>Locked external results</h1><p>Native clean test; five seeds. Matching/reference qualifications remain binding.</p><table><tr><th>Arm</th><th>MF1 mean (%)</th><th>SD (pp)</th></tr>'
    page += ''.join(f'<tr><td>{html.escape(r["arm"])}</td><td>{100*r["mean_macro_f1"]:.3f}</td><td>{100*r["sample_sd"]:.3f}</td></tr>' for r in primary)
    page += '</table><pre>'+html.escape(json.dumps(summary, indent=2))+'</pre>'
    (root/'reports/summary.html').write_bytes(page.encode('utf-8'))
    return summary


def export(path, *, summary_only=False):
    values = p.registered(path); spec, cfg, base, doc, reg = values; root = root_of(cfg)
    summary = report(path); files = {}
    branches = ['reports', 'verification', 'numerical', 'bootstrap', 'membership']
    if 'membership_resolution' in reg: branches += ['data_resolution']
    if not summary_only: branches += ['development', 'validation_audit', 'validation', 'test']
    for branch in branches:
        for file in (root/branch).rglob('*'):
            if file.is_file() and 'runtime' not in file.relative_to(root).parts and file.suffix in ('.json', '.csv', '.npz', '.html'):
                if summary_only and file.name == 'inputs.json': continue
                files[file.relative_to(root).as_posix()] = file
    for name in ('registration.json', 'training_approval.json', 'training_verification.json', 'preflight.json',
                 'data_roles.json', 'evaluation_request.json', 'evaluation_approval.json'):
        files[name] = root/name
    for item in reg['runs']:
        run = run_root(values, item)
        for name in ('completion.json', 'evaluation_bundle.json', 'selected_development.json', 'efficiency.json', 'prediction_parity.json'):
            files['provenance/'+item['run_id']+'/'+name] = run/name
    for name in reg['source']['files']: files['source/'+name] = ROOT/name
    continuations = root/'source_continuations'
    if continuations.exists():
        for file in continuations.glob('*.json'):
            files['provenance/source_continuations/'+file.name] = file
        files['source_runtime/audit_patch.json'] = ROOT/'docs/verification/diverge_external_audit_patch.json'
        extension = ROOT/'docs/verification/diverge_external_membership_extension.json'
        if extension.exists(): files['source_runtime/membership_extension.json'] = extension
        matching = ROOT/'docs/verification/diverge_external_matching_patch.json'
        if matching.exists(): files['source_runtime/matching_patch.json'] = matching
        for name in p.source()['files']: files['source/'+name] = ROOT/name
    if 'membership_resolution' in reg:
        request = read_sealed(root/'data_resolution/request.json')
        for name in request['source_audit_files']:
            file = Path(name)
            files['data_resolution/parent_failed_audit/'+file.name] = file
    pspec = p.parent.load(spec['protocol_specification'])
    _, inherited_files = p.parent.parent_evidence(pspec)
    for name in inherited_files: files['source/'+name] = ROOT/name
    for name in doc['source']: files['source/'+name] = ROOT/name
    for name in ('protocol_draft.json', 'protocol.md', 'parent/recipe_lock.json'):
        files['protocol/'+name] = p.parent.output(pspec)/name
    from diverge_v2.provenance import source_manifest
    for name in source_manifest()['files']: files['source/'+name] = ROOT/name
    label = 'mm_health_summary_only' if summary_only else 'mm_health_results_only'
    target = root/'exports'/(label+'.zip'); target.parent.mkdir(parents=True, exist_ok=True); temporary = target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, file in sorted(files.items()):
            if file.suffix in ('.pt', '.pth', '.safetensors') or '/runs/' in name: raise ValueError('Results exports exclude checkpoints/training directories')
            z.write(file, label+'/'+name)
        z.writestr(label+'/inventory.json', json.dumps(sealed({'files': {name: file_hash(file) for name, file in files.items()},
            'raw_predictions_included': not summary_only, 'checkpoints_included': False}), indent=2))
    os.replace(temporary, target)
    result = sealed({'zip': str(target), 'bytes': target.stat().st_size, 'sha256_zip': file_hash(target),
        'raw_predictions_included': not summary_only, 'checkpoints_included': False, 'training_directories_included': False,
        'report_sha256': summary['sha256'], 'REMOTE_EXPERIMENT_VERIFIED': summary['REMOTE_EXPERIMENT_VERIFIED']})
    write_json(root/'exports'/(label+'.json'), result); return result


def retire_controls(path):
    values = p.registered(path); spec, cfg, base, doc, reg = values; root = root_of(cfg)
    final = verify(path); summary = report(path)
    inventory = read_sealed(root/'exports/mm_health_results_only.json')
    if inventory['report_sha256'] != summary['sha256'] or file_hash(root/'exports/mm_health_results_only.zip') != inventory['sha256_zip']:
        raise ValueError('Retirement requires the verified full results-only export')
    retired = []
    for item in reg['runs']:
        if item['arm'] == 'PR': continue
        complete = verify_run(values, item); run = run_root(values, item); bundle = run/'evaluation_bundle.pt'
        if not bundle.exists(): continue
        record = sealed({'registration_sha256': reg['sha256'], 'completion_sha256': complete['sha256'],
            'verification_sha256': final['sha256'], 'bundle_sha256': file_hash(bundle),
            'bytes': bundle.stat().st_size, 'reason': 'all frozen matching/test/diagnostic/report dependencies complete; final PR bundles preserved'})
        write_immutable(run/'retired_bundle.json', record)
        regular_path(bundle, root).unlink(); retired.append({'run_id': item['run_id'], 'bytes': record['bytes']})
    return {'retired': retired, 'freed_bytes': sum(r['bytes'] for r in retired), 'PR_bundles_preserved': 5, 'small_scientific_artifacts_preserved': True}
