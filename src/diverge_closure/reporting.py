"""Current-artifact verification, four contrasts, explicit recipe lock and results exports."""
import html
import json
import os
import statistics as st
import zipfile
from diverge_v2.provenance import (ROOT, root_of, sealed, file_hash, write_json, write_immutable,
    write_csv, read_csv, read_sealed)
from diverge_pts1.metrics import check_predictions
from . import protocol as p
from .training import verify_run, location
from .evaluation import measured_rows
from .metrics import paired_test, holm


def verify(path):
    values = p.registered(path); cfg, reg = values[1], values[-1]; root = root_of(cfg)
    folder = root/'verification'
    if (folder/'receipt.json').exists():
        result = p.receipt(folder, reg)
        for phase in ['selection', 'audit']: p.receipt(root/'evaluation'/phase, reg)
        for item in reg['runs']: verify_run(values, item)
        return result
    output = []; matching = []; numerics = []
    for phase, role in [('selection', 'development'), ('audit', 'validation_audit')]:
        whole = p.receipt(root/'evaluation'/phase, reg)
        manifest = read_sealed(root/'evaluation'/phase/'panel_manifest.json')
        for item in reg['runs']:
            complete = verify_run(values, item); folder_run = root/'evaluation'/phase/item['run_id']
            done = p.receipt(folder_run, reg)
            if (done['sha256'] != whole['snapshots'][item['run_id']] or done['source_completion_sha256'] != complete['sha256']
                or done['panel_sha256'] != manifest['sha256'] or done['native_and_matched_parity'] != 'passed'):
                raise ValueError('B model/actual-input/parity evidence differs')
            selected = root/'evaluation/selection'/item['run_id']; selected_receipt = p.receipt(selected, reg)
            if phase == 'audit' and done['selection_receipt_sha256'] != selected_receipt['sha256']:
                raise ValueError('B audit used another selection/matching fit')
            info = read_sealed(selected/'matching.json')
            settings = json.loads((selected/'thresholds.json').read_text())
            reference = read_csv(root/'evaluation'/phase/f'PR__seed_{item["seed"]}'/'native_predictions.csv')
            if phase == 'selection':
                matching.append({'run_id': item['run_id'], 'arm': item['arm'], 'seed': item['seed'],
                    'qualified': info['qualified'], 'status': info['status'],
                    'criteria': info.get('criteria', ['reference']), 'normalized_errors': info.get('normalized_errors', []),
                    'scales': info['scales'], 'uses_labels': info['uses_labels'], 'capacity_matched': False,
                    'source_transfer_qualified': complete['qualified_transfer'],
                    'recipient_scope': info.get('recipient_scope', 'vision')})
                numerics.append({'run_id': item['run_id'], **json.loads((selected/'numerics/summary.json').read_text())})
            for condition in ['native', 'matched']:
                rows = read_csv(folder_run/(condition+'_predictions.csv'))
                threshold = settings[condition]['PR_shared']
                check_predictions(rows, threshold, cfg)
                output.extend(measured_rows(rows, reference, settings[condition], item=item,
                    condition=condition, qualified=info['qualified'] and condition == 'matched',
                    scope='logit_mean_only' if item['arm'] == 'SCALAR' else 'weight_anchor_logit_means'))
    write_csv(folder/'metrics.csv', output); write_csv(folder/'matching.csv', matching)
    write_json(folder/'numerics.json', numerics)
    qualified = all(r['status'] in ['passed', 'not_applicable_no_iterative_solver'] for r in numerics)
    return p.save_receipt(folder, reg, status='passed', raw_outputs_verified=True,
        metrics_rows=len(output), matched_controls_qualified=sum(r['qualified'] for r in matching if r['arm'] != 'PR'),
        matched_controls_required=20, B_NUMERICS_QUALIFIED=qualified,
        unqualified_references=sum(r['cases']-r['qualified_references'] for r in numerics),
        derivative_failures=sum(r['derivative_failures'] for r in numerics),
        reference_cases=sum(r['cases'] for r in numerics),
        thresholds_refitted_during_verification=False, matching_failures_preserved=True,
        acceptance_criteria_weakened=False, official_test_opened=False, independent_confirmation=False)


def report(path):
    values = p.registered(path); cfg, reg = values[1], values[-1]; root = root_of(cfg)
    verified = verify(path); rows = read_csv(root/'verification/metrics.csv')
    matching = read_csv(root/'verification/matching.csv')
    def scores(role, arm, condition, mode='selection_refit'):
        chosen = [r for r in rows if r['role'] == role and r['arm'] == arm and r['condition'] == condition
                  and r['threshold_mode'] == mode and r['view'] == 'mean_views']
        if len(chosen) != 5 or {int(r['seed']) for r in chosen} != set(p.SEEDS):
            raise ValueError('All five paired seeds are required for each B contrast')
        return {int(r['seed']): float(r['macro_f1']) for r in chosen}
    contrast_rows = []; score_rows = []
    for role in ['development', 'validation_audit']:
        for condition in ['native', 'matched']:
            family = []
            for a, b in p.CONTRASTS:
                left, right = scores(role, a, condition), scores(role, b, condition)
                qualified = all(str(r['qualified']).lower() == 'true' for r in matching if r['arm'] == b)
                reference_transfer = all(str(r['source_transfer_qualified']).lower() == 'true'
                                         for r in matching if r['arm'] == 'PR')
                family.append({'role': role, 'condition': condition, 'contrast': a+'-'+b,
                    **paired_test([left[s]-right[s] for s in p.SEEDS]),
                    'all_five_magnitude_matches_qualified': qualified,
                    'all_five_PR_transfer_qualified': reference_transfer,
                    'eligible_magnitude_and_transfer_interpretation': qualified and reference_transfer,
                    'matching_scope': 'logit mean only' if b == 'SCALAR' else 'weight/anchor/logit means',
                    'strict_geometry_specific_superiority_established': False,
                    'ineligible_matching_failures_do_not_support_PR': not qualified})
            adjusted = holm([r['two_sided_exact_p'] for r in family])
            for row, adjusted_p in zip(family, adjusted):
                row['holm_p_four_contrasts'] = adjusted_p
                row['reject_at_existing_alpha_005'] = adjusted_p <= .05
                row['family_contains_all_four_contrasts_including_unqualified'] = True
            contrast_rows.extend(family)
        for arm in p.ARMS:
            for condition in ['native', 'matched']:
                for mode in ['PR_shared', 'fixed_05', 'selection_refit']:
                    group = scores(role, arm, condition, mode)
                    score_rows.append({'role': role, 'arm': arm, 'condition': condition, 'threshold_mode': mode,
                        'mean_macro_f1': st.mean(group.values()), 'sample_sd': st.stdev(group.values()),
                        'minimum_macro_f1': min(group.values()), 'maximum_macro_f1': max(group.values()),
                        'seeds': p.SEEDS, 'per_seed': group, 'independent_confirmation': False})
    registry = []
    for item in reg['runs']:
        complete = verify_run(values, item)
        registry.append({'run_id': item['run_id'], 'arm': item['arm'], 'seed': item['seed'],
            'origin': item['origin'], 'source_completion_sha256': complete['sha256'],
            'stage_epochs': {k: v['completed_epochs'] for k, v in complete['stage_records'].items()},
            'selected_joint_epoch': complete['stage_records']['joint']['selected_epoch'],
            'optimizer_updates': complete['stage_records']['joint']['optimizer_updates'],
            'joint_trainable_parameters': complete['stage_records']['joint']['initial']['trainable_parameters'],
            'native_training_scale': 1., 'capacity_matching_claimed': False})
    folder = root/'reports'; write_csv(folder/'scores.csv', score_rows)
    write_csv(folder/'contrasts.csv', contrast_rows); write_csv(folder/'training_registry.csv', registry)
    summary = sealed({'kind': 'geometric_value_AB_report', 'registration_sha256': reg['sha256'],
        'verification_sha256': verified['sha256'], 'LOCAL_IMPLEMENTATION_READY': True,
        'REMOTE_AUDIT_A_COMPLETE': True, 'REMOTE_CONTROLLED_B_COMPLETE': True,
        'REMOTE_B_NUMERICS_QUALIFIED': verified['B_NUMERICS_QUALIFIED'], 'REMOTE_EXPERIMENT_VERIFIED': False,
        'registered_models': 25, 'fresh_models': 23, 'authentic_reused_PR_models': 2,
        'contrasts': p.CONTRASTS, 'seeds': p.SEEDS,
        'matched_controls_qualified': verified['matched_controls_qualified'], 'matched_controls_required': 20,
        'PR_reference_transfer_qualified_seeds': sum(str(r['source_transfer_qualified']).lower() == 'true'
                                                   for r in matching if r['arm'] == 'PR'),
        'numerical_unqualified': verified['unqualified_references'], 'derivative_failures': verified['derivative_failures'],
        'historical_matching_and_reference_failures_not_rewritten': True,
        'probability_calibration_refit': False, 'capacity_matching_claimed': False,
        'minimum_attainable_exact_p_with_five_seeds': .0625,
        'statistical_power_limitation_is_explicit': True, 'scientific_superiority_claimed': False,
        'all_comparisons_previously_inspected_benchmark_exploratory': True,
        'phase_c_authorized': False, 'official_test_opened': False, 'automatic_recipe_freeze': False,
        'next_step': 'review source-bound candidate recipe request and explicitly approve; no additional automatic grid'})
    write_json(folder/'summary.json', summary)
    body = ''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in
        ['role', 'arm', 'condition', 'threshold_mode', 'mean_macro_f1', 'sample_sd'])+'</tr>' for r in score_rows)
    page = ('<!doctype html><meta charset="utf-8"><title>DIVERGE A/B</title>'
        '<style>body{font:16px system-ui;margin:35px}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}</style>'
        '<h1>DIVERGE: geometric readout and value of optimization</h1>'
        '<p>25 registered models, 2 authentic PR reuses and 23 fresh trainings. All results are exploratory development evidence. '
        'Magnitude-matching failures remain visible. Scalar matches logit magnitude only; no latent-recipient or capacity equivalence is claimed. '
        'Five seeds cannot reach two-sided exact p&lt;0.05; this report does not claim superiority or authorize Phase C.</p>'
        '<table><tr><th>Role</th><th>Arm</th><th>Condition</th><th>Threshold</th><th>MF1</th><th>Sample SD</th></tr>'+body+'</table>')
    (folder/'summary.html').write_bytes(page.encode())
    return summary


def prepare_recipe(path):
    summary = report(path); values = p.registered(path); cfg, reg = values[1], values[-1]; root = root_of(cfg)
    rows = read_csv(root/'verification/metrics.csv'); candidates = []
    for arm in ['PR', 'AFFINE', 'FIXED']:
        current = [r for r in rows if r['role'] == 'development' and r['arm'] == arm
                   and r['condition'] == 'native' and r['threshold_mode'] == 'selection_refit' and r['view'] == 'mean_views']
        per_view = {view: st.mean(float(r['macro_f1']) for r in rows if r['role'] == 'development' and r['arm'] == arm
            and r['condition'] == 'native' and r['threshold_mode'] == 'selection_refit' and r['view'] == view)
            for view in ['clean', 'stress']}
        candidates.append({'arm': arm, 'mean_macro_f1': st.mean(float(r['macro_f1']) for r in current),
                           'worst_view_macro_f1': min(per_view.values()), 'variant': p.variants(values[3])[arm]})
    ranking = sorted(candidates, key=lambda r: (-r['mean_macro_f1'], -r['worst_view_macro_f1'], r['arm']))
    incumbent = next(r for r in candidates if r['arm'] == 'PR'); best = ranking[0]
    recommended = best if best['mean_macro_f1'] > incumbent['mean_macro_f1']+reg['minimum_meaningful_delta'] else incumbent
    request = sealed({'kind': 'geometric_value_final_development_recipe_request',
        'registration_sha256': reg['sha256'], 'report_sha256': summary['sha256'],
        'verification_sha256': summary['verification_sha256'], 'candidates': candidates,
        'recommendation': recommended['arm'], 'selection_role': 'development',
        'audit_used_for_recommendation': False, 'minimum_meaningful_delta': reg['minimum_meaningful_delta'],
        'matched_controls_qualified': summary['matched_controls_qualified'], 'matched_controls_required': 20,
        'numerical_unqualified': summary['numerical_unqualified'], 'derivative_failures': summary['derivative_failures'],
        'superiority_established': False, 'lock_scope': 'native recipe only; no matched-scale promotion or probability recalibration',
        'formal_ood_gates_remain_mandatory': True, 'phase_c_authorized': False, 'automatic_approval': False})
    write_immutable(root/'recipe_request.json', request)
    job = {'action': 'freeze_recipe', 'specification': 'config/diverge_closure.yaml',
        'request_sha256': request['sha256'], 'candidate': recommended['arm'], 'accept': False,
        'researcher': 'luuvannhathao',
        'rationale': 'Lock the reviewed native recipe from development after A/B; retain failed matching and numerical qualifications; no superiority or Phase C authorization.'}
    path = root/'approve_recipe.yaml'
    if not path.exists():
        import yaml
        path.write_bytes(yaml.safe_dump(job, sort_keys=False).encode())
    return {'request_sha256': request['sha256'], 'recommendation': recommended['arm'],
            'approval_yaml': str(path), 'recipe_automatically_frozen': False, 'phase_c_authorized': False}


def freeze_recipe(path, job):
    values = p.registered(path); cfg, reg = values[1], values[-1]; root = root_of(cfg)
    verify(path); request = read_sealed(root/'recipe_request.json')
    current = read_sealed(root/'reports/summary.json')
    if (request['registration_sha256'] != reg['sha256'] or request['report_sha256'] != current['sha256']
        or request['selection_role'] != 'development' or request['audit_used_for_recommendation'] is not False):
        raise ValueError('Recipe proposal/evidence binding differs')
    if (job.get('accept') is not True or job.get('request_sha256') != request['sha256']
        or not job.get('researcher', '').strip() or not job.get('rationale', '').strip()):
        raise ValueError('Explicit researcher acceptance of the concrete recipe request required')
    if job.get('candidate') != request['recommendation']:
        raise ValueError('This request locks its development-only recommendation; another candidate needs a separately reviewed proposal')
    candidate = next(r for r in request['candidates'] if r['arm'] == job['candidate'])
    lock = sealed({'kind': 'geometric_value_native_recipe_lock', 'request': request,
        'candidate': candidate, 'training': cfg['training'], 'selection': cfg['selection'],
        'role_allocation_sha256': reg['roles_sha256'], 'source': reg['source'], 'solver_steps': 10,
        'researcher': job['researcher'].strip(), 'rationale': job['rationale'].strip(),
        'approved': True, 'phase_c_authorized': False, 'official_test_authorized': False,
        'strict_geometry_specific_superiority_established': False,
        'unqualified_matching_or_numerical_cases_not_overridden': True})
    write_immutable(root/'recipe_lock.json', lock)
    return {'recipe_lock_sha256': lock['sha256'], 'candidate': candidate['arm'], 'phase_c_authorized': False}


def export(path, *, audit_only=False):
    if audit_only:
        values = p.context(path); cfg, registration = values[1], values[-1]
        p.receipt(root_of(cfg)/'audit', registration)
    else:
        values = p.registered(path); cfg, registration = values[1], values[-1]; prepare_recipe(path)
    root = root_of(cfg); files = {}
    branches = ['audit'] if audit_only else ['audit', 'evaluation', 'verification', 'reports']
    for branch in branches:
        for file in (root/branch).rglob('*'):
            if file.is_file() and 'runtime' not in file.relative_to(root).parts and file.suffix in ['.json', '.csv', '.npz', '.html']:
                files[file.relative_to(root).as_posix()] = file
    for name in ['audit_registration.json', 'data_roles.json', 'registration.json', 'training_approval.json',
                 'preflight.json', 'recipe_request.json', 'approve_recipe.yaml', 'recipe_lock.json']:
        if (root/name).exists(): files[name] = root/name
    source = values[-1]['source']
    for name in source['files']: files['source/'+name] = ROOT/name
    if not audit_only:
        for item in registration['runs']:
            run = location(values, item)[0]
            for name in ['completion.json', 'evaluation_bundle.json', 'selected_development.json', 'efficiency.json']:
                if (run/name).exists(): files['provenance/'+item['run_id']+'/'+name] = run/name
    label = 'geometric_value_A_results_only' if audit_only else 'geometric_value_AB_results_only'
    dest = root/'exports'; dest.mkdir(parents=True, exist_ok=True)
    archive = dest/(label+'.zip'); temporary = dest/(label+'.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, file in sorted(files.items()):
            if file.suffix == '.pt': raise ValueError('Results-only export cannot contain checkpoints')
            z.write(file, label+'/'+name)
        inventory = sealed({'kind': 'geometric_value_results_only_inventory',
            'files': {name: file_hash(file) for name, file in files.items()}, 'checkpoints_included': False})
        z.writestr(label+'/inventory.json', json.dumps(inventory, indent=2))
    os.replace(temporary, archive)
    result = sealed({'kind': label, 'zip': str(archive), 'sha256_zip': file_hash(archive),
        'bytes': archive.stat().st_size, 'checkpoints_included': False, 'training_directories_included': False,
        'A_COMPLETE': True, 'B_COMPLETE': not audit_only, 'phase_c_authorized': False,
        'REMOTE_EXPERIMENT_VERIFIED': False})
    write_json(dest/(label+'.json'), result); return result
