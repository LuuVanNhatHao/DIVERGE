"""Report native clean E3 audit scores and run its locked stress follow-up."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT/'src'))

from diverge import protocol, rank_validation
from diverge.artifacts import checked_file, implementation_ready, receipt, save_receipt, seed_directory, write_results_zip
from diverge.records import digest, file_hash, read_sealed, sealed, write_immutable, writer_lock


ROLES = ('policy_selection', 'validation_audit')
GROUPS = ('G0', 'G1', 'G2')


def clean_context(path):
    spec, parent = rank_validation.load(path)
    root = protocol.root(spec)
    with writer_lock(root):
        reg, source, original = rank_validation.registered(spec, parent)
        request = rank_validation.approval_request(root, reg)
    return root, parent, reg, request, source, original


def stress_registration(parent, clean, request, original):
    degradation = {}
    for dataset in parent['datasets']:
        cfg, _ = rank_validation.dataset_context(parent, original, dataset)
        degradation[dataset] = {k: cfg['degradation'][k] for k in
            ('stress_brightness', 'stress_blur_radius', 'text_policy', 'label_policy')}
    return sealed({'kind': 'rank_conditioned_stress_development', 'clean_registration_sha256': clean['sha256'],
        'clean_request_sha256': request['sha256'], 'units': clean['units'], 'clean_selection_locks': request['seed_locks'],
        'source_sha256': protocol.source_identity()['sha256'], 'tool_sha256': file_hash(Path(__file__)),
        'view': 'stress', 'view_transform': 'registered_role_loader', 'panel_seed': parent['panel_seed'], 'view_epoch': 0,
        'degradation': degradation, 'fit_role': ROLES[0], 'audit_role': ROLES[1], 'matching_settings': parent['dose'],
        'solver_steps': clean['solver_steps'], 'spectrum_tolerance': clean['spectrum_tolerance'],
        'numerical_cases_per_seed': clean['numerical_cases_per_seed'], 'clean_reference_retry': 'one_fp64_restart_at_original_criteria',
        'test_access_authorized': False})


def clean_selection(root, clean, unit, lock):
    folder = seed_directory(root, unit['dataset'], unit['seed'])/'selection'
    proof = receipt(folder, clean)
    if proof['sha256'] != lock['selection_sha256']:
        raise ValueError('The E3 clean selection receipt differs from its access request')
    return folder, proof


def read_clean_panel(folder, proof, role):
    from diverge import panels

    name = role + '.parquet'
    return panels.read_predictions(checked_file(folder, name, proof['files'][name]))


def coverage(rows, threshold):
    counts = []
    for group in GROUPS:
        part = [row for row in rows if row['rank_group'] == group]
        class_counts = [sum(row['target'] == label for row in part) for label in (0, 1)]
        errors = sum(int(row['base_prob_1'] >= threshold) != row['target'] for row in part)
        counts.append({'rank_group': group, 'samples': len(part), 'class_0': class_counts[0], 'class_1': class_counts[1],
                       'base_wrong': errors, 'base_correct': len(part)-errors,
                       'coverage_qualified': bool(all(class_counts) and 0 < errors < len(part))})
    return counts


def native_rows(rows, labels, unit):
    from diverge import rank_reporting
    from diverge.metrics import summarize

    threshold = unit['threshold']
    for counts in coverage(rows, threshold):
        group = counts['rank_group']
        part = [row for row in rows if row['rank_group'] == group]
        for arm in rank_reporting.ARMS:
            scores = summarize(rank_reporting.long_rows(part, arm), labels, threshold) if part else {}
            yield {'dataset': unit['dataset'], 'seed': unit['seed'], 'arm': arm, **counts,
                   **{key: scores.get(key) for key in ('macro_f1', 'ECR', 'preservation', 'WC', 'CW')}}


def write_native_tables(folder, prefix, rows):
    from diverge.core.provenance import write_csv
    from diverge.rank_reporting import native_summary

    table = native_summary(rows)
    totals = {}
    for row in rows:
        if row['arm'] == 'base':
            group = row['dataset'], row['rank_group']
            group_totals = totals.setdefault(group, dict.fromkeys(('base_wrong', 'base_correct', 'class_0', 'class_1'), 0))
            for key in group_totals:
                group_totals[key] += row[key]
    for row in table:
        row.update(totals[row['dataset'], row['rank_group']])
    write_csv(folder/(prefix+'_by_seed.csv'), rows)
    write_csv(folder/(prefix+'_summary.csv'), table)


def export_clean(root, clean, request, original):
    target = root/'paper_clean_audit'
    rows = []
    for unit, lock in zip(clean['units'], request['seed_locks'], strict=True):
        folder, proof = clean_selection(root, clean, unit, lock)
        observed = read_clean_panel(folder, proof, ROLES[1])
        labels = original['datasets'][unit['dataset']]['reference_data_config']['labels']
        if any(row['role'] != ROLES[1] or row['view'] != 'clean' or row['threshold'] != unit['threshold'] for row in observed):
            raise ValueError('Paper table requires the original clean validation audit and threshold')
        rows.extend(native_rows(observed, labels, unit))
    write_native_tables(target, 'native', rows)
    value = sealed({'clean_registration_sha256': clean['sha256'], 'clean_request_sha256': request['sha256'],
                    'panel': 'clean_validation_audit', 'test_inference_dispatched': False,
                    'files': {p.name: file_hash(p) for p in sorted(target.glob('native_*.csv'))}})
    write_immutable(target/'manifest.json', value)
    return {**value, 'report_directory': str(target)}


def stress_readouts(parent, reg, role, name, state, numerical=0):
    from diverge import panels
    from diverge.datasets.roles import role_loader
    from diverge.rank_geometry import readouts

    model, runtime, device, _ = state
    loader = role_loader(role, model.cfg, runtime, reg['panel_seed'], reg['view_epoch'], views=[reg['view']])
    panel = panels.encode(model, loader, runtime, device, role=name)
    return readouts(panel, model, runtime, device, steps=reg['solver_steps'], tolerance=reg['spectrum_tolerance'],
                    box_tolerance=model.cfg['reference']['box_tolerance'], numerical=numerical, panel_seed=parent['panel_seed'])


def compare_stress_inputs(clean, stress, role):
    def indexed(rows, view):
        mapping = {row['id']: row for row in rows}
        if not rows or len(mapping) != len(rows) or any(row['view'] != view or row['role'] != role for row in rows):
            raise ValueError('Unexpected stress or clean development panel')
        return mapping

    before, after = indexed(clean, 'clean'), indexed(stress, 'stress')
    if before.keys() != after.keys() or any(
            (row['group_id'], row['target']) != (after[key]['group_id'], after[key]['target']) for key, row in before.items()):
        raise ValueError('Stress altered the registered sample identities, labels or source groups')
    changed = sum(row['input_sha256'] != after[key]['input_sha256'] for key, row in before.items())
    if not changed:
        raise ValueError('The canonical stress transform changed no model inputs')
    return {'changed_inputs': changed, 'samples': len(before), 'panel_sha256': digest(stress)}


def refine_reference(case, cfg):
    import numpy as np
    from scipy.optimize import minimize
    from diverge.core.reference import solve_reference, value_gradient
    from diverge.core.verification import independent_derivatives

    _, _, problem, native = case
    settings = cfg['reference']
    initial = solve_reference(problem, settings)
    lower, upper = problem['lower'].ravel(), problem['upper'].ravel()
    if initial['qualified']:
        flat = initial['delta'].ravel()
        refined = False
        library_success, message = initial['library_success'], initial['message']
    else:
        # Polish the same objective from the FP64 reference under the original box.
        solution = minimize(lambda x: value_gradient(problem, x), initial['delta'].ravel(), jac=True,
            method='L-BFGS-B', bounds=list(zip(lower, upper)), options={'maxiter': settings['max_iterations'],
                'ftol': 0., 'gtol': settings['gradient_tolerance'], 'maxls': settings['max_line_search']})
        flat, refined = solution.x, True
        library_success, message = bool(solution.success), str(solution.message)
    value, gradient = value_gradient(problem, flat)
    eta = settings['residual_eta']
    residual = float(np.linalg.norm(flat-np.clip(flat-eta*gradient, lower, upper))/eta/max(1., np.linalg.norm(flat)))
    violation = float(max(0., np.max(lower-flat), np.max(flat-upper)))
    derivatives = independent_derivatives(problem, flat.reshape(problem['base'].shape), cfg['checks']['verification'])
    gap = value_gradient(problem, native.ravel())[0] - value
    negative = gap < -settings['objective_relative_tolerance']*max(1., abs(value))
    qualifies = (residual <= settings['qualification_tolerance'] and violation <= settings['box_tolerance']
                 and derivatives['derivatives_qualified'] and not negative)
    return {'qualified': bool(qualifies), 'restarted': refined, 'scaled_residual': residual, 'hard_violation': violation,
            'initial_scaled_residual': initial['scaled_residual'], 'library_success': library_success, 'message': message,
            'signed_native_reference_gap': gap, 'negative_gap': negative, **derivatives}


def recheck_clean(parent, clean, unit, role, state, folder, proof, original_rows):
    from diverge import rank_reporting as reporting
    from diverge.core.canonical import parity

    ref_file = checked_file(folder, 'references.csv', proof['files']['references.csv'])
    with ref_file.open(encoding='utf8', newline='') as handle:
        cases = list(csv.DictReader(handle))
    failed = [row for row in cases if row['qualified'] == 'False']
    if len(cases) != clean['numerical_cases_per_seed'] or len(failed) != proof['unqualified_references_preserved']:
        raise ValueError('Clean E3 numerical table and receipt disagree')
    if not failed:
        return []
    model, _, _, meta = state
    amount = parent['execution']['numerical_samples']
    readout, replay = reporting.panel_readouts(parent, clean, role, ROLES[0], state, numerical=amount)
    rows = reporting.wide_rows(readout, {})
    threshold = unit['threshold']

    def decisions(table, arm):
        return [{**row, 'threshold': threshold, 'prediction': int(row['prob_1'] >= threshold)}
                for row in reporting.long_rows(table, arm)]

    options = model.cfg['checks']['parity']
    checks = {arm: parity(decisions(original_rows, arm), decisions(rows, arm), options, precision=meta['precision'])
              for arm in reporting.ARMS}
    same = all(proof['status'] == 'passed' for proof in checks.values())
    by_case = {(identity, arm): (identity, arm, problem, native) for identity, arm, problem, native in replay}
    outcomes = []
    for previous in failed:
        case = by_case.get((previous['id'], previous['arm']))
        result = refine_reference(case, model.cfg) if same and case else {'qualified': False, 'reason': 'clean_case_replay_unverified'}
        outcomes.append({'original': previous, 'same_checkpoint_parity': same, 'result': result})
    return outcomes


def stress_seed(parent, reg, clean, unit, roles, state, folder, original_folder, clean_proof):
    from diverge import panels, rank_reporting as reporting
    from diverge.core.provenance import write_csv

    model, runtime, _, _ = state
    labels, threshold = runtime['data']['labels'], unit['threshold']
    identity = {'registration_sha256': reg['sha256'], 'dataset': unit['dataset'], 'seed': unit['seed'],
                'checkpoint_sha256': unit['checkpoint_sha256'], 'threshold': threshold}
    clean_selection = read_clean_panel(original_folder, clean_proof, ROLES[0])
    amount = parent['execution']['numerical_samples']
    selection, cases = stress_readouts(parent, reg, roles[ROLES[0]], ROLES[0], state, numerical=amount)
    selection_panel = compare_stress_inputs(clean_selection, selection.rows, ROLES[0])
    selection_coverage = coverage(selection.render('base'), threshold)
    points = reporting.fit_points(selection, labels, threshold, reg['matching_settings'])
    lock = sealed({**identity, 'role': ROLES[0], 'panel': selection_panel, 'coverage': selection_coverage, 'points': points})
    write_immutable(folder/'policy_lock.json', lock)
    panels.write_predictions(folder/(ROLES[0]+'.parquet'), reporting.wide_rows(selection, points), identity=identity)
    del selection

    references = reporting.check_references(cases, model.cfg, amount)
    write_csv(folder/'references.csv', references)
    critical = sum(r['negative_gap'] or not r['derivatives_qualified'] for r in references)
    by_case = {(case[0], case[1]): case for case in cases}
    stress_retries = [{'original': row, 'result': refine_reference(by_case[row['id'], row['arm']], model.cfg)}
                      for row in references if not row['qualified'] and row['derivatives_qualified'] and not row['negative_gap']]
    clean_retries = recheck_clean(parent, clean, unit, roles[ROLES[0]], state, original_folder, clean_proof, clean_selection)
    write_immutable(folder/'reference_rechecks.json', sealed({'clean': clean_retries, 'stress': stress_retries}))
    resolved = {(retry['original']['id'], retry['original']['arm']) for retry in stress_retries if retry['result']['qualified']}
    numerical = {'clean_unresolved': sum(not r['result']['qualified'] for r in clean_retries),
                 'stress_unresolved': sum(not r['qualified'] and (r['id'], r['arm']) not in resolved for r in references),
                 'stress_critical': critical}

    audit, _ = stress_readouts(parent, reg, roles[ROLES[1]], ROLES[1], state)
    audit_panel = compare_stress_inputs(read_clean_panel(original_folder, clean_proof, ROLES[1]), audit.rows, ROLES[1])
    rows = reporting.wide_rows(audit, points)
    panels.write_predictions(folder/(ROLES[1]+'.parquet'), rows, identity=identity)
    matching = []
    for group in GROUPS[1:]:
        group_rows = [row for row in rows if row['rank_group'] == group]
        for arm, point in points[group].items():
            observed = reporting.matched_cell(group_rows, arm, labels, threshold, reg['matching_settings'])
            matching.append({'rank_group': group, 'control': arm, 'selection_qualified': point['qualified'],
                'selection_reason': point['reason'], 'audit_qualified': observed['qualified'], 'audit_reason': observed['reason'],
                'audit_support': observed.get('support'), 'audit_preservation_qualified': observed.get('preservation_qualified'),
                'audit_coverage_qualified': observed.get('coverage_qualified'),
                'qualified': point['qualified'] and observed['qualified']})
    write_immutable(folder/'audit.json', sealed({**identity, 'role': ROLES[1], 'panel': audit_panel,
        'coverage': coverage(rows, threshold), 'matching': matching, 'numerical': numerical,
        'policy_lock_sha256': lock['sha256']}))
    return save_receipt(folder, reg, checkpoint_sha256=unit['checkpoint_sha256'],
                        clean_selection_sha256=clean_proof['sha256'], test_inference_dispatched=False)


def stress_gate(units, coverage_rows, matching, numerical):
    eligible = {(row['dataset'], row['seed'], row['role'], row['rank_group'])
                for row in coverage_rows if row['coverage_qualified']}
    pairs = {(row['dataset'], row['seed'], row['rank_group'])
             for row in matching if row['control'] == 'rank1' and row['qualified']}
    needed = {(unit['dataset'], unit['seed'], group) for unit in units for group in GROUPS[1:]}
    coverage_complete = bool(needed) and all((d, s, role, g) in eligible for d, s, g in needed for role in ROLES)
    matching_complete = bool(needed) and needed <= pairs
    fp64_complete = bool(units) and len(numerical) == len(units) and all(not any(row.values()) for row in numerical)
    counts = {unit['dataset']: dict.fromkeys(GROUPS[1:], 0) for unit in units}
    for dataset, _, group in needed & pairs:
        counts[dataset][group] += 1
    return {'coverage_complete': coverage_complete, 'primary_matching_complete': matching_complete,
            'qualified_rank1_seed_counts': counts, 'fp64_complete': fp64_complete,
            'eligible_to_register_test_evaluation': coverage_complete and matching_complete and fp64_complete,
            'test_access_authorized': False}


def publish_stress(root, reg, original):
    from diverge import panels
    from diverge.core.provenance import write_csv

    counts, matching, numerical, rows, proofs = [], [], [], [], []
    for unit, lock in zip(reg['units'], reg['clean_selection_locks'], strict=True):
        dataset, seed = unit['dataset'], unit['seed']
        folder = seed_directory(root, dataset, seed)
        proof = receipt(folder, reg)
        if (proof['checkpoint_sha256'] != unit['checkpoint_sha256'] or proof['clean_selection_sha256'] != lock['selection_sha256']
                or proof['test_inference_dispatched'] is not False):
            raise ValueError('Stress result belongs to a different checkpoint or clean selection')
        select, audit = [read_sealed(folder/name) for name in ('policy_lock.json', 'audit.json')]
        if audit['policy_lock_sha256'] != select['sha256']:
            raise ValueError('Stress audit differs from its validation-only operating points')
        identity = {'dataset': dataset, 'seed': seed}
        for role, record in zip(ROLES, (select, audit), strict=True):
            counts.extend({**identity, 'role': role, **row} for row in record['coverage'])
        matching.extend({**identity, **row} for row in audit['matching'])
        numerical.append(audit['numerical'])
        labels = original['datasets'][dataset]['reference_data_config']['labels']
        rows.extend(native_rows(panels.read_predictions(folder/(ROLES[1]+'.parquet')), labels, unit))
        proofs.append({**identity, **audit['numerical'], 'receipt_sha256': proof['sha256']})
    target = root/'report'
    write_csv(target/'coverage.csv', counts)
    write_csv(target/'matching.csv', matching)
    write_csv(target/'numerical_by_seed.csv', proofs)
    write_native_tables(target, 'stress_audit_native', rows)
    summary = sealed({'registration_sha256': reg['sha256'], 'units_completed': len(proofs),
                      'unit_receipts': proofs, **stress_gate(reg['units'], counts, matching, numerical),
                      'LOCAL_IMPLEMENTATION_READY': implementation_ready('e3_development', reg['tool_sha256']),
                      'REMOTE_DEVELOPMENT_COMPLETE': True, 'REMOTE_EXPERIMENT_VERIFIED': False})
    write_immutable(target/'summary.json', summary)
    paths = [root/'registration.json', *sorted(target.iterdir())]
    for dataset in sorted({unit['dataset'] for unit in reg['units']}):
        paths.extend(path for path in sorted((root/dataset/'seeds').rglob('*')) if path.is_file()
            and 'runtime' not in path.relative_to(root).parts and path.suffix in ('.json', '.csv', '.parquet'))
    files = {path: path.relative_to(root).as_posix() for path in paths}
    archive = root/'exports/e3_stress_development.zip'
    write_results_zip(archive, files, root)
    result = sealed({'registration_sha256': reg['sha256'], 'report_sha256': summary['sha256'],
        'results_zip': str(archive), 'zip_sha256': file_hash(archive), 'files': {name: file_hash(path) for path, name in files.items()}})
    write_immutable(root/'exports/export.json', result)
    return {**summary, 'results_zip': result['results_zip'], 'zip_sha256': result['zip_sha256']}


def verify_stress(root, reg):
    summary = read_sealed(root/'report/summary.json')
    export = read_sealed(root/'exports/export.json')
    if (summary['registration_sha256'] != reg['sha256'] or export['registration_sha256'] != reg['sha256']
            or export['report_sha256'] != summary['sha256']):
        raise ValueError('Stress report and export identify different registrations')
    checked_file(root, 'exports/e3_stress_development.zip', export['zip_sha256'])
    for name, expected in export['files'].items():
        checked_file(root, name, expected)
    return {**summary, 'results_zip': export['results_zip'], 'zip_sha256': export['zip_sha256']}


def run_stress(root, reg, parent, clean_root, clean, source, original):
    from diverge.execution import progress
    from diverge.runtime import import_deberta

    if (root/'exports/export.json').is_file():
        return verify_stress(root, reg)
    rank_validation.verify_inputs(source, original)
    rank_validation.check_runtime(root, parent, original)
    import_deberta()
    all_units = list(zip(reg['units'], reg['clean_selection_locks'], strict=True))
    for dataset in parent['datasets']:
        cfg, base = rank_validation.dataset_context(parent, original, dataset)
        roles = None
        work = [(unit, lock) for unit, lock in all_units if unit['dataset'] == dataset]
        for unit, lock in progress(work, base, desc=f'E3 stress {dataset}', unit='seed'):
            folder = seed_directory(root, dataset, unit['seed'])
            if (folder/'receipt.json').is_file():
                receipt(folder, reg)
                continue
            if roles is None:
                roles = rank_validation.selection_roles(source, original, dataset, cfg, base)
            original_folder, proof = clean_selection(clean_root, clean, unit, lock)
            with rank_validation.loaded(source, original, unit, cfg, base, folder) as state:
                stress_seed(parent, reg, clean, unit, roles, state, folder, original_folder, proof)
    return publish_stress(root, reg, original)


def main(argv=None):
    from diverge.runtime import remote_only

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study_yaml')
    parser.add_argument('action', choices=('export_clean', 'prepare_stress', 'run_stress', 'verify_stress'))
    args = parser.parse_args(argv)
    remote_only()
    clean_root, parent, clean, request, source, original = clean_context(args.study_yaml)
    if args.action == 'export_clean':
        with writer_lock(clean_root/'paper_clean_audit'):
            result = export_clean(clean_root, clean, request, original)
    else:
        root = clean_root.with_name(clean_root.name+'_stress')
        expected = stress_registration(parent, clean, request, original)
        with writer_lock(root):
            if args.action == 'prepare_stress':
                write_immutable(root/'registration.json', expected)
                result = {'registration': str(root/'registration.json'), 'sha256': expected['sha256'],
                          'checkpoints': len(expected['units']), 'view': expected['view'], 'test_access_authorized': False}
            else:
                reg = read_sealed(root/'registration.json')
                if reg != expected:
                    raise ValueError('Stress source, clean locks, or validation protocol differs from registration')
                result = (run_stress(root, reg, parent, clean_root, clean, source, original) if args.action == 'run_stress'
                          else verify_stress(root, reg))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
