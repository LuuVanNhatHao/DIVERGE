"""E3 matched operating points, paired contrasts and reproducibility export."""

from collections import defaultdict
from statistics import mean, stdev

from diverge import data, dose, panels, protocol, statistics as stats
from diverge.artifacts import (checked_file, implementation_ready, receipt, save_receipt, seed_directory,
                              write_results_zip)
from diverge.core.canonical import parity
from diverge.core.provenance import write_csv
from diverge.core.reference import solve_reference, value_gradient
from diverge.core.verification import independent_derivatives
from diverge.metrics import summarize
from diverge.rank_geometry import ARMS, COMPARATORS, GROUPS, readouts
from diverge.records import digest, file_hash, project_path, read_sealed, regular_path, sealed, write_immutable


ENDPOINTS = ('macro_f1', 'ECR')
CONTRASTS = ('G1', 'G2', 'G2_minus_G1')
SCORES = ('prob_1', 'logit_0', 'logit_1', 'centered_logit_delta_l2')


def panel_readouts(parent, reg, role, name, state, *, numerical=0, replay_native=False):
    model, runtime, device, _ = state
    panel = panels.encode(model, data.shift_loader(role, parent, runtime, 'clean'), runtime, device, role=name)
    return readouts(panel, model, runtime, device, steps=reg['solver_steps'], tolerance=reg['spectrum_tolerance'],
                    box_tolerance=model.cfg['reference']['box_tolerance'], numerical=numerical,
                    panel_seed=parent['panel_seed'], replay_native=replay_native)


def fit_points(readout, labels, threshold, settings):
    if not readout.rows or any(row['role'] != 'policy_selection' for row in readout.rows):
        raise ValueError('E3 operating points may only fit policy_selection')
    result = {}
    for group in GROUPS[1:]:
        positions = readout.group_indices(group)
        if len({readout.rows[index]['target'] for index in positions}) < 2:
            result[group] = {arm: {'qualified': False, 'reason': 'insufficient_class_support_on_selection'}
                             for arm in COMPARATORS}
            continue
        cache = {}

        def evaluate(policy):
            key = policy['name'], policy['alpha']
            if key not in cache:
                cache[key] = readout.render(*key, indices=positions)
            return cache[key]

        result[group] = {}
        for arm in COMPARATORS:
            pair = dose.search_operating_pair({'name': 'full'}, {'name': arm}, evaluate, settings, labels, threshold)
            result[group][arm] = {**pair, 'stratum': group, 'reference': 'full', 'control': arm}
    return result


def prefix(arm, comparator=None):
    return f'native_{arm}' if comparator is None else f'matched_{comparator}_{arm}'


def wide_rows(readout, points):
    rows = [{**row} for row in readout.rows]

    def add(table, key, indices):
        for index, value in zip(indices, table, strict=True):
            rows[index].update({f'{key}_{metric}': value[metric] for metric in SCORES})

    for arm in ARMS:
        table = readout.render(arm)
        if arm == 'base':
            for row, value in zip(rows, table, strict=True):
                row.update(base_prob_1=value['prob_1'], base_logit_0=value['logit_0'], base_logit_1=value['logit_1'])
        add(table, prefix(arm), range(len(rows)))
    for comparator in COMPARATORS:
        for arm in ('full', comparator):
            for row in rows:
                row.update({f'{prefix(arm, comparator)}_{metric}': None for metric in SCORES})
        for group, variants in points.items():
            point = variants[comparator]
            alphas = [(point.get(name) or {}).get('alpha') for name in ('left_policy', 'right_policy')]
            # Early dose-search exits keep the input policies without fitted amplitudes.
            if alphas == [None, None] and not point['qualified']:
                continue
            if any(type(alpha) not in (int, float) or not 0. < alpha <= 1. for alpha in alphas):
                raise ValueError(f'Invalid E3 fitted amplitudes for {group} vs {comparator}')
            indices = readout.group_indices(group)
            for arm, alpha in zip(('full', comparator), alphas, strict=True):
                add(readout.render(arm, alpha, indices), prefix(arm, comparator), indices)
    return rows


def long_rows(rows, arm, comparator=None):
    key = prefix(arm, comparator)
    result = []
    for row in rows:
        probability = row[f'{key}_prob_1']
        if probability is None:
            continue
        result.append({**{k: row[k] for k in ('role', 'view', 'id', 'target', 'group_id', 'input_sha256',
                                              'base_prob_1', 'base_logit_0', 'base_logit_1')},
                       **{metric: row[f'{key}_{metric}'] for metric in SCORES},
                       'prob_0': 1. - probability, 'base_prob_0': 1. - row['base_prob_1']})
    return result


def matched_cell(rows, comparator, labels, threshold, settings):
    full, control = long_rows(rows, 'full', comparator), long_rows(rows, comparator, comparator)
    if not rows or len(rows) != len(full) or len(rows) != len(control):
        return {'qualified': False, 'reason': 'no_locked_operating_point_or_empty_stratum'}
    left, right = [summarize(table, labels, threshold, settings['quantiles']) for table in (full, control)]
    support = dose.common_support(left, right, settings)
    preserving = all(value['preservation'] is not None and value['preservation'] >= settings['primary_preservation']
                     for value in (left, right))
    coverage = len({row['target'] for row in rows}) == 2 and left['base_wrong'] > 0
    return {'qualified': bool(support['qualified'] and preserving and coverage),
            'reason': 'qualified' if support['qualified'] and preserving and coverage else 'dose_preservation_or_coverage_failed',
            'support': support, 'preservation_qualified': preserving, 'coverage_qualified': coverage,
            'full': left, 'control': right}


def check_references(cases, cfg, amount):
    expected = {'full', 'rank1', 'affine'}
    if len(cases) != amount*len(expected) or {name for _, name, _, _ in cases} != expected:
        raise ValueError('E3 requires complete numerical coverage for all three solver readouts')
    result = []
    for identity, arm, problem, native in cases:
        settings = cfg['reference']
        reference = solve_reference(problem, settings)
        derivatives = independent_derivatives(problem, reference['delta'], cfg['checks']['verification'])
        gap = value_gradient(problem, native.ravel())[0] - reference['objective']
        negative = gap < -settings['objective_relative_tolerance']*max(1., abs(reference['objective']))
        result.append({'id': identity, 'arm': arm, 'signed_native_reference_gap': gap, 'negative_gap': negative,
                       **derivatives, **{k: v for k, v in reference.items() if k != 'delta'}})
    return result


def verify_parent_predictions(source, unit, readout, state):
    model, _, _, meta = state
    if readout.native is None:
        parent = seed_directory(source, unit['dataset'], unit['seed'])
        parent_receipt = read_sealed(parent/'receipt.json')
        name = 'evaluation/validation_audit/PR/clean/pr.parquet'
        archive = panels.read_predictions(checked_file(parent, name, parent_receipt['files'][name]))
    else:
        archive = readout.render('native_replay')
    threshold = unit['threshold']

    def decisions(rows):
        keys = ('id', 'view', 'role', 'target', 'input_sha256', 'prob_0', 'prob_1', 'logit_0', 'logit_1',
                'base_prob_0', 'base_prob_1', 'base_logit_0', 'base_logit_1')
        return [{**{key: row[key] for key in keys}, 'threshold': threshold,
                 'prediction': int(row['prob_1'] >= threshold)} for row in rows]

    expected = decisions(archive)
    for row, reference in zip(archive, expected, strict=True):
        if 'prediction' in row and row['prediction'] != reference['prediction']:
            raise ValueError('Archived PR decision differs at its locked threshold')
    proof = parity(expected, decisions(readout.render('full')), model.cfg['checks']['parity'], precision=meta['precision'])
    if proof['status'] != 'passed':
        raise ValueError(f'Archived and E3 full PR disagree on validation: {proof["failures"][:4]}')
    return {**proof, 'reference': 'native_checkpoint_replay' if readout.native is not None else 'archived_pr_audit'}


def select(parent, reg, source, unit, roles, state, folder):
    from diverge.rank_recovery import KIND

    model, runtime, _, _ = state
    labels, threshold = runtime['data']['labels'], unit['threshold']
    amount = parent['execution']['numerical_samples']
    selected, cases = panel_readouts(parent, reg, roles['policy_selection'], 'policy_selection', state, numerical=amount)
    numerical = check_references(cases, model.cfg, amount)
    write_csv(folder/'references.csv', numerical)
    if any(r['negative_gap'] or not r['derivatives_qualified'] for r in numerical):
        raise ValueError('Derivative or negative reference gap failure blocks E3 test access')
    points = fit_points(selected, labels, threshold, parent['dose'])
    identity = {'registration_sha256': reg['sha256'], 'dataset': unit['dataset'], 'seed': unit['seed'],
                'checkpoint_sha256': unit['checkpoint_sha256'], 'threshold': threshold}
    panels.write_predictions(folder/'policy_selection.parquet', wide_rows(selected, points), identity=identity)
    del selected, cases
    audit, _ = panel_readouts(parent, reg, roles['validation_audit'], 'validation_audit', state,
                              replay_native=reg['parent_kind'] == KIND)
    anchor_parity = verify_parent_predictions(source, unit, audit, state)
    audit_rows = wide_rows(audit, points)
    panels.write_predictions(folder/'validation_audit.parquet', audit_rows, identity=identity)
    qualification = {group: {arm: matched_cell([row for row in audit_rows if row['rank_group'] == group], arm,
                     labels, threshold, parent['dose']) for arm in COMPARATORS} for group in GROUPS[1:]}
    lock = sealed({**identity, 'fitting_role': 'policy_selection', 'test_used': False, 'points': points,
                   'audit': qualification, 'native_parity': anchor_parity, 'numerical_cases': len(numerical),
                   'unqualified_references_preserved': sum(not r['qualified'] for r in numerical)})
    write_immutable(folder/'policy_lock.json', lock)
    return save_receipt(folder, reg, checkpoint_sha256=unit['checkpoint_sha256'], test_used=False,
                        policy_lock_sha256=lock['sha256'], numerical_cases=len(numerical),
                        unqualified_references_preserved=lock['unqualified_references_preserved'])


def evaluate(parent, reg, unit, roles, state, lock, target, gate):
    if (lock['checkpoint_sha256'] != unit['checkpoint_sha256'] or lock['test_used'] is not False
            or unit['threshold'] != lock['threshold'] or gate['test_splits'] != list(roles)):
        raise ValueError('Evaluation requires the locked readouts and original threshold')
    for split, role in roles.items():
        partition = target/split
        if (partition/'receipt.json').exists():
            record = receipt(partition, reg)
            if record['test_access_sha256'] != gate['sha256']:
                raise ValueError('Test partition belongs to a different access approval')
            continue
        readout, _ = panel_readouts(parent, reg, role, f'test:{split}', state)
        rows = wide_rows(readout, lock['points'])
        panels.write_predictions(partition/'predictions.parquet', rows,
            identity={'registration_sha256': reg['sha256'], 'test_access_sha256': gate['sha256'],
                      'dataset': unit['dataset'], 'seed': unit['seed'], 'threshold': unit['threshold']})
        save_receipt(partition, reg, test_access_sha256=gate['sha256'], samples=len(rows),
                     panel_sha256=digest([(r['id'], r['input_sha256'], r['target']) for r in rows]))


def result_unit(root, reg, unit, lock, consent):
    dataset, seed = unit['dataset'], unit['seed']
    folder = seed_directory(root, dataset, seed)
    selected = receipt(folder/'selection', reg)
    policy = read_sealed(folder/'selection/policy_lock.json')
    proof = receipt(folder/'test', reg)
    gate = read_sealed(folder/'test/test_access.json')
    if (selected['sha256'] != lock['selection_sha256'] or selected['policy_lock_sha256'] != policy['sha256']
            or proof['test_access_sha256'] != gate['sha256'] or gate['approval_sha256'] != consent['sha256']
            or gate['selection_sha256'] != selected['sha256'] or gate['checkpoint_sha256'] != unit['checkpoint_sha256']
            or gate['test_splits'] != reg['test_splits'][dataset] or proof['test_fitting'] is not False):
        raise ValueError('E3 paired test receipt or lock differs')
    predictions = []
    for split in gate['test_splits']:
        partition = folder/'test'/split
        report = receipt(partition, reg)
        rows = panels.read_predictions(partition/'predictions.parquet')
        if (report['test_access_sha256'] != gate['sha256'] or len(rows) != report['samples']
                or len(rows) != reg['test_counts'][dataset][split]
                or len({row['id'] for row in rows}) != len(rows)
                or any(row['role'] != 'test:'+split or row['test_access_sha256'] != gate['sha256']
                       or row['threshold'] != unit['threshold'] for row in rows)
                or digest([(r['id'], r['input_sha256'], r['target']) for r in rows]) != report['panel_sha256']):
            raise ValueError('Invalid E3 test panel identity or sample coverage')
        predictions.extend(rows)
    return predictions, policy, proof


def effect_cells(rows, threshold, metric, coefficient=1.):
    return [stats.cell(long_rows(rows, 'full', 'rank1'), threshold, metric, coefficient,
                       shared_group_scope='e3_content'),
            stats.cell(long_rows(rows, 'rank1', 'rank1'), threshold, metric, -coefficient,
                       shared_group_scope='e3_content')]


def analyze(root, parent, reg, request, consent):
    raw, matching, unit_receipts = [], [], []
    effects, failures = defaultdict(list), defaultdict(list)
    unqualified = defaultdict(int)
    required = len(parent['seeds'])
    original = read_sealed(project_path(reg['parent_root'])/'registration.json')
    for unit, lock in zip(reg['units'], request['seed_locks'], strict=True):
        dataset, seed, threshold = unit['dataset'], unit['seed'], unit['threshold']
        labels = original['datasets'][dataset]['reference_data_config']['labels']
        rows, policy, test_receipt = result_unit(root, reg, unit, lock, consent)
        unit_receipts.append({'dataset': dataset, 'seed': seed, 'test_receipt_sha256': test_receipt['sha256']})
        unqualified[dataset] += policy['unqualified_references_preserved']
        panels_by_group = {group: [row for row in rows if row['rank_group'] == group] for group in GROUPS}
        reasons = {}
        for group, values in panels_by_group.items():
            for arm in ARMS:
                scores = summarize(long_rows(values, arm), labels, threshold, parent['dose']['quantiles']) if values else {}
                raw.append({'dataset': dataset, 'seed': seed, 'rank_group': group, 'arm': arm, 'samples': len(values),
                            **{key: scores.get(key) for key in ('macro_f1', 'ECR', 'preservation', 'base_wrong',
                                                                'base_correct', 'WC', 'CW', 'mean_output_dose')}})
            if group == 'G0':
                continue
            for comparator in COMPARATORS:
                selection = policy['points'][group][comparator]
                audit = policy['audit'][group][comparator]
                test = matched_cell(values, comparator, labels, threshold, parent['dose'])
                passed = selection['qualified'] and audit['qualified'] and test['qualified']
                if comparator == 'rank1' and not passed:
                    reasons[group] = [name for name, point in (('selection', selection), ('audit', audit), ('test', test))
                                      if not point['qualified']]
                matching.append({'dataset': dataset, 'seed': seed, 'rank_group': group, 'comparator': comparator,
                                 'samples': len(values), 'selection_qualified': selection['qualified'],
                                 'audit_qualified': audit['qualified'], 'test_qualified': test['qualified'],
                                 'qualified': passed, 'selection_reason': selection['reason'], 'audit_reason': audit['reason'],
                                 'test_reason': test['reason'], 'support': test.get('support'),
                                 **{f'{side}_{metric}': test.get(side, {}).get(metric) for side in ('full', 'control')
                                    for metric in ('ECR', 'macro_f1', 'preservation', 'base_wrong', 'base_correct', 'WC', 'CW')}})
        for metric in ENDPOINTS:
            for contrast in CONTRASTS:
                groups = GROUPS[1:] if contrast == 'G2_minus_G1' else (contrast,)
                key = dataset, metric, contrast
                if any(group in reasons for group in groups):
                    failures[key].append({'seed': seed, 'unqualified_strata': {g: reasons[g] for g in groups if g in reasons}})
                    continue
                cells = [cell for group in groups for cell in effect_cells(panels_by_group[group], threshold, metric,
                         -1. if contrast == 'G2_minus_G1' and group == 'G1' else 1.)]
                effects[key].append(cells)
    keys = [(dataset, metric, contrast) for dataset in reg['test_splits'] for metric in ENDPOINTS for contrast in CONTRASTS]
    settings = {**parent['statistics'], 'primary_family': [':'.join(key) for key in keys]}
    contrasts = []
    for dataset, metric, contrast in keys:
        key = dataset, metric, contrast
        cases = effects[key]
        sesoi = settings['sesoi_ecr' if metric == 'ECR' else 'sesoi_mf1']
        info = {'dataset': dataset, 'metric': metric, 'contrast': contrast, 'required_seeds': required, 'SESOI': sesoi}
        if len(cases) != required:
            outcome = {'status': 'inconclusive', 'qualified': False, 'raw_p': None, 'paired_seeds': len(cases),
                       'reasons': failures[key], 'mean_effect': None}
        else:
            exclusions = ['unqualified_fp64_references_preserved'] if unqualified[dataset] else []
            outcome = stats.inference(cases, settings, qualified=not exclusions, reasons=exclusions, sesoi=sesoi)
        contrasts.append({**info, **outcome})
    for row, adjusted in zip(contrasts, stats.holm([row['raw_p'] for row in contrasts]), strict=True):
        row['holm_p'] = adjusted if row['raw_p'] is not None else None
        interval = row.get('hierarchical_seed_and_shared_group_CI')
        row['positive_supported'] = bool(row['qualified'] and adjusted <= settings['alpha'] and interval and interval[0] > 0)
        row['positive_meets_sesoi'] = bool(row['positive_supported'] and row['mean_effect'] >= row['SESOI'])
    return raw, matching, contrasts, unit_receipts, dict(unqualified), stats.power_sensitivity(required, settings)


def mean_sd(rows, metric):
    values = [row[metric] for row in rows if row[metric] is not None]
    return {'mean': mean(values) if values else None, 'sd': stdev(values) if len(values) > 1 else None, 'seeds': len(values)}


def native_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['dataset'], row['rank_group'], row['arm']].append(row)
    table = [{'dataset': dataset, 'rank_group': group, 'arm': arm, 'cases': sum(r['samples'] for r in values),
              'seeds_with_samples': sum(r['samples'] > 0 for r in values),
              **{f'{metric}_{key}': value for metric in ENDPOINTS+('preservation',)
                 for key, value in mean_sd(values, metric).items()}}
             for (dataset, group, arm), values in groups.items()]
    full = {(r['dataset'], r['rank_group'], r['seed']): r['macro_f1'] for r in rows if r['arm'] == 'full'}
    for row in table:
        if row['arm'] != 'rank1':
            continue
        effects = [{'difference': full[r['dataset'], r['rank_group'], r['seed']] - r['macro_f1']}
                   for r in groups[row['dataset'], row['rank_group'], 'rank1'] if r['macro_f1'] is not None]
        row.update({f'full_minus_rank1_MF1_{key}': value for key, value in mean_sd(effects, 'difference').items()})
    return table


def matched_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['dataset'], row['rank_group'], row['comparator']].append(row)
    table = []
    for (dataset, group, comparator), values in groups.items():
        measured = [row for row in values if row['full_ECR'] is not None and row['control_ECR'] is not None]
        paired = [{**row, 'delta_ECR': row['full_ECR'] - row['control_ECR']} for row in measured]
        qualified = sum(row['qualified'] for row in values)
        table.append({'dataset': dataset, 'rank_group': group, 'comparator': comparator,
                      'cases': sum(row['samples'] for row in values), 'required_seeds': len(values),
                      'qualified_seeds': qualified, 'scored_paired_seeds': len(measured),
                      'status': 'qualified' if qualified == len(values) else 'descriptive_attempted_points',
                      **{f'{metric}_{stat}': value for metric in ('full_ECR', 'control_ECR', 'delta_ECR',
                          'full_preservation', 'control_preservation') for stat, value in mean_sd(paired, metric).items()}})
    return table


def publish(spec, parent, reg, request, consent):
    root = protocol.root(spec)
    if (root/'exports/export.json').exists():
        return verify(spec, reg, request, consent)
    raw, matching, contrasts, tests, unqualified, power = analyze(root, parent, reg, request, consent)
    target = root/'report'
    for name, rows in (('rank_metrics_by_seed', raw), ('e3a_native_summary', native_summary(raw)),
                       ('e3b_matched_summary', matched_summary(matching)), ('matching_by_seed', matching),
                       ('e3c_paired_contrasts', contrasts)):
        write_csv(target/(name+'.csv'), rows)
    index = {(row['dataset'], row['metric'], row['contrast']): row for row in contrasts}
    support = {dataset: (index[dataset, 'macro_f1', 'G2']['positive_meets_sesoi']
                         and index[dataset, 'ECR', 'G2']['positive_meets_sesoi']
                         and index[dataset, 'macro_f1', 'G2_minus_G1']['positive_supported'])
               for dataset in reg['test_splits']}
    primary_matching = all(row['qualified'] for row in matching if row['comparator'] == 'rank1')
    repair = root/'source_repair.json'
    execution_source = read_sealed(repair)['execution_source_sha256'] if repair.is_file() else reg['source']['sha256']
    summary = sealed({'kind': 'E3_rank_conditioned_results', 'registration_sha256': reg['sha256'],
        'evaluation_request_sha256': request['sha256'], 'approval_sha256': consent['sha256'],
        'test_receipts': tests, 'test_scope': reg['test_scope'], 'paired_seeds': parent['seeds'],
        'effect_support_by_benchmark': support, 'multidirectional_gain_supported_on_both_benchmarks': all(support.values()),
        'primary_matching_complete': primary_matching, 'unqualified_references_preserved': unqualified,
        'power_sensitivity': power, 'contrasts': contrasts, 'test_fitting': False, 'INDEPENDENT_CONFIRMATORY_VERIFIED': False,
        'LOCAL_IMPLEMENTATION_READY': implementation_ready('e3', execution_source),
        'REMOTE_EXECUTION_COMPLETE': True,
        'REMOTE_EXPERIMENT_VERIFIED': primary_matching and not any(unqualified.values()) and all(r['qualified'] for r in contrasts)})
    write_immutable(target/'summary.json', summary)
    archive = root/'exports/e3_results_only.zip'
    files = {path: path.relative_to(root).as_posix() for path in sorted(root.rglob('*')) if path.is_file()
             and (path.parent == target or path.name in ('registration.json', 'evaluation_request.json', 'evaluation_approval.json',
                                                        'source_repair.json')
                  or (path.relative_to(root).parts[1:2] == ('seeds',) and 'runtime' not in path.relative_to(root).parts
                      and path.suffix in ('.json', '.csv', '.parquet')))}
    write_results_zip(archive, files, root)
    report = sealed({'registration_sha256': reg['sha256'], 'report_sha256': summary['sha256'],
                     'request_sha256': request['sha256'], 'approval_sha256': consent['sha256'],
                     'results_zip': str(archive), 'zip_sha256': file_hash(archive), 'checkpoints_included': False,
                     'files': {name: file_hash(path) for path, name in files.items()},
                     **{key: summary[key] for key in ('REMOTE_EXECUTION_COMPLETE', 'REMOTE_EXPERIMENT_VERIFIED',
                                                     'multidirectional_gain_supported_on_both_benchmarks')}})
    write_immutable(root/'exports/export.json', report)
    return report


def verify(spec, reg, request, consent):
    root = protocol.root(spec)
    summary = read_sealed(root/'report/summary.json')
    report = read_sealed(root/'exports/export.json')
    if (report['registration_sha256'] != reg['sha256'] or report['report_sha256'] != summary['sha256']
            or report['request_sha256'] != request['sha256'] or report['approval_sha256'] != consent['sha256']
            or report['zip_sha256'] != file_hash(regular_path(root/'exports/e3_results_only.zip', root))):
        raise ValueError('E3 result and export proofs differ')
    for name, expected in report['files'].items():
        checked_file(root, name, expected)
    return report
