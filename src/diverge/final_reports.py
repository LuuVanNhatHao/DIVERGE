"""Verified E1/E2 tables and checkpoint-free result archives."""
from __future__ import annotations

from statistics import mean, stdev

from diverge import metrics, protocol, statistics as stats, validation_protocol as p
from diverge.artifacts import implementation_ready, receipt, write_results_zip
from diverge.core.provenance import write_csv
from diverge.final_validation import matching_observation, panel_identity
from diverge.records import file_hash, read_sealed, regular_path, sealed, write_immutable


def result_receipts(spec, reg, experiment):
    request = p.access_request(spec, reg, experiment)
    approval = p.approval(spec, reg, experiment)
    results = []
    for seed in spec['seeds']:
        seed_dir = p.seed_root(spec, seed)
        folder = seed_dir/'e1'/'test' if experiment == 'e1' else seed_dir
        value = receipt(folder, reg)
        if (value['seed'] != seed or value['approval_sha256'] != approval['sha256']
                or value['test_fitting'] is not False):
            raise ValueError(f'{experiment.upper()} seed receipt differs from its authorized test')
        if experiment == 'e1':
            lock = request['seed_locks'][str(seed)]
            selection = receipt(seed_dir/'e1'/'selection', reg)
            numerical = receipt(seed_dir/'e1'/'numerics', reg)
            membership = read_sealed(protocol.root(spec)/p.SOURCE/'membership'/'proposal.json')
            if (value['selection_sha256'] != lock['selection_sha256'] or selection['sha256'] != lock['selection_sha256']
                    or numerical['sha256'] != lock['numerical_sha256']
                    or set(value['scores']) != set(request['test_splits'])
                    or any(row['samples'] != membership['retained_counts'][split]
                           for split, values in value['scores'].items() for row in values.values())):
                raise ValueError('E1 results differ from the locked OOD coverage')
        elif (value['experiment'] != 'e2' or value['target_membership_sha256'] != request['target_membership_sha256']
              or set(value['scores']) != {*p.ARMS, 'PR_base'} or value['all_seed_jobs_complete'] is not True
              or value['results_only_export_verified'] is not True
              or any(row['samples'] != request['target_samples'] for row in value['scores'].values())):
            raise ValueError('E2 results differ from complete official DGM4 coverage')
        results.append((seed, folder, value))
    return results


def prediction_rows(folder, name):
    from diverge.panels import read_predictions

    return read_predictions(folder/(name+'.parquet'))


def compare_cells(left, right, left_threshold, right_threshold, metric, *, common_base=False):
    if panel_identity(left) != panel_identity(right):
        raise ValueError('Paired contrast inputs, order or targets differ')
    if common_base and (left_threshold != right_threshold or
            any(a['base_prob_1'] != b['base_prob_1'] for a, b in zip(left, right, strict=True))):
        raise ValueError('E1 contrasts require the same base decisions and threshold')
    scope = 'mirage_ood' if common_base else None
    return [stats.cell(left, left_threshold, metric, 1., shared_group_scope=scope),
            stats.cell(right, right_threshold, metric, -1., shared_group_scope=scope)]


def infer(spec, cases, reasons, sesoi, unqualified):
    output = []
    for name, cells in cases.items():
        if len(cells) == len(spec['seeds']):
            value = stats.inference(cells, spec['statistics'], qualified=True, reasons=[], sesoi=sesoi)
        else:
            value = {'status': 'inconclusive', 'qualified': False, 'raw_p': None, 'mean_effect': None,
                     'paired_seeds': len(cells), 'reasons': reasons[name]}
        output.append({'comparison': name, 'required_seeds': len(spec['seeds']), **value})
    for row, adjusted in zip(output, stats.holm([row['raw_p'] for row in output]), strict=True):
        row['holm_p'] = adjusted if row['raw_p'] is not None else None
        interval = row.get('hierarchical_seed_and_shared_group_CI')
        row['scientific_superiority_supported'] = bool(not unqualified and row['qualified']
            and row['holm_p'] is not None and row['holm_p'] <= spec['statistics']['alpha']
            and row['mean_effect'] >= sesoi and interval and interval[0] > 0)
    return output


def aggregate_e1(spec, reg, results):
    cases = {name: [] for name in p.COMPARATORS}
    reasons = {name: [] for name in p.COMPARATORS}
    matching = []
    raw = []
    unqualified = 0
    splits = spec['datasets'][p.SOURCE]['ood_splits']
    _, base = protocol.model_context(spec, p.SOURCE)
    for seed, folder, value in results:
        selected = receipt(folder.parent/'selection', reg)
        numerical = receipt(folder.parent/'numerics', reg)
        unqualified += numerical['unqualified_references_preserved']
        threshold = selected['model']['threshold']
        lock = read_sealed(folder.parent/'selection'/'policy_lock.json')
        for split, policies in value['scores'].items():
            raw.extend({'seed': seed, 'split': split, 'policy': name, **row} for name, row in policies.items())
        for name in p.COMPARATORS:
            operating = lock['operating_pairs'][name]
            development = selected['selection_and_audit_qualification'][name]
            audit = {'seed': seed, 'comparison': name, 'selection_qualified': operating['qualified'],
                     'audit_qualified': development['qualified'], 'test_qualified': False,
                     'reason': 'selection_or_validation_audit_matching_failed'}
            if development['qualified']:
                left = [row for split in splits for row in prediction_rows(folder/split, f'{name}_pr')]
                right = [row for split in splits for row in prediction_rows(folder/split, f'{name}_control')]
                scores = [metrics.summarize(rows, base['data']['labels'], threshold, spec['dose']['quantiles'])
                          for rows in (left, right)]
                matched = matching_observation(scores[0], scores[1], spec['dose'])
                audit.update(test_qualified=matched['qualified'], match=matched,
                             pr_pooled_ecr=scores[0]['ECR'], comparator_pooled_ecr=scores[1]['ECR'],
                             pr_mean_output_dose=scores[0]['mean_output_dose'],
                             comparator_mean_output_dose=scores[1]['mean_output_dose'],
                             reason='qualified' if matched['qualified'] else 'heldout_matching_failed')
                if matched['qualified']:
                    cells = compare_cells(left, right, threshold, threshold, 'ECR', common_base=True)
                    if stats.effect(cells) is not None:
                        cases[name].append(cells)
                    else:
                        audit.update(test_qualified=False, reason='undefined_ECR')
            if not audit['test_qualified']:
                reasons[name].append(f'seed_{seed}:{audit["reason"]}')
            matching.append(audit)
    return raw, matching, infer(spec, cases, reasons, spec['statistics']['sesoi_ecr'], unqualified), unqualified


def aggregate_e2(spec, reg, results):
    cases = {arm: [] for arm in p.ARMS[1:]}
    reasons = {arm: [] for arm in cases}
    raw = []
    unqualified = 0
    for seed, folder, value in results:
        unqualified += value['unqualified_references_preserved']
        scores = value['scores']
        raw.extend({'seed': seed, 'split': 'dgm4_test', 'policy': name, **row} for name, row in scores.items())
        native = prediction_rows(folder/'e2', 'PR')
        for arm in p.ARMS[1:]:
            control = prediction_rows(folder/'e2', arm)
            cases[arm].append(compare_cells(native, control, scores['PR']['threshold'], scores[arm]['threshold'], 'macro_f1'))
    paired_spec = {**spec, 'statistics': {**spec['statistics'], 'primary_family': list(cases)}}
    return raw, [], infer(paired_spec, cases, reasons, spec['statistics']['sesoi_mf1'], unqualified), unqualified


def native_summary(spec, experiment, rows):
    set_names = ('base', 'pr', 'affine', 'scalar', 'gate', 'fixed', 'local_geometry') if experiment == 'e1' else (*p.ARMS, 'PR_base')
    output = []
    for name in set_names:
        seeds = [[row for row in rows if row['policy'] == name and row['seed'] == seed] for seed in spec['seeds']]
        values = {'policy': name, 'seeds': len(seeds)}
        for metric in ('macro_f1', 'roc_auc', 'accuracy', 'ECR', 'preservation'):
            means = [mean(row[metric] for row in group) for group in seeds
                     if group and all(row[metric] is not None for row in group)]
            values[metric+'_mean'] = mean(means) if len(means) == len(seeds) else None
            values[metric+'_sd'] = stdev(means) if len(means) == len(seeds) and len(means) > 1 else None
        output.append(values)
    return output


def verify(path, experiment):
    spec, reg = p.registered(path, training=True)
    root = protocol.root(spec)
    target = root/'reports'/experiment
    proof = read_sealed(target/'export.json')
    summary = read_sealed(target/'summary.json')
    results = result_receipts(spec, reg, experiment)
    archive = regular_path(root/proof['archive'], root)
    if (summary['registration_sha256'] != reg['sha256'] or summary['experiment'] != experiment
            or summary['seed_receipts'] != [value['sha256'] for _, _, value in results]
            or summary['sha256'] != proof['report_sha256'] or file_hash(archive) != proof['zip_sha256']):
        raise ValueError('Final validation report or archive differs from its verified evaluation')
    return {'experiment': experiment, 'report_sha256': summary['sha256'], 'results_zip': str(archive),
            'zip_sha256': proof['zip_sha256'], 'REMOTE_EXECUTION_COMPLETE': summary['REMOTE_EXECUTION_COMPLETE'],
            'REMOTE_EXPERIMENT_VERIFIED': summary['REMOTE_EXPERIMENT_VERIFIED'],
            'LOCAL_IMPLEMENTATION_READY': summary['LOCAL_IMPLEMENTATION_READY'], 'checkpoints_included': False}


def report(path, experiment):
    spec, reg = p.registered(path, training=True)
    root = protocol.root(spec)
    target = root/'reports'/experiment
    if (target/'export.json').is_file():
        return verify(path, experiment)
    results = result_receipts(spec, reg, experiment)
    aggregate = aggregate_e1 if experiment == 'e1' else aggregate_e2
    rows, matching, contrasts, unqualified = aggregate(spec, reg, results)
    native = native_summary(spec, experiment, rows)
    write_csv(target/'metrics.csv', rows)
    write_csv(target/'summary.csv', native)
    write_csv(target/'contrasts.csv', contrasts)
    if matching:
        write_csv(target/'matching.csv', matching)
    complete_matching = experiment == 'e2' or all(row['test_qualified'] for row in matching)
    summary = sealed({'registration_sha256': reg['sha256'], 'experiment': experiment,
        'seed_receipts': [value['sha256'] for _, _, value in results], 'native': native, 'contrasts': contrasts,
        'unqualified_references_preserved': unqualified, 'test_fitting': False,
        'evaluation_scope': 'retrospective_same_checkpoint' if experiment == 'e1' else 'independent_source_only_transfer',
        'power_sensitivity': stats.power_sensitivity(len(spec['seeds']), spec['statistics'] if experiment == 'e1' else
                             {**spec['statistics'], 'primary_family': p.ARMS[1:]}),
        'scientific_matching_complete': complete_matching,
        'LOCAL_IMPLEMENTATION_READY': implementation_ready('final_validation', reg['source']['sha256']),
        'REMOTE_EXECUTION_COMPLETE': True, 'REMOTE_EXPERIMENT_VERIFIED': unqualified == 0 and complete_matching})
    write_immutable(target/'summary.json', summary)
    files = [target/name for name in ('metrics.csv', 'summary.csv', 'contrasts.csv', 'summary.json')]
    if matching:
        files.append(target/'matching.csv')
    files += [root/name for name in ('registration.json', 'data_request.json', 'data_approval.json',
                                    'training_approval.json', f'{experiment}_request.json', p.APPROVAL_FILE[experiment])]
    if experiment == 'e2':
        files.extend((root/'dgm4_membership.json', root/'dgm4_audit'/'overlap.csv'))
    for seed, folder, value in results:
        files.append(folder/'receipt.json')
        prefix = 'e2/' if experiment == 'e2' else ''
        files.extend(folder/name for name in value['files'] if name.startswith(prefix) and not name.endswith('.zip'))
        if experiment == 'e1':
            selection = receipt(folder.parent/'selection', reg)
            numerical = receipt(folder.parent/'numerics', reg)
            files.extend((folder.parent/'selection'/'receipt.json', folder.parent/'numerics'/'receipt.json',
                          folder.parent/'controls'/'heads.json'))
            files.extend(folder.parent/'selection'/name for name in selection['files'])
            files.extend(folder.parent/'numerics'/name for name in numerical['files'])
    archive = root/'exports'/f'{experiment}_results_only.zip'
    write_results_zip(archive, {file: file.relative_to(root).as_posix() for file in files}, root)
    write_immutable(target/'export.json', sealed({'archive': archive.relative_to(root).as_posix(),
        'zip_sha256': file_hash(archive), 'report_sha256': summary['sha256']}))
    return verify(path, experiment)
