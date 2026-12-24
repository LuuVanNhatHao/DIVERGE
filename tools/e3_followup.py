"""Audit E3 rank coverage and evaluate the locked historical MiRAGeNews domains."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path[:0] = [str(ROOT), str(ROOT/'src')]

from diverge import protocol, rank_validation
from diverge.artifacts import (approval_details, checked_file, receipt, save_receipt, seed_directory,
                              write_approval_yaml, write_results_zip)
from diverge.records import digest, file_hash, project_path, read_sealed, read_yaml, sealed, write_immutable, writer_lock
from tools import e3_development as development, e3_native_table as native_table


RANKS = {'G0': 'Rank = 0', **native_table.GROUPS}
POSITIVE_RANKS = tuple(native_table.GROUPS)
MIRAGE = 'mirage_news'
AUDIT = 'validation_audit'
FIT = 'policy_selection'
POOL = 'pooled_four_ood_domains'
SCOPE_KEYS = ('panel', 'dataset', 'split')


def by(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result.items()


def coverage_summary(rows):
    result = []
    for key, cells in by(rows, (*SCOPE_KEYS, 'role')):
        total = sum(row['samples'] for row in cells)
        for (rank,), part in by(cells, ('rank_group',)):
            cases = sum(row['samples'] for row in part)
            errors = sum(row['base_wrong'] for row in part)
            result.append({**dict(zip((*SCOPE_KEYS, 'role'), key, strict=True)), 'rank_group': rank,
                'seed_sample_cases': cases, 'share_of_seed_sample_cases': cases/total if total else None,
                'class_0': sum(row['class_0'] for row in part), 'class_1': sum(row['class_1'] for row in part),
                'base_wrong': errors, 'base_correct': cases-errors, 'base_acc_pooled': (cases-errors)/cases if cases else None,
                'empty_seed_cells': sum(row['class_support'] == 'empty' for row in part),
                'single_class_seed_cells': sum(row['class_support'] == 'one_class' for row in part),
                'nonempty_zero_base_error_cells': sum(row['samples'] > 0 and row['base_wrong'] == 0 for row in part)})
    return result


def checked_rows(rows, unit, identity):
    expected = {**identity, **{key: unit[key] for key in ('dataset', 'seed', 'threshold')}}
    if (not rows or len({row['id'] for row in rows}) != len(rows)
            or any(any(row.get(key) != value for key, value in expected.items())
                   or row['target'] not in (0, 1) or row['rank_group'] not in RANKS for row in rows)):
        raise ValueError('Prediction identity, coverage or rank strata differ from the locked panel')
    return rows


class Results:
    """Aggregate readouts on identical seed–rank cells at the locked decision threshold."""

    def __init__(self, reg):
        self.reg = reg
        self.coverage = []
        self.native = []
        self.matching = []
        self.interactions = []
        self.matched_cases = defaultdict(list)

    def add_coverage(self, rows, unit, panel, split, role):
        for cell in development.coverage(rows, unit['threshold']):
            classes = int(cell['class_0'] > 0) + int(cell['class_1'] > 0)
            self.coverage.append({'panel': panel, 'dataset': unit['dataset'], 'split': split, 'role': role,
                'seed': unit['seed'], 'threshold': unit['threshold'], **cell,
                'class_support': ('empty', 'one_class', 'both_classes')[classes],
                'base_accuracy': cell['base_correct']/cell['samples'] if cell['samples'] else None})

    def add(self, rows, unit, labels, panel, split, role, *, policy=None, audit_decisions=None, fp64=False):
        from diverge import rank_reporting as reporting, statistics

        scope = {'panel': panel, 'dataset': unit['dataset'], 'split': split}
        threshold = unit['threshold']
        self.add_coverage(rows, unit, panel, split, role)
        scores = list(development.native_rows(rows, labels, unit))
        self.native.extend({**scope, **row} for row in scores)
        native = {(row['rank_group'], row['arm']): row for row in scores}
        for metric in reporting.ENDPOINTS:
            gains = []
            for group in POSITIVE_RANKS:
                full, rank1 = [native[group, arm][metric] for arm in ('full', 'rank1')]
                gains.append(full-rank1 if full is not None and rank1 is not None else None)
            self.interactions.append({**scope, 'method': 'native_descriptive', 'seed': unit['seed'],
                'metric': metric, 'contrast': 'G2_minus_G1', 'G1_delta': gains[0], 'G2_delta': gains[1],
                'effect': gains[1]-gains[0] if None not in gains else None})
        if policy is None:
            return

        parts = {group: [row for row in rows if row['rank_group'] == group] for group in POSITIVE_RANKS}
        allowed = {}
        for group, part in parts.items():
            for arm, point in policy[group].items():
                current = reporting.matched_cell(part, arm, labels, threshold, self.reg['dose'])
                audit = audit_decisions[group, arm]
                if role == AUDIT and current['qualified'] != audit:
                    raise ValueError('Recomputed E3 audit differs from the sealed matching decision')
                qualified = bool(point['qualified'] and audit and current['qualified'])
                if arm == 'rank1':
                    allowed[group] = qualified
                self.matching.append({**scope, 'seed': unit['seed'], 'rank_group': group, 'comparator': arm,
                    'samples': len(part), 'selection_qualified': point['qualified'], 'selection_reason': point['reason'],
                    'validation_audit_qualified': audit, 'panel_qualified': current['qualified'], 'qualified': qualified,
                    'fp64_qualified': fp64, 'panel_reason': current['reason'], 'support': current.get('support'),
                    'panel_preservation_qualified': current.get('preservation_qualified'),
                    'panel_coverage_qualified': current.get('coverage_qualified'),
                    'full_alpha': (point.get('left_policy') or {}).get('alpha'),
                    'control_alpha': (point.get('right_policy') or {}).get('alpha'),
                    **{f'{side}_{key}': current.get(side, {}).get(key) for side in ('full', 'control')
                       for key in ('ECR', 'macro_f1', 'preservation', 'base_wrong', 'base_correct', 'WC', 'CW')}})
        for metric in reporting.ENDPOINTS:
            for contrast in reporting.CONTRASTS:
                groups = POSITIVE_RANKS if contrast == 'G2_minus_G1' else (contrast,)
                accepted = fp64 and all(allowed[group] for group in groups)
                effect = None
                if accepted:
                    cells = [cell for group in groups for cell in reporting.effect_cells(
                        parts[group], threshold, metric, -1. if contrast == 'G2_minus_G1' and group == 'G1' else 1.)]
                    effect = statistics.effect(cells)
                    if effect is not None:
                        self.matched_cases[panel, unit['dataset'], split, metric, contrast].append(cells)
                self.interactions.append({**scope, 'seed': unit['seed'], 'method': 'matched_rank1',
                    'metric': metric, 'contrast': contrast, 'effect': effect, 'fp64_qualified': fp64,
                    'unqualified_rank_groups': [group for group in groups if not allowed[group]]})

    def paired_summaries(self):
        from diverge import statistics

        result = []
        settings = self.reg['statistics']
        required = len(self.reg['seeds'])
        for key, rows in by(self.interactions, (*SCOPE_KEYS, 'method', 'metric', 'contrast')):
            panel, dataset, split, method, metric, contrast = key
            valid = [row for row in rows if row['effect'] is not None]
            info = dict(zip((*SCOPE_KEYS, 'method', 'metric', 'contrast'), key, strict=True))
            info.update(required_seeds=required, seed_ids=[row['seed'] for row in valid])
            if method == 'matched_rank1':
                cases = self.matched_cases[panel, dataset, split, metric, contrast]
                if len(cases) != required:
                    result.append({**info, 'status': 'inconclusive', 'paired_seeds': len(cases),
                        'qualified': False, 'raw_p': None, 'mean_effect': None,
                        'reason': 'missing_qualified_seed_stratum_or_fp64'})
                    continue
                sesoi = settings['sesoi_ecr' if metric == 'ECR' else 'sesoi_mf1']
                result.append({**info, **statistics.inference(cases, settings, qualified=True, reasons=[], sesoi=sesoi)})
            else:
                summary = statistics.paired_summary([row['effect'] for row in valid]) if valid else {'paired_seeds': 0}
                result.append({**info, **summary, 'status': 'descriptive', 'raw_p': None})

        for _, family in by([row for row in result if row['method'] == 'matched_rank1'], ('panel', 'split')):
            names = {f'{row["dataset"]}:{row["metric"]}:{row["contrast"]}': row for row in family}
            registered = settings['primary_family']
            if len(names) != len(family) or set(names) - set(registered):
                raise ValueError('Matched inference changed the registered E3 statistical family')
            adjusted = statistics.holm([names.get(name, {}).get('raw_p') for name in registered])
            for name, p in zip(registered, adjusted, strict=True):
                if name in names:
                    row = names[name]
                    interval = row.get('hierarchical_seed_and_shared_group_CI')
                    row['holm_p'] = p if row['raw_p'] is not None else None
                    row['positive_supported'] = bool(row['qualified'] and p <= settings['alpha']
                                                     and interval and interval[0] > 0)
                    row['positive_meets_sesoi'] = bool(row['positive_supported'] and row['mean_effect'] >= row['SESOI'])
        return result

    def tables(self):
        summary = []
        for scope, rows in by(self.native, SCOPE_KEYS):
            units = [{'dataset': scope[1], 'seed': seed} for seed in self.reg['seeds']]
            summary.extend({**dict(zip(SCOPE_KEYS, scope, strict=True)), **row}
                           for row in native_table.paired_table(rows, units, groups=RANKS))
        return {'coverage_by_seed': self.coverage, 'coverage_summary': coverage_summary(self.coverage),
            'e3a_native_by_seed': self.native, 'e3a_native_summary': summary, 'e3b_matching': self.matching,
            'e3c_paired_by_seed': self.interactions, 'e3c_paired_summary': self.paired_summaries()}


def verify_export(root, reg, stage):
    folder = root/stage
    result = read_sealed(folder/'export.json')
    if result['registration_sha256'] != reg['sha256'] or result['stage'] != stage:
        raise ValueError('The follow-up export belongs to another protocol')
    checked_file(root, stage+'/e3_'+stage+'_results_only.zip', result['zip_sha256'])
    for name, checksum in result['files'].items():
        checked_file(root, name, checksum)
    summary = read_sealed(folder/'summary.json')
    manifest = read_sealed(folder/'manifest.json')
    if summary['sha256'] != result['report_sha256'] or summary['registration_sha256'] != reg['sha256']:
        raise ValueError('The result summary differs from the sealed export')
    expected = {name: checksum for name, checksum in result['files'].items() if name != stage+'/manifest.json'}
    if (manifest['sha256'] != result['manifest_sha256'] or manifest['report_sha256'] != summary['sha256']
            or manifest['files'] != expected or manifest['registration_sha256'] != reg['sha256']):
        raise ValueError('The archived table inventory differs from the export')
    return {**summary, **result}


def publish(root, reg, stage, results, metadata, *, inputs):
    from diverge.statistics import power_sensitivity
    from diverge.core.provenance import write_csv

    folder = root/stage
    if (folder/'export.json').exists():
        return verify_export(root, reg, stage)
    tables = results.tables()
    files = [root/'registration.json', *inputs]
    for table, rows in tables.items():
        if rows:
            path = folder/(table+'.csv')
            write_csv(path, rows)
            files.append(path)
    if stage == 'ood':
        matched = [row for row in tables['e3c_paired_summary'] if row['method'] == 'matched_rank1']
        metadata = {**metadata, 'REMOTE_EXPERIMENT_VERIFIED': bool(matched) and all(row['qualified'] for row in matched)}
    summary = sealed({'registration_sha256': reg['sha256'],
        'power_sensitivity': power_sensitivity(len(reg['seeds']), reg['statistics']), **metadata})
    write_immutable(folder/'summary.json', summary)
    files.append(folder/'summary.json')
    archive = folder/('e3_'+stage+'_results_only.zip')
    inventory = {path: path.relative_to(root).as_posix() for path in files}
    checksums = {name: file_hash(path) for path, name in inventory.items()}
    manifest = sealed({'registration_sha256': reg['sha256'], 'report_sha256': summary['sha256'], 'files': checksums})
    manifest_file = folder/'manifest.json'
    write_immutable(manifest_file, manifest)
    inventory[manifest_file] = manifest_file.relative_to(root).as_posix()
    write_results_zip(archive, inventory, root)
    result = sealed({'stage': stage, 'registration_sha256': reg['sha256'], 'report_sha256': summary['sha256'],
        'manifest_sha256': manifest['sha256'], 'results_zip': str(archive), 'zip_sha256': file_hash(archive),
        'files': {**checksums, inventory[manifest_file]: file_hash(manifest_file)}})
    write_immutable(folder/'export.json', result)
    return {**summary, **result}


def registration(clean_root, parent, clean, request, original):
    from diverge import rank_reporting as reporting

    stress_root = clean_root.with_name(clean_root.name+'_stress')
    stress = read_sealed(stress_root/'registration.json')
    if stress != development.stress_registration(parent, clean, request, original):
        raise ValueError('Use the locked stress development registration for these PR checkpoints')
    summary = read_sealed(stress_root/'report/summary.json')
    if summary['registration_sha256'] != stress['sha256'] or summary['REMOTE_DEVELOPMENT_COMPLETE'] is not True:
        raise ValueError('Finish the registered stress development audit before preparing the follow-up')
    return sealed({'kind': 'rank_conditioned_followup', 'clean_registration_sha256': clean['sha256'],
        'clean_request_sha256': request['sha256'], 'stress_registration_sha256': stress['sha256'],
        'stress_report_sha256': summary['sha256'],
        'analysis_files': {path.relative_to(ROOT).as_posix(): file_hash(path)
                           for path in (Path(__file__), Path(native_table.__file__))},
        'seeds': parent['seeds'], 'units': clean['units'], 'solver_steps': clean['solver_steps'],
        'spectrum_tolerance': clean['spectrum_tolerance'], 'test_splits': clean['test_splits'][MIRAGE],
        'test_counts': clean['test_counts'][MIRAGE], 'test_scope': clean['test_scope'],
        'test_fitting': False, 'independent_test_authorized': False, 'dose': parent['dose'],
        'statistics': {**parent['statistics'], 'primary_family': [
            f'{dataset}:{metric}:{contrast}' for dataset in clean['test_splits']
            for metric in reporting.ENDPOINTS for contrast in reporting.CONTRASTS]},
        'native_interaction': 'within_seed_G2_minus_G1_descriptive',
        'matched_ood_gate': 'all_clean_rank1_seed_strata_qualified_with_resolved_clean_fp64'})


def matching_readiness(reg, results, datasets):
    matches = {(row['panel'], row['dataset'], row['seed'], row['rank_group'])
               for row in results.matching if row['comparator'] == 'rank1' and row['qualified']}
    qualified = {(row['panel'], row['dataset'], row['seed'], row['rank_group'])
                 for row in results.matching if row['comparator'] == 'rank1' and row['qualified'] and row['fp64_qualified']}
    coverage = {(row['panel'], row['dataset'], row['seed'], row['rank_group'], row['role'])
                for row in results.coverage if row['coverage_qualified']}
    # The OOD view is clean, so its matched readout requires clean development locks.
    needed = {('clean', MIRAGE, seed, group) for seed in reg['seeds'] for group in POSITIVE_RANKS}
    eligible = bool(needed) and needed <= qualified and all((*unit, role) in coverage
                                                           for unit in needed for role in (FIT, AUDIT))

    def counts(points):
        return {view: {dataset: {group: sum((view, dataset, seed, group) in points for seed in reg['seeds'])
                                for group in POSITIVE_RANKS} for dataset in datasets} for view in ('clean', 'stress')}

    return {'matched_ood_eligible': eligible, 'qualified_rank1_seed_counts': counts(matches),
            'rank1_seed_counts_passing_matching_and_fp64': counts(qualified)}


def develop(root, reg, clean_root, clean, request, original):
    stress_root = clean_root.with_name(clean_root.name+'_stress')
    stress = read_sealed(stress_root/'registration.json')
    proof = development.verify_stress(stress_root, stress)
    if proof['sha256'] != reg['stress_report_sha256'] or proof['test_access_authorized'] is not False:
        raise ValueError('The stress report differs from the registered development evidence')
    results = Results(reg)
    numerical = []
    for unit, lock in zip(reg['units'], request['seed_locks'], strict=True):
        dataset, seed = unit['dataset'], unit['seed']
        labels = original['datasets'][dataset]['reference_data_config']['labels']
        clean_folder, clean_proof = development.clean_selection(clean_root, clean, unit, lock)
        folder = seed_directory(stress_root, dataset, seed)
        stress_proof = receipt(folder, stress)
        stress_lock, stress_audit = (read_sealed(folder/name) for name in ('policy_lock.json', 'audit.json'))
        checks = stress_audit['numerical']
        if (stress_proof['clean_selection_sha256'] != clean_proof['sha256']
                or stress_proof['checkpoint_sha256'] != unit['checkpoint_sha256']
                or stress_proof['test_inference_dispatched'] is not False
                or stress_audit['policy_lock_sha256'] != stress_lock['sha256']):
            raise ValueError('The stress audit is not paired to the registered clean readouts')
        numerical.append({'dataset': dataset, 'seed': seed, **checks,
                          'clean_selection_sha256': clean_proof['sha256'], 'stress_receipt_sha256': stress_proof['sha256']})
        policy = read_sealed(clean_folder/'policy_lock.json')
        clean_audit = {(g, arm): value['qualified'] for g, variants in policy['audit'].items()
                       for arm, value in variants.items()}
        stress_audit = {(row['rank_group'], row['control']): row['audit_qualified'] for row in stress_audit['matching']}
        sources = (
            ('clean', clean, clean_folder, clean_proof, policy, clean_audit, checks['clean_unresolved'] == 0),
            ('stress', stress, folder, stress_proof, stress_lock, stress_audit, not any(checks.values())),
        )
        for view, item, directory, seal, lock, decisions, fp64 in sources:
            for role in (FIT, AUDIT):
                rows = checked_rows(development.read_clean_panel(directory, seal, role), unit,
                                    {'registration_sha256': item['sha256'], 'role': role, 'view': view})
                if role == FIT:
                    results.add_coverage(rows, unit, view, FIT, FIT)
                else:
                    results.add(rows, unit, labels, view, AUDIT, AUDIT,
                                policy=lock['points'], audit_decisions=decisions, fp64=fp64)

    return publish(root, reg, 'development', results, {
        'test_inference_dispatched': False, **matching_readiness(reg, results, clean['test_splits']),
        'numerical_and_source_receipts': numerical,
        'REMOTE_DEVELOPMENT_COMPLETE': True, 'REMOTE_EXPERIMENT_VERIFIED': False}, inputs=[])


def ood_request(reg, development_report):
    return sealed({'registration_sha256': reg['sha256'], 'development_report_sha256': development_report['report_sha256'],
        'dataset': MIRAGE, 'test_splits': reg['test_splits'], 'test_scope': reg['test_scope'],
        'native_readouts': list(native_table.ARMS), 'matched_rank1_authorized_scope': development_report['matched_ood_eligible'],
        'test_fitting': False, 'independent_test_authorized': False})


def prepare(root, reg, path, ctx):
    write_immutable(root/'registration.json', reg)
    complete = (root/'development/export.json').exists()
    report = verify_export(root, reg, 'development') if complete else develop(root, reg, *ctx)
    request = ood_request(reg, report)
    write_immutable(root/'ood_request.json', request)
    template = write_approval_yaml(root/'approve_ood.yaml', action='approve_ood', specification=path,
        request_sha256=request['sha256'], rationale='Approve the locked retrospective MiRAGeNews panels and declared analyses.')
    return {'development_export': report['results_zip'], 'qualified_rank1_seed_counts': report['qualified_rank1_seed_counts'],
            'rank1_seed_counts_passing_matching_and_fp64': report['rank1_seed_counts_passing_matching_and_fp64'],
            'request_sha256': request['sha256'], 'approval_yaml': template,
            'test_splits': request['test_splits'], 'matched_rank1_in_scope': request['matched_rank1_authorized_scope'],
            'official_test_opened_by_prepare': False}


def approved_request(root, reg, *, job=None):
    report = verify_export(root, reg, 'development')
    request = read_sealed(root/'ood_request.json')
    if request != ood_request(reg, report):
        raise ValueError('The OOD request differs from the locked rank audit and eligibility')
    binding = {'registration_sha256': reg['sha256'], 'request_sha256': request['sha256'],
               'approved': True, 'test_fitting': False, 'independent_test_authorized': False}
    if job is not None:
        consent = sealed({**binding, **approval_details(job, 'request_sha256', request['sha256'])})
        write_immutable(root/'ood_approval.json', consent)
    else:
        consent = read_sealed(root/'ood_approval.json')
        if any(consent.get(key) != value for key, value in binding.items()):
            raise ValueError('The current OOD request requires researcher approval')
    return request, consent


def ood_policy(policy, matched):
    points = {group: {'rank1': variants['rank1'],
                      'affine': {'qualified': False, 'reason': 'native_affine_readout'}}
              for group, variants in policy['points'].items()} if matched else {}
    return {**policy, 'points': points}


def evaluate_ood(root, reg, parent, source, original, clean_root, clean, clean_request, request, consent):
    from diverge import data, panels, rank_reporting as reporting
    from diverge.execution import progress
    from diverge.runtime import import_deberta

    if (root/'ood/export.json').exists():
        return verified_ood(root, reg, consent)
    rank_validation.verify_inputs(source, original)
    rank_validation.check_runtime(root, parent, original)
    import_deberta()
    cfg, base = rank_validation.dataset_context(parent, original, MIRAGE)
    labels = original['datasets'][MIRAGE]['reference_data_config']['labels']
    splits = request['test_splits']
    matched = request['matched_rank1_authorized_scope']
    results = Results(reg)
    roles, proofs = None, []
    work = [(unit, lock) for unit, lock in zip(reg['units'], clean_request['seed_locks'], strict=True)
            if unit['dataset'] == MIRAGE]
    for unit, lock in progress(work, base, desc='E3 retrospective MiRAGeNews OOD', unit='seed'):
        selection, _ = development.clean_selection(clean_root, clean, unit, lock)
        policy = read_sealed(selection/'policy_lock.json')
        target = seed_directory(root/'ood', MIRAGE, unit['seed'])
        gate = sealed({'registration_sha256': reg['sha256'], **lock, 'approval_sha256': consent['sha256'],
                       'checkpoint_sha256': unit['checkpoint_sha256'], 'test_splits': splits,
                       'test_fitting': False, 'matched_rank1_in_scope': matched})
        write_immutable(target/'test_access.json', gate)
        if not (target/'receipt.json').exists():
            if roles is None:
                roles, records = rank_validation.inputs(source, original, MIRAGE, cfg, base, splits)
                groups = data.exact_groups(records)
                for role in roles.values():
                    role.group_by_id = groups
            with rank_validation.loaded(source, original, unit, cfg, base, target) as state:
                reporting.evaluate(parent, reg, unit, roles, state, ood_policy(policy, matched), target, gate)
            save_receipt(target, reg, test_access_sha256=gate['sha256'], test_fitting=False)
        proof = receipt(target, reg)
        if proof['test_access_sha256'] != gate['sha256'] or proof['test_fitting'] is not False:
            raise ValueError('The OOD seed receipt differs from the approved analysis')
        pooled = []
        for split in splits:
            folder = target/split
            part = receipt(folder, reg)
            role = 'test:'+split
            rows = checked_rows(panels.read_predictions(folder/'predictions.parquet'), unit,
                {'registration_sha256': reg['sha256'], 'test_access_sha256': gate['sha256'], 'role': role, 'view': 'clean'})
            if (len(rows) != reg['test_counts'][split] or len(rows) != part['samples']
                    or part['test_access_sha256'] != gate['sha256']
                    or digest([(r['id'], r['input_sha256'], r['target']) for r in rows]) != part['panel_sha256']):
                raise ValueError('The OOD predictions differ from the declared test panel')
            results.add(rows, unit, labels, 'retrospective_ood', split, role)
            pooled.extend(rows)
        points = {group: {'rank1': policy['points'][group]['rank1']} for group in POSITIVE_RANKS} if matched else None
        audit = {(group, 'rank1'): policy['audit'][group]['rank1']['qualified'] for group in POSITIVE_RANKS}
        results.add(pooled, unit, labels, 'retrospective_ood', POOL, POOL, policy=points, audit_decisions=audit, fp64=matched)
        proofs.append({'seed': unit['seed'], 'test_receipt_sha256': proof['sha256'], 'files': proof['files']})
    return publish(root, reg, 'ood', results, {'test_scope': request['test_scope'],
        'approval_sha256': consent['sha256'], 'test_fitting': False, 'test_splits': splits, 'seed_receipts': proofs,
        'matched_rank1_in_scope': matched, 'INDEPENDENT_CONFIRMATORY_VERIFIED': False,
        'REMOTE_EXECUTION_COMPLETE': True, 'NATIVE_OOD_VERIFIED': True},
        inputs=[root/'ood_request.json', root/'ood_approval.json'])


def verified_ood(root, reg, consent):
    result = verify_export(root, reg, 'ood')
    if result['approval_sha256'] != consent['sha256'] or [r['seed'] for r in result['seed_receipts']] != reg['seeds']:
        raise ValueError('OOD report coverage or approval differs from registration')
    for record in result['seed_receipts']:
        if receipt(seed_directory(root/'ood', MIRAGE, record['seed']), reg)['sha256'] != record['test_receipt_sha256']:
            raise ValueError('OOD source receipt differs from the report')
    return result


def main(argv=None):
    from diverge.runtime import remote_only

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file')
    parser.add_argument('action', nargs='?', choices=('prepare', 'verify_development', 'run_ood', 'verify_ood'))
    args = parser.parse_args(argv)
    remote_only()
    path = project_path(args.yaml_file)
    job = read_yaml(path) if args.action is None else None
    if job is not None:
        if job.get('action') != 'approve_ood':
            parser.error('Use a study action or pass the generated approve_ood.yaml')
        path = project_path(job['specification'])
    clean_root, parent, clean, request, source, original = development.clean_context(path)
    root = clean_root.with_name(clean_root.name+'_followup')
    reg = registration(clean_root, parent, clean, request, original)
    with writer_lock(root):
        if args.action == 'prepare':
            result = prepare(root, reg, path, (clean_root, clean, request, original))
        elif read_sealed(root/'registration.json') != reg:
            raise ValueError('Use the registered follow-up code and its original clean and stress evidence')
        elif args.action == 'verify_development':
            result = verify_export(root, reg, 'development')
        else:
            ood, consent = approved_request(root, reg, job=job)
            if job is not None:
                result = {'approval_sha256': consent['sha256'], 'matched_rank1_in_scope': ood['matched_rank1_authorized_scope'],
                          'official_test_opened_by_approval': False}
            elif args.action == 'run_ood':
                result = evaluate_ood(root, reg, parent, source, original, clean_root, clean, request, ood, consent)
            else:
                result = verified_ood(root, reg, consent)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
