"""Run, resume and verify the fixed-vision pilot using completed V2.5 checkpoints."""
from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import zipfile

from bmrga.utils.config import dataset_path
from bmrga.utils.runtime import progress
from diverge_v2.provenance import config_identity, numerical_environment, write_csv
from diverge_v25 import controls, data, evaluation, model, panels, protocol as v25, statistics, training
from tools.diverge_core.common import ROOT, digest, file_hash, project_path, read_sealed, regular_path, sealed, write_immutable
from . import policy, protocol
from .protocol import seed_dir


def _parent_file(folder, receipt, relative):
    path = regular_path(folder/relative, folder)
    if file_hash(path) != receipt['files'][relative]:
        raise ValueError('V2.5 input artifact changed: '+str(path))
    return path


def _train_roles(parent, parent_reg, dataset):
    cfg, base = v25.model_context(parent, dataset)
    record = parent_reg['datasets'][dataset]
    if config_identity(cfg, base) != record['model_context_sha256']:
        raise ValueError('The V2.5 runtime differs from the registered checkpoint configuration')
    prepared = dataset_path(base, base['data']['prepared_dir'])
    folder = v25.root(parent)/dataset
    inputs = [prepared/'train.jsonl', *[folder/name for name in (
        'data_roles.json', 'role_allocation.json', 'membership/proposal.json', 'membership/audit.json')]]
    registered = {project_path(name): expected for name, expected in parent_reg['input_files'].items()}
    for path in inputs:
        if file_hash(regular_path(path, ROOT)) != registered.get(path.absolute()):
            raise ValueError('V3 training-role input differs from V2.5: '+str(path))
    roles, allocation = data.roles(parent, dataset, cfg, base, processors=True)
    if allocation['sha256'] != record['roles_sha256']:
        raise ValueError('V2.5 fit and audit membership differ from their registered groups')
    return cfg, base, roles


def _archived_readouts(role, view):
    if role == policy.FIT_ROLE and view == 'clean':
        return {'evidence': 'policy_selection/PR/evidence.parquet',
                'strong_evidence': 'policy_selection/EVIDENCE_ONLY/native.parquet',
                'pr_1': 'policy_selection/PR/pr.parquet'}
    if role == policy.AUDIT_ROLE and view in ('clean', 'stress'):
        base = f'evaluation/{role}'
        pr = f'{base}/PR/{view}'
        return {'evidence': f'{pr}/evidence.parquet', 'pr_1': f'{pr}/native.parquet',
                'pr_0.5': f'{pr}/pr_k10_a0.5.parquet', 'affine_1': f'{pr}/affine.parquet',
                'scalar_1': f'{pr}/scalar.parquet', 'gate_1': f'{pr}/gate.parquet',
                'strong_evidence': f'{base}/EVIDENCE_ONLY/{view}/native.parquet'}
    raise ValueError('The V3 pilot cannot materialize this role or view')


def candidate_tables(spec, parent, cfg, roles, role, view, model_state, heads, parent_folder, receipt):
    archived = _archived_readouts(role, view)
    values = {name: panels.read_predictions(_parent_file(parent_folder, receipt, path))
              for name, path in archived.items()}
    network, runtime, device, _ = model_state
    batches = evaluation.loader(roles[role], cfg, parent, runtime, view)
    panel = panels.encode(network, batches, runtime, device, role=role)
    if policy.identities(panel.rows) != policy.identities(values['evidence']):
        raise ValueError('V3 replayed tensor inputs or labels differ from the sealed V2.5 evidence panel')
    policies = model.primary_policies()
    for family, names in policy.actions(spec).items():
        for name, alpha in zip(names, spec['amplitudes']):
            if name not in values:
                item = {**policies[family], 'alpha': alpha}
                values[name], _ = panels.predict(panel, network, runtime, device, item,
                                                  head=heads.get(item['readout']))
            if family in ('pr', 'affine', 'gate'):
                for row in values[name]:
                    if (row['recipient'] != spec['recipient'] or abs(row['delta_w_text_l2']) > 1e-8
                            or row['box_violation'] > cfg['reference']['box_tolerance']):
                        raise ValueError(f'Candidate {name} violates the original vision-recipient trust box')
    policy.validate_panel(values, spec, role, view)
    return values


def _table_fingerprint(tables):
    return digest({name: {'panel': policy.identities(rows), 'margin': policy.raw_margin(rows).tolist()}
                   for name, rows in tables.items()})


def _parent_seed(parent, unit):
    folder = seed_dir(v25.root(parent), unit)
    receipt = read_sealed(folder/'receipt.json')
    lock = read_sealed(folder/'policy_lock.json')
    if receipt['sha256'] != unit['parent_seed_sha256'] or lock['sha256'] != unit['policy_sha256']:
        raise ValueError('Registered parent seed/policy changed during the V3 run')
    return folder, receipt, {arm: lock['arms'][arm]['native_threshold'] for arm in ('PR', 'EVIDENCE_ONLY')}


def run_seed(spec, reg, parent, parent_reg, unit, roles, cfg, base):
    folder = seed_dir(protocol.root(spec), unit)
    parent_folder, parent_receipt, thresholds = _parent_seed(parent, unit)
    binding = {'registration_sha256': reg['sha256'], **unit}
    with training.loaded(parent, parent_reg, unit['dataset'], cfg, base, unit['seed'], 'PR', folder) as state:
        network, _, device, _ = state
        heads = controls.load_heads(parent_folder/'controls', network, device, parent, parent_reg)
        lock_path = folder/'policy_lock.json'
        if lock_path.exists():
            lock = read_sealed(lock_path)
            if lock['binding'] != binding:
                raise ValueError('V3 policy lock belongs to another seed or registry')
            print('Reuse locked V3 development policy', flush=True)
        else:
            tables = candidate_tables(spec, parent, cfg, roles, policy.FIT_ROLE, 'clean', state, heads,
                                      parent_folder, parent_receipt)
            fitted = policy.fit(tables, spec, reg['dose_settings'], base['training']['threshold'])
            lock = sealed({'binding': binding, 'candidate_input_sha256': _table_fingerprint(tables), **fitted})
            write_immutable(lock_path, lock)
            del tables
        metrics = []; matching = []
        for view in spec['audit_views']:
            tables = candidate_tables(spec, parent, cfg, roles, policy.AUDIT_ROLE, view, state, heads,
                                      parent_folder, parent_receipt)
            summary, observed, rows = policy.evaluate(tables, lock, spec, reg['dose_settings'],
                                                       base['data']['labels'], view, thresholds)
            identity = {**binding, 'policy_sha256': lock['sha256'], 'candidate_input_sha256': _table_fingerprint(tables)}
            panels.write_predictions(folder/'predictions'/f'{view}.parquet', rows, identity=identity)
            metrics.extend({'dataset': unit['dataset'], 'seed': unit['seed'], 'view': view, 'method': name, **values}
                           for name, values in summary.items())
            for name, support in observed.items():
                selection = lock['selection_dose_matching'][name]
                matching.append({'dataset': unit['dataset'], 'seed': unit['seed'], 'view': view, 'control': name,
                                 'selection_matching_qualified': selection['qualified'],
                                 'audit_matching_observed': support['qualified'],
                                 'audit_preservation_observed': summary['pr_utility']['observed_preservation_passed']
                                    and summary[name+'_utility']['observed_preservation_passed'],
                                 'selection_support': selection, 'audit_support': support})
    result = sealed({'binding': binding, 'policy_sha256': lock['sha256'], 'metrics': metrics, 'matching': matching,
                     'official_test_inference_executed': False, 'adaptive_recipient_tested': False})
    write_immutable(folder/'audit.json', result)
    write_csv(folder/'metrics.csv', metrics)
    return v25.save_receipt(folder, reg, dataset=unit['dataset'], seed=unit['seed'],
                            audit_sha256=result['sha256'], policy_sha256=lock['sha256'])


def _checked_audit(folder, reg, unit):
    proof = v25.receipt(folder, reg)
    lock = read_sealed(folder/'policy_lock.json')
    report = read_sealed(folder/'audit.json')
    expected = {'registration_sha256': reg['sha256'], **unit}
    if (lock['binding'] != expected or report['binding'] != expected or report['sha256'] != proof['audit_sha256']
            or report['policy_sha256'] != lock['sha256'] or proof['policy_sha256'] != lock['sha256']
            or report['official_test_inference_executed'] is not False):
        raise ValueError('V3 seed artifacts differ from the registered development-only scope')
    return report


def _paired(reports):
    grouped = defaultdict(dict)
    for report in reports:
        for row in report['metrics']:
            grouped[row['dataset'], row['view']].setdefault(row['seed'], {})[row['method']] = row
    rows = []
    for (dataset, view), seeds in grouped.items():
        for comparator in ('evidence', 'strong_evidence', 'strong_evidence_native', 'pr_fixed', 'pr_native',
                           'pr_confidence', 'affine_utility', 'scalar_utility', 'gate_utility'):
            left = [seed['pr_utility'] for seed in seeds.values()]
            right = [seed[comparator] for seed in seeds.values()]
            rows.append({'dataset': dataset, 'view': view, 'comparator': comparator,
                **statistics.paired_summary([a['macro_f1']-b['macro_f1'] for a,b in zip(left, right)]),
                'pr_utility_mean_macro_f1': sum(row['macro_f1'] for row in left)/len(left),
                'comparator_mean_macro_f1': sum(row['macro_f1'] for row in right)/len(right),
                'pr_utility_preservation_qualified_seeds': sum(row['observed_preservation_passed'] for row in left),
                'pr_utility_repaired': sum(row['WC'] for row in left), 'pr_utility_harmed': sum(row['CW'] for row in left),
                'descriptive_only': True})
    return rows


def _fmt(value):
    return f'{100*value:.2f}%'.replace('.', ',')


def _export(root, reg, summary):
    target = root/'exports/DIVERGE_V3_pilot_results_only.zip'
    target.parent.mkdir(parents=True, exist_ok=True)
    record_path = target.parent/'export.json'
    if record_path.exists():
        record = read_sealed(record_path)
        if record['summary_sha256'] != summary['sha256'] or file_hash(target) != record['sha256_zip']:
            raise ValueError('V3 export no longer matches its summary and zip receipt')
        return record
    files = {'registration.json', 'approval.json', 'report/summary.json', 'report/report.md',
             'report/paired.csv', 'report/metrics.csv', 'report/dose_matching.csv'}
    for unit in reg['runs']:
        directory = seed_dir(root, unit)
        files.update((directory/name).relative_to(root).as_posix() for name in (
            'policy_lock.json', 'receipt.json', 'audit.json', 'metrics.csv',
            *['predictions/'+view+'.parquet' for view in reg['specification']['audit_views']]))
    temporary = None
    try:
        with NamedTemporaryFile(dir=target.parent, suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for name in sorted(files):
                archive.write(regular_path(root/name, root), 'V3_pilot_results_only/'+name)
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None or len(archive.namelist()) != len(files):
                raise ValueError('V3 results-only zip failed read-back verification')
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    record = sealed({'zip': str(target), 'sha256_zip': file_hash(target), 'bytes': target.stat().st_size,
        'summary_sha256': summary['sha256'], 'files': len(files), 'checkpoints_included': False,
        'official_test_inference_executed': False, 'phase_c_authorized': False})
    write_immutable(record_path, record)
    return record


def verify(spec, reg):
    root = protocol.root(spec)
    reports = [_checked_audit(seed_dir(root, unit), reg, unit) for unit in reg['runs']]
    rows = [row for report in reports for row in report['metrics']]
    matching = [row for report in reports for row in report['matching']]
    paired = _paired(reports)
    dest = root/'report'
    write_csv(dest/'metrics.csv', rows)
    write_csv(dest/'dose_matching.csv', matching)
    write_csv(dest/'paired.csv', paired)
    evidence_file = ROOT/'docs/verification/v3_pilot_local.json'
    local = read_sealed(evidence_file) if evidence_file.exists() else {}
    result = sealed({'kind': 'v3_development_pilot_report', 'registration_sha256': reg['sha256'],
        'parent_v25_report_sha256': reg['parent_report_sha256'], 'pr_checkpoints': len(reports),
        'LOCAL_IMPLEMENTATION_READY': local.get('status') == 'passed' and local.get('source_sha256') == reg['source']['sha256'],
        'REMOTE_DEVELOPMENT_PILOT_COMPLETE': True, 'REMOTE_EXPERIMENT_VERIFIED': False,
        'independent_confirmation_verified': False, 'official_test_inference_executed': False,
        'phase_c_authorized': False, 'new_cohort_dispatched': False, 'candidate_automatically_frozen': False,
        'same_policy_class_for_geometry_and_controls': True,
        'geometry_specific_superiority_claimed': False, 'paired_macro_f1': paired})
    write_immutable(dest/'summary.json', result)
    lines = ['# DIVERGE V3 development pilot', '',
        'Fixed vision recipient. Calibrated evidence is an explicit readout. Two positive magnitudes use the same solver budget.',
        'All evaluation inputs are from the original held-out train audit role. Comparisons are descriptive.', '',
        '| Benchmark | View | Comparator | PR utility Macro-F1 | Comparator Macro-F1 | Paired difference |',
        '| --- | --- | --- | ---: | ---: | ---: |']
    for row in paired:
        lines.append(f"| {row['dataset']} | {row['view']} | {row['comparator']} | {_fmt(row['pr_utility_mean_macro_f1'])} | "
                     f"{_fmt(row['comparator_mean_macro_f1'])} | {100*row['mean_effect']:+.2f} pp |".replace('.', ','))
    lines += ['', 'See metrics.csv for correction, harm, preservation and coverage, and dose_matching.csv for both support checks.']
    (dest/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    return {**result, 'export': _export(root, reg, result)}


def run_all(spec, parent, parent_reg, reg):
    v25.remote_only()
    if parent_reg['numerical_environment'] != numerical_environment():
        raise ValueError('Use the same numerical Python environment that produced V2.5')
    root = protocol.root(spec)
    pending = []
    for unit in reg['runs']:
        folder = seed_dir(root, unit)
        if (folder/'receipt.json').exists():
            _checked_audit(folder, reg, unit)
        else:
            pending.append(unit)
    if pending:
        protocol.check_capacity(spec, parent)
        from tools.diverge_v25_vast import import_deberta
        _, compiler = import_deberta()
        print(f'V3 preflight passed | DeBERTa TorchScript={compiler} | {len(pending)} pending PR checkpoints', flush=True)
    for dataset in parent['datasets']:
        units = [run for run in pending if run['dataset'] == dataset]
        if not units:
            continue
        cfg, base, roles = _train_roles(parent, parent_reg, dataset)
        for unit in progress(units, base, desc='V3 '+dataset+' development pilot', unit='seed'):
            protocol.check_capacity(spec, parent)
            print(f"V3 {dataset} seed {unit['seed']} | lock policy then run held-out audit", flush=True)
            run_seed(spec, reg, parent, parent_reg, unit, roles, cfg, base)
    return verify(spec, reg)
