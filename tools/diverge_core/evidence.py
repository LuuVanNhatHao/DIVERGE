"""Read-only physical origins, scientific equivalence and dependency closure."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from bmrga.engine.curriculum import config_digest, stage_configuration
from bmrga.experiments.source_execution import OPERATIONAL, verify_registration
from bmrga.reporting.diverge_loading import load_run, read_csv
from bmrga.reporting.diverge_metrics import binary_scores, keyed
from bmrga.utils.config import output_dir
from bmrga.utils.runtime import progress

from .common import (digest, protocol_digest, file_hash, project_path, read_yaml, regular_path,
                     read_sealed, sealed, write_immutable)
from .registry import MATCHED, configuration

# Only these registration/physical-location fields may differ. Data, model,
# runtime, losses, stages, threshold and diagnostic settings remain compared.
REGISTRATION_FIELDS = (
    'project.output_dir', 'project.protocol_sha256', 'project.data_lock_file',
    'project.seed_cohort', 'training.data_lock_file', 'training.checkpoint.resume',
    'training.curriculum.partition_file', 'training.curriculum.displacement_reference_run',
    'evaluation.data_lock_file',
)


def scientific_equivalence(original, target):
    left, right = copy.deepcopy(original), copy.deepcopy(target)
    allowed = []
    for name in REGISTRATION_FIELDS:
        a, b = left, right
        fields = name.split('.')
        for part in fields[:-1]:
            a, b = a[part], b[part]
        va, vb = a.pop(fields[-1], None), b.pop(fields[-1], None)
        if va != vb:
            allowed.append({'field': name, 'original': va, 'target': vb})
    from bmrga.engine.checkpoint import _differences
    differences = _differences(left, right)
    if differences:
        raise ValueError('Scientific configuration differs: ' + ', '.join(differences))
    return {'canonical_scientific_sha256': digest(left), 'allowed_differences': allowed,
            'original_config_sha256': config_digest(original),
            'target_config_sha256': config_digest(target)}


def protocol_configuration(root: Path, reference: dict, expected_source: str):
    marker = regular_path(root / 'protocol.yaml', root)
    record = read_yaml(marker)
    unsigned = {key: value for key, value in record.items() if key != 'sha256'}
    if (protocol_digest(unsigned) != record.get('sha256') or
            record.get('purpose') != 'diverge_completion_protocol' or
            record['fingerprints']['source_sha256'] != expected_source):
        raise ValueError('Physical protocol seal/source is invalid')
    cfg = copy.deepcopy(record['fingerprints']['configuration'])
    defaults = reference['experiments']['diverge']
    for name in OPERATIONAL:
        if name in defaults:
            cfg['experiments']['diverge'][name] = copy.deepcopy(defaults[name])
    cfg['experiments']['diverge']['action'] = 'plan'
    if project_path(cfg['experiments']['diverge']['output_dir']).resolve() != root.resolve():
        raise ValueError('Restore the complete historical store at its original configured suite path')
    verify_registration(cfg, expected_source)
    return cfg, record, {str(marker): file_hash(marker)}


def physical_definition(suite_root: Path, run_id: str, reference: dict, expected_source: str):
    cfg, protocol, inputs = protocol_configuration(suite_root, reference, expected_source)
    plan_path = suite_root / 'core_plan.json'
    if plan_path.is_file():
        plan = read_sealed(plan_path)
        if plan['protocol_sha256'] != protocol['sha256']:
            raise ValueError('Core registry differs from its physical protocol')
        definitions = plan['runs']
    else:
        plan_path = regular_path(suite_root / 'plan.yaml', suite_root)
        plan = read_yaml(plan_path)
        if plan['protocol_sha256'] != protocol['sha256'] or plan['source_sha256'] != expected_source:
            raise ValueError('Historical plan differs from its sealed protocol/source')
        definitions = plan['runs']
    matches = [row for row in definitions if row['run_id'] == run_id]
    if len(matches) != 1:
        raise ValueError('Missing or duplicate physical run definition')
    definition = matches[0]
    path = regular_path(suite_root / 'configs' / (run_id + '.yaml'), suite_root)
    effective = read_yaml(path)
    if config_digest(effective) != definition['config_sha256']:
        raise ValueError('Original effective configuration hash differs from original plan')
    if (effective['project']['protocol_sha256'] != protocol['sha256'] or
            effective['project']['variant'] != definition['training_variant'] or
            effective['project']['seed'] != definition['seed'] or
            effective['project']['run_name'] != run_id):
        raise ValueError('Physical configuration seed/variant/protocol differs')
    inputs.update({str(path): file_hash(path), str(plan_path): file_hash(plan_path)})
    return definition, effective, inputs


def _stage_evidence(run, cfg, identity, inputs):
    records = {}
    for stage in ('base', 'evidence', 'joint'):
        effective = stage_configuration(cfg, stage, records.get('base' if stage == 'evidence' else 'evidence'))
        directory = output_dir(effective)
        regular_path(directory, run, exists=False)
        path = regular_path(directory / 'stage_completion.yaml', run)
        record = read_yaml(path)
        if (record.get('status') != 'complete' or record.get('stage') != stage or
                record.get('config_sha256') != config_digest(effective) or
                record.get('source_sha256') != identity['source_sha256'] or
                record.get('data_fingerprints') != identity['_train_validation_fingerprints']):
            raise ValueError('Stage configuration/source/roles differ from selected test evidence')
        if stage != 'base' and record.get('initialization_sha256') != records['base' if stage == 'evidence' else 'evidence']['checkpoint_sha256']:
            raise ValueError('Stage handoff did not consume its selected parent')
        if Path(record['checkpoint']).absolute() != directory / 'best.pt':
            raise ValueError('Stage selected checkpoint escapes its physical run')
        inputs[str(path)] = file_hash(path)
        records[stage] = record
    joint = records['joint']
    if (joint['checkpoint_sha256'] != identity['checkpoint_sha256'] or
            joint['threshold'] != identity['threshold'] or
            joint['best_epoch'] != int(identity['checkpoint_best_epoch'])):
        raise ValueError('Joint selection differs from evaluated checkpoint/threshold')
    return records


def _validation_evidence(root, cfg, run, inputs, expected_membership=None):
    """Check selected validation provenance without loading a checkpoint."""
    identity = run['identity']
    name = cfg['training']['validation_predictions_file']
    marker = regular_path((root / name).with_suffix('.manifest.yaml'), root)
    record = read_yaml(marker)
    path = regular_path(root / name, root)
    if (record.get('status') != 'complete' or record.get('split') != 'validation' or
            record.get('threshold_source') != 'validation' or
            record.get('checkpoint_sha256') != identity['checkpoint_sha256'] or
            record.get('selected_threshold') != identity['threshold'] or
            record.get('checkpoint_epoch') != int(identity['checkpoint_best_epoch']) or
            record.get('source_sha256') != identity['source_sha256'] or
            record.get('data_fingerprints') != run['manifest']['train_validation_fingerprints'] or
            file_hash(path) != record.get('predictions_sha256')):
        raise ValueError('Selected validation receipt/threshold/probability inventory differs')
    rows = read_csv(path)
    if len(rows) != record['samples'] or len(keyed(rows)) != len(rows):
        raise ValueError('Selected validation membership is incomplete or duplicate')
    for row in rows:
        if (row['checkpoint_sha256'] != identity['checkpoint_sha256'] or row['split'] != 'validation' or
                float(row['threshold']) != identity['threshold'] or
                int(row['prediction']) != int(float(row['prob_1']) >= identity['threshold'])):
            raise ValueError('Selected validation decision/provenance differs')
    if expected_membership is not None:
        verify_membership(rows, expected_membership, 'validation')
    selected = binary_scores(rows)
    if abs(selected['macro_f1'] - float(record['selection_score'])) > 1e-12:
        raise ValueError('Validation selection score differs from saved probabilities')
    history_path = regular_path(root / cfg['training']['history_file'], root)
    history = json.loads(history_path.read_text(encoding='utf8'))['history']
    epoch = int(identity['checkpoint_best_epoch'])
    if ([row['epoch'] for row in history] != list(range(1, len(history) + 1)) or
            not 1 <= epoch <= len(history) or history[epoch - 1]['threshold'] != identity['threshold'] or
            float(history[epoch - 1]['macro_f1']) != float(record['selection_score'])):
        raise ValueError('Selected validation history differs')
    from bmrga.engine.checkpoint import _strict_history_state
    state = _strict_history_state(history, cfg['training']['early_stopping'])
    if state['best_epoch'] != epoch or state['best_score'] != float(record['selection_score']):
        raise ValueError('Checkpoint is not strict validation-best in authoritative history')
    for item in (marker, path, history_path):
        inputs[str(item)] = file_hash(item)


def verify_membership(rows, expected, split):
    indexed = keyed(rows)
    if set(indexed) != {(split, sample) for sample in expected}:
        raise ValueError('Prediction sample IDs/split differ from preflight prepared membership')
    for (_, sample), row in indexed.items():
        actual = expected[sample]
        if int(row['target']) != actual['target'] or row['group_pair_sha256'] != actual['group_pair_sha256']:
            raise ValueError('Prediction target/image-text pair differs from prepared membership')


def verify_physical(origin, target, reference, expected_source, expected_data=None):
    suite_root = project_path(origin['suite_root'])
    definition, original, inputs = physical_definition(suite_root, origin['run_id'], reference, expected_source)
    proof = scientific_equivalence(original, target)
    root = regular_path(suite_root / 'runs' / origin['run_id'], suite_root, exists=False)
    if root.resolve() != output_dir(original).resolve():
        raise ValueError('Physical run differs from original configured location')
    completion = regular_path(root / 'result_completion.yaml', root)
    if origin.get('receipt_sha256') and file_hash(completion) != origin['receipt_sha256']:
        raise ValueError('Selected evidence origin completion receipt changed')
    run = load_run(root, definition, original, inputs)
    if run is None:
        raise ValueError('No committed physical result')
    if run.get('excluded') or original['project'].get('evidence_status') != 'measured':
        raise ValueError('Synthetic/non-measured evidence cannot enter the core cohort')
    identity, manifest = run['identity'], run['manifest']
    if (identity['source_sha256'] != expected_source or identity.get('checkpoint_kind') != 'best' or
            identity['label_mapping'] != json.dumps(dict(enumerate(target['data']['labels']))) or
            identity.get('comparison_id') != original['project']['protocol_sha256']):
        raise ValueError('Physical source/selection/labels/protocol differs from required evidence')
    if expected_data is not None and (manifest['train_validation_fingerprints'] != expected_data['train_validation'] or
                                     manifest['test_fingerprints'] != expected_data['test']):
        raise ValueError('Physical data/split/role fingerprints differ from cohort preflight')
    receipt = read_yaml(completion)
    required = ['evaluation/evaluation_manifest.yaml', 'evaluation/summary.csv', 'evaluation/evaluation_config.yaml']
    required += [f'evaluation/{prefix}_{split}.csv' for split in target['data']['test_splits'] for prefix in ('predictions', 'confusion_matrix')]
    if not set(required).issubset(receipt['files']):
        raise ValueError('Completion inventory omits required test evidence')
    if original['evaluation']['discriminative']['enabled']:
        validation_root = root / original['evaluation']['discriminative']['validation_output_subdir']
        marker = regular_path(validation_root / 'reference.yaml', root)
        if (run['validation'] is None or 'geometry.csv' not in run['validation'] or
                set(run['diagnostics']) != set(original['data']['test_splits']) or
                marker.relative_to(root).as_posix() not in receipt['files']):
            raise ValueError('Enabled Full validation/test diagnostics are incomplete')
        binding = read_yaml(marker)['binding']
        expected_binding = {'checkpoint_sha256': identity['checkpoint_sha256'],
            'source_sha256': expected_source, 'seed': definition['seed'], 'dataset': 'mirage_news',
            'protocol_sha256': original['project']['protocol_sha256'],
            'validation_sha256': manifest['train_validation_fingerprints']['validation']['sha256']}
        if any(binding.get(field) != value for field, value in expected_binding.items()):
            raise ValueError('Full validation reference differs from its selected physical identity')
        inputs[str(marker)] = file_hash(marker)
    if definition['training_variant'] in MATCHED:
        final = manifest.get('validation_calibration') or {}
        initial = (manifest.get('training_matching') or {}).get('initial') or {}
        if initial:
            shape = (1,) if definition['training_variant'] == 'direct_logit' else (2,)
            for calibration in (initial, final):
                for name in ('target', 'achieved', 'relative_errors'):
                    array = np.asarray(calibration[name], dtype=float)
                    if array.shape != shape or not np.isfinite(array).all() or (array < 0).any():
                        raise ValueError('Malformed initial/final matching measurements')
                search = calibration.get('search') or {}
                if search:
                    allowance = np.asarray(search['component_absolute_tolerances'])
                    within = np.all(np.abs(np.asarray(calibration['achieved']) - calibration['target']) <= allowance)
                    if calibration['status'] == 'matched' and not within:
                        raise ValueError('Saved initial/final matched status violates tolerance')
            if initial['target'] != final['target']:
                raise ValueError('Startup/final matching targets changed for a frozen Full reference')
            if initial.get('search', {}).get('zero_target'):
                run['matching'].update(matching_claim_eligible=False,
                    matching_reason='Initial zero reference budget is not informative')
        reference_path = project_path(original['training']['curriculum']['displacement_reference_run'])
        if (final and (project_path(final['reference_run']).resolve() != reference_path.resolve() or
                reference_path.name != f'full__seed_{definition["seed"]}')):
            raise ValueError('Matching reference path differs from the same-seed physical Full')
    for split in target['data']['test_splits']:
        if expected_data is not None:
            verify_membership(run['predictions'][split], expected_data['memberships'][split], split)
        matrix_path = regular_path(root / 'evaluation' / f'confusion_matrix_{split}.csv', root)
        matrix = read_csv(matrix_path)
        scores = binary_scores(run['predictions'][split])
        if len(matrix) != 2 or [row['target'] for row in matrix] != ['0', '1'] or any(
                int(matrix[i][f'pred_{j}']) != scores[key] for i, j, key in
                ((0, 0, 'tn'), (0, 1, 'fp'), (1, 0, 'fn'), (1, 1, 'tp'))):
            raise ValueError('Stored confusion matrix differs from raw predictions')
    stage_identity = {**identity, '_train_validation_fingerprints': manifest['train_validation_fingerprints']}
    run['stages'] = _stage_evidence(root, original, stage_identity, inputs)
    expected_selected = stage_configuration(original, 'joint', run['stages']['evidence'])
    actual_selected = read_yaml(regular_path(root / 'evaluation/evaluation_config.yaml', root))
    from bmrga.engine.checkpoint import validate_resume_config
    validate_resume_config(expected_selected, actual_selected)
    expected_validation = expected_data['memberships']['validation'] if expected_data is not None else None
    _validation_evidence(root, original, run, inputs, expected_validation)
    best = root / 'best.pt'
    if best.is_file():
        if file_hash(regular_path(best, root)) != identity['checkpoint_sha256']:
            raise ValueError('Retained selected checkpoint bytes differ')
        checkpoint_presence = 'present_verified'
    else:
        from bmrga.experiments.diverge_retention import verify_retirement
        retirement = verify_retirement(root, original)
        retired = (retirement is not None and 'best.pt' in retirement['delete_targets']) or receipt.get('checkpoint_retired')
        if not retired:
            raise ValueError('Selected checkpoint is missing without authorized retirement')
        checkpoint_presence = 'checkpoint_retired'
    run.update(original_config=original, equivalence=proof, inputs=inputs,
               checkpoint_presence=checkpoint_presence, origin={**origin,
               'receipt_sha256': file_hash(completion), 'original_config_sha256': definition['config_sha256'],
               'physical_protocol_sha256': original['project']['protocol_sha256'],
               'checkpoint_sha256': identity['checkpoint_sha256']})
    return run


def compare_memberships(left, right, splits):
    """Cross-registration equality without replacing either comparison_id."""
    for field in ('dataset', 'data_protocol', 'label_mapping', 'source_sha256'):
        if left['identity'][field] != right['identity'][field]:
            raise ValueError(f'Core evidence differs at {field}')
    if left['manifest']['train_validation_fingerprints'] != right['manifest']['train_validation_fingerprints']:
        raise ValueError('Core train/CAR/validation memberships differ')
    if left['manifest']['test_fingerprints'] != right['manifest']['test_fingerprints']:
        raise ValueError('Core test fingerprints differ')
    for split in splits:
        a, b = keyed(left['predictions'][split]), keyed(right['predictions'][split])
        if a.keys() != b.keys() or any((a[k]['target'], a[k]['group_pair_sha256']) != (b[k]['target'], b[k]['group_pair_sha256']) for k in a):
            raise ValueError('Core prediction membership, label or pair identity differs')


def select_origins(settings, reference, plan, data):
    origins, audits, verified = {}, [], {}
    root, historical = project_path(settings['output_dir']), project_path(settings['historical_root'])
    for row in progress(plan['runs'], reference, desc='Verify core historical origin candidates', unit='key'):
        run_id, variant, seed = row['run_id'], row['training_variant'], row['seed']
        target = configuration(settings, reference, variant, seed, plan['protocol_sha256'])
        origin = {'kind': 'new', 'suite_root': str(root), 'run_id': run_id,
                  'target_config_sha256': row['config_sha256'], 'reuse_status': 'not_candidate'}
        if settings['reuse']['enabled'] and seed == 42 and variant != 'jde_only':
            candidate = {**origin, 'kind': 'historical', 'suite_root': str(historical)}
            if not historical.exists():
                origin.update(reuse_status='reuse_unverified', reason='Original complete historical store is unavailable')
            else:
                try:
                    run = verify_physical(candidate, target, reference, settings['source']['expected_sha256'], data)
                    origin = {**run['origin'], 'reuse_status': 'reusable_verified'}
                    verified[run_id] = run
                except (ValueError, OSError, KeyError, TypeError) as error:
                    origin.update(reuse_status='invalid_artifact', reason=f'{type(error).__name__}: {error}')
            audits.append({'run_id': run_id, **origin})
        origins[run_id] = origin
    group = [f'{variant}__seed_42' for variant in ('full', *MATCHED)]
    if not all(origins[name]['kind'] == 'historical' for name in group):
        # Frozen calibrator requires equal protocol IDs as well as same seed.
        # Mixing a new control with an old physical Full would violate it.
        for name in group:
            previous = origins[name]
            origins[name] = {'kind': 'new', 'suite_root': str(root), 'run_id': name,
                'target_config_sha256': next(row['config_sha256'] for row in plan['runs'] if row['run_id'] == name),
                'reuse_status': 'rerun_coherent_reference_group',
                'reason': 'Full and both matched controls must share a verified physical reference protocol',
                'candidate_audit': previous}
            verified.pop(name, None)
    from bmrga.reporting.diverge_loading import matching_checks
    runs = {('mirage_news', run['definition']['training_variant'], run['definition']['seed']): run for run in verified.values()}
    matching_checks(runs)
    if verified:
        reference_run = next(iter(verified.values()))
        for run in verified.values():
            compare_memberships(run, reference_run, reference['data']['test_splits'])
    selection = sealed({'schema_version': 1, 'cohort_sha256': plan['sha256'], 'origins': origins,
                        'data_identity_sha256': digest({key: data.get(key) for key in ('train_validation', 'test')}),
                        'reuse_audit': audits, 'selection_rule': 'provenance_only_never_metrics'})
    return selection


def commit_origins(root, selection):
    write_immutable(root / 'evidence_origins.json', selection)


def load_evidence(settings, reference, plan, selection=None, data=None):
    root = project_path(settings['output_dir'])
    if selection is None and (root / 'evidence_origins.json').is_file():
        selection = read_sealed(root / 'evidence_origins.json')
    if selection is not None and (selection['cohort_sha256'] != plan['sha256'] or
            set(selection['origins']) != {row['run_id'] for row in plan['runs']}):
        raise ValueError('Duplicate, missing or foreign canonical evidence origin')
    state = read_sealed(root / 'core_state.json') if (root / 'core_state.json').is_file() else None
    if state is not None and state['cohort_sha256'] != plan['sha256']:
        raise ValueError('Execution state differs from the cohort')
    runs, inventory, inputs = {}, [], {}
    for row in progress(plan['runs'], reference, desc='Verify selected core evidence', unit='key'):
        origin = (selection['origins'][row['run_id']] if selection is not None else
                  {'kind': 'new', 'suite_root': str(root), 'run_id': row['run_id'], 'reuse_status': 'reuse_unverified'})
        physical = project_path(origin['suite_root']) / 'runs' / row['run_id']
        target = configuration(settings, reference, row['training_variant'], row['seed'], plan['protocol_sha256'])
        item = {**row, 'origin': origin['kind'], 'physical_run_root': str(physical),
                'reuse_status': origin['reuse_status'], 'reason': origin.get('reason')}
        if not (physical / 'result_completion.yaml').is_file():
            if origin['kind'] == 'historical':
                raise ValueError('Previously selected historical completion is missing')
            previous = state['runs'].get(row['run_id'], {}) if state else {}
            item.update(status=previous.get('status', 'pending'),
                        reason=previous.get('reason', item.get('reason')))
            if item['status'] in ('completed_verified', 'reusable_verified'):
                raise ValueError('Previously completed core evidence is missing')
        else:
            run = verify_physical(origin, target, reference, settings['source']['expected_sha256'], data)
            key = ('mirage_news', row['training_variant'], row['seed'])
            if key in runs:
                raise ValueError('Duplicate canonical measured key')
            if runs:
                compare_memberships(run, next(iter(runs.values())), reference['data']['test_splits'])
            runs[key] = run
            inputs.update(run['inputs'])
            item.update(status='reusable_verified' if origin['kind'] == 'historical' else 'completed_verified',
                        receipt_sha256=run['origin']['receipt_sha256'],
                        original_config_sha256=run['origin']['original_config_sha256'],
                        physical_protocol_sha256=run['origin']['physical_protocol_sha256'],
                        checkpoint_sha256=run['identity']['checkpoint_sha256'],
                        training_source_sha256=run['identity']['source_sha256'],
                        checkpoint_presence=run['checkpoint_presence'])
        inventory.append(item)
    from bmrga.reporting.diverge_loading import matching_checks
    matching_checks(runs)
    return runs, inventory, inputs
