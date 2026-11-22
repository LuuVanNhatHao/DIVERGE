"""Immutable scientific registrations and genuine capacity-control sizing.

Registration records experimental declarations, not completed experiments.
New training seeds do not constitute an independent test set. Data hashes bind
provided membership evidence but are not a semantic leakage or independence audit.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re

import yaml

from ..utils.config import path_of
from ..utils.io import dump_yaml


INITIAL_SEEDS = (7, 13, 42, 44, 46)
_REGIMES = ('fine_tuned', 'frozen', 'alternative')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(',', ':')).encode('utf8')).hexdigest()


def _checksum(value, field):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError(f'{field} must be a SHA256 hex digest')
    return value


def _names(value, field):
    if (not isinstance(value, list) or not value or
            any(not isinstance(name, str) or re.fullmatch('[a-z][a-z0-9_]*', name) is None for name in value) or
            len(set(value)) != len(value)):
        raise ValueError(f'{field} must contain distinct scientific variant names')
    return list(value)


def _seeds(value, field):
    if (not isinstance(value, list) or len(value) != 5 or
            any(type(seed) is not int or not 0 <= seed < 2**32 for seed in value) or
            len(set(value)) != len(value)):
        raise ValueError(f'{field} must declare five distinct uint32 seeds')
    return list(value)


def _file_checksum(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('An independent-set manifest must be a regular non-symlink file')
    checksum = hashlib.sha256()
    print(f'Fingerprint declared independent-set manifest: {path}', flush=True)
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def validate_protocol_settings(settings):
    """Validate a preregistered seed roster, contrast family and exposure record."""
    required = {'initial_seeds', 'confirmatory_seeds', 'primary_controls',
                'test_exposure', 'independent_confirmatory_set'}
    if not isinstance(settings, dict) or set(settings) != required:
        raise ValueError('Scientific registration requires exactly '+', '.join(sorted(required)))
    initial = _seeds(settings['initial_seeds'], 'initial_seeds')
    if initial != list(INITIAL_SEEDS):
        raise ValueError('Initial paired seeds must be [7,13,42,44,46] in declared order')
    additional = _seeds(settings['confirmatory_seeds'], 'confirmatory_seeds')
    if set(initial) & set(additional):
        raise ValueError('Additional registered seeds must be disjoint from initial seeds')
    controls = _names(settings['primary_controls'], 'primary_controls')
    if 'full' in controls:
        raise ValueError('The primary contrast family must name controls separately from full')
    exposure = settings['test_exposure']
    if (not isinstance(exposure, dict) or set(exposure) != {'prior_test_exposure', 'description'} or
            type(exposure['prior_test_exposure']) is not bool or
            not isinstance(exposure['description'], str) or not exposure['description'].strip()):
        raise ValueError('Test exposure needs a boolean prior_test_exposure and nonempty description')
    independent = settings['independent_confirmatory_set']
    if (not isinstance(independent, dict) or set(independent) != {'available', 'manifest', 'sha256'} or
            type(independent['available']) is not bool):
        raise ValueError('Independent-set declaration requires available/manifest/sha256')
    if independent['available']:
        if not isinstance(independent['manifest'], str) or not independent['manifest']:
            raise ValueError('An available independent set needs a declared manifest path')
        _checksum(independent['sha256'], 'independent-set manifest checksum')
    elif independent['manifest'] is not None or independent['sha256'] is not None:
        raise ValueError('An unavailable independent set must not claim a manifest or checksum')
    _digest(settings)
    return copy.deepcopy(settings)


def scientific_contract(cfg):
    """The declared shared protocol, excluding intended classifier/geometry factors.

    Actual data bytes are recorded separately when available. Auxiliary-loss
    coefficients and the displacement-calibration enable/reference fields are
    explicit model controls; their common search budget remains in this contract.
    A different encoder regime has a different contract and cannot be pooled as
    an identical fine-tuning protocol.
    """
    model = cfg['model']; training = cfg['training']; project = cfg['project']
    inferred = 'frozen' if model['freeze_text'] and model['freeze_vision'] else 'fine_tuned'
    regime = project.get('encoder_regime', inferred)
    if regime not in _REGIMES:
        raise ValueError('Encoder regime must be fine_tuned, frozen or alternative')
    if regime == 'frozen' and not (model['freeze_text'] and model['freeze_vision']):
        raise ValueError('Frozen regime requires both encoder towers to be frozen')
    if model['freeze_text'] != model['freeze_vision']:
        raise ValueError('A partially frozen encoder pair needs a separate explicitly implemented regime')
    if regime != 'frozen' and (model['freeze_text'] or model['freeze_vision']):
        raise ValueError('Fine-tuned/alternative regimes cannot silently freeze encoder towers')
    encoder_keys = ('text_id', 'vision_id', 'text_revision', 'vision_revision',
        'text_max_length', 'image_size', 'embed_dim', 'num_classes',
        'text_tokenizer_use_fast', 'image_processor_backend', 'image_processor_use_fast',
        'freeze_text', 'freeze_vision', 'gradient_checkpointing', 'checkpoint_use_reentrant',
        'trust_remote_code')
    encoders = {key: copy.deepcopy(model[key]) for key in encoder_keys}
    # DataLoader/memory calibration may choose a different physical microbatch,
    # but cannot change the configured effective optimizer batch or schedule.
    budget_keys = ('epochs', 'effective_batch_size', 'learning_rate', 'head_learning_rate',
        'weight_decay', 'warmup_ratio', 'max_grad_norm', 'precision', 'tf32',
        'class_weights', 'early_stopping', 'threshold', 'use_fused_adamw')
    budget = {key: copy.deepcopy(training[key]) for key in budget_keys}
    if training.get('batch_size') != 'auto' and training.get('accumulation_steps') != 'auto':
        budget['actual_declared_effective_batch_size'] = training['batch_size']*training['accumulation_steps']
    matching = training.get('displacement_matching')
    if matching is not None:
        if not isinstance(matching, dict) or 'settings' not in matching:
            raise ValueError('Declared displacement calibration needs its prespecified search settings')
        budget['displacement_matching_search'] = copy.deepcopy(matching['settings'])
    result = {'dataset': cfg['data']['dataset'],
        'data_protocol': cfg['data'].get('split_protocol', 'official'),
        'data': copy.deepcopy(cfg['data']), 'encoder_regime': regime,
        'encoders_and_preprocessing': encoders, 'optimizer_selection_budget': budget,
        'decision_rule': 'validation_selected_binary_threshold' if model['num_classes'] == 2 else 'argmax',
        'metric_definition': 'sklearn_classification_report_and_locked_decision_rule',
        'ood_aggregation': 'equal_split_metric_mean_within_seed_before_seed_aggregation'}
    _digest(result)
    return result


def capacity_match(cfg):
    """Size an actual MLP against the actual full geometric head, with no encoders.

    CPU initialization is isolated from the caller's RNG. Parameter counts are
    measured on modules; the linear formula only identifies the two candidate
    hidden widths. Projection parameters are excluded from both compared heads.
    """
    import torch
    from ..models.geometry import BMRGAGeometry
    from ..models.fusion import FusionBaseline
    model = cfg['model']; dim = model['embed_dim']; classes = model['num_classes']
    if any(type(value) is not int or value < 2 for value in (dim, classes)):
        raise ValueError('Capacity matching requires integer projected dimension/class count >=2')
    params = copy.deepcopy(cfg['geometry'])
    # Calibration is a solver-free-gate-only buffer, not a parameter of Full.
    params['calibrate_displacement'] = False
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        head = BMRGAGeometry(dim, classes, model['subprototypes_per_class'],
                             model['metric_rank'], params, mode='bmrga')
        target = sum(parameter.numel() for parameter in head.parameters())
        slope = 2*dim+classes+1
        continuous = (target-classes)/slope
        candidates = sorted({max(1, math.floor(continuous)), max(1, math.ceil(continuous))})
        measured = []
        for hidden in candidates:
            control = FusionBaseline(dim, classes, 'concat_mlp', hidden_dim=hidden,
                dropout=model.get('fusion_dropout', .1), attention_heads=model.get('cross_attention_heads', 4))
            count = sum(parameter.numel() for parameter in control.parameters())
            if count != slope*hidden+classes:
                raise ArithmeticError('Actual capacity-control module disagrees with its parameter formula')
            measured.append((abs(count-target), hidden, count))
        mismatch, hidden, count = min(measured)
    result = {'target_head_parameters': target, 'matched_hidden_dim': hidden,
        'matched_head_parameters': count, 'absolute_parameter_mismatch': mismatch,
        'relative_parameter_mismatch': mismatch/target,
        'projected_dim': dim, 'classes': classes,
        'text_id': model['text_id'], 'vision_id': model['vision_id'],
        'text_revision': model['text_revision'], 'vision_revision': model['vision_revision'],
        'head_definition': 'excludes_shared_projections_and_pretrained_encoders',
        'count_method': 'sum(p.numel() for p in module.parameters())',
        'tie_break': 'smaller_positive_hidden_dimension'}
    print(f'Capacity control: Full head={target}; MLP hidden={hidden}, head={count}; mismatch={mismatch}', flush=True)
    return result


def _fingerprints(cfg, fingerprints):
    if fingerprints is None:
        return None, 'registered_unbound_data'
    if not isinstance(fingerprints, dict) or not fingerprints:
        raise ValueError('A data-bound registration needs nonempty split fingerprints')
    if set(fingerprints)-set(cfg['data']['required_splits']):
        raise ValueError('Protocol fingerprints contain an unknown/nonofficial split')
    normalized = {}
    for split, record in fingerprints.items():
        if not isinstance(record, dict):
            raise ValueError('Protocol split fingerprint must be a mapping')
        count = record.get('samples', record.get('records'))
        if type(count) is not int or count < 1:
            raise ValueError('Protocol split fingerprint needs a positive sample count')
        normalized[split] = {'samples': count, 'sha256': _checksum(record.get('sha256'), split+' checksum')}
    complete = set(normalized) == set(cfg['data']['required_splits'])
    return normalized, 'registered_data_locked' if complete else 'registered_partial_data_binding'


def lock_protocol(path, cfg, settings, manifest_fingerprints=None):
    """Publish or verify an immutable, deterministic registration at a YAML path.

    Use a distinct configured path for a later actual-data lock if planning
    initially registered without dataset bytes. A registration can never be
    silently upgraded or rewritten after results have been observed.
    """
    path = path_of(str(path))
    if path.is_symlink():
        raise ValueError('Scientific registration cannot be a symlink')
    for parent in path.parents:
        if parent.is_symlink():
            raise ValueError('Scientific registration directory cannot contain a symlink')
    registered = validate_protocol_settings(settings)
    independent = registered['independent_confirmatory_set']
    if independent['available']:
        if _file_checksum(path_of(independent['manifest'])) != independent['sha256']:
            raise ValueError('Declared independent-set manifest bytes differ from their preregistered hash')
    variants = cfg.get('experiments', {}).get('variants')
    if variants is not None and not set(registered['primary_controls']).issubset(variants):
        raise ValueError('Primary controls are absent from the declared executable variant registry')
    fingerprints, status = _fingerprints(cfg, manifest_fingerprints)
    payload = {'format_version': 1, 'role': 'scientific_protocol_registration',
        'status': status, 'contract': scientific_contract(cfg), 'settings': registered,
        'manifest_fingerprints': fingerprints,
        'uncertainty_units': {'seed': 'independent_training_seed_differences',
                              'sample': 'paired_input_groups_with_shared_split_membership'},
        'claim_scope': {'additional_seeds_prove_test_independence': False,
                        'fingerprints_are_semantic_leakage_audit': False,
                        'independent_set_available': independent['available'],
                        'independent_set_membership_audit_verified': False}}
    payload['definition_sha256'] = _digest(payload)
    path.parent.mkdir(parents=True, exist_ok=True)

    def verify():
        if path.is_symlink() or not path.is_file():
            raise ValueError('Scientific registration is not a regular immutable artifact')
        stored = yaml.safe_load(path.read_text(encoding='utf8'))
        if not isinstance(stored, dict):
            raise ValueError('Scientific registration is malformed')
        unsigned = dict(stored); seal = unsigned.pop('definition_sha256', None)
        if seal != _digest(unsigned):
            raise ValueError('Scientific registration checksum changed')
        if stored != payload:
            raise FileExistsError('Scientific protocol/settings/data binding changed; select a fresh registration destination')
        return stored

    if path.exists():
        print(f'Verify immutable scientific protocol: {path}', flush=True)
        return verify()
    lock = path.with_name(path.name+'.lock')
    with lock.open('x', encoding='utf8') as handle:
        handle.write(json.dumps({'pid': os.getpid(), 'target': str(path)}))
        handle.flush()
    try:
        if path.exists():
            return verify()
        dump_yaml(path, payload)
    finally:
        lock.unlink()
    print(f'Registered scientific protocol: {path} | {status}; no results inferred', flush=True)
    return payload
