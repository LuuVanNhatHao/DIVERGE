"""Frozen MM-Health train roles and label-blind input/source membership audit."""
import copy
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json

from tools.diverge_core.common import project_path, read_sealed, sealed, write_immutable, write_json, file_hash
from diverge_v2.provenance import root_of, write_csv, config_identity
from diverge_v2.data import official_dataset as parent_dataset, build_roles, _image_signature
from diverge_pts1.data import split_development


def official_dataset(base, split, tokenizer, processor):
    # Full authentic parent manifests still pass their original cleaning/schema
    # validation before an explicitly approved cohort subset is applied.
    dataset = parent_dataset(base, split, tokenizer, processor)
    if base['project'].get('mm_health_membership_view'):
        from .resolution import filter_dataset
        return filter_dataset(dataset, base)
    return dataset


def prepare_roles(cfg, base, spec, *, processors=False):
    tokenizer = processor = None
    if processors:
        from bmrga.models.encoders import load_processors
        local = copy.deepcopy(base); local['model']['local_files_only'] = True
        tokenizer, processor = load_processors(local)
    dataset = official_dataset(base, 'train', tokenizer, processor)
    allocation_path = root_of(cfg)/'role_allocation.json'
    if allocation_path.exists():
        from .audit_runtime import cached_roles
        roles, allocation = cached_roles(dataset, cfg, base, allocation_path)
    else:
        roles, allocation = build_roles(dataset, cfg, base, allocation_path)
    roles, allocation = split_development(dataset, roles, allocation, spec['validation'])
    write_immutable(root_of(cfg)/'data_roles.json', allocation)
    return roles, allocation


def input_records(datasets, cfg, base):
    from bmrga.utils.runtime import progress
    cache = {}; records = []
    for split, dataset in datasets.items():
        for raw in progress(dataset.rows, base, desc='MM-Health label-blind membership '+split, unit='sample'):
            path = project_path(raw['image_path'])
            if path not in cache: cache[path] = _image_signature(path)
            image, phash = cache[path]; text = ' '.join(raw['text'].casefold().split())
            row = {'id': str(raw['id']), 'split': split, 'image_sha256': image, 'phash': phash,
                'text_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(), 'normalized_text': text,
                'image_path': str(raw['image_path'])}
            for field in cfg['roles']['source_id_fields']: row['source:'+field] = raw.get(field)
            records.append(row)
    return records


def inspect(records, roles, settings, **runtime):
    from .audit_runtime import inspect as checked_inspect
    return checked_inspect(records, roles, settings, **runtime)


def audit_membership(cfg, base, roles):
    from bmrga.data.cleaning import validate_clean_preparation
    from bmrga.utils.config import dataset_path
    from .protocol import remote_only
    remote_only()
    clean = validate_clean_preparation(base)
    datasets = {s: official_dataset(base, s, None, None) for s in ('train', 'validation', 'test')}
    from .audit_runtime import workers_for
    records = input_records(datasets, cfg, base)
    checked = inspect(records, roles, cfg['roles'], workers=workers_for(base), base=base,
        cache_dir=root_of(cfg)/'runtime_audit_cache')
    prepared = project_path(base['data']['prepared_dir'])
    paths = [prepared/(s+'.jsonl') for s in datasets]+[prepared/'preparation_config.yaml', prepared/'cleaning_report.yaml']
    raw = project_path(base['data']['raw_json'])
    if not raw.is_file() or file_hash(raw) != clean.get('source_metadata', {}).get('sha256'):
        raise ValueError('Prepared MM-Health must retain the authentic raw metadata/cleaning provenance')
    paths.append(raw)
    from .resolution import input_paths
    paths.extend(input_paths(base))
    folder = root_of(cfg)/'membership'
    identity = [{k: v for k, v in r.items() if k not in ('normalized_text', 'phash')} for r in records]
    write_json(folder/'inputs.json', sealed({'records': identity, 'roles_sha256': roles['sha256']}))
    result = sealed({'kind': 'mm_health_external_membership_audit',
        **{k: v for k, v in checked.items() if k != 'findings'}, 'roles_sha256': roles['sha256'],
        'config_sha256': config_identity(cfg, base), 'input_files': {str(p): file_hash(p) for p in paths},
        'split_counts': dict(Counter(r['split'] for r in records)),
        'test_labels_used_for_fitting_or_selection': False, 'test_inference_executed': False,
        'input_records_file_sha256': file_hash(folder/'inputs.json'),
        'schema_and_cleaning_checks_can_read_labels': True, 'cleaning_protocol_unchanged': True,
        'no_automatic_removal_or_protocol_change': True})
    write_csv(folder/'overlap.csv', checked['findings'] or [{'status': 'no_overlap_in_declared_checks'}])
    write_json(folder/'audit.json', result)
    if result['status'] != 'passed_with_coverage_limitations':
        raise ValueError('MM-Health source/content overlap or missing source IDs require reviewed resolution; see membership/overlap.csv')
    return result


def validate_audit(cfg, base, reg, *, images=False):
    audit = read_sealed(root_of(cfg)/'membership/audit.json')
    roles = read_sealed(root_of(cfg)/'data_roles.json')
    if (audit['sha256'] != reg['data_audit_sha256'] or audit['roles_sha256'] != roles['sha256']
            or roles['sha256'] != reg['roles_sha256'] or audit['status'] != 'passed_with_coverage_limitations'
            or audit['input_files'] != reg['data_inputs'] or audit['material_overlap_count'] or audit['cross_role_group_count']):
        raise ValueError('Frozen MM-Health membership/role qualification differs')
    if file_hash(root_of(cfg)/'membership/inputs.json') != audit['input_records_file_sha256']:
        raise ValueError('Frozen image/text/source audit inventory changed')
    for name, expected in audit['input_files'].items():
        if file_hash(project_path(name)) != expected: raise ValueError('MM-Health prepared/raw metadata changed: '+name)
    if images:
        current = input_records({s: official_dataset(base, s, None, None) for s in ('train', 'validation', 'test')}, cfg, base)
        old = read_sealed(root_of(cfg)/'membership/inputs.json')['records']
        if old != [{k: v for k, v in r.items() if k not in ('normalized_text', 'phash')} for r in current]:
            raise ValueError('Frozen MM-Health image/text/source membership changed')
    return audit
