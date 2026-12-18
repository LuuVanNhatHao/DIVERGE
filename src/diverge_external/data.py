"""Frozen MM-Health train roles and label-blind input/source membership audit."""
import copy
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json

from tools.diverge_core.common import project_path, read_sealed, sealed, write_immutable, write_json, file_hash
from diverge_v2.provenance import root_of, write_csv, config_identity
from diverge_v2.data import official_dataset, build_roles, _image_signature
from diverge_pts1.data import split_development


def prepare_roles(cfg, base, spec, *, processors=False):
    tokenizer = processor = None
    if processors:
        from bmrga.models.encoders import load_processors
        local = copy.deepcopy(base); local['model']['local_files_only'] = True
        tokenizer, processor = load_processors(local)
    dataset = official_dataset(base, 'train', tokenizer, processor)
    roles, allocation = build_roles(dataset, cfg, base, root_of(cfg)/'role_allocation.json')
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


def inspect(records, roles, settings):
    from diverge_v2.phase_b_membership import inspect_membership
    original = inspect_membership(records, roles, settings)
    # Also check validation/test overlap; the original routine checks train vs
    # other roles. Nothing is removed or relabeled when a new audit fails.
    seen = defaultdict(list); buckets = defaultdict(list); previous = []; extra = []; truncated = 0
    fields = ['text_sha256', 'image_sha256', *['source:'+k for k in settings['source_id_fields']]]
    for row in records:
        for key in fields:
            value = row.get(key)
            if not value: continue
            for other in seen[key, value]:
                if {row['split'], other['split']} == {'validation', 'test'}:
                    extra.append({'kind': key, 'left_split': other['split'], 'left_id': other['id'],
                        'right_split': row['split'], 'right_id': row['id'], 'labels_used': False})
            seen[key, value].append(row)
        if row['split'] == 'train': continue
        candidates = set(); phash = row['phash']
        for band in range(4): candidates.update(buckets[band, (phash>>(16*band))&65535])
        if len(candidates) > settings['near_duplicate_bucket_limit']:
            truncated += 1; candidates = set(sorted(candidates)[:settings['near_duplicate_bucket_limit']])
        for index in sorted(candidates):
            other = previous[index]
            if (row['split'] != other['split'] and (phash^other['phash']).bit_count() <= settings['near_duplicate_image_hamming']
                    and SequenceMatcher(None, row['normalized_text'], other['normalized_text'], autojunk=False).ratio() >= settings['near_duplicate_text_similarity']):
                extra.append({'kind': 'bounded_near_duplicate', 'left_split': other['split'], 'left_id': other['id'],
                    'right_split': row['split'], 'right_id': row['id'], 'labels_used': False})
        for band in range(4): buckets[band, (phash>>(16*band))&65535].append(len(previous))
        previous.append(row)
    findings = original.pop('findings')+extra
    missing = sum(not r.get('source:source_id') for r in records)
    return {**original, 'findings': findings, 'material_overlap_count': len(findings),
        'source_ids_missing': missing, 'validation_test_additional_near_candidate_rows_truncated': truncated,
        'status': 'failed_material_overlap' if findings or original['cross_role_group_count'] or missing else 'passed_with_coverage_limitations'}


def audit_membership(cfg, base, roles):
    from bmrga.data.cleaning import validate_clean_preparation
    from bmrga.utils.config import dataset_path
    from .protocol import remote_only
    remote_only()
    clean = validate_clean_preparation(base)
    datasets = {s: official_dataset(base, s, None, None) for s in ('train', 'validation', 'test')}
    records = input_records(datasets, cfg, base); checked = inspect(records, roles, cfg['roles'])
    prepared = project_path(base['data']['prepared_dir'])
    paths = [prepared/(s+'.jsonl') for s in datasets]+[prepared/'preparation_config.yaml', prepared/'cleaning_report.yaml']
    raw = project_path(base['data']['raw_json'])
    if not raw.is_file() or file_hash(raw) != clean.get('source_metadata', {}).get('sha256'):
        raise ValueError('Prepared MM-Health must retain the authentic raw metadata/cleaning provenance')
    paths.append(raw)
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
