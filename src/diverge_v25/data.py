"""Fresh train-only roles, reviewed membership view, and deterministic paired panels."""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import re

import numpy as np
from PIL import ImageFilter
import torch
from torch.utils.data import Dataset

from bmrga.data.loader import loader_from_dataset
from bmrga.data.partition import TrainingRole
from diverge_v2.data import build_roles, official_dataset, sample_seed
from diverge_v2.provenance import write_csv
from tools.diverge_core.common import (
    ROOT, digest, file_hash, project_path, read_sealed, sealed, write_immutable,
)
from . import protocol as p


def _audit(records, cfg, base, folder, allocation=None):
    from diverge_external.audit_runtime import inspect, workers_for
    if allocation is None:
        train = [r for r in records if r['split'] == 'train']
        allocation = {'samples': [{**{k: r[k] for k in ('id', 'image_sha256', 'text_sha256')},
            'group_id': digest(['preliminary', r['id']])} for r in train],
            'roles': {'preliminary_train': [r['id'] for r in train]},
            'source_grouping_status': 'authoritative' if cfg['roles']['source_ids_authoritative'] else 'incomplete_source_ids'}
    result = inspect(records, allocation, cfg['roles'], workers=workers_for(base), base=base,
                     cache_dir=folder/'runtime_cache')
    # Mirage's original contract explicitly permits incomplete source coverage;
    # Health's authoritative source-ID requirement remains mandatory.
    failed = bool(result['findings'] or result['cross_role_group_count']
        or cfg['roles']['source_ids_authoritative'] and result['source_ids_missing'])
    return {**result, 'status': 'failed_material_overlap' if failed else 'passed_with_coverage_limitations',
        'source_ids_required': cfg['roles']['source_ids_authoritative'],
        'source_id_coverage_is_not_zero_leakage_proof': True}


def resolve_membership(records, findings, dataset):
    original = {s: [r['id'] for r in records if r['split'] == s] for s in dict.fromkeys(r['split'] for r in records)}
    removed = defaultdict(list)
    if findings and dataset != 'mm_health':
        raise ValueError('Mirage material overlap needs a separately reviewed resolution; no automatic removal')
    rank = {'test': 0, 'validation': 1, 'train': 2}
    for witness in findings:
        a = witness['left_split'], witness['left_id']
        b = witness['right_split'], witness['right_id']
        if a[0] == b[0] or a[0] not in rank or b[0] not in rank:
            raise ValueError('Invalid membership-resolution witness')
        keep, drop = sorted((a, b), key=lambda k: rank[k[0]])
        if drop[0] == 'test':
            raise ValueError('Never remove a test observation')
        removed[drop].append({'higher_priority_split': keep[0], 'higher_priority_id': keep[1], 'kind': witness['kind']})
    retained = {s: [i for i in ids if (s, i) not in removed] for s, ids in original.items()}
    if any(not ids for ids in retained.values()):
        raise ValueError('Membership resolution leaves an empty split')
    return original, retained, [{'split': s, 'id': i, 'witnesses': w} for (s, i), w in sorted(removed.items())]


def prepare_raw(path):
    """Remote CPU work only; never load an encoder or dispatch training."""
    p.remote_only()
    spec = p.load(path)
    from runpy import run_path
    from diverge_external.data import input_records
    results = {}
    for dataset, settings in spec['datasets'].items():
        cfg, base = p.model_context(spec, dataset)
        # The canonical preparer is resumable and validates existing preparation.
        run_path(str(ROOT/'scripts/prepare_data.py'))['main'](settings['reference_config'])
        datasets = {s: official_dataset(base, s, None, None) for s in base['data']['required_splits']}
        records = input_records(datasets, cfg, base)
        folder = p.root(spec)/dataset/'membership'
        audit = _audit(records, cfg, base, folder)
        write_csv(folder/'original_overlap.csv', audit['findings'] or [{'status': 'no_material_overlap'}])
        if audit['cross_role_group_count'] or cfg['roles']['source_ids_authoritative'] and audit['source_ids_missing']:
            raise ValueError('Source-ID/role failure cannot be resolved by content exclusions')
        original, retained, removed = resolve_membership(records, audit['findings'], dataset)
        prepared = project_path(base['data']['prepared_dir'])
        paths = [prepared/(s+'.jsonl') for s in datasets]
        paths += [f for f in prepared.glob('*.yaml') if f.name in ('preparation_config.yaml', 'cleaning_report.yaml')]
        if base['data'].get('raw_json'):
            paths.append(project_path(base['data']['raw_json']))
        identity = [{k: v for k, v in r.items() if k not in ('normalized_text', 'phash')} for r in records]
        value = sealed({'kind': 'v25_label_blind_membership_proposal', 'dataset': dataset,
            'source_sha256': p.source_identity()['sha256'], 'original_ids': original, 'retained_ids': retained,
            'exclusions': removed, 'original_counts': {s: len(v) for s, v in original.items()},
            'retained_counts': {s: len(v) for s, v in retained.items()},
            'input_files': {str(f.relative_to(ROOT)): file_hash(f) for f in paths},
            'input_records': identity, 'original_audit': {k: v for k, v in audit.items() if k != 'findings'},
            'policy': settings['membership_resolution'], 'test_order_and_membership_preserved': True,
            'labels_used_for_exclusions': False, 'original_files_modified': False,
            'fresh_post_exclusion_audit_required': True, 'automatic_extension_after_approval': False})
        write_immutable(folder/'proposal.json', value)
        results[dataset] = {'proposal_sha256': value['sha256'], 'original_counts': value['original_counts'],
            'retained_counts': value['retained_counts'], 'excluded': len(removed)}
    request = sealed({'kind': 'v25_data_review_request', 'specification': spec,
        'source_sha256': p.source_identity()['sha256'], 'datasets': results, 'training_authorized': False,
        'test_inference_authorized': False})
    write_immutable(p.root(spec)/'data_request.json', request)
    job = {'action': 'approve_data', 'specification': str(path), 'accept': False,
        'request_sha256': request['sha256'], 'researcher': 'luuvannhathao',
        'rationale': 'Approve these exact label-blind membership views; preserve original test IDs/order and require a fresh audit. No training or inference authorization.'}
    target = p.root(spec)/'approve_data.yaml'
    if not target.exists():
        import yaml
        target.write_text(yaml.safe_dump(job, sort_keys=False), encoding='utf-8')
    return {'datasets': results, 'approval_yaml': str(target), 'official_test_opened': False}


def approve_data(path, job):
    spec = p.load(path)
    request = read_sealed(p.root(spec)/'data_request.json')
    if (request['specification'] != spec or request['source_sha256'] != p.source_identity()['sha256']
            or job.get('accept') is not True or job.get('request_sha256') != request['sha256']
            or not str(job.get('researcher', '')).strip() or not str(job.get('rationale', '')).strip()):
        raise ValueError('Review and explicitly accept the current label-blind data proposal')
    for dataset in spec['datasets']:
        view = read_sealed(p.root(spec)/dataset/'membership/proposal.json')
        if view['sha256'] != request['datasets'][dataset]['proposal_sha256']:
            raise ValueError('Membership proposal changed before approval')
        for name, expected in view['input_files'].items():
            if file_hash(project_path(name)) != expected:
                raise ValueError('Original membership input changed')
    approval = sealed({'request_sha256': request['sha256'], 'approved': True,
        'researcher': job['researcher'].strip(), 'rationale': job['rationale'].strip(),
        'training_authorized': False, 'official_test_authorized': False})
    write_immutable(p.root(spec)/'data_approval.json', approval)
    return {'data_approval_sha256': approval['sha256'], 'training_dispatched': False}


def view_dataset(spec, dataset, base, split, tokenizer=None, processor=None):
    value = official_dataset(base, split, tokenizer, processor)
    view = read_sealed(p.root(spec)/dataset/'membership/proposal.json')
    if [r['id'] for r in value.rows] != view['original_ids'][split]:
        raise ValueError('Prepared membership/order differs from its reviewed proposal')
    selected = view['retained_ids'][split]
    if split.startswith('test') and selected != view['original_ids'][split]:
        raise ValueError('Never alter original test membership/order')
    allowed = set(selected)
    value.rows = [r for r in value.rows if r['id'] in allowed]
    if [r['id'] for r in value.rows] != selected:
        raise ValueError('Membership view must preserve original order')
    signatures = [r for r in view['input_records'] if r['split'] == split and r['id'] in allowed]
    value.group_by_id = exact_groups(signatures)
    value.v25_image_hashes = {r['id']: r['image_sha256'] for r in signatures}
    return value


def exact_groups(records):
    """Declared observable content/source groups; never fabricate missing source metadata."""
    parent = list(range(len(records))); seen = {}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, row in enumerate(records):
        keys = [('text', row['text_sha256']), ('image', row['image_sha256'])]
        if row.get('source:source_id'):
            keys.append(('source', str(row['source:source_id'])))
        for key in keys:
            if key in seen:
                a, b = find(i), find(seen[key]); parent[max(a, b)] = min(a, b)
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[find(i)].append(row['id'])
    return {row['id']: digest(sorted(groups[find(i)])) for i, row in enumerate(records)}


def split_roles(dataset, cfg, base, allocation, roles, spec):
    by_id = {r['id']: r for r in allocation['samples']}
    groups = defaultdict(list)
    for i in roles['development'].indices:
        groups[by_id[dataset.rows[i]['id']]['group_id']].append(i)
    strata = defaultdict(list)
    for group, indices in sorted(groups.items()):
        counts = Counter(dataset.rows[i]['label'] for i in indices)
        strata[min(counts, key=lambda c: (-counts[c], c))].append(group)
    names = list(spec['development_fractions'])
    selected = {name: [] for name in names}
    rng = np.random.default_rng(spec['role_seed'])
    for label, values in sorted(strata.items()):
        if len(values) < len(names):
            raise ValueError('Insufficient independent class groups for separate selection/policy/audit')
        ordered = [values[i] for i in rng.permutation(len(values))]
        sizes = np.array([spec['development_fractions'][n]*len(ordered) for n in names])
        whole = np.floor(sizes).astype(int)
        for j in np.argsort(-(sizes-whole), kind='stable')[:len(ordered)-whole.sum()]:
            whole[j] += 1
        for j in range(len(names)):
            if whole[j] == 0:
                donor = int(whole.argmax())
                if whole[donor] <= 1:
                    raise ValueError('Infeasible V2.5 development role allocation')
                whole[j] += 1; whole[donor] -= 1
        cursor = 0
        for name, size in zip(names, whole):
            selected[name].extend(i for g in ordered[cursor:cursor+size] for i in groups[g])
            cursor += size
    result = dict(roles)
    for name, indices in selected.items():
        result[name] = TrainingRole(dataset, sorted(indices), name)
    claimed = set(); all_indices = []; counts = {}
    for name, role in result.items():
        role.group_by_id = {r['id']: by_id[r['id']]['group_id'] for r in role.rows}
        current = set(role.group_by_id.values())
        if current & claimed or set(r['label'] for r in role.rows) != {0, 1}:
            raise ValueError('V2.5 roles need disjoint groups and both classes')
        claimed.update(current); all_indices.extend(role.indices)
        counts[name] = {'samples': len(role), 'groups': len(current)}
    if sorted(all_indices) != list(range(len(dataset))):
        raise ValueError('V2.5 roles must partition the reviewed official train exactly once')
    value = sealed({'kind': 'v25_official_train_roles', 'parent_allocation_sha256': allocation['sha256'],
        'roles': {n: [r['id'] for r in role.rows] for n, role in result.items()}, 'counts': counts,
        'samples': allocation['samples'], 'source_grouping_status': allocation['source_grouping_status'],
        'audit_used_for_fit_or_selection': False, 'official_train_only': True})
    return result, value


def roles(spec, dataset, cfg, base, *, processors=False):
    tokenizer = processor = None
    if processors:
        from bmrga.models.encoders import load_processors
        tokenizer, processor = load_processors(base)
    ds = view_dataset(spec, dataset, base, 'train', tokenizer, processor)
    folder = p.root(spec)/dataset
    target = folder/'role_allocation.json'
    if target.exists():
        from diverge_external.audit_runtime import cached_roles
        allocated, allocation = cached_roles(ds, cfg, base, target)
    else:
        allocated, allocation = build_roles(ds, cfg, base, target)
    result, value = split_roles(ds, cfg, base, allocation, allocated, spec)
    write_immutable(folder/'data_roles.json', value)
    return result, value


def audit_reviewed(spec, dataset, cfg, base, allocation):
    from diverge_external.data import input_records
    datasets = {s: view_dataset(spec, dataset, base, s) for s in base['data']['required_splits']}
    records = input_records(datasets, cfg, base)
    folder = p.root(spec)/dataset/'membership'
    audit = _audit(records, cfg, base, folder/'reviewed', allocation)
    write_csv(folder/'reviewed_overlap.csv', audit['findings'] or [{'status': 'no_material_overlap_in_declared_checks'}])
    if audit['status'] != 'passed_with_coverage_limitations':
        raise ValueError('Fresh reviewed-view audit found unresolved overlap; no automatic extension of approved exclusions')
    result = sealed({k: v for k, v in audit.items() if k != 'findings'})
    write_immutable(folder/'audit.json', result)
    return result


def validate_images(spec, dataset, cfg, base):
    """Remote, once per process/dataset; all current pixels bound before training."""
    from diverge_external.data import input_records
    view = read_sealed(p.root(spec)/dataset/'membership/proposal.json')
    datasets = {s: view_dataset(spec, dataset, base, s) for s in base['data']['required_splits']}
    actual = input_records(datasets, cfg, base)
    selected = {(s, i) for s, ids in view['retained_ids'].items() for i in ids}
    expected = [r for r in view['input_records'] if (r['split'], r['id']) in selected]
    measured = [{k: v for k, v in r.items() if k not in ('normalized_text', 'phash')} for r in actual]
    if measured != expected:
        raise ValueError('Frozen image/text/source inventory changed before V2.5 training')
    return {'status': 'passed', 'samples': len(actual), 'input_inventory_sha256': digest(measured)}


def mask_attention(ids, mask, seed, fraction, protected, protected_positions=()):
    """Controlled masking assumption, not a guarantee of semantic label preservation."""
    result = mask.clone()
    valid = torch.where(mask > 0)[0].tolist()
    if not 0 <= fraction <= 1 or not valid:
        raise ValueError('Invalid masking fraction or empty text')
    eligible = [i for i in valid[1:-1] if int(ids[i]) not in protected and i not in protected_positions]
    count = min(len(eligible), round(fraction*len(eligible)))
    if count:
        rng = np.random.default_rng(seed)
        for index in rng.choice(eligible, size=count, replace=False):
            result[int(index)] = 0
    return result


def protected_positions(tokenizer, text, ids, maximum):
    """Protect capitalized/numeric spans in addition to the declared cue lexicon."""
    encoded = tokenizer(text, max_length=maximum, truncation=True, padding='max_length',
        return_offsets_mapping=True, return_tensors='pt')
    if 'offset_mapping' not in encoded or not torch.equal(encoded['input_ids'][0], ids):
        raise ValueError('Fast-tokenizer offsets must reproduce the canonical tokenization for cue protection')
    spans = [(m.start(), m.end()) for m in re.finditer(r'\b\w+\b', text)
        if any(c.isdigit() for c in m.group()) or len(m.group()) > 1 and m.group()[0].isupper()]
    return {i for i, (a, b) in enumerate(encoded['offset_mapping'][0].tolist())
        if a < b and any(a < end and b > start for start, end in spans)}


def tokenizer_of(role):
    node = role
    while not hasattr(node, 'tokenizer'):
        node = node.dataset
    return node.tokenizer


class ShiftViews(Dataset):
    def __init__(self, role, spec, view, *, text_index=None, image_index=None):
        self.dataset, self.rows, self.split, self.role = role, role.rows, role.split, getattr(role, 'role', role.split)
        self.spec, self.view = spec, view
        self.text_index, self.image_index = text_index, image_index
        tokenizer = tokenizer_of(role)
        self.tokenizer = tokenizer
        self.protected = set(getattr(tokenizer, 'all_special_ids', []))
        for word in spec['shift']['protected_words']:
            if not isinstance(word, str):
                raise ValueError('Protected cue words must be YAML strings')
            for text in (word, ' '+word, word.upper(), word.capitalize()):
                self.protected.update(tokenizer.encode(text, add_special_tokens=False))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        radius = None if self.image_index is None else self.spec['shift']['image_blur_radii'][self.image_index]
        node = self.dataset
        while hasattr(node, 'dataset'):
            node = node.dataset
        expected = getattr(node, 'v25_image_hashes', {}).get(self.rows[index]['id'])
        def transform(image):
            if expected is not None:
                import hashlib
                actual = hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
                if actual != expected:
                    raise ValueError('Decoded image differs from the frozen membership audit')
            return image if radius is None else image.filter(ImageFilter.GaussianBlur(radius))
        item = self.dataset.get_item(index, image_transform=transform)
        if self.text_index is not None:
            protected = protected_positions(self.tokenizer, self.rows[index]['text'], item['input_ids'],
                node.cfg['model']['text_max_length'])
            item['attention_mask'] = mask_attention(item['input_ids'], item['attention_mask'],
                sample_seed(self.spec['panel_seed'], 0, self.role, item['id'], self.view),
                self.spec['shift']['text_fractions'][self.text_index], self.protected, protected)
        item['view'] = self.view
        item['group_id'] = getattr(self.dataset, 'group_by_id', {}).get(item['id'], item['id'])
        return item


def shift_loader(role, spec, runtime, view='clean', *, text_index=None, image_index=None):
    return loader_from_dataset(runtime, ShiftViews(role, spec, view, text_index=text_index, image_index=image_index), False)
