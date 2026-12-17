"""Group-disjoint selection/audit roles; no official test loader exists here."""
import copy
from collections import Counter, defaultdict
import numpy as np
from bmrga.data.partition import TrainingRole
from diverge_v2.data import build_roles, official_dataset
from diverge_v2.provenance import sealed, write_immutable, root_of, digest


def split_development(dataset, roles, record, settings):
    groups = defaultdict(list)
    by_id = {row['id']: row for row in record['samples']}
    for index in roles['development'].indices:
        groups[by_id[dataset.rows[index]['id']]['group_id']].append(index)
    strata = defaultdict(list)
    for group, indices in sorted(groups.items()):
        counts = Counter(dataset.rows[i]['label'] for i in indices)
        strata[min(counts, key=lambda c: (-counts[c], c))].append(group)
    selection, audit = [], []
    rng = np.random.default_rng(settings['audit_split_seed'])
    for label, values in sorted(strata.items()):
        if len(values) < 2:
            raise ValueError(f'Class {label} needs separate selection and audit groups')
        ordered = [values[i] for i in rng.permutation(len(values))]
        size = max(1, min(len(values)-1, round(len(values)*settings['audit_fraction_of_development'])))
        audit.extend(i for g in ordered[:size] for i in groups[g])
        selection.extend(i for g in ordered[size:] for i in groups[g])
    output = dict(roles)
    for name, indices in [('development', selection), ('validation_audit', audit)]:
        output[name] = TrainingRole(dataset, sorted(indices), name)
        output[name].group_by_id = {row['id']: by_id[row['id']]['group_id'] for row in output[name].rows}
    expected = set(range(len(dataset)))
    flat = [i for role in output.values() for i in role.indices]
    if len(flat) != len(set(flat)) or set(flat) != expected:
        raise ValueError('PTS roles must partition official train exactly once')
    claimed = set()
    counts = {}
    for name, role in output.items():
        current = {by_id[r['id']]['group_id'] for r in role.rows}
        if claimed & current:
            raise ValueError('A source/duplicate group crosses PTS roles')
        claimed.update(current)
        labels = Counter(r['label'] for r in role.rows)
        if set(labels) != {0, 1}:
            raise ValueError(name+' lacks a class')
        counts[name] = {'samples': len(role), 'groups': len(current),
                        'labels': {str(label): value for label, value in labels.items()}}
    value = sealed({**{k: v for k, v in record.items() if k != 'sha256'},
        'kind': 'pts1_official_train_roles', 'parent_allocation_sha256': record['sha256'],
        'roles': {k: [r['id'] for r in v.rows] for k, v in output.items()}, 'counts': counts,
        'audit_split': settings, 'audit_used_for_fit_calibration_threshold_or_selection': False,
        'domain_holdout_claimed': False, 'independent_confirmatory_test': False})
    return output, value


def prepare(cfg, base, spec, *, with_processors=False):
    root = root_of(cfg)
    tokenizer = processor = None
    if with_processors:
        from bmrga.models.encoders import load_processors
        local = copy.deepcopy(base); local['model']['local_files_only'] = True
        tokenizer, processor = load_processors(local)
    dataset = official_dataset(base, 'train', tokenizer, processor)
    roles, allocation = build_roles(dataset, cfg, base, root/'role_allocation.json')
    roles, record = split_development(dataset, roles, allocation, spec['validation'])
    write_immutable(root/'data_roles.json', record)
    return roles, record


def input_panel(rows):
    values = sorted((r['id'], r['view'], r['role'], r['input_sha256']) for r in rows)
    if not values or len(values) != len(set((a, b, c) for a, b, c, d in values)):
        raise ValueError('Panel must contain unique, nonempty ID/view/role keys')
    return digest(values)
