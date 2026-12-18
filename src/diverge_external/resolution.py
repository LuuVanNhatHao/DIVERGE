"""Reviewed, label-blind membership exclusions; original data and test stay intact."""
from collections import Counter, defaultdict
import copy
from pathlib import Path
import yaml

from tools.diverge_core.common import (ROOT, digest, file_hash, project_path,
    read_sealed, read_yaml, regular_path, sealed, write_immutable)

POLICY = {'priority': ['test', 'validation', 'train'],
    'rule': 'exclude_lower_priority_endpoint_of_every_original_reported_cross_split_pair',
    'uses_labels_or_predictions': False, 'preserve_every_test_id_and_order': True,
    'rebuild_train_roles': True, 'require_fresh_membership_audit': True,
    'automatically_extend_exclusions_after_approval': False}
VIEW_KEY = 'mm_health_membership_view'


def specification(path):
    value = read_yaml(project_path(path))
    if (set(value) != {'schema_version', 'source_specification', 'target_specification', 'source_audit_sha256', 'policy'}
            or type(value['schema_version']) is not int or value['schema_version'] != 1 or value['policy'] != POLICY):
        raise ValueError('Use the exact prospective, label-blind membership resolution policy')
    source, target = (read_yaml(project_path(value[k])) for k in ('source_specification', 'target_specification'))
    if 'membership_resolution' in source or target.get('membership_resolution') != str(path):
        raise ValueError('Resolution requires an original source and explicit separate target specification')
    expected = {**source, 'protocol_id': target['protocol_id'], 'membership_resolution': str(path)}
    if (source == target or target != expected or target['protocol_id'] == source['protocol_id']
            or target['output_root'] != source['output_root']):
        raise ValueError('Only a new namespace and reviewed membership view may differ; preserve the 50-model recipe')
    return value, source, target


def validate_spec(spec):
    path = spec['membership_resolution']; _, _, target = specification(path)
    if spec != target: raise ValueError('External specification differs from its exact resolution target')


def folder(spec):
    from .protocol import output
    return output(spec)/'data_resolution'


def exclusions(records, pairs):
    """All original findings participate, even if a higher-priority endpoint is excluded elsewhere."""
    rank = {name: i for i, name in enumerate(POLICY['priority'])}
    by_id = {(r['split'], r['id']): r for r in records}; dropped = defaultdict(list)
    if len(by_id) != len(records): raise ValueError('Resolution inventory IDs must be unique within split')
    for pair in pairs:
        left = pair['left_split'], pair['left_id']; right = pair['right_split'], pair['right_id']
        if left not in by_id or right not in by_id or left[0] == right[0]: raise ValueError('Invalid cross-split witness')
        keep, remove = sorted((left, right), key=lambda key: rank[key[0]])
        if remove[0] == 'test': raise ValueError('Never exclude a test observation')
        dropped[remove].append({'higher_priority_split': keep[0], 'higher_priority_id': keep[1],
            'finding_kinds': pair['finding_kinds']})
    retained = {s: [] for s in ('train', 'validation', 'test')}; removed = []
    for row in records:
        key = row['split'], row['id']
        if key in dropped:
            removed.append({'split': key[0], 'id': key[1], 'witnesses': dropped[key]})
        else: retained[key[0]].append(key[1])
    if any(not ids for ids in retained.values()): raise ValueError('Resolution would leave an empty split; review a different design')
    return retained, removed


def proposal(path):
    from . import protocol as p
    from tools.diverge_external_overlap import analyze
    policy, original, target = specification(path)
    p.load(policy['source_specification']); p.load(policy['target_specification'])
    _, cfg, base, doc = p.context(policy['source_specification'])
    root = p.output(original); report, pairs = analyze(root, 1)
    audit = read_sealed(root/'membership/audit.json'); inventory = read_sealed(root/'membership/inputs.json')
    if (audit['sha256'] != policy['source_audit_sha256'] or audit['status'] != 'failed_material_overlap'
            or audit['cross_role_group_count'] or audit['source_ids_missing']):
        raise ValueError('Resolution is restricted to this reviewed content-overlap failure, with intact roles/source IDs')
    from bmrga.data.cleaning import validate_clean_preparation
    validate_clean_preparation(base)
    if base['data']['clean_split_priority'] != POLICY['priority']: raise ValueError('Preserve the inherited split priority')
    for name, expected in audit['input_files'].items():
        if file_hash(project_path(name)) != expected: raise ValueError('Original audited prepared/raw input changed: '+name)
    retained, removed = exclusions(inventory['records'], pairs)
    counts = Counter(r['split'] for r in removed)
    paths = {str(root/'membership'/name): file_hash(root/'membership'/name) for name in ('audit.json', 'inputs.json', 'overlap.csv')}
    return sealed({'kind': 'mm_health_membership_resolution_request', 'specification': policy,
        'source_protocol_id': original['protocol_id'], 'target_protocol_id': target['protocol_id'],
        'recipe_lock_sha256': doc['parent_recipe_lock_sha256'], 'parent_protocol_sha256': doc['sha256'],
        'execution_source': p.source(), 'source_audit_sha256': audit['sha256'],
        'original_input_files': audit['input_files'], 'source_audit_files': paths,
        'original_ids': {s: [r['id'] for r in inventory['records'] if r['split'] == s] for s in retained},
        'retained_ids': retained, 'exclusions': removed,
        'original_counts': audit['split_counts'], 'excluded_counts': {s: counts[s] for s in retained},
        'retained_counts': {s: len(ids) for s, ids in retained.items()},
        'original_overlap_summary': {k: report[k] for k in ('finding_rows', 'unique_sample_pairs', 'findings_by_kind',
            'unique_pairs_by_classification', 'affected_unique_samples_by_split')},
        'policy': POLICY, 'test_labels_used_for_selection': False, 'test_inference_executed': False,
        'fresh_models_after_separate_training_consent': 50, 'original_dataset_files_modified': False,
        'images_copied': False, 'automatic_training_or_test_authorization': False,
        'claim_scope': 'fixed-recipe external training on an explicitly qualified subset; original test unchanged',
        'fresh_audit_may_find_additional_bounded_near_candidates': True})


def plan(path):
    request = proposal(path); policy, _, target = specification(path); root = folder(target)
    write_immutable(root/'request.json', request)
    job = {'action': 'approve_dataset', 'specification': str(path), 'request_sha256': request['sha256'],
        'accept': False, 'researcher': 'luuvannhathao',
        'rationale': 'Review these exact label-blind train/validation exclusions, preserve every original test ID; authorize this membership amendment only, no training or test inference.'}
    approval = root/'approve_dataset.yaml'
    if not approval.exists(): approval.write_bytes(yaml.safe_dump(job, sort_keys=False).encode('utf-8'))
    return {'request_sha256': request['sha256'], 'original_counts': request['original_counts'],
        'excluded_counts': request['excluded_counts'], 'retained_counts': request['retained_counts'],
        'request_file': str(root/'request.json'), 'approval_yaml': str(approval),
        'dataset_modified': False, 'training_dispatched': False, 'test_inference_executed': False}


def consent(path):
    policy, _, target = specification(path); root = folder(target)
    request = read_sealed(root/'request.json'); approval = read_sealed(root/'approval.json')
    if (request['specification'] != policy or approval['request_sha256'] != request['sha256']
            or approval['kind'] != 'mm_health_membership_resolution_consent' or approval['approved'] is not True
            or approval['official_test_authorized'] is not False):
        raise ValueError('Explicit acceptance of this exact membership amendment is required')
    return request, approval


def approve(path, job):
    from . import protocol as p
    policy, _, target = specification(path); root = folder(target)
    current = proposal(path)
    if read_sealed(root/'request.json') != current: raise ValueError('Membership request changed before acceptance')
    approval = p._consent(job, current['sha256'], 'mm_health_membership_resolution_consent')
    write_immutable(root/'approval.json', approval)
    return {'approval_sha256': approval['sha256'], 'training_authorized': False, 'official_test_authorized': False}


def apply(path):
    _, _, target = specification(path); root = folder(target)
    request, approval = consent(path)
    if proposal(path) != request: raise ValueError('Approved membership proposal no longer matches the authentic inputs/source')
    value = sealed({'kind': 'mm_health_approved_membership_view', 'request_sha256': request['sha256'],
        'approval_sha256': approval['sha256'], 'target_protocol_id': target['protocol_id'],
        'original_ids': request['original_ids'], 'retained_ids': request['retained_ids'],
        'excluded_counts': request['excluded_counts'], 'retained_counts': request['retained_counts'],
        'policy': POLICY, 'test_membership_and_order_unchanged': True,
        'original_files_modified': False, 'new_near_candidates_must_pass_fresh_audit': True})
    write_immutable(root/'view.json', value)
    return {'view_sha256': value['sha256'], 'retained_counts': value['retained_counts'],
        'original_files_modified': False, 'fresh_membership_audit_required': True}


def bind(spec, cfg, base, doc):
    """Bind a reviewed subset view after validating the unmodified parent recipe/data contract."""
    from . import protocol as p
    path = spec['membership_resolution']; request, approval = consent(path); root = folder(spec)
    view = read_sealed(root/'view.json')
    if request['execution_source'] != p.source():
        from .matching_runtime import require
        require(root.parent, request['execution_source'], p.source())
    if (request['policy'] != POLICY or view['policy'] != POLICY
            or view['request_sha256'] != request['sha256'] or view['approval_sha256'] != approval['sha256']
            or request['recipe_lock_sha256'] != spec['recipe_lock_sha256']
            or request['parent_protocol_sha256'] != spec['protocol_sha256']
            or view['target_protocol_id'] != spec['protocol_id']
            or view['original_ids'] != request['original_ids'] or view['retained_ids'] != request['retained_ids']
            or view['excluded_counts'] != request['excluded_counts'] or view['retained_counts'] != request['retained_counts']
            or view['retained_ids']['test'] != view['original_ids']['test'] or view['excluded_counts']['test'] != 0):
        raise ValueError('Membership view differs from its approved request, source, recipe or unchanged test')
    for name, expected in {**request['original_input_files'], **request['source_audit_files']}.items():
        if file_hash(project_path(name)) != expected: raise ValueError('Frozen parent membership input changed: '+name)
    base['project'][VIEW_KEY] = str(root/'view.json')
    doc = copy.deepcopy(doc)
    doc['membership_resolution'] = {'request_sha256': request['sha256'], 'approval_sha256': approval['sha256'],
        'view_sha256': view['sha256'], 'original_counts': request['original_counts'],
        'excluded_counts': request['excluded_counts'], 'retained_counts': view['retained_counts'],
        'source_audit_sha256': request['source_audit_sha256'], 'policy': POLICY,
        'claim_scope': request['claim_scope'], 'test_input_membership_used_for_disjointness_only': True}
    return doc


def filter_dataset(dataset, base):
    path = base['project'].get(VIEW_KEY)
    if path is None: return dataset
    expected = project_path(base['project']['output_dir'])/'data_resolution/view.json'
    if project_path(path).resolve() != expected.resolve(): raise ValueError('Membership view must belong to this cohort')
    view = read_sealed(expected); split = dataset.split
    if view['policy'] != POLICY or [r['id'] for r in dataset.rows] != view['original_ids'][split]:
        raise ValueError('Official parent membership/order differs from the approved subset view')
    original, selected = view['original_ids'][split], view['retained_ids'][split]
    if len(set(selected)) != len(selected) or not selected or not set(selected) <= set(original):
        raise ValueError('Subset view must contain authentic unique nonempty membership')
    if split == 'test' and selected != original: raise ValueError('Every original test ID and its order must remain intact')
    allowed = set(selected); retained = [r for r in dataset.rows if r['id'] in allowed]
    if [r['id'] for r in retained] != selected: raise ValueError('Subset view must preserve original order')
    dataset.rows = retained
    from bmrga.data.schema import validate_records
    validate_records(dataset.rows, base, split)
    return dataset


def input_paths(base):
    path = base['project'].get(VIEW_KEY)
    if path is None: return []
    root = project_path(path).parent
    request = read_sealed(root/'request.json')
    return [root/name for name in ('request.json', 'approval.json', 'view.json')] + [project_path(p) for p in request['source_audit_files']]


def continue_source(root, reg, current, *, create=False):
    descriptor = read_sealed(ROOT/'docs/verification/diverge_external_membership_extension.json')
    origin = descriptor['origins'].get(digest(reg['source']))
    if (origin != reg['source'] or descriptor['execution_source'] != current
            or reg['specification'].get('membership_resolution') is not None):
        raise ValueError('Source change is outside the exact published old-cohort compatibility extension')
    value = sealed({'kind': 'mm_health_membership_extension_legacy_continuation',
        'registration_sha256': reg['sha256'], 'extension_sha256': descriptor['sha256'],
        'original_source_sha256': digest(reg['source']), 'execution_source_sha256': digest(current),
        'roles_sha256': reg['roles_sha256'], 'config_sha256': reg['config_sha256'],
        'data_audit_sha256': reg['data_audit_sha256'], 'old_membership_and_recipe_unchanged': True,
        'no_training_or_test_authorization': True})
    path = Path(root)/'source_continuations'/('membership_extension_'+descriptor['sha256']+'.json')
    if create: write_immutable(path, value)
    if read_sealed(path) != value: raise ValueError('Explicit old-cohort source continuation receipt differs')
    return value
