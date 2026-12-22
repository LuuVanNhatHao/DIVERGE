"""Evaluate frozen MiRAGeNews decisions on the registered DGM4 test."""
from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

from diverge import data, metrics, protocol, validation_protocol as p
from diverge.artifacts import receipt, save_receipt
from diverge.datasets.releases import DGM4_REVISION, dgm4_annotations, dgm4_root, dgm4_rows
from diverge.final_validation import compact, model_lock, numerical_lock, panel_identity, require_space, runtime, source_roles
from diverge.records import file_hash, read_sealed, sealed, write_immutable
from diverge.runtime import import_deberta


def target_inputs(spec, reg, base, *, labelled=False):
    root = protocol.root(spec)
    membership = read_sealed(root/'dgm4_membership.json')
    release = read_sealed(dgm4_root(base)/'dgm4_release.json')
    if (membership['registration_sha256'] != reg['sha256'] or membership['release_sha256'] != release['sha256']
            or membership['material_overlap_count'] or release['revision'] != DGM4_REVISION
            or file_hash(dgm4_annotations(base)) != release['annotations_sha256']):
        raise ValueError('DGM4 release or independent membership differs from its reviewed record')
    rows = dgm4_rows(base, labelled=labelled)
    if [row['id'] for row in rows] != [row['id'] for row in membership['records']]:
        raise ValueError('DGM4 official test membership or order changed')
    return rows, membership


def cross_findings(findings):
    by_pair = defaultdict(set)
    for item in findings:
        pair = (item['left_split'], item['left_id'], item['right_split'], item['right_id'])
        by_pair[pair].add(item['kind'])
    exact = sum({'image_sha256', 'text_sha256'} <= kinds for kinds in by_pair.values())
    near = sum('bounded_near_duplicate' in kinds and not {'image_sha256', 'text_sha256'} <= kinds
               for kinds in by_pair.values())
    return {'exact_pair_overlaps': exact, 'bounded_near_pair_overlaps': near,
            'component_only_pairs': len(by_pair)-exact-near, 'material_overlap_count': exact+near}


def audit_target(path):
    from diverge.config import read_config
    from diverge.core.provenance import write_csv
    from diverge.datasets.membership import input_records

    spec, reg = p.registered(path)
    root = protocol.root(spec)
    cfg, source = protocol.model_context(spec, p.SOURCE)
    base = read_config(spec['independent_benchmark'])
    if (root/'dgm4_membership.json').exists():
        _, membership = target_inputs(spec, reg, base)
        return {key: value for key, value in membership.items() if key != 'records'}
    release = read_sealed(dgm4_root(base)/'dgm4_release.json')
    if release['revision'] != DGM4_REVISION or file_hash(dgm4_annotations(base)) != release['annotations_sha256']:
        raise ValueError('Acquire the pinned official DGM4 test before running its audit')
    target = input_records({'test': SimpleNamespace(rows=dgm4_rows(base))}, cfg, source)
    original = {split: data.view_dataset(spec, p.SOURCE, source, split) for split in source['data']['required_splits']}
    source_records = input_records(original, cfg, source)
    # The source and target origin remain distinct. Earlier source test cases also enter the overlap audit.
    source_records = [{**row, 'split': 'train', 'id': row['split']+'/'+row['id']}
                      for row in source_records]
    overlapping = data._audit([*source_records, *target], cfg, source, root/'dgm4_audit')
    findings = overlapping['findings']
    counts = cross_findings(findings)
    write_csv(root/'dgm4_audit'/'overlap.csv', findings or [{'status': 'no_observed_cross_dataset_overlap'}])
    records = [{key: value for key, value in row.items() if key not in ('phash', 'normalized_text')} for row in target]
    value = sealed({'registration_sha256': reg['sha256'], 'release_sha256': release['sha256'],
        'dataset': p.TARGET, 'samples': len(records), 'records': records, 'labels_used': False,
        'source_samples_audited': len(source_records), 'near_duplicate_coverage': 'bounded_candidates',
        'audit': {key: value for key, value in overlapping.items() if key not in ('findings', 'status')}, **counts})
    if counts['material_overlap_count']:
        write_immutable(root/'dgm4_audit'/'blocked_membership.json', value)
        raise ValueError('Observed exact or near-duplicate multimodal pairs cross MiRAGeNews and DGM4. See dgm4_audit/overlap.csv.')
    write_immutable(root/'dgm4_membership.json', value)
    return {key: value for key, value in value.items() if key != 'records'}


def prepare_e2(path):
    from diverge.final_reports import verify

    spec, reg = p.registered(path, training=True)
    root = protocol.root(spec)
    verified = verify(path, 'e1')
    target = audit_target(path)
    request = sealed({'experiment': 'e2', 'registration_sha256': reg['sha256'], 'seeds': spec['seeds'],
        'e1_report_sha256': verified['report_sha256'], 'target_membership_sha256': target['sha256'],
        'target_samples': target['samples'], 'requires_unseen_target_attestation': True,
        'arms': p.ARMS, 'fit_benchmark': p.SOURCE, 'test_benchmark': p.TARGET,
        'target_fit_or_calibration': False, 'test_fitting': False})
    write_immutable(root/'e2_request.json', request)
    return {'request_sha256': request['sha256'], 'test_samples': target['samples'],
            'approval_yaml': p.approval_template(path, root, 'e2', request), 'official_test_opened': False}


def evaluate_seed(spec, reg, cfg, base, seed, test_role, pre, roles, request, access):
    from diverge import numerics, panels, training
    from diverge.evaluation import export_seed

    seed_root = p.seed_root(spec, seed)
    folder = seed_root/'e2'
    if (seed_root/'receipt.json').exists():
        return receipt(seed_root, reg)
    require_space(spec, pre)
    for arm in ('AFFINE', 'EVIDENCE_ONLY'):
        training.train_branch(spec, reg, p.SOURCE, cfg, base, roles, seed, arm)
    policies = {'AFFINE': {'native': {'readout': 'native'}}}
    numerics.check_seed(spec, reg, p.SOURCE, cfg, base, roles, seed, folder/'numerics', policies=policies)
    numerical = numerical_lock(spec, reg, folder/'numerics', policies)
    locks = {arm: model_lock(spec, reg, cfg, base, seed, arm) for arm in p.ARMS}
    original = p.access_request(spec, reg, 'e1')['seed_locks'][str(seed)]
    if original['model'] != locks['PR']:
        raise ValueError('E2 PR must reuse the exact checkpoint tested in E1')
    e1_numerical = receipt(seed_root/'e1'/'numerics', reg)
    if e1_numerical['sha256'] != original['numerical_sha256']:
        raise ValueError('The E1 PR numerical certificate changed before E2')
    identity = {'registration_sha256': reg['sha256'], 'approval_sha256': access['sha256'], 'seed': seed,
                'target_membership_sha256': request['target_membership_sha256'], 'models': locks,
                'numerical_sha256': numerical['sha256'], 'e1_numerical_sha256': e1_numerical['sha256'],
                'target_fit': False, 'test_fitting': False}
    write_immutable(folder/'test_access.json', sealed(identity))
    role = test_role()
    scores = {}
    coverage = set()
    for arm in p.ARMS:
        with training.loaded(spec, reg, p.SOURCE, cfg, base, seed, arm, folder, native_only=True) as (model, rt, device, meta):
            panel = panels.encode(model, data.shift_loader(role, spec, rt), rt, device, role='test:dgm4')
            values, _ = panels.predict(panel, model, rt, device, {'readout': 'native'})
            readouts = {arm: compact(values)}
            if arm == 'PR':
                readouts['PR_base'] = [{**row, 'prob_0': row['base_prob_0'], 'prob_1': row['base_prob_1'],
                    'logit_0': full['base_logit_0'], 'logit_1': full['base_logit_1'], 'centered_logit_delta_l2': 0.}
                    for row, full in zip(readouts[arm], values, strict=True)]
            for name, rows in readouts.items():
                coverage.add(panel_identity(rows))
                scores[name] = metrics.summarize(rows, base['data']['labels'], meta['threshold'], spec['dose']['quantiles'])
                panels.write_predictions(folder/(name+'.parquet'), rows, identity={**identity, 'readout': name})
    if len(coverage) != 1 or any(row['samples'] != request['target_samples'] for row in scores.values()):
        raise ValueError('E2 arms must score the same complete official DGM4 test')
    archive = export_seed(folder, reg)
    return save_receipt(seed_root, reg, experiment='e2', seed=seed, approval_sha256=access['sha256'],
        target_membership_sha256=request['target_membership_sha256'], scores=scores, test_fitting=False,
        unqualified_references_preserved=numerical['unqualified_references_preserved']+e1_numerical['unqualified_references_preserved'],
        results_archive=archive, all_seed_jobs_complete=True, results_only_export_verified=True)


def evaluate_e2(path):
    from functools import cache

    from diverge import training
    from diverge.config import read_config
    from diverge.datasets.loader import ImageTextDataset
    from diverge.encoders import load_processors
    from diverge.execution import progress
    from diverge.final_reports import report, verify

    spec, reg, pre, cfg, base = runtime(path)
    access = p.approval(spec, reg, 'e2')
    request = p.access_request(spec, reg, 'e2')
    if verify(path, 'e1')['report_sha256'] != request['e1_report_sha256']:
        raise ValueError('E1 final report changed after the independent test request')
    target = read_config(spec['independent_benchmark'])
    _, membership = target_inputs(spec, reg, target)
    if membership['sha256'] != request['target_membership_sha256']:
        raise ValueError('Independent DGM4 membership changed after test approval')
    import_deberta()
    @cache
    def test_role():
        rows, checked = target_inputs(spec, reg, target, labelled=True)
        if checked['sha256'] != membership['sha256']:
            raise ValueError('Independent DGM4 membership changed before label access')
        tokenizer, processor = load_processors(base)
        role = ImageTextDataset.from_reviewed_rows(target, 'test', rows, tokenizer, processor)
        role.group_by_id = data.exact_groups(checked['records'])
        role.registered_image_hashes = {row['id']: row['image_sha256'] for row in checked['records']}
        return role

    roles = source_roles(spec, reg, cfg, base)
    for seed in progress(spec['seeds'], base, desc='E2 frozen DGM4 transfer', unit='seed'):
        done = evaluate_seed(spec, reg, cfg, base, seed, test_role, pre, roles, request, access)
        training.retire_seed(spec, reg, p.SOURCE, cfg, base, seed, done)
    return report(path, 'e2')
