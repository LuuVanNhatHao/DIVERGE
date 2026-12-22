"""Prepare -> explicit consent -> per-seed training/verification/test -> final report."""
from __future__ import annotations

import copy
import shutil
import sys

from diverge.records import (
    ROOT,
    file_hash,
    project_path,
    read_sealed,
    read_yaml,
    regular_path,
    sealed,
    write_immutable,
    write_json,
)
from diverge import protocol as p
from diverge.artifacts import receipt, seed_directory
from diverge.runtime import import_deberta, remote_only


def status(path):
    spec = p.load(path); root = p.root(spec)
    result = {'protocol_id': spec['protocol_id'], 'registered_final_models': len(p.roster(spec)),
        'completed_training_metadata': 0, 'completed_seed_units': 0, 'test_access_seed_units': 0,
        'metadata_only_not_full_verification': True, 'datasets': {}}
    for dataset in spec['datasets']:
        counts = {'final_model_completion_files': 0, 'warmup_completion_files': 0, 'completed_seed_units': 0}
        for seed in spec['seeds']:
            for arm in p.ARMS:
                counts['final_model_completion_files'] += int((root/dataset/'runs'/f'{arm}__seed_{seed}'/'completion.json').is_file())
            counts['warmup_completion_files'] += int((root/dataset/'runs'/f'WARMUP__seed_{seed}'/'completion.json').is_file())
            folder = seed_directory(root, dataset, seed)
            counts['completed_seed_units'] += int((folder/'receipt.json').is_file())
            result['test_access_seed_units'] += int((folder/'test_access.json').is_file())
        result['datasets'][dataset] = counts
        result['completed_training_metadata'] += counts['final_model_completion_files']
        result['completed_seed_units'] += counts['completed_seed_units']
    if root.exists():
        result['free_disk_bytes'] = shutil.disk_usage(root).free
    report = root/'report/summary.json'
    if report.exists():
        recorded = read_sealed(report)
        result.update({k: recorded[k] for k in ('REMOTE_EXECUTION_COMPLETE', 'REMOTE_EXPERIMENT_VERIFIED', 'INDEPENDENT_CONFIRMATORY_VERIFIED')})
    else:
        result['REMOTE_EXECUTION_COMPLETE'] = False
    return result


def bootstrap(path):
    remote_only()
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Pinned pretrained downloads are Vast/Linux only')
    from diverge.cache import populate
    spec = p.load(path)
    _, base = p.model_context(spec, 'mirage_news')
    return populate(base)


def prepare(path):
    remote_only()
    from diverge import data
    from diverge.core.provenance import numerical_environment, source_manifest
    from diverge.statistics import power_sensitivity
    spec = p.load(path); root = p.root(spec)
    request, approval, inputs, datasets = registration_inputs(spec)
    for dataset in spec['datasets']:
        cfg, base = p.model_context(spec, dataset)
        roles, _ = data.roles(spec, dataset, cfg, base)
        review_perturbations(spec, dataset, cfg, base, roles)
    reg = sealed({'kind': 'mechanistic_fresh_mechanistic_registry', 'specification': spec,
        'registration_git_revision': source_manifest()['git_revision'],
        'source': p.source_identity(), 'numerical_environment': numerical_environment(),
        'data_request_sha256': request['sha256'], 'data_approval_sha256': approval['sha256'],
        'input_files': inputs, 'datasets': datasets, 'runs': p.roster(spec),
        'fresh_final_models': len(p.roster(spec)), 'shared_warmups': len(spec['datasets'])*len(spec['seeds']),
        'same_snapshot_controls_require_additional_small_head_fits': True,
        'warmup_selection_recipe': 'PR_geometry_readout_as_in_warmup_selection',
        'training_readout_design': 'paired_common_warmup_then_joint_policy_factorial',
        'independently_selected_V2_warmup_claimed': False,
        'power_sensitivity': power_sensitivity(len(spec['seeds']), spec['statistics']),
        'primary_family': p.FAMILY, 'test_fitting': False, 'independent_test_authorized': False,
        'new_hypotheses_on_observed_test_data_are_retrospective': True,
        'automatic_success_or_superiority_claim': False})
    write_immutable(root/'registration.json', reg)
    access = sealed({'kind': 'mechanistic_conditional_retrospective_access_request', 'registration_sha256': reg['sha256'],
        'test_inputs': {d: spec['datasets'][d]['test_splits'] for d in spec['datasets']},
        'streaming_unit': 'dataset/paired-seed',
        'required_before_each_first_test_forward': [
            'all_six_branch_completions_and_native_reload_parity', 'qualified_active_auxiliary_state',
            'valid_trained_E_to_G_plugin_state', 'locked_policy_selection_operating_points',
            'complete_16_case_reference_coverage_per_geometry_policy',
            'zero_derivative_failures', 'zero_negative_reference_objective_gaps', 'unchanged_registered_inputs'],
        'unqualified_references_preserved_and_block_strict_claims': True,
        'no_test_fitting_or_recipe_change': True, 'independent_test_authorized': False,
        'seed_streaming_avoids_retaining_all_120_bundles': True})
    write_immutable(root/'access_request.json', access)
    return {'registration_sha256': reg['sha256'], 'fresh_final_models': reg['fresh_final_models'],
        'shared_base_evidence_warmups': reg['shared_warmups'], 'datasets': datasets,
        'training_approval_yaml': p.approval_template(spec, reg, 'training', path),
        'access_approval_yaml': p.approval_template(spec, access, 'access', path),
        'official_test_opened': False, 'independent_test_authorized': False}


def registration_inputs(spec):
    from diverge import data
    from diverge.core.provenance import config_identity

    root = p.root(spec)
    request = read_sealed(root/'data_request.json'); approval = read_sealed(root/'data_approval.json')
    if (request['specification'] != spec or request['source_sha256'] != p.source_identity()['sha256']
            or approval['request_sha256'] != request['sha256'] or approval['approved'] is not True):
        raise ValueError('Current reviewed data views are required before mechanistic study registration')
    inputs = {}; datasets = {}
    for dataset in spec['datasets']:
        cfg, base = p.model_context(spec, dataset)
        _, allocation = data.roles(spec, dataset, cfg, base)
        audit = data.audit_reviewed(spec, dataset, cfg, base, allocation)
        view = read_sealed(root/dataset/'membership/proposal.json')
        inputs.update(view['input_files'])
        for file in ('membership/proposal.json', 'membership/audit.json', 'role_allocation.json', 'data_roles.json'):
            target = root/dataset/file
            inputs[str(target.relative_to(ROOT))] = file_hash(target)
        datasets[dataset] = {'roles_sha256': allocation['sha256'], 'membership_audit_sha256': audit['sha256'],
            'membership_view_sha256': view['sha256'], 'role_counts': allocation['counts'],
            'retained_counts': view['retained_counts'], 'variants': p.variants(cfg),
            'source_grouping_status': allocation['source_grouping_status'],
            'model_context_sha256': config_identity(cfg, base), 'expanded_model_config': cfg,
            'reference_data_config': base['data'], 'reference_model_config': base['model'],
            'reference_training_config': base['training']}
    return request, approval, inputs, datasets


def review_perturbations(spec, dataset, cfg, base, roles):
    from diverge import data
    from diverge.encoders import load_processors

    preview = []
    tokenizer, _ = load_processors(base)
    cue_ids = set(tokenizer.all_special_ids)
    for word in spec['shift']['protected_words']:
        for text in (word, ' '+word, word.upper(), word.capitalize()):
            cue_ids.update(tokenizer.encode(text, add_special_tokens=False))
    for row in sorted(roles['fit'].rows, key=lambda r: p.digest([spec['panel_seed'], r['id']]))[:8]:
        tokenized = tokenizer(row['text'], max_length=base['model']['text_max_length'],
            truncation=True, padding='max_length', return_tensors='pt')
        ids = tokenized['input_ids'][0]; mask = tokenized['attention_mask'][0]
        protected = data.protected_positions(tokenizer, row['text'], ids, base['model']['text_max_length'])
        masked = []
        for index, fraction in enumerate(spec['shift']['text_fractions']):
            seed = data.sample_seed(spec['panel_seed'], 0, 'fit', row['id'], 'text_shift_'+str(index))
            attention = data.mask_attention(ids, mask, seed, fraction, cue_ids, protected)
            masked.append({'fraction': fraction, 'visible_tokens': tokenizer.decode(ids[attention.bool()], skip_special_tokens=True)})
        preview.append({'id': row['id'], 'text': row['text'], 'image_path': row['image_path'],
            'masked_observation_previews': masked,
            'role': 'fit', 'label': row['label'], 'review_question': 'Would the declared text masking/image blur preserve the task label?'})
    write_immutable(p.root(spec)/dataset/'perturbation_review.json', sealed({'examples': preview,
        'shift': spec['shift'], 'selection_uses_test_labels': False,
        'semantic_preservation_is_an_assumption': True}))


def release_download(path):
    remote_only()
    spec = p.load(path)
    request = read_sealed(p.root(spec)/'data_request.json')
    if request['specification'] != spec:
        raise ValueError('Prepared raw-data proof differs')
    for dataset in spec['datasets']:
        view = read_sealed(p.root(spec)/dataset/'membership/proposal.json')
        for name, expected in view['input_files'].items():
            if file_hash(project_path(name)) != expected:
                raise ValueError('Do not release acquisition archive before successful canonical preparation')
    download = read_yaml(ROOT/'config/download.yaml')['download']
    archive = regular_path(project_path(download['archive_path']), ROOT/'outputs/downloads', exists=False)
    if not archive.exists():
        return {'released_bytes': 0, 'already_absent': True}
    regular_path(archive, ROOT/'outputs/downloads')
    amount = archive.stat().st_size
    archive.unlink()
    return {'released_bytes': amount, 'only_download_archive_deleted': str(archive),
        'datasets_and_historical_results_preserved': True}


def preflight(path):
    remote_only()
    spec, reg = p.registered(path, training=True)
    return preflight_registered(spec, reg)


def preflight_registered(spec, reg, *, warmups_span_phases=False):
    remote_only()
    import_deberta()
    from diverge.execution import init_runtime, resolve_device
    from diverge.cache import cached_encoders
    from diverge.core.storage import estimate_storage_layout
    from diverge.environment import inspect_environment
    from importlib.metadata import version
    from packaging.version import Version
    plot_version = version('matplotlib')
    if not Version('3.9') <= Version(plot_version) < Version('4'):
        raise RuntimeError('Install requirements.txt before study preflight and reporting')
    root = p.root(spec); layouts = {}; cache = None; environment = None
    for dataset in spec['datasets']:
        cfg, base = p.model_context(spec, dataset)
        runtime = copy.deepcopy(base)
        runtime['project'].update(output_dir=str(root/dataset/'preflight_runtime'), run_name='preflight')
        init_runtime(runtime, 'mechanistic study PREFLIGHT')
        if resolve_device(runtime).type != 'cuda':
            raise RuntimeError('mechanistic study cannot fall back to CPU')
        if cache is None:
            environment = inspect_environment(base, probe=True)
            if environment['problems']:
                raise RuntimeError('Resolve dependency/CUDA problems before mechanistic study: '+str(environment['problems']))
            cache = cached_encoders(base)
        plan = {'arms': {arm: p.variants(cfg)[arm] for arm in spec['arms']}}
        layout = estimate_storage_layout(cfg, base, plan)
        if layout['status'] != 'estimated_from_cached_meta_shapes':
            raise RuntimeError('Cannot make a reliable storage estimate from the pinned cache: '+str(layout))
        layouts[dataset] = layout
    bundle = max(r['bundle_bytes'] for r in layouts.values())
    stage = {k: max(r['stage_bytes'][k] for r in layouts.values()) for k in ('base', 'evidence', 'joint')}
    remaining_pr = sum(not (root/d/'runs'/f'PR__seed_{s}'/'evaluation_bundle.pt').exists()
        for d in spec['datasets'] for s in spec['seeds'])
    # Resume best/last plus atomic write reserve; warmup/controls only live for
    # one seed. Final PR inference states remain available for paper replay.
    working = max(2*stage['base']+2*stage['evidence']+max(stage.values()), 3*stage['joint'])
    pending_warmups = sum(not (root/d/'runs'/f'WARMUP__seed_{s}'/'evaluation_bundle.pt').exists()
        for d in spec['datasets'] for s in spec['seeds']) if warmups_span_phases else 0
    required = (remaining_pr+pending_warmups+len(spec['arms'])+1)*bundle+working+int(
        (spec['execution']['minimum_free_gib']+spec['execution']['raw_artifact_budget_gib'])*2**30)
    free = shutil.disk_usage(root).free
    value = sealed({'registration_sha256': reg['sha256'], 'status': 'passed' if free >= required else 'blocked_storage',
        'free_bytes': free, 'required_free_bytes': required, 'shortfall_bytes': max(0, required-free),
        'per_bundle_bytes': bundle, 'working_set_bytes': working, 'layouts': layouts,
        'future_retained_PR_bundles': remaining_pr, 'future_retained_warmup_bundles': pending_warmups, 'seed_streaming': True,
        'atomic_write_reserve_included': True, 'cached_encoders': cache,
        'environment': environment, 'matplotlib_version': plot_version,
        'pretrained_forward_pending_first_researcher_run': True, 'automatic_deletion': False})
    write_json(root/'preflight.json', value)
    if value['status'] != 'passed':
        raise RuntimeError(f'mechanistic study needs {required/2**30:.1f} GiB free, available {free/2**30:.1f}; inspect preflight.json; no historical artifacts deleted')
    return value


def run_all(path):
    remote_only()
    spec, reg = p.registered(path, training=True, access=True)
    pre = read_sealed(p.root(spec)/'preflight.json')
    if pre['registration_sha256'] != reg['sha256'] or pre['status'] != 'passed':
        raise ValueError('Current passed mechanistic study CUDA/cache/storage preflight required')
    import_deberta()
    from diverge.execution import progress
    from diverge import data, evaluation, training
    results = []
    for dataset in spec['datasets']:
        cfg, base = p.model_context(spec, dataset)
        image_check = data.validate_images(spec, dataset, cfg, base)
        write_immutable(p.root(spec)/dataset/'input_image_verification.json', sealed({
            'registration_sha256': reg['sha256'], **image_check}))
        roles, allocation = data.roles(spec, dataset, cfg, base, processors=True)
        if allocation['sha256'] != reg['datasets'][dataset]['roles_sha256']:
            raise ValueError('Frozen train role identities changed')
        for seed in progress(spec['seeds'], base, desc='mechanistic study '+dataset+' paired seeds', unit='seed'):
            folder = seed_directory(p.root(spec), dataset, seed)
            if (folder/'receipt.json').exists():
                done = receipt(folder, reg)
                training.retire_seed(spec, reg, dataset, cfg, base, seed, done)
                results.append({'dataset': dataset, 'seed': seed, 'status': 'verified_existing'}); continue
            needed = spec['execution']['minimum_free_gib']*2**30+pre['working_set_bytes']
            if shutil.disk_usage(p.root(spec)).free < needed:
                raise RuntimeError('Insufficient free disk for the next seed working set and original reserve; resume after freeing approved storage')
            training.warmup(spec, reg, dataset, cfg, base, roles, seed)
            for arm in p.ARMS:
                training.train_branch(spec, reg, dataset, cfg, base, roles, seed, arm)
            done = evaluation.run_seed(spec, reg, dataset, cfg, base, roles, seed)
            training.retire_seed(spec, reg, dataset, cfg, base, seed, done)
            results.append({'dataset': dataset, 'seed': seed, 'status': 'verified_seed_exported'})
    from diverge.reporting import report
    return {'seeds': results, 'report': report(path)}
