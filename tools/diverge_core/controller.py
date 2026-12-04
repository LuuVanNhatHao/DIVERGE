"""Explicit plan/preflight/execute/report lifecycle for the 35-key cohort."""
from __future__ import annotations

import shutil
import subprocess
import sys

from bmrga.reporting.diverge_loading import matching_checks
from bmrga.reporting.diverge_validation import verify_diagnostics
from bmrga.utils.runtime import progress

from .common import (ROOT, digest, orchestration_identity, project_path,
                     read_sealed, sealed, write_json, write_immutable, writer_lock)
from .registry import load_settings, register, configuration
from .evidence import (select_origins, commit_origins, load_evidence,
                       verify_physical, compare_memberships)
from .source import prepare_source, invoke
from .reporting import export_report


def disk_status(settings):
    root = project_path(settings['output_dir'])
    parent = root
    while not parent.exists():
        parent = parent.parent
    usage = shutil.disk_usage(parent)
    minimum = settings['storage']['minimum_free_gib'] * 1024 ** 3
    return {'free_bytes': usage.free, 'total_bytes': usage.total,
            'minimum_free_bytes': minimum, 'passed': usage.free >= minimum,
            'future_retained_checkpoint_estimate': 'unknown_without_comparable_actual_checkpoint_sizes',
            'policy': 'keep selected best for declared variants; delete verified new intermediates only'}


def retention_estimate(free_bytes, working_floor, observed_sizes, pending_kept):
    """Condition a storage estimate on actual comparable selected checkpoints."""
    if not observed_sizes:
        return {'status': 'unknown_no_verified_checkpoint_size', 'passed': free_bytes >= working_floor,
                'pending_kept_best': pending_kept, 'estimated_additional_bytes': None}
    maximum = max(observed_sizes)
    estimated = maximum * pending_kept + working_floor
    return {'status': 'conditional_on_largest_observed_selected_checkpoint',
            'observed_maximum_checkpoint_bytes': maximum, 'observations': len(observed_sizes),
            'pending_kept_best': pending_kept, 'estimated_additional_bytes': estimated,
            'passed': free_bytes >= estimated,
            'guarantee': 'Measured-size planning estimate, not a guarantee of future checkpoint size'}


def _check_retention_space(settings, space, sizes, pending_kept):
    estimate = retention_estimate(space['free_bytes'], space['minimum_free_bytes'], sizes, pending_kept)
    if estimate['estimated_additional_bytes'] is not None:
        gib = 1024 ** 3
        print(f'Core storage: free={space["free_bytes"] / gib:.2f} GiB | '
              f'observed largest best={estimate["observed_maximum_checkpoint_bytes"] / gib:.2f} GiB | '
              f'pending retained best={pending_kept} | '
              f'estimated reserve including working floor={estimate["estimated_additional_bytes"] / gib:.2f} GiB | '
              f'keep best variants={settings["storage"]["keep_best_variants"]}', flush=True)
    return estimate


def _preflight(settings, reference):
    plan = register(settings, reference)
    root = project_path(settings['output_dir'])
    result = {'cohort_sha256': plan['sha256'], 'status': 'BLOCKED', 'total': 35,
              'verified_reuse': 0, 'pending_new': 0, 'completed_new': 0, 'blocked': 35,
              'orchestration_identity': orchestration_identity(), 'problems': [],
              'storage_policy_sha256': read_sealed(root / 'storage_policy.json')['sha256'],
              'storage': disk_status(settings), 'data': None, 'training_dispatched': 0}
    try:
        source = prepare_source(settings, reference)
        result['numerical_source'] = source
        describe = invoke(settings, reference, 'describe', source=source,
                          runs=plan['runs'], protocol_sha256=plan['protocol_sha256'])
        if len(describe['configurations']) != 35 or describe['training_dispatched'] != 0:
            raise ValueError('Actual pinned scoped delegation did not verify exactly 35 keys')
        result['pinned_configuration_verification'] = describe
        if not result['storage']['passed']:
            raise RuntimeError('Insufficient free disk: increase storage or explicitly register a safe storage policy')
        runtime = invoke(settings, reference, 'preflight', source=source)
        result['runtime_preflight'] = runtime
        if runtime['status'] != 'verified':
            raise RuntimeError('Production dependency/CUDA/data preflight is blocked: ' +
                               '; '.join(runtime.get('environment', {}).get('problems', [])))
        result['data'] = runtime['data']
        mapping = root / 'evidence_origins.json'
        if mapping.is_file():
            selection = read_sealed(mapping)
            if selection['data_identity_sha256'] != digest({key: runtime['data'][key] for key in ('train_validation', 'test')}):
                raise ValueError('Previously selected evidence origins bind different data/roles')
        else:
            selection = select_origins(settings, reference, plan, runtime['data'])
            commit_origins(root, selection)
        runs, inventory, _ = load_evidence(settings, reference, plan, selection, runtime['data'])
        result.update(selection_sha256=selection['sha256'],
            verified_reuse=sum(row['status'] == 'reusable_verified' for row in inventory),
            completed_new=sum(row['status'] == 'completed_verified' for row in inventory),
            pending_new=sum(row['status'] not in ('completed_verified', 'reusable_verified') for row in inventory), blocked=0,
            planned_training_order=[row['run_id'] for row in inventory if row['status'] not in ('completed_verified', 'reusable_verified')],
            reuse_audit=selection['reuse_audit'], original_store_available=project_path(settings['historical_root']).exists())
        sizes = [(run['root'] / 'best.pt').stat().st_size for run in runs.values()
                 if (run['root'] / 'best.pt').is_file()]
        kept = sum(row['training_variant'] in settings['storage']['keep_best_variants'] and
                   row['status'] not in ('completed_verified', 'reusable_verified') for row in inventory)
        current_disk = disk_status(settings)
        estimate = _check_retention_space(settings, current_disk, sizes, kept)
        result['storage'].update(current_disk, retention_estimate=estimate)
        if not estimate['passed']:
            result.update(blocked=result['pending_new'], pending_new=0)
            raise RuntimeError('Estimated selected-checkpoint retention exceeds free disk; extend storage or register an explicit reduced best-retention policy')
        result['status'] = 'PRODUCTION_PREFLIGHT_PASSED'
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        result['problems'].append(f'{type(error).__name__}: {error}')
    record = sealed(result)
    write_immutable(root / 'preflight_revisions' / (record['sha256'] + '.json'), record)
    write_json(root / 'preflight.json', record)
    print(f'Core preflight {result["status"]}: 35 = reuse {result["verified_reuse"]} + '
          f'completed new {result["completed_new"]} + pending new {result["pending_new"]} + blocked {result["blocked"]}', flush=True)
    for problem in result['problems']:
        print('BLOCKER: ' + problem, flush=True)
    return result


def _state(root, plan, inventory):
    path = root / 'core_state.json'
    previous = read_sealed(path) if path.is_file() else {'cohort_sha256': plan['sha256'], 'runs': {}}
    if previous['cohort_sha256'] != plan['sha256']:
        raise ValueError('Execution state belongs to another cohort')
    return {'cohort_sha256': plan['sha256'], 'runs': {
        row['run_id']: {**previous['runs'].get(row['run_id'], {}),
                        'status': row['status'], 'origin': row['origin']} for row in inventory}}


def _commit_verification(run, key, runs, reference, plan):
    path = run['root'] / 'core_verification.json'
    binding = {'cohort_sha256': plan['sha256'], 'run_id': run['definition']['run_id'],
               'checkpoint_sha256': run['identity']['checkpoint_sha256'],
               'completion_receipt_sha256': run['origin']['receipt_sha256']}
    if path.is_file():
        previous = read_sealed(path)
        if any(previous.get(field) != value for field, value in binding.items()):
            raise ValueError('Committed core verification identity changed')
        return previous
    checks = matching_checks(runs)
    checks.extend(verify_diagnostics({key: run}, [reference]))
    record = sealed({**binding, 'status': 'artifact_and_numerical_audit_committed',
                     'checks': checks, 'scientific_success_required': False})
    write_json(path, record)
    return record


def execute(settings, reference):
    root = project_path(settings['output_dir'])
    if not (root / 'preflight.json').is_file() or read_sealed(root / 'preflight.json')['status'] != 'PRODUCTION_PREFLIGHT_PASSED':
        raise RuntimeError('Run explicit production preflight successfully before execute')
    # Re-entry revalidates source, actual environment/data, selected origins and
    # disk without silently changing the frozen evidence-origin selection.
    preflight = _preflight(settings, reference)
    if preflight['status'] != 'PRODUCTION_PREFLIGHT_PASSED':
        return preflight
    plan = read_sealed(root / 'core_plan.json')
    selection = read_sealed(root / 'evidence_origins.json')
    runs, inventory, _ = load_evidence(settings, reference, plan, selection, preflight['data'])
    state = _state(root, plan, inventory)
    failed = set()
    pending = [row for row in inventory if row['status'] not in ('completed_verified', 'reusable_verified')]
    # Recover interrupted cleanup of committed NEW evidence even when no
    # training remains. Original historical directories are always read-only.
    existing_new = [row for row in inventory if row['status'] == 'completed_verified']
    for item in existing_new:
        key = ('mirage_news', item['training_variant'], item['seed'])
        _commit_verification(runs[key], key, runs, reference, plan)
    if existing_new:
        invoke(settings, reference, 'retire', source=preflight['numerical_source'],
               configuration_path=str(root / 'configs' / (existing_new[0]['run_id'] + '.yaml')))
    print(f'Core execution: {len(pending)} pending curricula; sequential; no inactive catalog arms', flush=True)
    for index, item in enumerate(progress(pending, reference, desc='DIVERGE core pending runs', unit='run'), 1):
        name = item['run_id']
        missing = [dependency for dependency in item['dependencies'] if
                   state['runs'][dependency]['status'] not in ('completed_verified', 'reusable_verified')]
        if missing:
            state['runs'][name].update(status='blocked_dependency', reason=missing)
            failed.add(name)
            write_json(root / 'core_state.json', sealed(state))
            continue
        target = configuration(settings, reference, item['training_variant'], item['seed'], plan['protocol_sha256'])
        print(f'Core run {index}/{len(pending)} | {name} | base/evidence/joint caps 4/2/6', flush=True)
        try:
            space = disk_status(settings)
            if not space['passed']:
                raise RuntimeError('Disk floor reached before starting the next curriculum')
            sizes = [(run['root'] / 'best.pt').stat().st_size for run in runs.values()
                     if (run['root'] / 'best.pt').is_file()]
            kept = sum(row['training_variant'] in settings['storage']['keep_best_variants'] and
                       state['runs'][row['run_id']]['status'] not in ('completed_verified', 'reusable_verified') for row in pending)
            estimate = _check_retention_space(settings, space, sizes, kept)
            if not estimate['passed']:
                raise RuntimeError('Measured-checkpoint storage estimate exceeds current disk before the next curriculum; '
                                   'see free/required GiB above. Extend disk or change only storage.keep_best_variants '
                                   'in the cohort YAML, retaining Full, then rerun preflight; preserve all scientific locks')
            state['runs'][name].update(status='running', reason=None)
            write_json(root / 'core_state.json', sealed(state))
            invocation = invoke(settings, reference, 'train', source=preflight['numerical_source'],
                                configuration_path=str(root / 'configs' / (name + '.yaml')))
            origin = selection['origins'][name]
            run = verify_physical(origin, target, reference, settings['source']['expected_sha256'], preflight['data'])
            if runs:
                compare_memberships(run, next(iter(runs.values())), reference['data']['test_splits'])
            key = ('mirage_news', item['training_variant'], item['seed'])
            runs[key] = run
            _commit_verification(run, key, runs, reference, plan)
            state['runs'][name].update(status='completed_verified', reason=None,
                execution_receipt=invocation['execution_receipt'],
                completion_receipt_sha256=run['origin']['receipt_sha256'])
            write_json(root / 'core_state.json', sealed(state))
            # No historical directory is passed to the managed retention job.
            invoke(settings, reference, 'retire', source=preflight['numerical_source'],
                   configuration_path=str(root / 'configs' / (name + '.yaml')),
                   retention_action='after_run')
        except BaseException as error:
            failed.add(name)
            state['runs'][name].update(status='failed', reason=f'{type(error).__name__}: {error}')
            for dependent in pending:
                if name in dependent['dependencies']:
                    state['runs'][dependent['run_id']].update(status='blocked_dependency', reason=[name])
            write_json(root / 'core_state.json', sealed(state))
            if not isinstance(error, Exception) or not settings['execution']['continue_on_error']:
                raise
            print(f'Core run failed and preserved: {name}: {error}', flush=True)
    report = export_report(settings, reference, plan)
    return {'status': 'partial' if failed else 'execution_complete', 'failed': sorted(failed), 'report': report}


def smoke():
    """Only an explicitly bounded test harness; no production run dispatch."""
    completed = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests',
                                '-p', 'test_diverge_core_smoke.py', '-v'], cwd=ROOT, check=False)
    if completed.returncode:
        raise RuntimeError('Bounded CPU core smoke failed; no production execution was attempted')
    return {'status': 'synthetic_test_only', 'production_training_dispatched': 0}


def dispatch(action, path):
    settings, reference = load_settings(path)
    if action == 'smoke':
        return smoke()
    if action == 'summarize':
        return export_report(settings, reference)
    if action not in ('plan', 'preflight', 'execute'):
        raise ValueError('Explicit core action is required')
    with writer_lock(project_path(settings['output_dir'])):
        if action == 'plan':
            return register(settings, reference)
        if action == 'preflight':
            return _preflight(settings, reference)
        return execute(settings, reference)
