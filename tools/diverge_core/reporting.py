"""Immutable, read-only core reports; no checkpoint loading or fitting."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bmrga.engine.checkpoint import source_identity
from bmrga.engine.metrics import calibration_metrics
from bmrga.reporting.diverge import _write_rows, _grouped
from bmrga.reporting.diverge_loading import matching_checks, verify_inventory
from bmrga.reporting.diverge_metrics import OOD, GENERATORS, scope_scores
from bmrga.reporting.diverge_records import diagnostic_seed_records, curriculum_records
from bmrga.reporting.diverge_statistics import paired_analysis, holm_family
from bmrga.reporting.diverge_validation import verify_diagnostics
from bmrga.reporting.diverge_tables import calibration_table
from bmrga.utils.io import dump_yaml
from bmrga.utils.runtime import progress

from .common import (digest, file_hash, orchestration_identity, project_path,
                     read_sealed, write_json, writer_lock)
from .evidence import load_evidence
from .registry import VARIANTS, SEEDS, MATCHED, build_registry

CONTROLS = [name for name in VARIANTS if name != 'full']


def statistical_plan(reference):
    return {'status': 'exploratory_follow_up_on_previously_inspected_test',
            'benchmark': 'mirage_news', 'seed_roster': list(SEEDS),
            'primary_estimand': 'arithmetic_mean_Macro_F1_over_test2_test3_test4_test5',
            'family': [{'hypothesis': f'H{index + 1}', 'left': 'full', 'right': variant}
                       for index, variant in enumerate(CONTROLS)],
            'replicate': 'training_seed; neither split nor sample',
            'effect_units': 'percentage_points_only_in_named_pp_fields',
            'metric_definitions': {
                'macro_f1': 'sklearn labels [0,1], zero_division=0; primary is arithmetic mean over four OOD splits',
                'roc_auc': 'positive-class probability ranking; NA with one target class',
                'argmax_ece_15': '15 bins of maximum class probability vs argmax correctness, independent of selected threshold',
                'binary_brier': 'mean squared positive-class probability error; range [0,1]',
                'multiclass_brier': 'mean sum over class squared errors; range [0,2], not a probability'},
            'family_adjustment': 'Holm only when all six eligible paired t p-values exist',
            'sign_flip_minimum_two_sided_p_at_five_nonzero_pairs': 0.0625,
            'settings': reference['diverge']['statistics'],
            'original_two_benchmark_statistical_family': 'preserved_separately_pending',
            'limitations': ['Test benchmark was inspected in round 1',
                'Five seeds do not restore an untouched confirmatory test',
                'Validation matching does not certify equal OOD displacement',
                'No source-level independent grouping certificate']}


def _score_views(run):
    predictions = run['predictions']
    views = {}
    for scope in ['ood_split_mean', 'test1_nyt_mj', *OOD, 'ood_pooled', *GENERATORS]:
        result = scope_scores(predictions, scope)
        if result is None:
            raise ValueError('Measured core run is missing a required estimand')
        if scope != 'ood_split_mean':
            splits = OOD if scope == 'ood_pooled' else GENERATORS[scope] if scope in GENERATORS else [scope]
            rows = [row for split in splits for row in predictions[split]]
            y = np.asarray([int(row['target']) for row in rows])
            p = np.asarray([[float(row['prob_0']), float(row['prob_1'])] for row in rows])
            result.update(calibration_metrics(y, p))
            tn, fp, fn, tp = (result[key] for key in ('tn', 'fp', 'fn', 'tp'))
            result.update(negative_precision=tn / (tn + fn) if tn + fn else None,
                          positive_precision=tp / (tp + fp) if tp + fp else None,
                          negative_recall=tn / (tn + fp) if tn + fp else None,
                          positive_recall=tp / (tp + fn) if tp + fn else None,
                          roc_auc_reason=None if result['roc_auc'] is not None else 'undefined_single_target_class')
            for metric, denominator, reason in (
                ('negative_precision', tn + fn, 'undefined_no_predicted_negative'),
                ('positive_precision', tp + fp, 'undefined_no_predicted_positive'),
                ('negative_recall', tn + fp, 'undefined_no_actual_negative'),
                ('positive_recall', tp + fn, 'undefined_no_actual_positive')):
                result[metric + '_reason'] = None if denominator else reason
            result['average_precision_reason'] = None if result['average_precision'] is not None else 'undefined_no_actual_positive'
        views[scope] = result
    a, b = (views[name]['macro_f1'] for name in GENERATORS)
    views['generator_summary'] = {'worst_generator_macro_f1': min(a, b),
                                   'absolute_generator_macro_f1_gap_pp': 100 * abs(a - b)}
    return views


def paired_effects(values, qualifications, reference):
    settings = reference['diverge']['statistics']
    rows = []
    for index, control in enumerate(CONTROLS):
        row = paired_analysis(values.get('full', {}), values.get(control, {}), SEEDS, settings)
        statuses = qualifications.get(control, {})
        qualified = control not in MATCHED or (set(statuses) == set(SEEDS) and all(statuses.values()))
        row.update(hypothesis=f'H{index + 1}', control=control,
                   matching_claim_eligible=qualified,
                   claim_status='eligible_exploratory' if qualified else 'unqualified_matching_or_reference')
        nonzero = sum(value != 0 for value in json.loads(row['paired_differences']).values())
        row.update(nonzero_paired_differences=nonzero,
                   sign_flip_minimum_attainable_p=2 ** (1 - nonzero) if nonzero else 1.,
                   sign_flip_reference_floor_at_five_nonzero_pairs=0.0625)
        rows.append(row)
    family = copy.deepcopy(rows)
    for row in family:
        if not row['matching_claim_eligible']:
            row['raw_p'] = None
    holm_family(family, size=6)
    result = []
    for row, adjusted in zip(rows, family):
        changes = json.loads(row.pop('paired_differences'))
        row['seed_differences_pp'] = {seed: 100 * value for seed, value in changes.items()}
        for old, new in [('mean_difference', 'mean_difference_pp'),
                         ('sample_sd_difference', 'sample_sd_difference_pp'),
                         ('ci_low', 'ci95_low_pp'), ('ci_high', 'ci95_high_pp')]:
            value = row.pop(old)
            row[new] = None if value is None else 100 * value
        row.update(holm_p=adjusted['holm_p'], holm_status=adjusted['holm_status'],
                   holm_family_size=6, scope='ood_split_mean',
                   scientific_status='exploratory_not_confirmatory')
        result.append(row)
    return result


def _matching_row(variant, seed, run, reference_run):
    row = {'variant': variant, 'seed': seed, 'status': 'pending_missing_run',
           'matching_claim_eligible': False, 'reference_available': reference_run is not None}
    if run is None:
        return row
    row.update(run['matching'], status='measured', checkpoint_sha256=run['identity']['checkpoint_sha256'])
    calibration = run['manifest'].get('validation_calibration') or {}
    lifecycle = run['manifest'].get('training_matching') or {}
    initial = lifecycle.get('initial') or {}
    for prefix, receipt in [('initial', initial), ('final', calibration)]:
        for name in ('status', 'scale', 'target', 'achieved', 'relative_errors', 'search',
                     'training_rng_preserved', 'loader_rng_preserved', 'fit_phase',
                     'reference_checkpoint_sha256', 'reference_evidence_sha256', 'sample_ids_sha256'):
            row[f'{prefix}_{name}'] = receipt.get(name)
        row[f'{prefix}_zero_target'] = receipt.get('search', {}).get('zero_target')
        achieved = receipt.get('achieved')
        row[f'{prefix}_zero_correction'] = None if achieved is None else all(value == 0 for value in achieved)
    row['scale_used_for_training'] = lifecycle.get('scale_during_epoch')
    if reference_run is None or (run['matching'].get('matching_reference_checkpoint_sha256') != reference_run['identity']['checkpoint_sha256']):
        row.update(matching_claim_eligible=False, reference_status='missing_or_different_full')
    else:
        geometry = (reference_run.get('validation') or {}).get('geometry.csv')
        if not geometry:
            row.update(matching_claim_eligible=False, reference_status='pending_full_validation_geometry')
        else:
            row['reference_status'] = 'same_seed_selected_full'
    return row


def build_tables(settings, reference, plan, runs, inventory, inputs):
    """Pure calculations on verified records; fixtures may test this boundary."""
    values = {name: {} for name in VARIANTS}
    seed_rows, domains, predictions, metadata = [], [], [], []
    for item in inventory:
        variant, seed = item['training_variant'], item['seed']
        run = runs.get(('mirage_news', variant, seed))
        if run is None:
            seed_rows.append({'variant': variant, 'seed': seed, 'scope': 'ood_split_mean',
                              'status': item['status'], 'macro_f1': None})
            domains.append({'variant': variant, 'seed': seed, 'scope': 'pending_all_views', 'status': item['status']})
            metadata.append({**item, 'status': item['status']})
            continue
        identity = {'variant': variant, 'seed': seed, 'checkpoint_sha256': run['identity']['checkpoint_sha256'],
                    'threshold': run['identity']['threshold'], 'threshold_source': 'validation',
                    'physical_protocol_sha256': run['identity']['comparison_id'],
                    'origin': item['origin'], 'status': 'measured', 'evidence_status': 'measured'}
        identity.update(run['matching'])
        if variant in MATCHED:
            qualification = _matching_row(variant, seed, run, runs.get(('mirage_news', 'full', seed)))
            identity['matching_claim_eligible'] = qualification['matching_claim_eligible']
        for scope, scores in _score_views(run).items():
            row = {**identity, 'scope': scope, **scores}
            seed_rows.append(row)
            if scope != 'ood_split_mean':
                domains.append(row)
            else:
                values[variant][seed] = scores['macro_f1']
        for split, rows in run['predictions'].items():
            predictions.extend({**record, **identity, 'split': split,
                                'cohort_id': settings['cohort_id']} for record in rows)
        metadata.append({**item, **identity, 'effective_config': run['original_config'],
            'configuration_equivalence': run['equivalence'], 'training_environment': run['manifest'].get('training_versions'),
            'resolved_training_batching': run['manifest'].get('resolved_training_batching'),
            'training_reproducibility': run['manifest'].get('training_reproducibility'),
            'stages': run.get('stages'), 'selection_identity': run['identity'],
            **{key: value for key, value in run['summary'][0].items() if key.startswith('parameters_')},
            'inference_profile': {key: value for key, value in run['summary'][0].items() if key.startswith('profile_')},
            'inference_profile_scope': run['summary'][0]['split'],
            'loss_configuration': {**run['original_config']['training']['curriculum']['losses'],
                                   **run['original_config']['training']['auxiliary_losses']}})
    matching = [_matching_row(variant, seed, runs.get(('mirage_news', variant, seed)),
                             runs.get(('mirage_news', 'full', seed))) for variant in MATCHED for seed in SEEDS]
    qualification = {name: {row['seed']: row['matching_claim_eligible'] for row in matching if row['variant'] == name} for name in MATCHED}
    main = []
    for variant in VARIANTS:
        measured = values[variant]
        vector = [measured[seed] for seed in SEEDS if seed in measured]
        complete = len(vector) == 5
        main.append({'variant': variant, **{f'seed_{seed}': measured.get(seed) for seed in SEEDS},
                     'n': len(vector), 'expected_n': 5,
                     'mean': float(np.mean(vector)) if complete else None,
                     'sample_sd': float(np.std(vector, ddof=1)) if complete else None,
                     'median': float(np.median(vector)) if complete else None,
                     'minimum': float(min(vector)) if complete else None,
                     'maximum': float(max(vector)) if complete else None,
                     'matching_required': variant in MATCHED,
                     'matching_claim_eligible': variant not in MATCHED or all(qualification[variant].values()),
                     'matching_seed_statuses': {row['seed']: {
                         'final_status': row.get('matching_status', row['status']),
                         'eligible': row['matching_claim_eligible']} for row in matching if row['variant'] == variant},
                     'status': 'measured_complete_follow_up_pilot' if complete else 'pending_incomplete_cohort'})
    contrasts = paired_effects(values, qualification, reference)
    diagnostics, solvers = diagnostic_seed_records(runs, [reference])
    mechanisms = [{**row, 'diagnostic_kind': 'fixed_checkpoint_intervention'} for row in diagnostics]
    for row in mechanisms:
        row['checkpoint_validation_threshold'] = row.get('threshold')
        fixed = row.get('condition', '').endswith('_threshold_control')
        row['applied_threshold'] = reference['evaluation']['discriminative']['settings']['threshold_control'] if fixed else row.get('threshold')
        row['decision_threshold_source'] = 'fixed_diagnostic_control' if fixed else 'selected_checkpoint_validation'
    mechanisms += [{**row, 'diagnostic_kind': 'solver_sweep_not_primary_selection'} for row in solvers]
    for seed in SEEDS:
        if ('mirage_news', 'full', seed) not in runs:
            mechanisms.append({'variant': 'full', 'seed': seed, 'status': 'pending_missing_full_checkpoint_evidence'})
        else:
            run = runs['mirage_news', 'full', seed]
            for kind, records in [('interventions', diagnostics), ('solver', solvers)]:
                if not any(row['seed'] == seed for row in records):
                    mechanisms.append({'variant': 'full', 'seed': seed, 'diagnostic_kind': kind,
                        'checkpoint_sha256': run['identity']['checkpoint_sha256'],
                        'status': 'pending_missing_saved_diagnostics',
                        'reason': 'No verified raw store; no new inference or aggregate reconstruction performed'})
    stages = curriculum_records(runs, inputs)
    _, calibration = calibration_table(runs, [reference])
    grouped = _grouped(runs, [reference])
    claims = [{'hypothesis': row['hypothesis'], 'control': row['control'], 'paired_seeds': row['paired_seeds'],
               'evidence_status': row['status'], 'matching_claim_eligible': row['matching_claim_eligible'],
               'mean_difference_pp': row['mean_difference_pp'], 'ci95_low_pp': row['ci95_low_pp'],
               'ci95_high_pp': row['ci95_high_pp'], 'holm_status': row['holm_status'],
               'claim_status': 'pending' if row['n'] < 5 else row['claim_status'],
               'caveats': 'Exploratory follow-up; no CAR attribution; validation match does not imply OOD equivalence'} for row in contrasts]
    return {'core_run_inventory.csv': inventory, 'core_seed_metrics.csv': seed_rows,
            'core_main_results.csv': main, 'core_paired_effects.csv': contrasts,
            'core_domain_metrics.csv': domains, 'core_matching_audit.csv': matching,
            'core_mechanism_diagnostics.csv': mechanisms, 'core_run_metadata.csv': metadata,
            'core_predictions.csv': predictions, 'core_curriculum_stages.csv': stages,
            'core_calibration_seed_metrics.csv': calibration,
            'core_grouped_sample_effects.csv': grouped,
            'core_claim_status.csv': claims}


def _markdown(main, consistency):
    lines = ['# DIVERGE v1 core validation', '',
        'Exploratory follow-up on previously inspected OOD data. Missing is NA, not zero.',
        f'Measured keys: {consistency["measured_runs"]}/35. Consistency: {consistency["status"]}.', '',
        'Primary: arithmetic mean of four OOD split Macro-F1 scores; ID excluded.',
        'CSV scores are proportions; named _pp fields are percentage points.', '',
        '| Variant | Seed 7 | Seed 13 | Seed 42 | Seed 44 | Seed 46 | Mean ± sample SD (%) | n/5 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in main:
        cell = lambda value: 'NA' if value is None else f'{100 * value:.4f}'
        mean = 'NA' if row['mean'] is None else cell(row['mean']) + ' ± ' + cell(row['sample_sd'])
        label = row['variant'] + (' [matching unqualified]' if row['matching_required'] and not row['matching_claim_eligible'] else '')
        lines.append('| ' + ' | '.join([label, *[cell(row[f'seed_{seed}']) for seed in SEEDS], mean, f'{row["n"]}/5']) + ' |')
    lines += ['', 'No superiority is an engineering acceptance gate. All negative comparisons remain visible.',
        'Holm requires the entire six-contrast family and eligible matching. Exact two-sided sign flips at n=5 cannot yield p<.05.',
        'Same-checkpoint JDE/independent/50-step interventions are diagnostics, never independently trained cohort arms.',
        'CAR/preservation retraining ablations and Health are outside this cohort.',
        'Source-level leakage exclusion is not certified. Validation matching does not imply OOD strength equivalence.', '']
    return '\n'.join(lines)


def export_report(settings, reference, plan=None):
    root = project_path(settings['output_dir'])
    if plan is None:
        plan = read_sealed(root / 'core_plan.json')
    _, protocol_sha, expected = build_registry(settings, reference)
    if plan['runs'] != expected or plan['protocol_sha256'] != protocol_sha:
        raise ValueError('Core plan no longer matches frozen settings/reference')
    if file_hash(project_path(settings['reference_config'])) != plan['reference_config_sha256']:
        raise ValueError('Frozen reference configuration bytes changed')
    stats = statistical_plan(reference)
    if plan['statistical_plan_sha256'] != digest(stats):
        raise ValueError('Frozen core statistical family/settings changed')
    if json.loads((root / 'core_statistical_plan.json').read_text(encoding='utf8')) != stats:
        raise ValueError('Committed exploratory statistical plan changed')
    preflight = read_sealed(root / 'preflight.json') if (root / 'preflight.json').is_file() else None
    data = preflight.get('data') if preflight else None
    runs, inventory, inputs = load_evidence(settings, reference, plan, data=data)
    for path in [root / 'core_plan.json', root / 'protocol.yaml', root / 'evidence_origins.json',
                 root / 'preflight.json', root / 'core_state.json', root / 'core_statistical_plan.json',
                 root / 'storage_policy.json', *sorted((root / 'storage_policy_revisions').glob('*.json')),
                 project_path(settings['reference_config'])]:
        if path.is_file():
            inputs[str(path)] = file_hash(path)
    checks = [{'check': 'canonical_roster', 'status': 'pass', 'active_keys': len(inventory)},
              {'check': 'cross_origin_scientific_and_membership_equality',
               'status': 'pass' if runs else 'pending_no_measured_evidence'}]
    checks.extend(matching_checks(runs))
    checks.extend(verify_diagnostics(runs, [reference]))
    for (dataset, variant, seed), run in runs.items():
        if variant == 'full':
            available = set(OOD).issubset(run['diagnostics']) and run.get('validation') is not None
            checks.append({'check': 'required_saved_full_diagnostics', 'seed': seed,
                           'status': 'pass' if available else 'pending_missing_saved_diagnostics'})
    environments = {digest({field: run['manifest'].get('training_versions', {}).get(field) for field in
        ('python', 'torch_build', 'torch_cuda', 'gpu', 'capability', 'resolved_precision',
         'transformers', 'cpu_threads', 'train_microbatch')}) for run in runs.values()}
    checks.append({'check': 'training_environment_comparability',
                   'status': 'pending_no_measured_evidence' if not environments else 'pass' if len(environments) == 1 else 'pending_mixed_runtime_confound',
                   'distinct_runtime_signatures': len(environments), 'bitwise_reproducibility_claim': False})
    tables = build_tables(settings, reference, plan, runs, inventory, inputs)
    complete = len(runs) == 35
    consistency = {'status': 'complete_follow_up_evidence' if complete and all(row['status'] == 'pass' for row in checks) else 'incomplete',
        'measured_runs': len(runs), 'required_runs': 35, 'checks': checks,
        'reused': sum(row['status'] == 'reusable_verified' for row in inventory),
        'pending': sum(row['status'] == 'pending' for row in inventory),
        'scientific_superiority': 'not_decided_by_exporter',
        'research_readiness': 'not_certified_by_software_or_five_seeds',
        'source_level_isolation_certified': False}
    evidence = {'cohort_sha256': plan['sha256'], 'protocol_sha256': plan['protocol_sha256'],
        'input_files': inputs, 'reporter_source_sha256': source_identity(),
        'orchestration_identity': orchestration_identity(), 'settings': settings,
        'origins': inventory, 'consistency': consistency, 'statistical_plan': stats}
    revision = digest(evidence)
    destination = project_path(settings['report_dir'])
    with writer_lock(destination):
        target = destination / revision
        if target.exists():
            previous = json.loads((target / 'core_provenance.json').read_text(encoding='utf8'))
            if previous['evidence'] != evidence:
                raise ValueError('Immutable report provenance differs')
            verify_inventory(target, previous['files'], {})
        else:
            with TemporaryDirectory(prefix='.core-report-', dir=destination) as temporary:
                stage = Path(temporary)
                for name, rows in progress(tables.items(), reference, desc='Export core validation evidence', unit='artifact'):
                    _write_rows(stage / name, rows or [{'status': 'pending_no_measured_evidence'}])
                write_json(stage / 'core_consistency_report.json', consistency)
                write_json(stage / 'core_statistical_plan.json', stats)
                (stage / 'core_tables.md').write_text(_markdown(tables['core_main_results.csv'], consistency), encoding='utf8')
                files = {p.name: file_hash(p) for p in stage.iterdir()}
                write_json(stage / 'report_index.json', {'revision': revision, 'files': files,
                    'manifest': 'core_provenance.json additionally hashes report_index.json; manifests exclude themselves',
                    'download': 'Preserve the entire revision directory',
                    'read_first': ['core_consistency_report.json', 'core_main_results.csv', 'core_paired_effects.csv',
                                   'core_matching_audit.csv', 'core_claim_status.csv']})
                files['report_index.json'] = file_hash(stage / 'report_index.json')
                write_json(stage / 'core_provenance.json', {'revision': revision, 'evidence': evidence, 'files': files})
                # Abort if an external writer changed any source evidence.
                for path, expected_hash in inputs.items():
                    if file_hash(Path(path)) != expected_hash:
                        raise ValueError('Input evidence changed while rendering the report')
                stage.rename(target)
        dump_yaml(destination / 'latest.yaml', {'revision': revision, 'output_dir': str(target), 'status': consistency['status']})
    print(f'Core report: {target}; {len(runs)}/35 measured; status={consistency["status"]}', flush=True)
    return {'output_dir': str(target), 'revision': revision, **consistency}
