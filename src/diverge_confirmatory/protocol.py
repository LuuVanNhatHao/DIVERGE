"""Metadata-only handoff from the reviewed A/B recipe to an external study draft.

No weights, raw predictions or dataset records are opened by this module. A recipe
lock and a prospective protocol are distinct from training/evaluation consent.
"""
import copy
import json
from pathlib import Path
import re
import zipfile

from tools.diverge_core.common import (ROOT, digest, file_hash, project_path, read_yaml,
    read_sealed, regular_path, sealed, write_immutable, write_json)

SEEDS = [7, 13, 42, 44, 46]
REQUIRED = ['PR', 'V1_INDEPENDENT', 'STATIC', 'EVIDENCE_ONLY', 'AFFINE', 'LOCAL', 'DIRECT_LOGIT']
RETAINED = ['FIXED', 'SCALAR', 'GATE']
EXPECTED_PR = {'anchor_mix': .5, 'coupling': 'none', 'coupling_maximum': 0.,
    'degraded': True, 'direction': 'both', 'dynamic': 'fixed', 'kind': 'geometry',
    'nonharm': 0., 'objective': 'anchor', 'recipient': 'vision', 'transfer': 'directed'}
PRIMARY_CONTROLS = ['V1_INDEPENDENT', 'STATIC', 'EVIDENCE_ONLY', 'AFFINE', 'LOCAL', 'DIRECT_LOGIT']
PARENT_NAMES = ['recipe_lock.json', 'recipe_request.json', 'registration.json',
                'reports/summary.json', 'verification/receipt.json']


def load(path):
    spec = read_yaml(project_path(path))
    keys = {'schema_version', 'protocol_id', 'output_root', 'closure_root',
        'recipe_request_sha256', 'report_sha256', 'registration_sha256', 'verification_sha256',
        'benchmark_config', 'test_exposure', 'seeds', 'required_arms', 'retained_ab_controls',
        'official_test_authorized', 'training_authorized'}
    if set(spec) != keys or type(spec['schema_version']) is not int or spec['schema_version'] != 1:
        raise ValueError('Complete external protocol specification required')
    if (spec['seeds'] != SEEDS or spec['required_arms'] != REQUIRED
            or spec['retained_ab_controls'] != RETAINED
            or spec['official_test_authorized'] is not False or spec['training_authorized'] is not False):
        raise ValueError('Preserve the complete required/control roster and separate execution gates')
    if not re.fullmatch('[a-z][a-z0-9_]*', spec['protocol_id']):
        raise ValueError('Confined protocol ID required')
    for key in ('recipe_request_sha256', 'report_sha256', 'registration_sha256', 'verification_sha256'):
        if not re.fullmatch('[0-9a-f]{64}', spec[key]): raise ValueError('Explicit reviewed evidence SHA required')
    exposure = spec['test_exposure']
    if (set(exposure) != {'status', 'researcher', 'declaration_date', 'statement'}
            or exposure['status'] not in ('not_inspected_declared', 'previously_inspected', 'unknown')
            or any(not isinstance(exposure[k], str) or not exposure[k].strip()
                   for k in ('researcher', 'declaration_date', 'statement'))):
        raise ValueError('Record the researcher test-exposure declaration without assuming independence')
    target, parent = output(spec).resolve(), project_path(spec['closure_root']).resolve()
    intended = (ROOT/'outputs/experiments/mm_health/diverge_v2').resolve()
    if (target == intended or not target.is_relative_to(intended) or target == parent
            or target.is_relative_to(parent) or parent.is_relative_to(target)):
        raise ValueError('External outputs must use a separate MM-Health protocol namespace')
    benchmark(spec)
    return spec


def output(spec):
    return project_path(spec['output_root'])/spec['protocol_id']


def benchmark(spec):
    # Configuration parsing only: no data/image/tokenizer access.
    from bmrga.utils.config import read_config
    cfg = read_config(project_path(spec['benchmark_config']))
    data = cfg['data']
    if (data['dataset'] != 'mm_health' or data['split_protocol'] != 'clean_exact_pairs_v1'
            or data['raw_label_mapping'] != {'0': 'unreliable', '1': 'reliable'}
            or data['labels'] != ['reliable', 'unreliable'] or data['positive_label'] != 1
            or data['required_splits'] != ['train', 'validation', 'test'] or data['test_splits'] != ['test']
            or data['max_samples_per_split'] is not None or data['text_variant'] != 'original'
            or data['image_variant'] != 'original' or data['image_index'] != 0
            or not data['reject_cross_split_duplicates'] or not data['reject_cross_split_source_ids']):
        raise ValueError('Preserve the original full clean MM-Health binary/pair/group contract')
    return cfg


def variants(candidate=EXPECTED_PR):
    # Do not alias the scalar head with the stronger direct-logit feature head.
    return {'PR': copy.deepcopy(candidate),
        'V1_INDEPENDENT': {**candidate, 'kind': 'legacy_independent'},
        'STATIC': {**candidate, 'kind': 'static'},
        'EVIDENCE_ONLY': {**candidate, 'kind': 'evidence_only', 'transfer': 'none'},
        'AFFINE': {**candidate, 'objective': 'affine_class'},
        'LOCAL': {**candidate, 'transfer': 'none'},
        'DIRECT_LOGIT': {**candidate, 'kind': 'direct_logit'},
        'FIXED': {**candidate, 'transfer': 'fixed'},
        'SCALAR': {**candidate, 'kind': 'scalar'},
        'GATE': {**candidate, 'kind': 'metric_gate'}}


def plan(spec):
    arms = variants()
    return {'kind': 'external_protocol_roster_proposal', 'protocol_id': spec['protocol_id'],
        'benchmark': 'mm_health', 'required_models': len(REQUIRED)*len(SEEDS),
        'retained_additional_models': len(RETAINED)*len(SEEDS), 'proposed_fresh_models': len(arms)*len(SEEDS),
        'seeds': SEEDS, 'arms': list(arms), 'historical_weights_reused': False,
        'test_exposure': spec['test_exposure'], 'output_root': str(output(spec)),
        'training_dispatched': False, 'official_test_opened': False,
        'phase_c_execution_authorized': False, 'scope': 'protocol preparation only'}


def _source_files(source):
    if 'pts1_source' in source:
        # The nested parent numerical digests cover core files beyond the direct
        # closure inventory. Recompute them, without opening experimental data.
        from diverge_closure.protocol import load as closure_load, source_identity
        spec, _, _, _ = closure_load('config/diverge_closure.yaml')
        if source_identity(spec) != source:
            raise ValueError('Locked A/B source changed, including nested numerical dependencies')
    files = {}
    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == 'files' and isinstance(child, dict):
                    for name, expected in child.items():
                        if not isinstance(expected, str) or not re.fullmatch('[0-9a-f]{64}', expected):
                            raise ValueError('Invalid parent source inventory')
                        if name in files and files[name] != expected:
                            raise ValueError('Conflicting parent source inventories')
                        files[name] = expected
                elif isinstance(child, (dict, list)): walk(child)
        elif isinstance(value, list):
            for child in value: walk(child)
    walk(source)
    if not files: raise ValueError('Complete retained source inventory required')
    for name, expected in files.items():
        path = regular_path(ROOT/name, ROOT)
        if file_hash(path) != expected: raise ValueError('Locked A/B source changed: '+name)
    return files


def parent_evidence(spec):
    folder = project_path(spec['closure_root'])
    records = {name: read_sealed(regular_path(folder/name, folder)) for name in PARENT_NAMES}
    lock, req, reg = (records[k] for k in PARENT_NAMES[:3])
    report, verification = records['reports/summary.json'], records['verification/receipt.json']
    expected = [('recipe_request_sha256', req), ('report_sha256', report),
                ('registration_sha256', reg), ('verification_sha256', verification)]
    if any(spec[key] != record['sha256'] for key, record in expected):
        raise ValueError('External proposal requires the exact reviewed A/B evidence')
    if (lock.get('kind') != 'geometric_value_native_recipe_lock' or lock.get('approved') is not True
            or lock.get('phase_c_authorized') is not False or lock.get('official_test_authorized') is not False
            or lock.get('unqualified_matching_or_numerical_cases_not_overridden') is not True
            or lock.get('strict_geometry_specific_superiority_established') is not False
            or lock['request'] != req or lock['candidate']['arm'] != 'PR'
            or req['recommendation'] != 'PR' or lock['candidate']['variant'] != EXPECTED_PR
            or lock['candidate'] not in req['candidates'] or lock['solver_steps'] != 10
            or req['registration_sha256'] != reg['sha256'] or req['report_sha256'] != report['sha256']
            or req['verification_sha256'] != verification['sha256']
            or req['audit_used_for_recommendation'] is not False or req['selection_role'] != 'development'
            or lock['source'] != reg['source'] or lock['training'] != reg['training']
            or lock['training'] != reg['expanded_model_config']['training']
            or lock['selection'] != reg['expanded_model_config']['selection']
            or lock['role_allocation_sha256'] != reg['roles_sha256']
            or report['verification_sha256'] != verification['sha256']
            or verification['registration_sha256'] != reg['sha256']
            or verification['raw_outputs_verified'] is not True
            or verification['matching_failures_preserved'] is not True
            or verification['acceptance_criteria_weakened'] is not False):
        raise ValueError('Native PR lock, provenance or non-overriding qualification scope differs')
    for name in ('matched_controls_qualified', 'matched_controls_required', 'derivative_failures'):
        if req[name] != report[name] or req[name] != verification[name]:
            raise ValueError('Carry actual A/B qualification counts without rewriting failures')
    if req['numerical_unqualified'] != verification['unqualified_references']:
        raise ValueError('Numerical qualification count differs')
    source_files = _source_files(lock['source'])
    return records, source_files


def own_source(spec):
    paths = [*ROOT.glob('src/diverge_confirmatory/*.py'), ROOT/'tools/diverge_confirmatory.py',
             project_path('config/diverge_confirmatory.yaml'), *ROOT.glob('config/diverge_confirmatory_jobs/*.yaml')]
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(set(paths))}


def proposal(spec, records):
    lock, reg = records['recipe_lock.json'], records['registration.json']
    req = records['recipe_request.json']; cfg = reg['expanded_model_config']
    bcfg = benchmark(spec); arms = variants(lock['candidate']['variant'])
    roles = copy.deepcopy(cfg['roles']); roles['source_ids_authoritative'] = True
    return sealed({'kind': 'prospective_external_protocol_draft', 'specification': spec,
        'parent_recipe_lock_sha256': lock['sha256'],
        'parent_evidence': {name: record['sha256'] for name, record in records.items()},
        'source': own_source(spec), 'candidate': lock['candidate'], 'solver_steps': lock['solver_steps'],
        'candidate_model_config': cfg, 'benchmark_data_contract': bcfg['data'],
        'encoder_contract': reg['reference_model_config'], 'runtime': reg['reference_training_config'],
        'training': lock['training'], 'role_policy': roles,
        'model_config_scope': 'parent recipe; replace benchmark data and experiment namespace; no recipe retuning',
        'arms': arms, 'seeds': SEEDS,
        'runs': [{'arm': arm, 'seed': seed, 'run_id': f'{arm}__seed_{seed}', 'variant': variant,
                  'origin': 'fresh_mm_health_training', 'reference_run_id': None if arm == 'PR' else f'PR__seed_{seed}'}
                 for seed in SEEDS for arm, variant in arms.items()],
        'proposed_fresh_models': 50, 'minimum_original_required_models': 35,
        'primary_contrasts': [['PR', arm] for arm in PRIMARY_CONTROLS],
        'secondary_contrasts': [['PR', arm] for arm in RETAINED],
        'roster_reason': 'original seven required external arms plus FIXED/SCALAR/GATE retained from A/B',
        'score_head_definitions': {'DIRECT_LOGIT': 'MLP on existing full control features',
            'SCALAR': 'MLP on fused base margin and modality disagreement; not a capacity-matched alias'},
        'primary_estimand': 'official clean test macro-F1; paired training-seed differences',
        'secondary_estimands': ['AUROC', 'NLL', 'binary Brier', 'top-label ECE',
            'predeclared stress view; same frozen model/threshold', 'base-to-adapted WC/CW and net gain'],
        'selection': {'recipe_search': False, 'checkpoint_and_threshold_roles': 'MM-Health official train role partition only',
            'panels': {'seed': 2026, 'epoch': 0, 'views': ['clean', 'stress']},
            'official_validation': 'separate diagnostic only; never revise the locked recipe',
            'official_test': 'no fitting, threshold/matching search or cohort selection'},
        'matching': {'relative_tolerance': cfg['diagnostics']['matching_relative_tolerance'],
            'absolute_floor': cfg['diagnostics']['matching_absolute_floor'],
            'maximum_scale': cfg['diagnostics']['matching_maximum_scale'],
            'iterations': cfg['diagnostics']['matching_iterations'],
            'fit_role': 'MM-Health train development role; label-blind',
            'geometry_criteria': ['weight_mae', 'anchor_l2', 'logit_l2'],
            'score_only_criteria': ['logit_l2'], 'capacity_matching_claimed': False,
            'no_magnitude_match_claim': ['V1_INDEPENDENT', 'STATIC', 'EVIDENCE_ONLY'],
            'failure_policy': 'retain native and attempted-matched results; no strict matched claim on failure'},
        'numerical_reference': cfg['reference'],
        'derivative_and_parity_policy': {name: cfg['phase_b'][name]
            for name in ['parity', 'verification', 'numerical_sampling']},
        'statistics': {**cfg['statistics'], 'primary_family': ['PR-'+a for a in PRIMARY_CONTROLS],
            'secondary_family': ['PR-'+a for a in RETAINED],
            'paired_seed_interval': '95% paired t interval with assumptions and exact two-sided sign-flip sensitivity',
            'multiple_comparisons': 'Holm within each predeclared family; retain missing/ineligible comparisons',
            'minimum_two_sided_exact_p_five_seeds': .0625,
            'replicate_unit': 'training seed; not sample, view or split',
            'no_significance_or_equivalence_automatic': True},
        'retention': {'delete_best_and_last_after': 'verified final inference bundle and parity; preserve unfinished dependencies',
            'retain_inference_bundles_until': 'matching, numerics, test, diagnostics, verification and results-only report complete',
            'retire_unneeded_inference_bundles_after': 'explicit reviewed retirement receipt; retain final candidate and required references',
            'preserve_all_small_scientific_artifacts': True},
        'parent_qualification_limits': {'matched_controls_qualified': req['matched_controls_qualified'],
            'matched_controls_required': req['matched_controls_required'],
            'unqualified_controls_retained': req['matched_controls_required']-req['matched_controls_qualified'],
            'numerical_unqualified': req['numerical_unqualified'],
            'historical_earlier_failures_not_repaired_by_this_protocol': True},
        'execution_gates': ['review/lock external design and concrete training budget',
            'prepared full MM-Health schema/labels/cleaning provenance',
            'source/group/pair leakage audit and frozen train role allocation',
            'Vast environment, pinned encoder cache, disk and execution-controller validation',
            'fresh cohort training approval and per-run bundle/parity/selection qualification',
            'MM-Health numerical references and matching qualifications',
            'separate researcher test authorization binding all eligible snapshots',
            'complete raw-output verification and claim eligibility report'],
        'data_membership_bound': False, 'test_independence': 'researcher declared; actual grouping and exposure checks pending',
        'execution_controller_validated': False, 'training_authorized': False, 'official_test_authorized': False,
        'phase_c_execution_authorized': False, 'REMOTE_EXPERIMENT_VERIFIED': False,
        'no_test_records_read': True, 'no_training_dispatched': True})


def _markdown(doc):
    lines = ['# MM-Health external protocol draft', '',
        'Scope: prospective design only. No training or test authorization.', '',
        f"Native recipe lock: `{doc['parent_recipe_lock_sha256']}`.",
        'PR: vision recipient, anchor objective, directed utility, coupling off, 10 steps, original J1 curriculum.', '',
        '**Budget proposal: 50 fresh models, 10 arms × 5 seeds [7,13,42,44,46].**',
        'The original required minimum is 35 models. FIXED/SCALAR/GATE add 15 to retain the A/B controls.',
        'DIRECT_LOGIT and SCALAR have different input features; neither is silently substituted for the other.', '',
        '| Arm | Kind | Objective | Transfer |', '|---|---|---|---|']
    for arm in REQUIRED+RETAINED:
        value = doc['arms'][arm]
        lines.append(f"| {arm} | {value['kind']} | {value['objective']} | {value['transfer']} |")
    lines += ['', 'Fit/checkpoint/threshold decisions use only MM-Health train roles. The locked recipe is not searched.',
        'Official validation is a separate diagnostic; official test is accessed only after its own authorization.',
        'Primary: official clean test MF1. Stress, AUROC, NLL, Brier, ECE and correction/harm are prespecified secondary outputs.',
        'Primary family: PR versus the six original required controls. Secondary family: PR versus FIXED/SCALAR/GATE.',
        'Keep paired seed uncertainty, original alpha/tolerances and Holm families. Five seeds have minimum exact two-sided p=0.0625.',
        'A nonsignificant result is not equivalence; additional seeds are not chosen after test outcomes.', '',
        'Raw labels: 0=unreliable, 1=reliable; internal labels: reliable=0, unreliable=1.',
        'Use clean_exact_pairs_v1 and original text/image variants; preserve cleaning exclusions and original source grouping.',
        'This is target-benchmark retraining, not zero-shot transfer.', '',
        f"A/B matching: {doc['parent_qualification_limits']['matched_controls_qualified']}/20 qualified; failures remain binding.",
        'Fresh target-benchmark matching is required for matched claims. Do not loosen tolerances or fit scales on test.',
        'Retire optimizer best/last only after verified bundle handoff. Keep bundles required for matching/evaluation until dependent outputs are verified.', '',
        '## Gates before experimental execution', '']
    lines += [f'{i}. {value}.' for i, value in enumerate(doc['execution_gates'], 1)]
    lines += ['', '**This handoff is not a completed/authorized Phase C experiment.**',
        'Dataset membership and actual execution-controller validation remain pending. Test exposure is a researcher declaration, not an inferred guarantee.', '']
    return '\n'.join(lines)


def prepare(spec):
    records, source_files = parent_evidence(spec)
    doc = proposal(spec, records); folder = output(spec)
    write_immutable(folder/'protocol_draft.json', doc)
    for name, value in records.items(): write_immutable(folder/'parent'/name, value)
    text_path = folder/'protocol.md'; encoded = _markdown(doc).encode('utf-8')
    if text_path.exists() and text_path.read_bytes() != encoded:
        raise ValueError('Immutable protocol text differs')
    text_path.write_bytes(encoded)
    files = {name: file_hash(folder/name) for name in ['protocol_draft.json', 'protocol.md',
             *['parent/'+name for name in PARENT_NAMES]]}
    receipt = sealed({'kind': 'external_protocol_preparation_receipt', 'protocol_sha256': doc['sha256'],
        'files': files, 'parent_source_files_checked': len(source_files), 'source': own_source(spec),
        'LOCAL_IMPLEMENTATION_READY': True, 'protocol_preparation_complete': True,
        'REMOTE_EXPERIMENT_VERIFIED': False, 'phase_c_execution_authorized': False,
        'training_dispatched': False, 'official_test_opened': False})
    write_immutable(folder/'preparation_receipt.json', receipt)
    return {**receipt, 'directory': str(folder), 'proposed_fresh_models': doc['proposed_fresh_models']}


def verify(spec):
    records, source_files = parent_evidence(spec); folder = output(spec)
    receipt = read_sealed(folder/'preparation_receipt.json'); doc = read_sealed(folder/'protocol_draft.json')
    if doc != proposal(spec, records) or receipt['source'] != own_source(spec) or receipt['protocol_sha256'] != doc['sha256']:
        raise ValueError('Protocol source, recipe or specification changed')
    expected = {'protocol_draft.json', 'protocol.md', *['parent/'+name for name in PARENT_NAMES]}
    if (set(receipt['files']) != expected or receipt['parent_source_files_checked'] != len(source_files)
            or (folder/'protocol.md').read_bytes() != _markdown(doc).encode('utf-8')):
        raise ValueError('Complete protocol artifact inventory and unchanged narrative required')
    for name, expected in receipt['files'].items():
        if file_hash(regular_path(folder/name, folder)) != expected: raise ValueError('Protocol artifact changed: '+name)
    return {'status': 'protocol_preparation_verified', 'protocol_sha256': doc['sha256'],
        'parent_source_files_checked': len(source_files), 'proposed_fresh_models': 50,
        'phase_c_execution_authorized': False, 'REMOTE_EXPERIMENT_VERIFIED': False,
        'training_dispatched': False, 'official_test_opened': False}


def export(spec):
    verified = verify(spec); folder = output(spec)
    receipt = read_sealed(folder/'preparation_receipt.json')
    files = {**receipt['files'], 'preparation_receipt.json': file_hash(folder/'preparation_receipt.json')}
    # Explicit allowlist: this archive never traverses a training/results directory.
    target = folder/'exports/mm_health_protocol_only.zip'; target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.zip.tmp')
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for name, expected in sorted(files.items()):
                path = regular_path(folder/name, folder)
                if path.suffix not in ('.json', '.md') or file_hash(path) != expected:
                    raise ValueError('Only verified small protocol metadata belongs in this export')
                z.write(path, 'mm_health_protocol_only/'+name)
            z.writestr('mm_health_protocol_only/inventory.json', json.dumps(sealed({'files': files}), indent=2))
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    result = {**verified, 'zip': str(target), 'sha256_zip': file_hash(target), 'bytes': target.stat().st_size,
        'checkpoints_included': False, 'training_directories_included': False}
    write_json(folder/'exports/protocol_export.json', result)
    return result
