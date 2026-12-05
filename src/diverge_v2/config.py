"""Strict v2 schema layered over unchanged, validated v1 data/runtime adapters."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import re

from bmrga.utils.config import read_config
from tools.diverge_core.common import ROOT, read_yaml, project_path

SEEDS = [7, 13, 42, 44, 46]

SCHEMA = {
 'geometry': 'dim classes prototypes rank temperature metric_epsilon base_weight_init base_weight_offset prototype_init_std proximal radius omega anchor_mix coupling_maximum screening_coupling coupling_normalization_floor',
 'evidence': 'hidden car_hidden utility_hidden control_hidden anchor_temperature teacher_temperature minimum_class_support',
 'transfer': 'policy fixed_gate maximum_gate utility_scale utility_reference_gate utility_clip',
 'dynamic': 'policy radius_min radius_max proximal_min proximal_max',
 'solver': 'steps policy initial_step growth safety contraction armijo max_backtracks roundoff_factor curvature_floor tolerance residual_eta adaptive_stopping',
 'reference': 'max_iterations max_line_search function_tolerance gradient_tolerance qualification_tolerance box_tolerance objective_relative_tolerance residual_eta nonconvex_start_fractions',
 'training': 'stages auxiliary_epochs auxiliary_lr refit_cadence loss utility_huber_delta runtime_overrides',
 'roles': 'seed fractions calibration_A_fraction auxiliary_views source_id_fields source_ids_authoritative minimum_class_groups_per_role near_duplicate_text_similarity near_duplicate_image_hamming near_duplicate_bucket_limit',
 'calibration': 'minimum_samples minimum_variance max_iterations fit_tolerance temperature_min temperature_max log_slope_min log_slope_max intercept_limit utility_slope_max utility_intercept_limit utility_enabled probe_regularization probe_max_iterations',
 'degradation': 'train_enabled brightness blur_radius stress_brightness stress_blur_radius text_policy label_policy',
 'selection': 'external_recipe_lock views tie_tolerance eligible_arms order minimum_meaningful_delta test_status',
 'execution': 'require_cuda continue_on_error official_test_after_run minimum_free_gib maximum_development_trials explicitly_registered_trials',
 'diagnostics': 'enabled detailed_arms max_cached_samples spectrum_tolerance reference_samples solver_steps donor_shuffle_seed matching_relative_tolerance matching_absolute_floor matching_maximum_scale matching_iterations probability_bins utility_bins',
 'statistics': 'confidence alpha primary_core_controls primary_external_controls bootstrap_iterations bootstrap_seed',
 'retention': 'enabled keep_best_arms require_diagnostics_before_retirement keep_stage_parents_until_handoff',
}


def merge(base, override):
    result = copy.deepcopy(base)
    for name, value in override.items():
        result[name] = merge(result[name], value) if isinstance(value, dict) and isinstance(result.get(name), dict) else copy.deepcopy(value)
    return result


def _load(path, seen):
    path = project_path(path).resolve()
    if path in seen:raise ValueError('Cyclic v2 YAML inheritance')
    seen.add(path);value = read_yaml(path)
    parent = value.pop('extends', None)
    return merge(_load(parent, seen), value) if parent else value


def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected.split()):
        raise ValueError('Incomplete/unknown v2 fields at ' + name)


def _number(value, name, lower=None, upper=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Finite number required at ' + name)
    if positive and value <= 0 or lower is not None and value < lower or upper is not None and value > upper:
        raise ValueError('Out-of-range v2 setting ' + name)


def validate(cfg, base, *, smoke=False):
    expected = set(SCHEMA) | set('schema_version mechanism reference_config protocol_id output_root historical_v1_report seeds development_seeds'.split())
    if 'phase_b' in cfg:expected.add('phase_b')
    if set(cfg) != expected or cfg['schema_version'] != 2 or cfg['mechanism'] != 'diverge_v2':
        raise ValueError('Explicit separate diverge_v2 schema is required')
    if not re.fullmatch('[a-z][a-z0-9_]*', cfg['protocol_id']):raise ValueError('Unsafe v2 protocol ID')
    if not project_path(cfg['output_root']).resolve().is_relative_to((ROOT/'outputs/experiments'/base['data']['dataset']/'diverge_v2').resolve()):
        if not smoke:raise ValueError('V2 outputs must use the separate dataset/diverge_v2 namespace')
    if cfg['seeds'] != SEEDS or cfg['development_seeds'] != [7, 42]:
        raise ValueError('Preserve the declared core and development seed rosters')
    for name, names in SCHEMA.items():_keys(cfg[name], names, name)
    g = cfg['geometry']
    for name in ('dim', 'classes', 'prototypes', 'rank'):
        if type(g[name]) is not int:raise ValueError('Geometry dimensions are integers')
    if not (g['dim']>=2 and 2<=g['classes']<=4 and 1<=g['prototypes']<=16 and 1<=g['rank']<=g['dim']):
        raise ValueError('Invalid prototype geometry dimensions')
    if not smoke and (g['dim'],g['classes'],g['prototypes'],g['rank']) != (256,2,3,16):
        raise ValueError('Initial production encoder/prototype dimensions are locked')
    for name in ('temperature','metric_epsilon','base_weight_offset','prototype_init_std','proximal','coupling_normalization_floor'):
        _number(g[name], 'geometry.'+name, positive=True)
    for name in ('radius','omega','coupling_maximum'):_number(g[name], 'geometry.'+name, lower=0)
    _number(g['anchor_mix'],'anchor_mix',0,1)
    if cfg['transfer']['policy'] not in ('none','fixed','directed'):raise ValueError('Unknown transfer policy')
    for key in ('fixed_gate','maximum_gate','utility_reference_gate'):_number(cfg['transfer'][key],key,0,1)
    for key in ('utility_scale','utility_clip'):_number(cfg['transfer'][key],key,positive=True)
    if cfg['dynamic']['policy'] not in ('fixed','radius','cost','both'):raise ValueError('Unknown dynamic budget policy')
    for key in ('radius_min','radius_max','proximal_min','proximal_max'):_number(cfg['dynamic'][key],key,positive=True)
    if cfg['dynamic']['radius_min']>cfg['dynamic']['radius_max'] or cfg['dynamic']['proximal_min']>cfg['dynamic']['proximal_max']:
        raise ValueError('Dynamic intervals are inverted')
    solver = cfg['solver']
    if solver['policy'] not in ('safe_fixed','backtracking') or type(solver['steps']) is not int or solver['steps']<0:
        raise ValueError('Invalid differentiable solver policy')
    for key in ('initial_step','growth','safety','contraction','armijo','curvature_floor','tolerance','residual_eta'):_number(solver[key],key,positive=True)
    if not 0<solver['safety']<=1 or not 0<solver['contraction']<1 or not 0<solver['armijo']<1:
        raise ValueError('Invalid solver sufficient-decrease constants')
    if type(solver['max_backtracks']) is not int or solver['max_backtracks']<1:raise ValueError('Require bounded backtracking')
    for name in ('base','evidence','joint'):
        _keys(cfg['training']['stages'][name], 'epochs encoder_lr head_lr', name)
        stage=cfg['training']['stages'][name]
        if type(stage['epochs']) is not int or stage['epochs']<1:raise ValueError('Positive stage epoch cap required')
        for key in ('encoder_lr','head_lr'):_number(stage[key],key,positive=True)
    _keys(cfg['training']['loss'],'base modality local_class anchor nonharm','loss')
    for key,value in cfg['training']['loss'].items():_number(value,'loss.'+key,lower=0)
    if cfg['training']['refit_cadence']!=1:raise ValueError('Initial protocol requires refit at every epoch boundary')
    roles=cfg['roles'];_keys(roles['fractions'],'fit reliability_fit calibration development','roles.fractions')
    for key,value in roles['fractions'].items():_number(value,key,positive=True)
    if abs(sum(roles['fractions'].values())-1)>1e-10:raise ValueError('Role fractions must sum to one')
    _number(roles['calibration_A_fraction'],'calibration_A_fraction',positive=True,upper=1)
    if roles['calibration_A_fraction']==1:raise ValueError('Calibration B must be separate and nonempty')
    if cfg['selection']['views']!=['clean','stress'] or cfg['selection']['order']!=['mean_macro_f1','worst_view_macro_f1','lower_solver_steps','arm_id']:
        raise ValueError('Development estimand and tie ordering are prespecified')
    if cfg['execution']['official_test_after_run'] is not False:raise ValueError('Official test evaluation is a separate explicit action')
    if base['data']['dataset'] not in ('mirage_news','mm_health'):raise ValueError('Unsupported v2 benchmark')
    if base['data']['dataset']=='mm_health' and (base['data']['split_protocol']!='clean_exact_pairs_v1' or
            base['data']['labels']!=['reliable','unreliable'] or base['data']['raw_label_mapping']!={'0':'unreliable','1':'reliable'}):
        raise ValueError('MM-Health clean original-pair label contract changed')
    if not smoke and base['data']['max_samples_per_split'] is not None:raise ValueError('Production cannot select a smoke subset')
    if base['training']['early_stopping']['mode']!='max' or base['training']['early_stopping']['metric']!='macro_f1':
        raise ValueError('V2 stopping maximizes the registered clean/stress mean macro F1')
    from bmrga.engine.metrics import validate_threshold_settings
    validate_threshold_settings(base['training']['threshold'])
    if base['training']['threshold']['objective']!='macro_f1':raise ValueError('V2 threshold objective must match development macro F1')
    for section,fields in {
        'evidence':'hidden car_hidden utility_hidden control_hidden minimum_class_support',
        'reference':'max_iterations max_line_search',
        'training':'auxiliary_epochs',
        'roles':'seed minimum_class_groups_per_role near_duplicate_image_hamming near_duplicate_bucket_limit',
        'calibration':'minimum_samples max_iterations probe_max_iterations',
        'execution':'maximum_development_trials',
        'diagnostics':'max_cached_samples reference_samples donor_shuffle_seed matching_iterations probability_bins',
        'statistics':'bootstrap_iterations bootstrap_seed'}.items():
        for field in fields.split():
            value=cfg[section][field]
            if type(value) is not int or value<(0 if field in ('seed','donor_shuffle_seed','bootstrap_seed','near_duplicate_image_hamming') else 1):
                raise ValueError('Invalid integer '+section+'.'+field)
    for section,fields in {
        'evidence':'anchor_temperature teacher_temperature',
        'reference':'function_tolerance gradient_tolerance qualification_tolerance box_tolerance objective_relative_tolerance residual_eta',
        'training':'auxiliary_lr utility_huber_delta',
        'calibration':'minimum_variance fit_tolerance temperature_min temperature_max intercept_limit utility_slope_max utility_intercept_limit probe_regularization',
        'diagnostics':'spectrum_tolerance matching_relative_tolerance matching_absolute_floor matching_maximum_scale',
        'execution':'minimum_free_gib'}.items():
        for field in fields.split():_number(cfg[section][field],section+'.'+field,positive=True)
    for section,fields in {'solver':'adaptive_stopping','roles':'source_ids_authoritative',
        'calibration':'utility_enabled','degradation':'train_enabled','execution':'require_cuda continue_on_error',
        'diagnostics':'enabled','retention':'enabled require_diagnostics_before_retirement keep_stage_parents_until_handoff'}.items():
        for field in fields.split():
            if type(cfg[section][field]) is not bool:raise ValueError('Boolean required at '+section+'.'+field)
    for field in ('brightness','stress_brightness'):_number(cfg['degradation'][field],field,0,1)
    for field in ('blur_radius','stress_blur_radius'):_number(cfg['degradation'][field],field,lower=0)
    if cfg['degradation']['text_policy']!='identity':raise ValueError('Only the declared identity text view is implemented')
    if cfg['roles']['auxiliary_views'] not in (['clean'],['clean','stress']):raise ValueError('Unknown held-out auxiliary view policy')
    _number(roles['near_duplicate_text_similarity'],'near_duplicate_text_similarity',0,1)
    _number(cfg['statistics']['confidence'],'confidence',positive=True,upper=1)
    _number(cfg['statistics']['alpha'],'alpha',positive=True,upper=1)
    if cfg['statistics']['confidence']>=1 or cfg['statistics']['alpha']>=1:raise ValueError('Probability interval endpoints are excluded')
    if cfg['calibration']['temperature_min']>=cfg['calibration']['temperature_max'] or cfg['calibration']['log_slope_min']>=cfg['calibration']['log_slope_max']:
        raise ValueError('Calibration bounds inverted')
    for field in ('log_slope_min','log_slope_max'):_number(cfg['calibration'][field],field)
    for field in ('base_weight_init','screening_coupling'):_number(g[field],field,lower=0)
    _number(solver['roundoff_factor'],'roundoff_factor',lower=0)
    if solver['growth']<1:raise ValueError('Backtracking growth must be at least one')
    for fraction in cfg['reference']['nonconvex_start_fractions']:_number(fraction,'nonconvex_start_fraction',0,1)
    for field in ('tie_tolerance','minimum_meaningful_delta'):_number(cfg['selection'][field],field,lower=0)
    if not cfg['diagnostics']['enabled']:raise ValueError('Required v2 diagnostics cannot be disabled')
    for field in ('solver_steps','utility_bins'):
        values=cfg['diagnostics'][field]
        if not isinstance(values,list) or not values or values!=sorted(set(values)):raise ValueError('Sorted unique diagnostic grid required')
        for value in values:_number(value,field,lower=0 if field=='solver_steps' else None)
        if field=='solver_steps' and any(type(value) is not int for value in values):raise ValueError('Solver sweep budgets must be integers')
    allowed_runtime=set(base['training'])-{'curriculum','checkpoint','auxiliary_losses','history_file','validation_predictions_file'}
    if set(cfg['training']['runtime_overrides'])-allowed_runtime:raise ValueError('Unknown or protocol-owned runtime override')
    from .model import principal_variant
    kinds={'geometry','static','evidence_only','direct_logit','metric_gate','bias','scalar','legacy_full','legacy_independent'}
    for trial in cfg['execution']['explicitly_registered_trials']:
        if set(trial)!={'id','overrides'} or not re.fullmatch('A[0-9]+',str(trial['id'])):raise ValueError('Unsafe development trial ID')
        variant=merge(principal_variant(cfg),trial['overrides'])
        if set(variant)!=set(principal_variant(cfg)) or variant['kind'] not in kinds or variant['objective'] not in ('anchor','affine_class','exact_class'):
            raise ValueError('Unknown explicit numerical recipe')
        if variant['coupling'] not in ('none','constant','conditional') or variant['transfer'] not in ('none','fixed','directed') or variant['dynamic'] not in ('fixed','radius','cost','both'):
            raise ValueError('Unknown explicit policy')
        _number(variant['anchor_mix'],'trial.anchor_mix',0,1)
        _number(variant['coupling_maximum'],'trial.coupling',lower=0);_number(variant['nonharm'],'trial.nonharm',lower=0)
        if type(variant['degraded']) is not bool:raise ValueError('Explicit view policy must be boolean')
    if 'phase_b' in cfg:
        p=cfg['phase_b']
        _keys(p,'schema_version literal_target_mass historical_results historical_checkpoints historical_config development_approval selection_approval evaluation_approval propose_b11 extra_controls parity numerical_sampling verification retention runtime_measurement split_domains','phase_b')
        if p['schema_version']!=1 or p['literal_target_mass'] is not True or base['data']['dataset']!='mirage_news':
            raise ValueError('Phase B is an explicit versioned MiRAGeNews precision-repair protocol')
        if cfg['protocol_id']=='prototype_resolved_initial':raise ValueError('Historical Phase A namespace is read-only')
        if cfg['retention']['enabled']:raise ValueError('Phase B uses approved bundle retention, not legacy automatic deletion')
        for name in ('historical_results','historical_checkpoints','historical_config','development_approval','selection_approval','evaluation_approval'):
            if not isinstance(p[name],str) or not p[name].strip():raise ValueError('Phase B path required: '+name)
        if type(p['propose_b11']) is not bool or not isinstance(p['extra_controls'],list):raise ValueError('Explicit proposed Phase B control roster required')
        if set(p['extra_controls'])-{'constant_coupling','uniform_reliability','no_utility_loss','fixed_budget'}:raise ValueError('Unknown optional Phase B control')
        if len(p['extra_controls'])!=len(set(p['extra_controls'])):raise ValueError('Duplicate optional control')
        _keys(p['parity'],'fp32_atol fp32_rtol amp_atol amp_rtol boundary_distance view_policy','phase_b.parity')
        for name in ('fp32_atol','fp32_rtol','amp_atol','amp_rtol','boundary_distance'):_number(p['parity'][name],name,positive=True)
        if p['parity']['view_policy']!='selected_epoch':raise ValueError('Canonical diagnostics must replay the selected view epoch')
        _keys(p['numerical_sampling'],'policy seed','phase_b.numerical_sampling')
        if p['numerical_sampling']['policy']!='label_blind_hash' or type(p['numerical_sampling']['seed']) is not int:raise ValueError('Label-blind numerical sampling required')
        _keys(p['verification'],'finite_difference_step gradient_atol gradient_rtol hessian_atol hessian_rtol','phase_b.verification')
        for name,value in p['verification'].items():_number(value,'phase_b.verification.'+name,positive=True)
        _keys(p['retention'],'compact_completed delete_resume_states archive_root require_report_before_bundle_retirement preserve_arms','phase_b.retention')
        for name in ('compact_completed','delete_resume_states','require_report_before_bundle_retirement'):
            if type(p['retention'][name]) is not bool:raise ValueError('Explicit bundle retention boolean required')
        if p['retention']['archive_root'] is not None and not isinstance(p['retention']['archive_root'],str):raise ValueError('Archive path must be explicitly configured')
        _keys(p['runtime_measurement'],'head_warmup_forwards synchronize_cuda','phase_b.runtime_measurement')
        if type(p['runtime_measurement']['head_warmup_forwards']) is not int or p['runtime_measurement']['head_warmup_forwards']<0:raise ValueError('Nonnegative head warmup count required')
        if type(p['runtime_measurement']['synchronize_cuda']) is not bool:raise ValueError('Explicit timing synchronization policy required')
        if set(p['split_domains'])!=set(base['data']['test_splits']):raise ValueError('Phase B domain metadata must cover the five official splits')
        for name,value in p['split_domains'].items():
            _keys(value,'domain source generator_condition','phase_b.split_domains.'+name)
        if [name for name,value in p['split_domains'].items() if value['domain']=='ID']!=[base['data']['test_splits'][0]]:
            raise ValueError('Official ID/OOD mapping changed')
    return cfg


def load(path, *, smoke=False):
    cfg = _load(path, set());base = read_config(cfg['reference_config'])
    if set(cfg['training']['runtime_overrides'])-set(base['training']):raise ValueError('Unknown reference runtime setting')
    base['training'].update(cfg['training']['runtime_overrides'])
    validate(cfg, base, smoke=smoke)
    return cfg, base
