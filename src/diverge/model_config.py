"""Geometry, curriculum, calibration and numerical contracts."""
from __future__ import annotations

import math

from diverge.config import is_clean_mm_protocol

MODEL_FIELDS = {
    'geometry': 'dim classes prototypes rank temperature metric_epsilon base_weight_init base_weight_offset prototype_init_std proximal radius omega anchor_mix coupling_maximum screening_coupling coupling_normalization_floor',
    'evidence': 'hidden car_hidden utility_hidden control_hidden anchor_temperature teacher_temperature minimum_class_support',
    'transfer': 'policy fixed_gate maximum_gate utility_scale utility_reference_gate utility_clip',
    'dynamic': 'policy radius_min radius_max proximal_min proximal_max',
    'solver': 'steps policy initial_step growth safety contraction armijo max_backtracks roundoff_factor curvature_floor tolerance residual_eta adaptive_stopping',
    'reference': 'max_iterations max_line_search function_tolerance gradient_tolerance qualification_tolerance box_tolerance objective_relative_tolerance residual_eta nonconvex_start_fractions',
    'training': 'stages auxiliary_epochs auxiliary_lr refit_cadence loss utility_huber_delta',
    'roles': 'seed fractions calibration_A_fraction auxiliary_views source_id_fields source_ids_authoritative minimum_class_groups_per_role near_duplicate_text_similarity near_duplicate_image_hamming near_duplicate_bucket_limit',
    'calibration': 'minimum_samples minimum_variance max_iterations fit_tolerance temperature_min temperature_max log_slope_min log_slope_max intercept_limit utility_slope_max utility_intercept_limit utility_enabled probe_regularization probe_max_iterations',
    'degradation': 'train_enabled brightness blur_radius stress_brightness stress_blur_radius text_policy label_policy',
    'checks': 'literal_target_mass parity verification spectrum_tolerance',
    'selection': 'views',
}


def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected.split()):
        raise ValueError('Incomplete/unknown model fields at ' + name)


def _number(value, name, lower=None, upper=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Finite number required at ' + name)
    if positive and value <= 0 or lower is not None and value < lower or upper is not None and value > upper:
        raise ValueError('Out-of-range DIVERGE setting ' + name)


def validate(cfg, base):
    _keys(cfg, " ".join(MODEL_FIELDS), "model")
    for name, fields in MODEL_FIELDS.items():
        _keys(cfg[name], fields, name)
    g = cfg['geometry']
    for name in ('dim', 'classes', 'prototypes', 'rank'):
        if type(g[name]) is not int:raise ValueError('Geometry dimensions are integers')
    if not (g['dim']>=2 and 2<=g['classes']<=4 and 1<=g['prototypes']<=16 and 1<=g['rank']<=g['dim']):
        raise ValueError('Invalid prototype geometry dimensions')
    if (g['dim'],g['classes'],g['prototypes'],g['rank']) != (256,2,3,16):
        raise ValueError('Registered encoder/prototype dimensions are locked')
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
    if cfg['selection']['views'] != ['clean', 'stress']:
        raise ValueError('Development uses the registered clean and stress views')
    if base['data']['dataset'] not in ('mirage_news','mm_health','mami'):raise ValueError('Unsupported benchmark')
    if base['data']['dataset']=='mm_health' and (not is_clean_mm_protocol(base['data']['split_protocol']) or
            base['data']['labels']!=['reliable','unreliable'] or base['data']['raw_label_mapping']!={'0':'unreliable','1':'reliable'}):
        raise ValueError('MM-Health clean original-pair label contract changed')
    if base['data']['max_samples_per_split'] is not None:raise ValueError('Production cannot select a smoke subset')
    if base['training']['early_stopping']['mode']!='max' or base['training']['early_stopping']['metric']!='macro_f1':
        raise ValueError('Stopping maximizes the registered clean/stress mean macro F1')
    from .core.scores import validate_threshold_settings
    validate_threshold_settings(base['training']['threshold'])
    if base['training']['threshold']['objective']!='macro_f1':raise ValueError('The threshold objective must match development macro F1')
    for section,fields in {
        'evidence':'hidden car_hidden utility_hidden control_hidden minimum_class_support',
        'reference':'max_iterations max_line_search',
        'training':'auxiliary_epochs',
        'roles':'seed minimum_class_groups_per_role near_duplicate_image_hamming near_duplicate_bucket_limit',
        'calibration':'minimum_samples max_iterations probe_max_iterations',
}.items():
        for field in fields.split():
            value=cfg[section][field]
            if type(value) is not int or value<(0 if field in ('seed','donor_shuffle_seed','bootstrap_seed','near_duplicate_image_hamming') else 1):
                raise ValueError('Invalid integer '+section+'.'+field)
    for section,fields in {
        'evidence':'anchor_temperature teacher_temperature',
        'reference':'function_tolerance gradient_tolerance qualification_tolerance box_tolerance objective_relative_tolerance residual_eta',
        'training':'auxiliary_lr utility_huber_delta',
        'calibration':'minimum_variance fit_tolerance temperature_min temperature_max intercept_limit utility_slope_max utility_intercept_limit probe_regularization',
}.items():
        for field in fields.split():_number(cfg[section][field],section+'.'+field,positive=True)
    for section,fields in {'solver':'adaptive_stopping','roles':'source_ids_authoritative', 'calibration':'utility_enabled', 'degradation':'train_enabled'}.items():
        for field in fields.split():
            if type(cfg[section][field]) is not bool:raise ValueError('Boolean required at '+section+'.'+field)
    for field in ('brightness','stress_brightness'):_number(cfg['degradation'][field],field,0,1)
    for field in ('blur_radius','stress_blur_radius'):_number(cfg['degradation'][field],field,lower=0)
    if cfg['degradation']['text_policy']!='identity':raise ValueError('Only the declared identity text view is implemented')
    if cfg['roles']['auxiliary_views'] not in (['clean'],['clean','stress']):raise ValueError('Unknown held-out auxiliary view policy')
    _number(roles['near_duplicate_text_similarity'],'near_duplicate_text_similarity',0,1)
    if cfg['calibration']['temperature_min']>=cfg['calibration']['temperature_max'] or cfg['calibration']['log_slope_min']>=cfg['calibration']['log_slope_max']:
        raise ValueError('Calibration bounds inverted')
    for field in ('log_slope_min','log_slope_max'):_number(cfg['calibration'][field],field)
    for field in ('base_weight_init','screening_coupling'):_number(g[field],field,lower=0)
    _number(solver['roundoff_factor'],'roundoff_factor',lower=0)
    if solver['growth']<1:raise ValueError('Backtracking growth must be at least one')
    for fraction in cfg['reference']['nonconvex_start_fractions']:_number(fraction,'nonconvex_start_fraction',0,1)

    checks = cfg['checks']
    if checks['literal_target_mass'] is not True:
        raise ValueError('The literal target-mass derivative contract is mandatory')
    _keys(checks['parity'], 'fp32_atol fp32_rtol amp_atol amp_rtol boundary_distance view_policy', 'parity')
    for key in ('fp32_atol', 'fp32_rtol', 'amp_atol', 'amp_rtol', 'boundary_distance'):
        _number(checks['parity'][key], key, positive=True)
    if checks['parity']['view_policy'] != 'selected_epoch':
        raise ValueError('Parity uses the views from the selected epoch')
    _keys(checks['verification'], 'finite_difference_step gradient_atol gradient_rtol hessian_atol hessian_rtol', 'verification')
    for key, value in checks['verification'].items():
        _number(value, key, positive=True)
    _number(checks['spectrum_tolerance'], 'spectrum_tolerance', positive=True)
    return cfg
