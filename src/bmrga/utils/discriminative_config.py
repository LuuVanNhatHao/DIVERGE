"""Strict declarations for the discriminative objective and staged protocol."""
from __future__ import annotations
import math

MODES = ('bmrga','static','jde_only','no_car','no_preservation','independent',
         'conditional_gating','displacement_matched_gating','direct_logit',
         'entropy_reliability','text_evidence','image_evidence','fixed_evidence','alignment')


def _number(value, name, lower=0., strict=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (value <= lower if strict else value < lower):
        raise ValueError(f'{name} must be finite and '+('greater than ' if strict else 'at least ')+str(lower))


def validate_discriminative_geometry(params):
    required={'objective','discriminative','qp_steps','qp_step_policy','qp_step_size','qp_step_safety',
        'qp_lipschitz_floor','qp_stationarity_tolerance','base_weight_init','base_weight_offset',
        'prototype_init_std','proximal_strength','preservation_strength','margin_stability_threshold',
        'trust_radius','prototype_softmin_temperature','metric_epsilon','preservation_mode','drift_budget_fraction'}
    if not isinstance(params,dict) or not required.issubset(params) or set(params)-required-{'inference_only','backtracking'}:
        raise ValueError(f'Discriminative geometry requires exactly {sorted(required)} and optional inference_only')
    if params['objective']!='discriminative_utility':raise ValueError('Unknown geometry objective')
    if params['qp_step_policy'] not in ('lipschitz','backtracking') or params['preservation_mode']!='anchor_drift':
        raise ValueError('DGO requires lipschitz/backtracking steps and anchor_drift preservation')
    search=params.get('backtracking')
    if params['qp_step_policy']=='backtracking' or search is not None:
        if not isinstance(search,dict) or set(search)!={'contraction','max_trials','armijo','roundoff_factor'}:
            raise ValueError('Backtracking requires contraction, max_trials, armijo and roundoff_factor')
        for key in ('contraction','armijo','roundoff_factor'):_number(search[key],'backtracking.'+key,strict=True)
        if search['contraction']>=1 or search['armijo']>=.5:
            raise ValueError('Backtracking requires contraction <1 and armijo <0.5')
        if type(search['max_trials']) is not int or search['max_trials']<1:
            raise ValueError('Backtracking max_trials must be a positive integer')
    inference=params.get('inference_only',False)
    if type(inference) is not bool:raise ValueError('inference_only must be boolean')
    if type(params['qp_steps']) is not int or params['qp_steps']<0 or params['qp_steps']==0 and not inference:
        raise ValueError('qp_steps must be positive, or zero with explicit inference_only')
    positive=('qp_step_size','qp_lipschitz_floor','qp_stationarity_tolerance','prototype_init_std',
              'proximal_strength','prototype_softmin_temperature','metric_epsilon','qp_step_safety')
    nonnegative=('base_weight_offset','preservation_strength','margin_stability_threshold','trust_radius','drift_budget_fraction')
    for key in positive+nonnegative:_number(params[key],key,strict=key in positive)
    value=params['base_weight_init']
    if type(value) not in (int,float) or not math.isfinite(value):raise ValueError('base_weight_init must be finite')
    if params['qp_step_safety']>1 or params['drift_budget_fraction']>=.5:
        raise ValueError('Step safety must be <=1 and drift_budget_fraction must be <0.5')
    options=params['discriminative']
    if not isinstance(options,dict) or not {'evidence_hidden_dim','correctness_hidden_dim','displacement_scale','preservation_power'}.issubset(options) or set(options)-{'evidence_hidden_dim','correctness_hidden_dim','displacement_scale','preservation_power','evidence_temperature','fixed_evidence'}:
        raise ValueError('Declare evidence/correctness widths, displacement_scale and preservation_power')
    for key in ('evidence_hidden_dim','correctness_hidden_dim'):
        if type(options[key]) is not int or options[key]<1:raise ValueError(f'{key} must be a positive integer')
    _number(options['displacement_scale'],'displacement_scale')
    if type(options['preservation_power']) is not int or options['preservation_power'] not in (2,4):
        raise ValueError('preservation_power must be 4 (literal squared V) or 2 (ordinary squared hinge)')
    _number(options.get('evidence_temperature',1.),'evidence_temperature',strict=True)
    fixed=options.get('fixed_evidence')
    if fixed is not None and (not isinstance(fixed,list) or not fixed or
            any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in fixed) or
            not math.isclose(sum(fixed),1.,abs_tol=1e-7)):
        raise ValueError('fixed_evidence must be a normalized nonnegative class distribution')


def validate_curriculum(cfg):
    validate_discriminative_evaluation(cfg)
    settings=cfg['training'].get('curriculum')
    required={'stage','calibration_fraction','partition_seed','partition_file','stages','losses',
              'initialization_checkpoint','initialization_sha256','displacement_reference_run','correctness_schedule'}
    if not isinstance(settings,dict) or set(settings)!=required:
        raise ValueError(f'training.curriculum requires exactly {sorted(required)}')
    if settings['stage'] not in ('base','evidence','joint'):
        raise ValueError('Persisted curriculum stage must be base, evidence or joint')
    if settings['correctness_schedule']!='constant':
        raise ValueError('CAR uses a positive stage head_learning_rate with constant schedule; main LR advances on fit batches only')
    fraction=settings['calibration_fraction']
    _number(fraction,'calibration_fraction',strict=True)
    if fraction>=.5:raise ValueError('Calibration fraction must be below 0.5')
    if type(settings['partition_seed']) is not int or not 0<=settings['partition_seed']<2**32:
        raise ValueError('partition_seed must be uint32')
    if not isinstance(settings['partition_file'],str) or not settings['partition_file'].strip():
        raise ValueError('partition_file must be a nonempty YAML path')
    from .config import path_of,ROOT
    partition=path_of(settings['partition_file'])
    if partition.suffix!='.yaml' or not partition.is_relative_to(ROOT/'outputs'):
        raise ValueError('Train partition lock must be a YAML file under outputs')
    for value in (cfg['training'].get('data_lock_file'),cfg['evaluation'].get('data_lock_file'),cfg['project'].get('data_lock_file')):
        if not isinstance(value,str) or not value or path_of(value).parent!=partition.parent or path_of(value).suffix!='.yaml':
            raise ValueError('Shared train/validation, test and all-split locks must be YAML paths beside the partition lock')
    if set(settings['stages'])!={'base','evidence','joint'}:
        raise ValueError('Curriculum requires base/evidence/joint budgets')
    for stage,budget in settings['stages'].items():
        if not isinstance(budget,dict) or set(budget)!={'epochs','learning_rate','head_learning_rate'}:
            raise ValueError('Every stage requires epochs and both learning rates')
        if type(budget['epochs']) is not int or budget['epochs']<1:raise ValueError('Stage epochs must be positive')
        for name in ('learning_rate','head_learning_rate'):_number(budget[name],name,strict=True)
    losses=settings['losses']
    if set(losses)!={'eta_evidence','eta_correctness','eta_utility'}:
        raise ValueError('Declare evidence, correctness and optional utility coefficients')
    for key,value in losses.items():_number(value,key,strict=key!='eta_utility')
    path,checksum=settings['initialization_checkpoint'],settings['initialization_sha256']
    if (path is None)!=(checksum is None) or path is not None and (not isinstance(path,str) or not isinstance(checksum,str) or len(checksum)!=64):
        raise ValueError('Stage initialization requires a paired path and SHA256')
    if cfg['model']['geometry_mode'] in ('displacement_matched_gating','direct_logit') and not settings['displacement_reference_run']:
        raise ValueError('Matched correction controls require a Full reference run configured in YAML')


def validate_roadmap(cfg):
    settings=cfg['experiments']['roadmap']
    fields={'phase','output_dir','seeds','pilot_seed','multiseed_variants','variants','cleanup_checkpoints',
            'gates','targets','historical_reference','reporting','statistics','benchmark_interpretation'}
    if not isinstance(settings,dict) or set(settings)!=fields:raise ValueError(f'roadmap requires {sorted(fields)}')
    if settings['phase'] not in ('oracle','reliability','utility','comparison','all','summarize'):
        raise ValueError('Unknown gated roadmap phase')
    if cfg['geometry'].get('objective')!='discriminative_utility':raise ValueError('Roadmap requires DGO')
    if not isinstance(settings['benchmark_interpretation'],str) or not settings['benchmark_interpretation'].strip():
        raise ValueError('Declare benchmark development/exposure interpretation')
    seeds=settings['seeds']
    if not isinstance(seeds,list) or not seeds or len(set(seeds))!=len(seeds) or any(type(x) is not int or not 0<=x<2**32 for x in seeds):
        raise ValueError('Roadmap seeds must be distinct uint32 values')
    if settings['pilot_seed'] not in seeds:raise ValueError('pilot_seed must belong to seeds')
    if settings['variants']!=['bmrga','static','conditional_gating','jde_only','no_car','no_preservation','independent','displacement_matched_gating']:
        raise ValueError('All mandatory discriminative controls must be declared in dependency order')
    if set(settings['multiseed_variants'])!={'bmrga','static','conditional_gating','independent','jde_only'}:
        raise ValueError('Primary paired comparisons require Full, three key controls and JDE-only')
    if type(settings['cleanup_checkpoints']) is not bool:raise ValueError('cleanup_checkpoints must be boolean')
    if set(settings['gates'])!={'oracle_corrected_fraction','correctness_min_auroc_gain','correctness_min_brier_gain','utility_min_gain','beneficial_harmful_ratio'}:
        raise ValueError('Declare all validation-only progression gates')
    for key,value in settings['gates'].items():_number(value,key)
    validate_discriminative_evaluation(cfg)
    diagnostic=cfg['evaluation']['discriminative']['settings']
    if not isinstance(settings['output_dir'],str) or not settings['output_dir'].strip():raise ValueError('roadmap.output_dir must be a path')
    reporting=settings['reporting']
    if not isinstance(reporting,dict) or set(reporting)!={'output_subdir','table_precision'} or type(reporting['table_precision']) is not int or reporting['table_precision']<1:
        raise ValueError('Reporting requires a confined output_subdir and positive table_precision')
    statistics=settings['statistics']
    if (not isinstance(statistics,dict) or set(statistics)!={'confidence','primary_controls','scopes','metrics','primary_scope','primary_metric'} or
            statistics['primary_controls']!=['static','conditional_gating','jde_only','independent']):
        raise ValueError('Declare the four mandatory primary paired controls')
    _number(statistics['confidence'],'confidence',strict=True)
    if statistics['confidence']>=1:raise ValueError('confidence must be below one')
    for name in ('scopes','metrics'):
        if not isinstance(statistics[name],list) or not statistics[name] or len(set(statistics[name]))!=len(statistics[name]):
            raise ValueError('Statistics scopes/metrics must be unique nonempty lists')
    if statistics['primary_scope'] not in statistics['scopes'] or statistics['primary_metric'] not in statistics['metrics']:
        raise ValueError('Primary statistical estimand must be declared in scopes and metrics')
    from .config import path_of,ROOT
    root=path_of(settings['output_dir'])
    if not root.is_relative_to(ROOT/'outputs') or root==ROOT/'outputs':
        raise ValueError('Discriminative results must use a dedicated outputs subdirectory')
    partition=path_of(cfg['training']['curriculum']['partition_file'])
    if not partition.is_relative_to(root) or partition.suffix!='.yaml':raise ValueError('Train partition lock must remain under the roadmap output directory')
    for name in (reporting['output_subdir'],diagnostic['output_subdir'],cfg['evaluation']['discriminative']['validation_output_subdir']):
        if not isinstance(name,str) or not name or name in ('.','..') or '/' in name or '\\' in name or ':' in name:
            raise ValueError('Diagnostic/report output subdirectories must be confined names')


def validate_discriminative_evaluation(cfg):
    settings=cfg['evaluation'].get('discriminative')
    if not isinstance(settings,dict) or set(settings)-{'enabled','validation_output_subdir','settings','robustness'} or not {'enabled','validation_output_subdir','settings'}.issubset(settings) or type(settings['enabled']) is not bool:
        raise ValueError('Discriminative evaluation must declare enabled, validation_output_subdir and settings')
    options=settings['settings']
    required={'output_subdir','oracle_radius_scale','reference_max_iterations','reference_tolerance',
              'reference_sample_limit','solver_steps','match_scales','match_relative_tolerance','threshold_control'}
    if not isinstance(options,dict) or not required.issubset(options) or set(options)-required-{'match_search','match_training','evidence_matching'}:
        raise ValueError('Incomplete discriminative diagnostic settings')
    if 'match_search' in options:validate_match_search(options['match_search'])
    training=options.get('match_training')
    if training is not None:
        if (not isinstance(training,dict) or set(training)!={'timing','preserve_rng'} or
                training['timing']!='before_joint_and_epoch_boundary' or training['preserve_rng'] is not True or
                'match_search' not in options):
            raise ValueError('match_training requires before_joint_and_epoch_boundary, preserve_rng=true and match_search')
        if cfg['training'].get('displacement_matching',{}).get('enabled',False):
            raise ValueError('Do not combine discriminative lifecycle matching with the historical calibration protocol')
    evidence=options.get('evidence_matching')
    if evidence is not None:
        if (not isinstance(evidence,dict) or set(evidence)!={'enabled','conditions','statistic'} or
                type(evidence['enabled']) is not bool or evidence['statistic']!='centered_logit_l2' or
                evidence['conditions']!=['uniform_evidence','mean_evidence','shuffled_evidence'] or 'match_search' not in options):
            raise ValueError('evidence_matching requires the three declared evidence controls, centered_logit_l2 and match_search')
    for name in (settings['validation_output_subdir'],options['output_subdir']):
        if not isinstance(name,str) or not name or name in ('.','..') or any(char in name for char in '/\\:'):
            raise ValueError('Diagnostic output paths must be confined directory names')
    for key in ('oracle_radius_scale','reference_tolerance'):_number(options[key],key,strict=True)
    for key in ('reference_max_iterations','reference_sample_limit'):
        if type(options[key]) is not int or options[key]<1:raise ValueError(f'{key} must be a positive integer')
    for key in ('solver_steps','match_scales'):
        if not isinstance(options[key],list) or not options[key]:raise ValueError(f'{key} cannot be empty')
    if any(type(step) is not int or step<0 for step in options['solver_steps']):raise ValueError('Solver steps must be nonnegative integers')
    for scale in options['match_scales']:_number(scale,'match_scale')
    _number(options['match_relative_tolerance'],'match_relative_tolerance')
    _number(options['threshold_control'],'threshold_control')
    if options['threshold_control']>1:raise ValueError('threshold_control must be within [0,1]')
    robust=settings.get('robustness')
    if robust is not None:
        if not isinstance(robust,dict) or set(robust)!={'enabled','seeds','seed','conditions'} or type(robust['enabled']) is not bool:
            raise ValueError('Robustness requires enabled/seeds/seed/conditions')
        if type(robust['seed']) is not int or not 0<=robust['seed']<2**64:raise ValueError('Corruption seed must be uint64')
        if not isinstance(robust['seeds'],list) or not robust['seeds'] or any(type(seed) is not int or not 0<=seed<2**32 for seed in robust['seeds']):
            raise ValueError('Robustness seeds must be uint32 values')
        if not isinstance(robust['conditions'],list) or not robust['conditions']:raise ValueError('Declare actual corruption conditions')
        for condition in robust['conditions']:
            if not isinstance(condition,dict) or not {'kind','severity'}.issubset(condition) or set(condition)-{'kind','severity','jpeg_quality'}:
                raise ValueError('Corruption conditions require kind/severity and optional JPEG quality')
            if condition['kind'] not in ('text_mask','text_truncate','image_blur','image_noise','image_jpeg'):raise ValueError('Unknown corruption kind')
            _number(condition['severity'],'corruption severity')
            if condition['kind']!='image_blur' and condition['severity']>1:raise ValueError('Normalized corruption severity must be <=1')
            if condition['kind']=='image_jpeg' and condition['severity']>0 and (type(condition.get('jpeg_quality')) is not int or not 1<=condition['jpeg_quality']<=100):
                raise ValueError('JPEG corruption requires explicit quality 1..100')


def validate_match_search(settings):
    """Optional new protocol; absence preserves the historical scalar grid."""
    required={'method','minimum_scale','maximum_scale','max_iterations',
              'relative_scale_tolerance','absolute_displacement_tolerance'}
    if not isinstance(settings,dict) or set(settings)!=required or settings['method']!='minimax_bisection':
        raise ValueError('match_search requires the declared bounded minimax_bisection settings')
    for key in ('minimum_scale','maximum_scale','relative_scale_tolerance','absolute_displacement_tolerance'):
        _number(settings[key],'match_search.'+key,strict=True)
    if not settings['minimum_scale']<=1.<=settings['maximum_scale'] or settings['minimum_scale']==settings['maximum_scale']:
        raise ValueError('match_search scale interval must be nondegenerate and contain one')
    if settings['minimum_scale']<2.**-126 or settings['maximum_scale']>(2.-2.**-23)*2.**127:
        raise ValueError('match_search scales must be representable as finite nonzero normal FP32 values')
    if settings['relative_scale_tolerance']>=1.:
        raise ValueError('match_search relative_scale_tolerance must be below one')
    if type(settings['max_iterations']) is not int or settings['max_iterations']<1:
        raise ValueError('match_search max_iterations must be a positive integer')
