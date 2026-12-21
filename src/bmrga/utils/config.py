"""Strict YAML loading, project-root path resolution, validated configuration."""
from __future__ import annotations
import copy
import logging
import os
import math
import re
from numbers import Real
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[3]
CLEAN_MM_PROTOCOL = 'clean_exact_pairs_v1'

OFFICIAL_SPLITS = {
    'mirage_news': ['train', 'validation', 'test1_nyt_mj', 'test2_bbc_dalle',
                    'test3_cnn_dalle', 'test4_bbc_sdxl', 'test5_cnn_sdxl'],
    'mm_health': ['train', 'validation', 'test'],
    'snli_ve': ['train', 'validation', 'test'],
}

ALIGNMENT_GEOMETRY_MODES = ('bmrga', 'static', 'no_joint', 'text_to_vision',
                  'image_to_text', 'no_preservation', 'no_relation',
                  'independent', 'conditional_gating','reliability_one_way')
GEOMETRY_MODES = ALIGNMENT_GEOMETRY_MODES + ('jde_only','no_car','displacement_matched_gating',
    'direct_logit','entropy_reliability','text_evidence','image_evidence','fixed_evidence','alignment')

FUSION_MODES = ('bmrga', 'text_only', 'image_only', 'concat_mlp',
                'late_fusion', 'cross_attention')


def validate_fusion_settings(model: dict) -> None:
    """Optional controls keep old BMRGA YAMLs valid without changing semantics."""
    mode = model.get('fusion_mode', 'bmrga')
    if mode not in FUSION_MODES:
        raise ValueError(f'model.fusion_mode must be one of {FUSION_MODES}')
    if mode != 'bmrga' and model['geometry_mode'] != 'bmrga':
        raise ValueError('Non-geometric fusion controls require geometry_mode: bmrga; geometric ablations do not apply')
    hidden = model.get('fusion_hidden_dim', model['embed_dim'])
    if type(hidden) is not int or hidden < 1:
        raise ValueError('model.fusion_hidden_dim must be a positive integer')
    dropout = model.get('fusion_dropout', 0.1)
    if isinstance(dropout, bool) or not isinstance(dropout, Real) or not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError('model.fusion_dropout must be finite and in [0,1)')
    heads = model.get('cross_attention_heads', 4)
    if type(heads) is not int or heads < 1:
        raise ValueError('model.cross_attention_heads must be a positive integer')
    if mode == 'cross_attention' and model['embed_dim'] % heads:
        raise ValueError('Cross-attention embed_dim must be divisible by cross_attention_heads')


def validate_log_filename(value,field):
    if (not isinstance(value,str) or not value.strip() or Path(value).name!=value
            or any(char in value for char in ('/','\\',':'))
            or Path(value).suffix.lower()!='.log'):
        raise ValueError(f'{field} must be a confined filename ending in .log')


def reliability_settings(params: dict) -> dict:
    """Omitted fields retain the historical symmetric checkpoint computation."""
    defaults={'enabled':False,'temperature_text':1.,'temperature_vision':1.,'eps':1e-7,
        'asymmetric_trust_regions':False,'reliability_proximal':False,
        'reliability_preservation':False,'reliability_alignment':False,
        'rho_min':0.,'rho_max':float(params['trust_radius']),
        'lambda_min':1.,'proximal_alpha':0.,'beta_min':0.,'preservation_gamma':0.,'omega_min':0.,'strength':1.}
    supplied=params.get('reliability')
    if supplied is None:return defaults
    if not isinstance(supplied,dict) or set(supplied) not in (set(defaults),set(defaults)-{'strength'}):
        raise ValueError('geometry.reliability requires exactly '+', '.join(sorted(defaults)))
    return {**defaults,**supplied}


def validate_geometry_settings(params: dict) -> None:
    """Preserve convexity, feasible boxes and a finite, explicit solver policy."""
    if not isinstance(params,dict):raise ValueError('geometry must be a mapping')
    if 'objective' in params:
        from .discriminative_config import validate_discriminative_geometry
        validate_discriminative_geometry(params)
        return
    required={'qp_steps','qp_step_policy','qp_step_size','qp_step_safety','qp_lipschitz_floor',
        'qp_stationarity_tolerance','prototype_softmin_temperature','metric_epsilon','prototype_init_std',
        'proximal_strength','preservation_strength','margin_tolerance','margin_stability_threshold',
        'trust_radius','relational_scale','relation_regularizer','base_weight_offset','base_weight_init'}
    optional={'reliability','regularization_space','preservation_mode','drift_budget_fraction',
        'relation_mode','gate_parameterization','calibrate_displacement','displacement_scale',
        'gate_output_init_std','adaptive_inference','inference_only'}
    missing=required-set(params);unknown=set(params)-required-optional
    if missing:raise ValueError('Missing geometry settings: '+', '.join(sorted(missing)))
    if unknown:raise ValueError('Unknown geometry settings: '+', '.join(sorted(unknown)))
    inference=params.get('inference_only',False)
    if type(inference) is not bool:raise ValueError('geometry.inference_only must be boolean')
    if type(params['qp_steps']) is not int or params['qp_steps'] < 0 or params['qp_steps']==0 and not inference:
        raise ValueError('geometry.qp_steps must be positive, or zero with explicit inference_only: true')
    if params['qp_step_policy'] not in ('lipschitz', 'fixed'):
        raise ValueError('geometry.qp_step_policy must be lipschitz or fixed')
    if params.get('regularization_space','legacy') not in ('legacy','metric_displacement'):
        raise ValueError('geometry.regularization_space must be legacy or metric_displacement')
    positive = ('qp_step_size', 'qp_lipschitz_floor', 'qp_stationarity_tolerance',
                'prototype_softmin_temperature', 'metric_epsilon', 'prototype_init_std')
    nonnegative = ('proximal_strength', 'preservation_strength', 'margin_tolerance',
                   'margin_stability_threshold', 'trust_radius', 'relational_scale',
                   'relation_regularizer', 'base_weight_offset')
    for key in positive + nonnegative + ('qp_step_safety', 'base_weight_init'):
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f'geometry.{key} must be a finite real number')
        if key in positive and value <= 0:
            raise ValueError(f'geometry.{key} must be positive')
        if key in nonnegative and value < 0:
            raise ValueError(f'geometry.{key} must be nonnegative')
    if not 0 < params['qp_step_safety'] <= 1:
        raise ValueError('geometry.qp_step_safety must be in (0,1]')
    reliability=reliability_settings(params)
    flags=('enabled','asymmetric_trust_regions','reliability_proximal','reliability_preservation','reliability_alignment')
    if any(type(reliability[key]) is not bool for key in flags):raise ValueError('Reliability switches must be boolean')
    for key,value in reliability.items():
        if key in flags:continue
        if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or value<0:
            raise ValueError(f'geometry.reliability.{key} must be finite and nonnegative')
    if (reliability['temperature_text']<=0 or reliability['temperature_vision']<=0 or
            not 0<reliability['eps']<1 or reliability['lambda_min']<=0 or
            reliability['rho_max']<reliability['rho_min'] or reliability['omega_min']>1 or reliability['strength']>1):
        raise ValueError('Invalid reliability temperature/epsilon/radius/proximal/alignment range')
    if params.get('preservation_mode','legacy_mean') not in ('legacy_mean','anchor_drift'):
        raise ValueError('geometry.preservation_mode must be legacy_mean or anchor_drift')
    fraction=params.get('drift_budget_fraction',.45)
    if type(fraction) not in (int,float) or not math.isfinite(fraction) or not 0<=fraction<.5:
        raise ValueError('geometry.drift_budget_fraction must lie in [0,0.5)')
    if params.get('relation_mode','learned') not in ('learned','identity','disabled'):
        raise ValueError('geometry.relation_mode must be learned, identity or disabled')
    if params.get('gate_parameterization','legacy') not in ('legacy','bounded_affine'):
        raise ValueError('geometry.gate_parameterization must be legacy or bounded_affine')
    if type(params.get('calibrate_displacement',False)) is not bool:
        raise ValueError('geometry.calibrate_displacement must be boolean')
    scale=params.get('displacement_scale',1.)
    if type(scale) not in (int,float) or not math.isfinite(scale) or scale<0:
        raise ValueError('geometry.displacement_scale must be finite and nonnegative')
    init=params.get('gate_output_init_std',0.)
    if type(init) not in (int,float) or not math.isfinite(init) or init<0:
        raise ValueError('geometry.gate_output_init_std must be finite and nonnegative')
    revised=reliability['enabled'] or params.get('preservation_mode','legacy_mean')=='anchor_drift'
    if revised and (params['proximal_strength']<=0 or params['qp_step_policy']!='lipschitz'):
        raise ValueError('Revised geometry requires positive proximal_strength and the Lipschitz step policy')
    adaptive=params.get('adaptive_inference',{'enabled':False,'max_steps':max(1,params['qp_steps']),'tolerance':params['qp_stationarity_tolerance']})
    if (not isinstance(adaptive,dict) or set(adaptive)!={'enabled','max_steps','tolerance'} or
            type(adaptive['enabled']) is not bool or type(adaptive['max_steps']) is not int or adaptive['max_steps']<1 or
            type(adaptive['tolerance']) not in (int,float) or not math.isfinite(adaptive['tolerance']) or adaptive['tolerance']<=0):
        raise ValueError('geometry.adaptive_inference requires boolean enabled, positive max_steps/tolerance')
    if params['qp_steps']==0 and adaptive['enabled']:
        raise ValueError('Zero configured solver steps cannot enable adaptive inference')


def validate_model_settings(model:dict,*,geometry=None,project=None)->None:
    """Validate representation and encoder contracts before any weight loading."""
    if not isinstance(model,dict):raise ValueError('model must be a mapping')
    required={'num_classes','embed_dim','metric_rank','subprototypes_per_class','geometry_mode',
        'text_id','vision_id','text_revision','vision_revision','cache_dir','text_max_length','image_size',
        'image_processor_backend','local_files_only','text_tokenizer_use_fast','image_processor_use_fast',
        'checkpoint_use_reentrant','freeze_text','freeze_vision','gradient_checkpointing','trust_remote_code'}
    missing=required-set(model)
    if missing:raise ValueError('Missing model settings: '+', '.join(sorted(missing)))
    for key in ('num_classes','embed_dim','metric_rank','subprototypes_per_class'):
        if type(model[key]) is not int:raise ValueError(f'model.{key} must be an integer')
    if model['num_classes'] not in (2,3,4):raise ValueError('model.num_classes must be in [2,4]')
    if model['embed_dim']<2:raise ValueError('model.embed_dim must be >=2')
    if not 1<=model['metric_rank']<=model['embed_dim']:
        raise ValueError('model.metric_rank must be within [1, model.embed_dim]')
    if not 2<=model['subprototypes_per_class']<=16:
        raise ValueError('model.subprototypes_per_class must be in [2,16]')
    if model['geometry_mode'] not in GEOMETRY_MODES:
        raise ValueError(f'model.geometry_mode must be one of {GEOMETRY_MODES}')
    completion_modes = ('direct_logit', 'entropy_reliability', 'text_evidence',
                        'image_evidence', 'fixed_evidence', 'alignment')
    if model['geometry_mode'] in completion_modes and not str((project or {}).get('mechanism_version','')).startswith('diverge'):
        raise ValueError('This control requires the versioned DIVERGE protocol')
    validate_fusion_settings(model)
    for key in ('text_id','vision_id','text_revision','vision_revision','cache_dir'):
        value=model[key]
        if (not isinstance(value,str) or not value.strip() or value!=value.strip()
                or any(ord(char)<32 for char in value)):
            raise ValueError(f'model.{key} must be a nonempty identifier/path without control characters')
    for key in ('text_max_length','image_size'):
        if type(model[key]) is not int or model[key]<1:raise ValueError(f'model.{key} must be a positive integer')
    for key in ('local_files_only','text_tokenizer_use_fast','image_processor_use_fast',
                'checkpoint_use_reentrant','freeze_text','freeze_vision','gradient_checkpointing','trust_remote_code'):
        if type(model[key]) is not bool:raise ValueError(f'model.{key} must be boolean')
    if model['image_processor_backend'] not in ('auto','siglip'):
        raise ValueError('model.image_processor_backend must be auto or siglip')
    if model['image_processor_backend']=='siglip' and model['image_processor_use_fast']:
        raise ValueError('The SiglipImageProcessor fallback requires image_processor_use_fast: false')
    for field,allowed in (('text_family',('deberta','roberta')),('vision_family',('siglip','vit')),
                          ('text_pooling',('auto','masked_mean','cls')),('vision_pooling',('auto','cls'))):
        if field in model and model[field] not in allowed:raise ValueError(f'Unknown explicit adapter setting {field}')
    regime=(project or {}).get('encoder_regime')
    if regime is not None:
        if regime not in ('fine_tuned','frozen','alternative'):
            raise ValueError('project.encoder_regime must be fine_tuned, frozen or alternative')
        frozen=model['freeze_text'] and model['freeze_vision']
        if regime=='frozen' and not frozen:
            raise ValueError('The frozen encoder regime requires both freeze flags')
        if regime!='frozen' and (model['freeze_text'] or model['freeze_vision']):
            raise ValueError('Fine-tuned/alternative encoder regimes require both encoders trainable')
    if geometry is not None:
        validate_geometry_settings(geometry)
        if geometry.get('objective')=='discriminative_utility':
            from .discriminative_config import MODES
            if model['geometry_mode'] not in MODES:
                raise ValueError('Discriminative utility requires a registered discriminative geometry mode')
            if model['geometry_mode']=='fixed_evidence' and len(geometry['discriminative'].get('fixed_evidence', []))!=model['num_classes']:
                raise ValueError('fixed_evidence must declare one probability per configured class')
            if model.get('fusion_mode','bmrga')!='bmrga' and not str((project or {}).get('mechanism_version','')).startswith('diverge'):
                raise ValueError('Conventional discriminative controls require the versioned DIVERGE role protocol')
        elif model['geometry_mode'] in ('jde_only','no_car','displacement_matched_gating') + completion_modes:
            raise ValueError('This geometry mode requires objective: discriminative_utility')
        if geometry.get('calibrate_displacement',False) and (model.get('fusion_mode','bmrga')!='bmrga' or model['geometry_mode']!='conditional_gating'):
            raise ValueError('Displacement calibration requires the conditional_gating geometric head')


def validate_matching_settings(settings):
    """Validate the YAML search declaration without importing the training engine."""
    def number(value,field,positive=False):
        if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or value<0 or positive and value<=0:
            raise ValueError(f'{field} must be finite and '+('positive' if positive else 'nonnegative'))
        return float(value)
    fields={'grid','objective','tie_break','tie_tolerance','epsilon','max_relative_mismatch','displacement_definition'}
    if not isinstance(settings,dict) or set(settings)!=fields:
        raise ValueError('Displacement matching requires exactly '+', '.join(sorted(fields)))
    grid=settings['grid']
    if not isinstance(grid,list) or not grid:raise ValueError('Matching requires a nonempty prespecified scale grid')
    values=[number(value,'matching scale') for value in grid]
    if len(set(values))!=len(values):raise ValueError('Matching scale grid must be distinct')
    if settings['objective'] not in ('absolute','relative','log_relative'):
        raise ValueError('Unknown validation displacement-matching objective')
    if settings['tie_break'] not in ('smallest_scale','closest_to_one'):
        raise ValueError('Unknown matching tie-break rule')
    if settings['displacement_definition'] not in ('mean_absolute_weight','l2_weight'):
        raise ValueError('Displacement statistic must explicitly name the metric-weight norm')
    number(settings['tie_tolerance'],'tie_tolerance')
    number(settings['epsilon'],'matching epsilon',positive=True)
    if settings['max_relative_mismatch'] is not None:number(settings['max_relative_mismatch'],'max_relative_mismatch')


def validate_training_settings(cfg: dict) -> None:
    """Reject invalid optimization, selection and persistence settings early.

    This utility intentionally has no engine dependency. Metric functions also
    validate standalone threshold calls; this check protects YAML/direct train
    entrypoints before model construction or result files can be changed.
    """
    training = cfg['training']
    if cfg['geometry'].get('objective')=='discriminative_utility':
        from .discriminative_config import validate_curriculum
        validate_curriculum(cfg)
    auxiliary=training.get('auxiliary_losses',{'eta_base':0.,'eta_modality':0.})
    if (not isinstance(auxiliary,dict) or set(auxiliary)!={'eta_base','eta_modality'} or
            any(type(value) not in (int,float) or not math.isfinite(value) or value<0 for value in auxiliary.values())):
        raise ValueError('training.auxiliary_losses requires nonnegative finite eta_base/eta_modality')
    if auxiliary['eta_modality'] and cfg['model'].get('fusion_mode','bmrga') not in ('bmrga','late_fusion'):
        raise ValueError('Modality auxiliary CE requires both genuine base modality classifiers')

    def finite(value, field):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f'{field} must be a finite real number')
        return float(value)

    for key in ('epochs','prefetch_factor','max_cpu_threads','worker_pool_budget',
                'effective_batch_size','cpu_batch_size'):
        if type(training[key]) is not int or training[key] < 1:
            raise ValueError(f'training.{key} must be a positive integer')
    for key in ('batch_size','eval_batch_size','accumulation_steps'):
        if training[key]!='auto' and (type(training[key]) is not int or training[key]<1):
            raise ValueError(f'training.{key} must be auto or a positive integer')
    if training['batch_size']=='auto' and training['accumulation_steps']!='auto':
        raise ValueError('Automatic training batch size requires accumulation_steps: auto')
    for key in ('batch_size_candidates','eval_batch_size_candidates'):
        values=training[key]
        if not isinstance(values,list) or not values or any(type(value) is not int or value<1 for value in values) or values!=sorted(set(values)):
            raise ValueError(f'training.{key} must contain sorted unique positive integers')
    if any(training['effective_batch_size']%value for value in training['batch_size_candidates']):
        raise ValueError('Every training batch candidate must divide effective_batch_size')
    if training['effective_batch_size']%training['cpu_batch_size']:
        raise ValueError('cpu_batch_size must divide effective_batch_size')
    if not 0<finite(training['auto_batch_memory_fraction'],'training.auto_batch_memory_fraction')<1:
        raise ValueError('auto_batch_memory_fraction must be in (0,1)')
    if finite(training['auto_batch_reserve_gb'],'training.auto_batch_reserve_gb')<0:
        raise ValueError('auto_batch_reserve_gb must be nonnegative')
    for key in ('learning_rate', 'head_learning_rate', 'max_grad_norm'):
        if finite(training[key], f'training.{key}') <= 0:
            raise ValueError(f'training.{key} must be positive')
    if finite(training['weight_decay'], 'training.weight_decay') < 0:
        raise ValueError('training.weight_decay must be nonnegative')
    if not 0 <= finite(training['warmup_ratio'], 'training.warmup_ratio') < 1:
        raise ValueError('training.warmup_ratio must be in [0,1)')
    if type(training['use_fused_adamw']) is not bool:
        raise ValueError('training.use_fused_adamw must be boolean')

    classes = cfg['model']['num_classes']
    weights = training['class_weights']
    if weights is not None and not (isinstance(weights, str) and weights == 'auto'):
        if not isinstance(weights, list) or len(weights) != classes:
            raise ValueError('training.class_weights must be auto, null, or a list matching num_classes')
        if any(finite(value, 'training.class_weights entry') <= 0 for value in weights):
            raise ValueError('training.class_weights entries must be positive')

    early = training['early_stopping']
    if type(early['enabled']) is not bool:
        raise ValueError('training.early_stopping.enabled must be boolean')
    if early['metric'] not in ('macro_f1', 'weighted_f1', 'accuracy', 'val_loss'):
        raise ValueError('Invalid training.early_stopping.metric')
    if early['mode'] not in ('min', 'max'):
        raise ValueError('training.early_stopping.mode must be min or max')
    if type(early['patience']) is not int or early['patience'] < 1:
        raise ValueError('training.early_stopping.patience must be a positive integer')
    if finite(early['min_delta'], 'training.early_stopping.min_delta') < 0:
        raise ValueError('training.early_stopping.min_delta must be nonnegative')
    if early.get('selection_rule','legacy_min_delta') not in ('legacy_min_delta','strict_best'):
        raise ValueError('training.early_stopping.selection_rule must be legacy_min_delta or strict_best')

    threshold = training['threshold']
    if type(threshold['enabled']) is not bool:
        raise ValueError('training.threshold.enabled must be boolean')
    if threshold['enabled'] and classes != 2:
        raise ValueError('Threshold tuning is binary-only; disable for multiclass')
    if threshold['objective'] not in ('macro_f1', 'f1', 'balanced_accuracy'):
        raise ValueError('training.threshold.objective must be macro_f1, f1 or balanced_accuracy')
    low = finite(threshold['min'], 'training.threshold.min')
    high = finite(threshold['max'], 'training.threshold.max')
    if not 0 <= low <= high <= 1:
        raise ValueError('training.threshold range requires 0 <= min <= max <= 1')
    if type(threshold['num_steps']) is not int or threshold['num_steps'] < 2:
        raise ValueError('training.threshold.num_steps must be an integer >=2')
    if threshold['tie_break'] not in ('closest_to_0.5', 'lowest', 'highest'):
        raise ValueError('training.threshold.tie_break must be closest_to_0.5, lowest or highest')
    if classes == 2 and (type(cfg['data']['positive_label']) is not int or cfg['data']['positive_label'] != 1):
        raise ValueError('Binary classification currently requires data.positive_label: 1')

    checkpoint = training['checkpoint']
    if type(checkpoint.get('retain_for_science',False)) is not bool:
        raise ValueError('training.checkpoint.retain_for_science must be boolean')
    if type(training.get('verify_frozen_encoders',False)) is not bool:
        raise ValueError('training.verify_frozen_encoders must be boolean')
    for key,suffix in (('history_file','.json'),('validation_predictions_file','.csv')):
        filename=training.get(key)
        if filename is not None and (not isinstance(filename,str) or not filename or
                Path(filename).name!=filename or any(char in filename for char in ('/','\\',':')) or
                Path(filename).suffix!=suffix):
            raise ValueError(f'training.{key} must be a confined {suffix} filename')
    matching=training.get('displacement_matching')
    if matching is not None:
        if not isinstance(matching,dict) or set(matching)!={'enabled','reference_run','settings'} or type(matching['enabled']) is not bool:
            raise ValueError('training.displacement_matching requires enabled, reference_run and settings')
        validate_matching_settings(matching['settings'])
        if matching['enabled']:
            if (cfg['model'].get('fusion_mode','bmrga')!='bmrga' or cfg['model']['geometry_mode']!='conditional_gating' or
                    not cfg['geometry'].get('calibrate_displacement',False) or
                    not isinstance(matching['reference_run'],str) or not matching['reference_run'].strip()):
                raise ValueError('Displacement calibration requires a genuine conditional gate and a Full reference run')
    for section in ('training','evaluation','project'):
        value=cfg[section].get('data_lock_file')
        if value is not None and (not isinstance(value,str) or not value.strip() or Path(value).suffix not in ('.yaml','.yml')):
            raise ValueError(f'{section}.data_lock_file must name a YAML protocol lock')
    for key in ('save_best', 'save_last', 'resume'):
        if type(checkpoint[key]) is not bool:
            raise ValueError(f'training.checkpoint.{key} must be boolean')
    if checkpoint['resume'] and not checkpoint['save_last']:
        raise ValueError('Checkpoint resume requires save_last: true')
    if type(cfg['evaluation']['test_only_best_checkpoint']) is not bool:
        raise ValueError('evaluation.test_only_best_checkpoint must be boolean')
    if cfg['evaluation']['test_only_best_checkpoint'] and not checkpoint['save_best']:
        raise ValueError('Best-checkpoint evaluation requires training.checkpoint.save_best: true')

    logging = cfg['logging']
    validate_log_filename(logging['log_file'],'logging.log_file')
    if type(logging['log_every_steps']) is not int or logging['log_every_steps'] < 1:
        raise ValueError('logging.log_every_steps must be a positive integer')
    for key in ('save_history_csv', 'tqdm'):
        if type(logging[key]) is not bool:
            raise ValueError(f'logging.{key} must be boolean')
    if finite(logging['tqdm_mininterval'], 'logging.tqdm_mininterval') < 0:
        raise ValueError('logging.tqdm_mininterval must be nonnegative')
    seed = cfg['project']['seed']
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError('project.seed must be an integer in [0,2**32-1]')
    if type(cfg['project']['deterministic']) is not bool:
        raise ValueError('project.deterministic must be boolean')


def validate_evaluation_settings(cfg: dict) -> None:
    settings=cfg['evaluation']
    for key in ('save_predictions','save_confusion_matrix','test_only_best_checkpoint'):
        if type(settings[key]) is not bool:
            raise ValueError(f'evaluation.{key} must be boolean')
    digits=settings['classification_digits']
    if type(digits) is not int or digits<0:
        raise ValueError('evaluation.classification_digits must be a nonnegative integer')
    value=settings['output_subdir']
    if not isinstance(value,str) or not value.strip() or Path(value).is_absolute() or ':' in value or '\\' in value:
        raise ValueError('evaluation.output_subdir must be a confined relative directory')
    if any(part in ('','.','..') for part in value.split('/')):
        raise ValueError('evaluation.output_subdir cannot contain empty/dot/parent components')
    validate_log_filename(settings['log_file'],'evaluation.log_file')
    if type(settings['hash_chunk_bytes']) is not int or settings['hash_chunk_bytes']<1:
        raise ValueError('evaluation.hash_chunk_bytes must be a positive integer')
    # Keep configuration independent of Torch and the engine package.
    profile = settings.get('profile', {})
    if not isinstance(profile, dict) or type(profile.get('enabled', False)) is not bool:
        raise ValueError('evaluation.profile must be a mapping with boolean enabled')
    for key, default in (('batch_size', 8), ('warmup_batches', 5), ('measured_batches', 20)):
        value = profile.get(key, default)
        if type(value) is not int or value < (0 if key == 'warmup_batches' else 1):
            raise ValueError(f'evaluation.profile.{key} has an invalid integer value')


def path_of(relative_or_absolute: str) -> Path:
    path = Path(relative_or_absolute).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def dataset_path(cfg: dict, value: str, description: str = 'path') -> Path:
    """Resolve a data path without permitting dataset, symlink or junction escapes."""
    data = cfg['data']
    dataset = data['dataset']
    if dataset not in OFFICIAL_SPLITS:
        raise ValueError(f'Unsupported data.dataset: {dataset!r}')
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{description} must be a nonempty YAML path')
    if not isinstance(data['storage_root'],str) or not data['storage_root'].strip():
        raise ValueError('data.storage_root must be a nonempty YAML path')
    storage = path_of(data['storage_root'])
    root = path_of(data['root'])
    if not root.is_relative_to(storage) or root == storage:
        raise ValueError(f'data.root must be a dataset directory under data.storage_root {storage}: {root}')
    directory = root.relative_to(storage).parts[0].casefold().replace('-','_')
    if directory != dataset:
        raise ValueError(f'Dataset directory {directory!r} does not match data.dataset {dataset!r}')
    resolved = path_of(value)
    if not resolved.is_relative_to(root):
        raise ValueError(f'{description} must remain under data.root {root}: {resolved}')
    return resolved


def validate_split_protocol(cfg:dict)->None:
    """The clean protocol is explicit, MM-only and keeps test membership fixed."""
    data=cfg['data']
    protocol=data.get('split_protocol','official')
    if protocol not in ('official',CLEAN_MM_PROTOCOL):
        raise ValueError('data.split_protocol must be official or clean_exact_pairs_v1')
    if protocol=='official':
        return
    if data['dataset']!='mm_health':
        raise ValueError('The clean split protocol is supported for MM-Health only')
    if data.get('clean_split_priority')!=['test','validation','train']:
        raise ValueError('Clean split priority must be exactly [test, validation, train]')
    if any(data.get(key) is not True for key in ('reject_cross_split_duplicates','reject_cross_split_source_ids')):
        raise ValueError('The clean protocol requires strict cross-split content and source-ID checks')
    if data.get('within_split_duplicates')!='retain_same_label_articles':
        raise ValueError('The clean protocol preserves distinct same-label articles within a retained split')
    if data.get('auto_extract_archives') is not False:
        raise ValueError('The clean protocol requires pre-extracted raw files; automatic raw extraction is disabled')


def validate_snli_image_overlaps(data: dict) -> None:
    """An official-row exception must identify exact images and both byte hashes."""
    entries = data.get('allowed_image_content_overlaps', [])
    if not isinstance(entries, list):
        raise ValueError('data.allowed_image_content_overlaps must be an explicit list')
    if entries and data.get('snli_format', 'jsonl') != 'parquet':
        raise ValueError('Documented image-content exceptions require Parquet source image hashes')
    official = OFFICIAL_SPLITS['snli_ve']
    seen = set()
    fields = {'splits', 'image_ids', 'source_image_sha256', 'processed_image_sha256'}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != fields:
            raise ValueError('SNLI image exceptions require splits, image_ids and source/processed SHA256')
        splits = entry['splits']
        if (not isinstance(splits, list) or len(splits) != 2
                or any(not isinstance(split, str) or split not in official for split in splits)
                or len(set(splits)) != 2 or splits != sorted(splits, key=official.index)):
            raise ValueError('SNLI image exception splits must be two distinct official splits in canonical order')
        identities = entry['image_ids']
        if (not isinstance(identities, dict) or set(identities) != set(splits)
                or any(not isinstance(value, str) or not re.fullmatch(r'[0-9]+', value, flags=re.ASCII)
                       for value in identities.values()) or len(set(identities.values())) != 2):
            raise ValueError('SNLI image exception image_ids must name distinct numeric IDs for exactly its splits')
        for key in ('source_image_sha256', 'processed_image_sha256'):
            if not isinstance(entry[key], str) or not re.fullmatch(r'[0-9a-f]{64}', entry[key]):
                raise ValueError(f'SNLI image exception {key} must be a lowercase SHA256 digest')
        identity = (tuple(splits), tuple(identities[split] for split in splits),
                    entry['source_image_sha256'], entry['processed_image_sha256'])
        if identity in seen:
            raise ValueError('Duplicate SNLI image-content exception')
        seen.add(identity)


def validate_data_paths(cfg: dict) -> None:
    """Check all configured preprocessing paths before any writes or extraction."""
    data = cfg['data']
    validate_split_protocol(cfg)
    if data['dataset'] == 'snli_ve':
        validate_snli_image_overlaps(data)
    official = OFFICIAL_SPLITS.get(data['dataset'])
    if official is None or data['required_splits'] != official or data['test_splits'] != official[2:]:
        raise ValueError('Dataset adapters require the exact official split lists and order')
    keys = ['root', 'raw_dir', 'prepared_dir', 'image_dir', 'prepare_log']
    if data['dataset'] == 'mirage_news':
        keys.append('parquet_dir')
    elif data['dataset'] == 'mm_health':
        keys.extend(['raw_json', 'extracted_image_root'])
    elif data.get('snli_format','jsonl') == 'parquet':
        keys.append('parquet_dir')
    else:
        keys.append('flickr_image_dir')
    paths = {key: dataset_path(cfg, data[key], f'data.{key}') for key in keys}
    raw, prepared = paths['raw_dir'], paths['prepared_dir']
    flat_source = raw == paths['root'] and prepared != raw and prepared.is_relative_to(raw)
    if raw.is_relative_to(prepared) or (prepared.is_relative_to(raw) and not flat_source):
        raise ValueError('Raw/prepared trees must be disjoint, or raw_dir must equal the dataset root with a separate prepared subdirectory')
    for key in ('image_dir', 'prepare_log'):
        if not paths[key].is_relative_to(prepared) or paths[key] == prepared:
            raise ValueError(f'data.{key} must be inside data.prepared_dir')
    if paths['prepare_log'].suffix.lower()!='.log':
        raise ValueError('data.prepare_log must end in .log and cannot collide with a manifest/image')
    inputs = [paths[key] for key in ('parquet_dir', 'raw_json', 'extracted_image_root') if key in paths]
    if data['dataset'] == 'snli_ve':
        if data.get('snli_format','jsonl') == 'jsonl':
            annotations = data.get('annotation_files')
            if not isinstance(annotations, dict) or set(annotations) != set(official):
                raise ValueError('data.annotation_files must map train, validation and test to official JSONL paths')
            inputs.extend(dataset_path(cfg, annotations[split], f'data.annotation_files.{split}') for split in official)
            inputs.append(paths['flickr_image_dir'])
    if data['dataset'] == 'mm_health':
        for key in ('archives', 'image_search_roots'):
            if not isinstance(data[key], list):
                raise ValueError(f'data.{key} must be a list of YAML paths')
            if not data[key] and (key == 'image_search_roots' or data['auto_extract_archives']):
                raise ValueError(f'data.{key} cannot be empty when required for image resolution/extraction')
            inputs.extend(dataset_path(cfg, p, f'data.{key}') for p in data[key])
    if any(not path.is_relative_to(raw) for path in inputs):
        raise ValueError('All source metadata, Parquet, archive and image-search paths must be inside data.raw_dir')
    if any(path.is_relative_to(prepared) for path in inputs):
        raise ValueError('Source inputs must not be located inside data.prepared_dir')


def merge_config(base: dict, override: dict) -> dict:
    """Apply nested mapping overrides without modifying the input profiles."""
    result = copy.deepcopy(base)
    for name, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(name), dict):
            result[name] = merge_config(result[name], value)
        else:
            result[name] = copy.deepcopy(value)
    return result


def _read_config_yaml(filename: Path, ancestors: tuple[Path, ...] = ()) -> dict:
    filename = filename.resolve()
    if filename in ancestors:
        raise ValueError(f'Cyclic YAML inheritance: {filename}')
    if not filename.is_file():
        raise FileNotFoundError(f"Missing YAML config: {filename}")
    with filename.open(encoding="utf8") as handle:
        # Both implementations use PyYAML's safe constructors. The C parser
        # avoids repeatedly interpreting the same large suite YAML in Python.
        # Minimal installations remain supported without requiring libyaml.
        loader=getattr(yaml,'CSafeLoader',yaml.SafeLoader)
        logging.debug('Read configuration %s with %s',filename,loader.__name__)
        config = yaml.load(handle,Loader=loader)
    if not isinstance(config, dict):
        raise ValueError(f"YAML must be a mapping: {filename}")
    if 'extends' not in config:
        return config
    parent = config.pop('extends')
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError(f'Expected a parent YAML path: {filename}')
    return merge_config(_read_config_yaml(path_of(parent), (*ancestors, filename)), config)


def read_config(path: str | Path) -> dict:
    filename = path_of(path)
    return validate_config(_read_config_yaml(filename), source=str(filename))


def validate_config(config:dict,*,purpose='general',source='configuration')->dict:
    """Central contract for YAML files and already-resolved in-memory settings.

    General validation permits explicitly marked inference-only zero-step
    configurations and historical semidefinite audit problems. Training adds
    the strict proximal/inference checks without changing archived dictionaries.
    """
    if purpose not in ('general','training','inference'):
        raise ValueError('Configuration purpose must be general, training or inference')
    if not isinstance(config, dict):
        raise ValueError(f"YAML must be a mapping: {source}")
    try:
        return _validate_config_fields(config,purpose)
    except KeyError as exc:
        raise ValueError(f'Missing required configuration field {exc.args[0]!r}: {source}') from exc


def _validate_config_fields(config,purpose):
    mandatory = ['project','data','model','geometry','training','environment','evaluation','logging','workflow']
    if any(key not in config for key in mandatory):
        raise ValueError(f"Missing config sections: {[x for x in mandatory if x not in config]}")
    for key in mandatory:
        if not isinstance(config[key],dict):raise ValueError(f'{key} must be a mapping')
    validate_model_settings(config['model'],geometry=config['geometry'],project=config['project'])
    if not isinstance(config['data']['labels'],list) or not config['data']['labels']:
        raise ValueError('data.labels must be a nonempty list of class names')
    if config['model']['num_classes'] != len(config['data']['labels']):
        raise ValueError('model.num_classes must match data.labels length')
    if config['model']['num_classes'] not in (2,3,4):
        raise ValueError('BMRGA starter supports 2-4 single-label classes only')
    data=config['data']
    labels=data['labels']
    if any(not isinstance(label,str) or not label.strip() for label in labels) or len({s.lower() for s in labels})!=len(labels):
        raise ValueError('data.labels must contain unique nonempty class names')
    required=data['required_splits'];tests=data['test_splits']
    for key,values in (('required_splits',required),('test_splits',tests)):
        if not isinstance(values,list) or not values or any(not isinstance(s,str) or not s or Path(s).name!=s or '/' in s or '\\' in s or s in ('.','..') for s in values):
            raise ValueError(f'data.{key} must be a nonempty list of safe split names')
        if len(set(values))!=len(values):raise ValueError(f'data.{key} has duplicate split names')
    if not {'train','validation'}.issubset(required) or not set(tests).issubset(required) or {'train','validation'}.intersection(tests):
        raise ValueError('Required splits must include train/validation and disjoint configured tests')
    official=OFFICIAL_SPLITS.get(data['dataset'])
    if official is None or required!=official or tests!=official[2:]:
        raise ValueError('Dataset adapters require the exact official split lists and order; no benchmark splits may be omitted')
    allowed=data['allowed_test_pair_overlaps']
    canonical={frozenset(('test2_bbc_dalle','test4_bbc_sdxl')),frozenset(('test3_cnn_dalle','test5_cnn_sdxl'))}
    if not isinstance(allowed,list) or any(not isinstance(pair,list) or len(pair)!=2 or any(not isinstance(name,str) for name in pair) or len(set(pair))!=2 or not set(pair).issubset(tests) for pair in allowed):
        raise ValueError('allowed_test_pair_overlaps must name distinct official test splits only')
    encoded=[frozenset(pair) for pair in allowed]
    if len(set(encoded))!=len(encoded) or any(pair not in canonical for pair in encoded) or (data['dataset']!='mirage_news' and allowed):
        raise ValueError('Only the documented MiRAGeNews same-publisher test-pair overlaps are permitted')
    maximum=data['max_samples_per_split']
    if maximum is not None and (type(maximum) is not int or maximum<1):
        raise ValueError('data.max_samples_per_split must be null or a positive integer')
    for key in ('reject_cross_split_duplicates','reject_cross_split_source_ids'):
        if type(data[key]) is not bool:raise ValueError(f'data.{key} must be boolean')
    duplicate_policy=data.get('within_split_duplicates','error')
    if duplicate_policy not in ('error','retain_same_label_articles','retain_official_annotations'):
        raise ValueError('Unsupported data.within_split_duplicates policy')
    if duplicate_policy=='retain_same_label_articles' and data['dataset']!='mm_health':
        raise ValueError('Article-preserving within-split duplicate policy is MM-Health only')
    if duplicate_policy=='retain_official_annotations' and data['dataset']!='snli_ve':
        raise ValueError('Official annotation retention is SNLI-VE only')
    if data['image_format']!='JPEG' or type(data['image_quality']) is not int or not 1<=data['image_quality']<=100:
        raise ValueError('Prepared images require image_format: JPEG and integer quality in [1,100]')
    if data['dataset']=='mirage_news':
        if labels!=['real','fake']:raise ValueError('MiRAGeNews source indices require labels: [real, fake]')
        if type(data['parquet_batch_size']) is not int or data['parquet_batch_size']<1:
            raise ValueError('data.parquet_batch_size must be a positive integer')
    elif data['dataset']=='mm_health':
        if type(data['auto_extract_archives']) is not bool:
            raise ValueError('data.auto_extract_archives must be boolean')
        if data['pairing_protocol']!='single_variant':raise ValueError('Only explicit single_variant MM-Health pairing is implemented')
        if type(data['image_index']) is not int or data['image_index']<0:raise ValueError('data.image_index must be a nonnegative integer')
        if data['text_variant']!='original' or data['image_variant']!='original':
            raise ValueError('The supported MM-Health protocol requires original/original variants')
        if data['labels']!=['reliable','unreliable']:
            raise ValueError('MM-Health Task 1 requires labels: [reliable, unreliable]')
        if type(data['allow_basename_fallback']) is not bool:
            raise ValueError('data.allow_basename_fallback must be boolean')
        if type(data['metadata_read_chunk_bytes']) is not int or data['metadata_read_chunk_bytes']<1:
            raise ValueError('data.metadata_read_chunk_bytes must be a positive integer')
        if type(data['max_smoke_metadata_bytes']) is not int or data['max_smoke_metadata_bytes']<1:
            raise ValueError('data.max_smoke_metadata_bytes must be a positive integer')
        if not isinstance(data['archives'],list) or any(not isinstance(p,str) or not p for p in data['archives']):
            raise ValueError('data.archives must be a list of archive paths')
        mapping=data['raw_label_mapping']
        if mapping is not None and (not isinstance(mapping,dict) or not mapping or any(type(k) is not str or v not in labels for k,v in mapping.items())):
            raise ValueError('data.raw_label_mapping must be null or a mapping of quoted source labels to configured class names')
    elif data['dataset']=='snli_ve':
        if data.get('snli_format','jsonl') not in ('jsonl','parquet'):
            raise ValueError('data.snli_format must be jsonl or parquet')
        if labels != ['entailment', 'neutral', 'contradiction']:
            raise ValueError('SNLI-VE requires labels: [entailment, neutral, contradiction]')
        if config['model']['num_classes'] != 3 or data['positive_label'] is not None:
            raise ValueError('SNLI-VE requires three classes and positive_label: null')
        if data.get('split_protocol', 'official') != 'official':
            raise ValueError('SNLI-VE uses the official image-disjoint splits')
        if any(data.get(key) is not True for key in ('reject_cross_split_duplicates', 'reject_cross_split_source_ids')):
            raise ValueError('SNLI-VE requires strict pair and source-ID leakage checks')
        if data.get('allowed_test_pair_overlaps'):
            raise ValueError('SNLI-VE cannot permit cross-test overlaps')
        if data.get('snli_format','jsonl') == 'jsonl':
            if type(data.get('snli_max_line_bytes')) is not int or data['snli_max_line_bytes'] < 1:
                raise ValueError('data.snli_max_line_bytes must be a positive integer')
        elif type(data.get('parquet_batch_size')) is not int or data['parquet_batch_size'] < 1:
            raise ValueError('data.parquet_batch_size must be a positive integer')
        expected = data.get('expected_split_counts')
        if expected is not None and (not isinstance(expected, dict) or set(expected) != set(official)
                or any(type(value) is not int or value < 1 for value in expected.values())):
            raise ValueError('data.expected_split_counts must map all three splits to positive integer counts')
    else:raise ValueError(f'Unsupported data.dataset: {data["dataset"]}')
    if config['training']['threshold']['enabled'] and config['model']['num_classes'] != 2:
        raise ValueError('Threshold tuning is binary-only; disable for multiclass')
    if purpose=='training':
        if config['geometry'].get('inference_only',False):
            raise ValueError('An inference_only geometry configuration cannot train')
        if config['geometry']['proximal_strength']<=0:
            raise ValueError('Training requires strictly positive geometry.proximal_strength')
    if config['training']['device'] not in ('auto','cpu','cuda'):
        raise ValueError('training.device must be auto, cpu or cuda')
    if config['training']['precision'] not in ('auto','fp32','fp16','bf16'):
        raise ValueError('training.precision must be auto, fp32, fp16 or bf16')
    if type(config['training']['non_blocking_transfer']) is not bool:
        raise ValueError('training.non_blocking_transfer must be boolean')
    if config['training']['cublas_workspace_config'] not in (':4096:8',':16:8'):
        raise ValueError('training.cublas_workspace_config must be :4096:8 or :16:8')
    for key in ('prefetch_factor','max_cpu_threads'):
        if type(config['training'][key]) is not int or config['training'][key]<1:
            raise ValueError(f'training.{key} must be a positive integer')
    selected=config['training']['num_workers']
    if selected!='auto' and (type(selected) is not int or selected<0):
        raise ValueError('training.num_workers must be auto or a nonnegative integer')
    if type(config['training']['max_workers']) is not int or config['training']['max_workers']<0:
        raise ValueError('training.max_workers must be a nonnegative integer')
    selected=config['training']['cpu_threads']
    if selected!='auto' and (type(selected) is not int or selected<1):
        raise ValueError('training.cpu_threads must be auto or a positive integer')
    for key in ('pin_memory','persistent_workers','tf32'):
        if type(config['training'][key]) is not bool:raise ValueError(f'training.{key} must be boolean')
    env=config['environment']
    validate_log_filename(env['log_file'],'environment.log_file')
    for key in ('requirements_file','log_file'):
        if not isinstance(env[key],str) or not env[key].strip():raise ValueError(f'environment.{key} must be a nonempty path')
    if type(env['check_imports']) is not bool:raise ValueError('environment.check_imports must be boolean')
    for key in ('check_on_start','probe_on_start','require_cuda'):
        if type(env[key]) is not bool:raise ValueError(f'environment.{key} must be boolean')
    if type(env['cuda_probe_size']) is not int or not 1<=env['cuda_probe_size']<=64:
        raise ValueError('environment.cuda_probe_size must be an integer in [1,64]')
    timeout = env.get('driver_query_timeout_seconds', 5.)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('environment.driver_query_timeout_seconds must be finite and positive')
    validate_training_settings(config)
    validate_evaluation_settings(config)
    from ..engine.research_settings import validate_research_settings
    validate_research_settings(config['evaluation'].get('research'))
    validate_data_paths(config)
    validate_experiment_settings(config)
    if 'diverge' in config and 'diverge' not in config.get('experiments',{}):
        from .diverge_config import validate_options
        validate_options(config)
    validate_paper_reporting(config.get('paper_reporting'))
    workflow=config['workflow']
    for key in ('prepare_if_missing','resume_existing','evaluate_after_training'):
        if type(workflow[key]) is not bool:raise ValueError(f'workflow.{key} must be boolean')
    return copy.deepcopy(config)


def validate_experiment_settings(cfg:dict)->None:
    """Check shared dataset/regime declarations without constructing any model."""
    experiments=cfg.get('experiments')
    if experiments is None:return
    if not isinstance(experiments,dict):raise ValueError('experiments must be a mapping')
    enabled=experiments.get('enabled',False)
    if type(enabled) is not bool:raise ValueError('experiments.enabled must be boolean')
    if 'diverge' in experiments:
        from .diverge_config import validate_suite
        validate_suite(cfg)
        return
    if 'roadmap' in experiments:
        from .discriminative_config import validate_roadmap
        validate_roadmap(cfg)
        return
    if not enabled or 'scientific' not in experiments:return
    if type(experiments.get('cleanup_checkpoints')) is not bool:
        raise ValueError('experiments.cleanup_checkpoints must be boolean')
    if experiments['cleanup_checkpoints'] and experiments.get('retention')!={'mode':'dependency_aware'}:
        raise ValueError('Scientific cleanup requires experiments.retention.mode: dependency_aware')
    scientific=experiments['scientific']
    if not isinstance(scientific,dict):raise ValueError('experiments.scientific must be a mapping')
    if scientific['action'] not in ('plan','validate','dry_run','execute','resume','summarize'):
        raise ValueError('Unknown experiments.scientific.action')
    if scientific.get('phase','matched') not in ('pilot','matched'):
        raise ValueError('experiments.scientific.phase must be pilot or matched')
    if type(scientific.get('pilot_seed',42)) is not int or scientific.get('pilot_seed',42)!=42:
        raise ValueError('The prespecified scientific pilot seed must be 42')
    reporting=scientific['reporting']
    if not isinstance(reporting,dict):raise ValueError('Scientific reporting must be a mapping')
    if reporting['dataset']!=cfg['data']['dataset'] or reporting['classes']!=cfg['model']['num_classes']:
        raise ValueError('Scientific reporting dataset/classes differ from the model/data contract')
    regimes=scientific['regimes']
    if not isinstance(regimes,dict) or set(regimes)!={'fine_tuned','frozen','alternative'}:
        raise ValueError('Scientific experiments must register all three encoder regimes')
    for name,settings in regimes.items():
        overrides=settings.get('model_overrides') if isinstance(settings,dict) else None
        if not isinstance(overrides,dict):raise ValueError(f'Scientific regime {name} requires model_overrides')
        candidate={**cfg['model'],**overrides}
        validate_model_settings(candidate,geometry=cfg['geometry'],project={'encoder_regime':name})
    variants=experiments['variants'];families=scientific['families']
    if not isinstance(variants,dict) or variants.get('full')!={}:
        raise ValueError('Scientific experiments require a Full reference with empty overrides')
    head_fields={'fusion_mode','fusion_hidden_dim','fusion_dropout','cross_attention_heads',
                 'geometry_mode','metric_rank','subprototypes_per_class'}
    for name,overrides in variants.items():
        if not isinstance(name,str) or not re.fullmatch('[a-z][a-z0-9_]*',name) or not isinstance(overrides,dict):
            raise ValueError('Scientific variants require safe names and override mappings')
        candidate=copy.deepcopy(cfg)
        for dotted,value in overrides.items():
            if not isinstance(dotted,str) or '.' not in dotted or isinstance(value,(dict,list,tuple,set)):
                raise ValueError(f'Scientific variant {name} has an invalid scalar override')
            section,*keys=dotted.split('.')
            if section=='model' and (len(keys)!=1 or keys[0] not in head_fields):
                raise ValueError(f'Scientific variant {name} must preserve shared encoders/preprocessing: {dotted}')
            if section not in ('model','geometry') and dotted not in ('training.auxiliary_losses.eta_base','training.auxiliary_losses.eta_modality'):
                raise ValueError(f'Scientific variant {name} cannot change the data or training protocol: {dotted}')
            target=candidate[section]
            for key in keys[:-1]:
                if key not in target or not isinstance(target[key],dict):
                    raise ValueError(f'Scientific variant {name} has an unknown override: {dotted}')
                target=target[key]
            if keys[-1] not in target and dotted not in ('model.fusion_hidden_dim','geometry.regularization_space'):
                raise ValueError(f'Scientific variant {name} has an unknown override: {dotted}')
            target[keys[-1]]=value
        validate_model_settings(candidate['model'],geometry=candidate['geometry'],project=candidate['project'])
        validate_training_settings(candidate)
    expected_families={'main','mechanism','frozen','alternative','interventions','solver',
                       'sensitivity','robustness','statistics','confirmatory'}
    if not isinstance(families,dict) or set(families)!=expected_families:
        raise ValueError('Scientific families must register the complete execution chain')
    for name,settings in families.items():
        if not isinstance(settings,dict) or type(settings.get('enabled')) is not bool:
            raise ValueError(f'Scientific family {name} requires boolean enabled')
        if settings.get('regime') not in regimes:raise ValueError(f'Scientific family {name} has an unknown encoder regime')
        names=settings.get('variants')
        if not isinstance(names,list) or not names or any(not isinstance(value,str) for value in names) or len(set(names))!=len(names) or any(value not in variants for value in names):
            raise ValueError(f'Scientific family {name} requires distinct registered variants')
        if settings['enabled'] and name in ('main','mechanism','frozen','alternative','sensitivity','confirmatory') and cfg['geometry'].get('inference_only',False):
            raise ValueError(f'Training family {name} cannot use inference_only geometry')


def validate_paper_reporting(settings)->None:
    """Validate optional paper declarations without importing target references."""
    if settings is None:return
    fields={'output_dir','source_configs','allowed_mechanism_versions','expected_seeds',
        'ood_splits','generator_splits','matched_seed','confidence','primary_controls',
        'full_method','table_precision','score_scale','publication_references',
        'include_published','require_complete','high_confidence_threshold','refresh_derived',
        'consistency_atol','consistency_rtol'}
    if (not isinstance(settings,dict) or not fields.issubset(settings)
            or set(settings)-fields-{'multiseed_variants'}):
        raise ValueError('paper_reporting requires fields '+', '.join(sorted(fields))+
                         '; optional: multiseed_variants')
    def names(value,field):
        if (not isinstance(value,list) or not value or
                any(not isinstance(item,str) or not item.strip() or item!=item.strip() or
                    any(ord(char)<32 for char in item) for item in value) or
                len(set(value))!=len(value)):
            raise ValueError(f'paper_reporting.{field} must contain distinct nonempty names/paths')
        return value
    for field in ('source_configs','allowed_mechanism_versions','primary_controls'):
        names(settings[field],field)
    if 'multiseed_variants' in settings:
        roster=names(settings['multiseed_variants'],'multiseed_variants')
        if not {settings['full_method'],*settings['primary_controls']}.issubset(roster):
            raise ValueError('paper_reporting multi-seed methods must include Full and every paired primary control')
    for field in ('output_dir','publication_references'):
        names([settings[field]],field)
    if any(Path(value).suffix.lower() not in ('.yaml','.yml') for value in settings['source_configs']):
        raise ValueError('paper_reporting.source_configs must name YAML configurations')
    if len({path_of(value) for value in settings['source_configs']})!=len(settings['source_configs']):
        raise ValueError('paper_reporting.source_configs aliases the same configuration more than once')
    if Path(settings['publication_references']).suffix.lower() not in ('.yaml','.yml'):
        raise ValueError('paper_reporting.publication_references must name a YAML declaration')
    seeds=settings['expected_seeds']
    if (not isinstance(seeds,list) or not seeds or
            any(type(seed) is not int or not 0<=seed<2**32 for seed in seeds) or len(set(seeds))!=len(seeds)):
        raise ValueError('paper_reporting.expected_seeds must contain distinct uint32 seeds')
    if type(settings['matched_seed']) is not int or settings['matched_seed']!=42:
        raise ValueError('paper_reporting.matched_seed must be the prespecified seed 42')
    if settings['full_method']!='full' or 'full' in settings['primary_controls']:
        raise ValueError('paper_reporting uses canonical full separately from primary controls')
    if settings['ood_splits']!=OFFICIAL_SPLITS['mirage_news'][3:]:
        raise ValueError('paper_reporting.ood_splits must contain the four official OOD splits in order')
    expected={'DALL_E':OFFICIAL_SPLITS['mirage_news'][3:5],'SDXL':OFFICIAL_SPLITS['mirage_news'][5:7]}
    if settings['generator_splits']!=expected:
        raise ValueError('paper_reporting.generator_splits must preserve the official DALL_E and SDXL memberships')
    for field in ('confidence','high_confidence_threshold','consistency_atol','consistency_rtol'):
        value=settings[field]
        if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value):
            raise ValueError(f'paper_reporting.{field} must be finite numeric data')
        if field=='confidence' and not 0<value<1:
            raise ValueError('paper_reporting.confidence must be strictly between zero and one')
        if field=='high_confidence_threshold' and not 0<=value<=1:
            raise ValueError('paper_reporting.high_confidence_threshold must lie in [0,1]')
        if field.startswith('consistency_') and value<0:
            raise ValueError(f'paper_reporting.{field} must be nonnegative')
    if type(settings['table_precision']) is not int or not 0<=settings['table_precision']<=10:
        raise ValueError('paper_reporting.table_precision must be an integer within [0,10]')
    if isinstance(settings['score_scale'],bool) or settings['score_scale'] not in (1,100):
        raise ValueError('paper_reporting.score_scale must be 1 or 100')
    for field in ('include_published','require_complete','refresh_derived'):
        if type(settings[field]) is not bool:raise ValueError(f'paper_reporting.{field} must be boolean')


def output_dir(cfg: dict) -> Path:
    p = path_of(cfg['project']['output_dir']) / cfg['project']['run_name']
    p.mkdir(parents=True, exist_ok=True)
    return p


def available_cpus() -> int:
    return max(1,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1))


def cpu_threads(cfg: dict) -> int:
    selected=cfg['training']['cpu_threads']
    return max(1,min(cfg['training']['max_cpu_threads'],available_cpus()//4)) if selected=='auto' else int(selected)


def num_workers(cfg: dict) -> int:
    selected = cfg['training']['num_workers']
    if selected == 'auto':
        # Train and validation can retain simultaneous persistent worker pools.
        # Reserve main-process compute threads, then divide the remaining CPU
        # capacity across the YAML-declared concurrent pool budget.
        capacity=max(0,available_cpus()-cpu_threads(cfg))
        return min(capacity//cfg['training']['worker_pool_budget'],int(cfg['training']['max_workers']))
    return int(selected)
