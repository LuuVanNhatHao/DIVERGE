"""Versioned completion protocol validation, separate from the archived roadmap."""
from __future__ import annotations
import math
import re
from pathlib import Path


def validate_suite(cfg):
    from .config import ROOT,path_of
    suite=cfg['experiments']['diverge']
    required={'action','output_dir','seeds','pilot_seed','pilot_variants','variants',
              'gate_policy','continue_on_error','cleanup_checkpoints','reporting','primary_estimand'}
    if not isinstance(suite,dict) or not required.issubset(suite) or set(suite)-required-{'retention','multiseed_variants','execution'}:
        raise ValueError('Incomplete DIVERGE suite declaration')
    if 'execution' in suite:
        from ..experiments.source_execution import validate_execution
        validate_execution(suite['execution'])
    if suite['action'] not in ('plan','pilot','execute','summarize','cleanup'):raise ValueError('Unknown DIVERGE action')
    if suite['gate_policy']!='report_only':raise ValueError('Completion protocol records original quality gates without outcome-dependent omission')
    if type(suite['cleanup_checkpoints']) is not bool:raise ValueError('cleanup_checkpoints must be boolean')
    retention=suite.get('retention')
    if retention is not None:
        if (not isinstance(retention,dict) or set(retention)!={'mode','keep_best_variants'} or
                retention['mode']!='dependency_aware' or not isinstance(retention['keep_best_variants'],list) or
                any(not isinstance(name,str) for name in retention['keep_best_variants']) or
                len(set(retention['keep_best_variants']))!=len(retention['keep_best_variants']) or
                not set(retention['keep_best_variants']).issubset(suite['variants'])):
            raise ValueError('DIVERGE retention requires dependency_aware mode and registered unique keep_best_variants')
    if suite['cleanup_checkpoints'] and retention is None:raise ValueError('Checkpoint cleanup requires an explicit dependency-aware retention policy')
    if type(suite['continue_on_error']) is not bool:raise ValueError('continue_on_error must be boolean')
    seeds=suite['seeds']
    if not isinstance(seeds,list) or not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or not 0<=s<2**32 for s in seeds):
        raise ValueError('Seeds must be unique uint32 values')
    if suite['pilot_seed'] not in seeds:raise ValueError('Pilot seed must be registered')
    if suite['primary_estimand'] not in ('ood_split_mean','test'):raise ValueError('Explicit primary estimand required')
    if (cfg['data']['dataset']=='mirage_news')!=(suite['primary_estimand']=='ood_split_mean'):
        raise ValueError('Compatibility primary is split-mean OOD for MiRAGeNews and test for Health')
    root=path_of(suite['output_dir'])
    if not root.is_relative_to(ROOT/'outputs') or root==ROOT/'outputs' or 'discriminative' in root.parts:
        raise ValueError('Use a new dedicated DIVERGE root outside historical discriminative runs')
    if not str(cfg['project'].get('mechanism_version','')).startswith('diverge'):
        raise ValueError('Explicit versioned DIVERGE method identity required')
    variants=suite['variants']
    if not isinstance(variants,dict) or variants.get('full',{}).get('overrides')!={}:
        raise ValueError('Full must be an unchanged, explicitly registered configuration')
    multiseed=suite.get('multiseed_variants')
    if multiseed is not None and (not isinstance(multiseed,list) or not multiseed or 'full' not in multiseed or
            len(set(multiseed))!=len(multiseed) or not set(multiseed).issubset(variants)):
        raise ValueError('multiseed_variants must uniquely declare Full and registered controls')
    for name,item in variants.items():
        if not re.fullmatch('[a-z][a-z0-9_]*',name) or set(item)!={'overrides','tables','depends_on'}:
            raise ValueError('Variants require safe names, overrides, tables and dependencies')
        if not isinstance(item['overrides'],dict) or not isinstance(item['tables'],list) or not item['tables']:
            raise ValueError('Variant overrides/tables malformed')
        if any(dep not in variants or dep==name for dep in item['depends_on']):raise ValueError('Unknown or self run dependency')
        for key,value in item['overrides'].items():
            if not key.startswith(('model.','geometry.','training.auxiliary_losses.','training.curriculum.losses.','project.encoder_regime')):
                raise ValueError('Variants must preserve data and common optimization budgets')
    if not set(suite['pilot_variants']).issubset(variants):raise ValueError('Unregistered pilot variant')
    required_variants={'full','text_only','image_only','late_fusion','concat_mlp','capacity_matched_mlp','cross_attention',
        'static','conditional_gating','jde_only','no_car','entropy_reliability','text_evidence','image_evidence','fixed_evidence',
        'alignment','independent','no_preservation','displacement_matched_gating','direct_logit','no_joint_base','no_unimodal',
        'utility_0_10','utility_0_25','rank_8','rank_32','original_frozen','alternative_ft','alternative_frozen'}
    if not required_variants.issubset(variants):raise ValueError('The twelve-table registry is missing required training controls')
    reporting=suite['reporting']
    if set(reporting)!={'output_dir','source_configs','published_manifest','require_complete','precision'}:
        raise ValueError('Twelve-table reporting requires roots, both sources, provenance and completeness policy')
    destination=path_of(reporting['output_dir'])
    if not destination.is_relative_to(ROOT/'outputs') or destination==ROOT/'outputs':raise ValueError('DIVERGE reports require a dedicated outputs subdirectory')
    validate_options(cfg)


def seeds_for_variant(cfg,variant):
    """Missing policy preserves the historical all-variants/all-seeds plan."""
    suite=cfg['experiments']['diverge']
    multiseed=suite.get('multiseed_variants')
    return list(suite['seeds']) if multiseed is None or variant in multiseed else [suite['pilot_seed']]


def validate_options(cfg):
    """Also validate generated/manual configurations with experiments disabled."""
    options=cfg.get('diverge')
    fields={'identity','correctness','diagnostics','sensitivity','statistics','pilot_gates','capacity_relative_tolerance'}
    if not isinstance(options,dict) or set(options)!=fields:raise ValueError('Incomplete DIVERGE scientific options')
    if options['identity']!={'method_display_name':'DIVERGE','mechanism_version':cfg['project']['mechanism_version']}:
        raise ValueError('Method identity differs from project')
    calibration=options['correctness']
    if set(calibration)!={'enabled','output_subdir','calibration_fraction','partition_seed','regularization_c','max_iterations','tolerance'}:
        raise ValueError('Declare all train-only correctness estimator settings')
    if type(calibration['enabled']) is not bool or not 0<calibration['calibration_fraction']<1:
        raise ValueError('Invalid correctness calibration policy')
    for field in ('regularization_c','tolerance'):
        if not math.isfinite(calibration[field]) or calibration[field]<=0:raise ValueError('Positive estimator numerical parameters required')
    if type(calibration['max_iterations']) is not int or calibration['max_iterations']<1:raise ValueError('Invalid estimator iteration budget')
    diagnostics=options['diagnostics']
    if set(diagnostics)!={'enabled','solver_steps','trace_sample_limit','reference_sample_limit','profile_solver','logit_scales','logit_match_tolerance'}:
        raise ValueError('Incomplete numerical diagnostic declaration')
    if diagnostics['solver_steps']!=[0,5,10,20,50,100]:raise ValueError('S2 requires the six registered solver budgets')
    for field in ('trace_sample_limit','reference_sample_limit'):
        if type(diagnostics[field]) is not int or diagnostics[field]<1:raise ValueError('Diagnostic roster must be positive')
    if any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in diagnostics['logit_scales']):
        raise ValueError('Logit scales must be finite nonnegative values')
    sensitivity=options['sensitivity']
    if set(sensitivity)!={'enabled','radius','proximal','preservation','evidence_temperature'}:
        raise ValueError('S3 inference sensitivity inventory incomplete')
    for field in ('radius','proximal','preservation','evidence_temperature'):
        values=sensitivity[field]
        if not isinstance(values,list) or len(values)!=3 or len(set(values))!=3 or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in values):
            raise ValueError('Each S3 scalar requires three distinct positive settings')
    statistics=options['statistics']
    if set(statistics)!={'test','confidence','alpha','planning_effect_pp','power','maximum_pairs','bootstrap_iterations','bootstrap_seed','assumptions'}:
        raise ValueError('Incomplete statistical analysis plan')
    if statistics['test'] not in ('paired_t','exact_sign_flip'):raise ValueError('Predeclare paired test')
    if not 0<statistics['confidence']<1 or not 0<statistics['alpha']<1 or not 0<statistics['power']<1:
        raise ValueError('Invalid statistical probabilities')
    if not isinstance(statistics['assumptions'],str) or not statistics['assumptions']:raise ValueError('Statistical assumptions must be explicit')
    for name in ('enabled','profile_solver'):
        if type(diagnostics[name]) is not bool:raise ValueError('Diagnostic switches must be boolean')
    if type(sensitivity['enabled']) is not bool:raise ValueError('Sensitivity enabled must be boolean')
    if not 0<=diagnostics['logit_match_tolerance']<float('inf'):raise ValueError('Invalid logit matching tolerance')
    if type(calibration['partition_seed']) is not int or not 0<=calibration['partition_seed']<2**32:raise ValueError('Correctness partition seed must be uint32')
    if not 0<options['capacity_relative_tolerance']<1:raise ValueError('Capacity mismatch tolerance must lie in (0,1)')
    if not 100<=statistics['bootstrap_iterations']<=100000 or statistics['maximum_pairs']<2 or statistics['planning_effect_pp']<=0:
        raise ValueError('Invalid statistical compute/effect declaration')
    for name in (calibration['output_subdir'],):
        if not isinstance(name,str) or not name or name in ('.','..') or Path(name).name!=name or any(c in name for c in '/\\:'):
            raise ValueError('Auxiliary artifacts require confined subdirectory names')
