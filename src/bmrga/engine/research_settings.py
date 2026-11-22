"""Validation of optional, YAML-declared post-checkpoint research protocols."""
from __future__ import annotations
import math
from pathlib import Path

from .interventions import MODES


ARTIFACTS = ('per_sample_predictions.csv', 'adaptation_effectiveness.csv',
             'modality_diagnostics.csv', 'robustness_summary.csv',
             'geometry_diagnostics.csv', 'solver_sweep.csv', 'profiling.csv')
SCIENTIFIC_ARTIFACTS = ('intervention_diagnostics.csv', 'adaptation_strata.csv')
INTERVENTIONS = set(MODES) | {'base', 'no_preservation', 'text_to_vision', 'image_to_text'}
KINDS = {'text_mask', 'text_truncate', 'image_blur', 'image_noise', 'image_jpeg'}


def _boolean(section, key):
    if type(section.get(key)) is not bool:
        raise ValueError(f'Research {key} must be boolean')


def artifact_names(settings):
    """Versioned evidence inventory; historical manifests keep their old schema."""
    version = settings.get('schema_version', 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError('Research schema_version must be 1 or 2')
    return ARTIFACTS + (SCIENTIFIC_ARTIFACTS if version == 2 else ())


def validate_research_settings(settings):
    if settings is None:
        return
    if not isinstance(settings, dict):
        raise ValueError('evaluation.research must be a mapping')
    _boolean(settings, 'enabled')
    if not settings['enabled']:
        return
    required = {'enabled', 'output_subdir', 'suite_output_subdir', 'mechanism', 'solver', 'robustness', 'statistics'}
    optional = {'schema_version', 'matching', 'strata', 'reporting', 'reference_by_seed'}
    if not required.issubset(settings) or set(settings) - required - optional:
        raise ValueError(f'Research protocol requires {sorted(required)} and only known optional settings')
    artifact_names(settings)
    for key in ('strata', 'reporting'):
        if key in settings and not isinstance(settings[key], dict):
            raise ValueError(f'Research {key} must be a mapping')
    if 'reference_by_seed' in settings:
        _boolean(settings, 'reference_by_seed')
    if 'matching' in settings:
        from .matching import validate_matching_settings
        validate_matching_settings(settings['matching'])
    name = settings['output_subdir']
    if not isinstance(name, str) or not name or Path(name).name != name or name in ('.', '..') or '/' in name or '\\' in name:
        raise ValueError('Research output_subdir must be a safe single directory name')
    name=settings['suite_output_subdir']
    if not isinstance(name,str) or not name or Path(name).name!=name or name in ('.','..') or '/' in name or '\\' in name:
        raise ValueError('Research suite_output_subdir must be a safe directory name')
    mechanism = settings['mechanism']; solver = settings['solver']; robust = settings['robustness']
    for section in (mechanism, solver, robust):
        if not isinstance(section, dict):
            raise ValueError('Research stages must be mappings')
        _boolean(section, 'enabled')
    if mechanism['enabled']:
        interventions = mechanism['interventions']
        if (not isinstance(interventions, list) or not interventions
                or any(not isinstance(name, str) for name in interventions)
                or len(set(interventions)) != len(interventions) or set(interventions)-INTERVENTIONS
                or 'full' not in interventions or not {'base', 'disable_adaptation'}.intersection(interventions)):
            raise ValueError('Mechanism interventions require unique known names including full and disable_adaptation (or legacy base)')
        if mechanism['relation_reference_split'] != 'validation':
            raise ValueError('Mean relation must be estimated on validation only')
        limit = mechanism['reference_sample_limit']
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError('Reference sample limit must be null or a positive integer')
        if type(mechanism['shuffle_seed']) is not int or not 0 <= mechanism['shuffle_seed'] < 2**32:
            raise ValueError('Relation shuffle seed must be uint32')
    for section in (mechanism, solver):
        if not isinstance(section.get('modes'), list) or not section['modes']:
            raise ValueError('Mechanism/solver stages require explicit applicable geometry modes')
    if solver['enabled']:
        steps = solver['steps']
        if not isinstance(steps, list) or not steps or len(set(steps)) != len(steps) or any(type(x) is not int or x < 0 for x in steps):
            raise ValueError('Solver sweep steps must be distinct nonnegative integers')
        reference = solver['reference']; _boolean(reference, 'enabled')
        if reference['enabled']:
            options = reference['options']
            for key in ('max_iterations', 'max_line_search_steps'):
                if type(options.get(key)) is not int or options[key] < 1:
                    raise ValueError(f'Reference {key} must be positive')
            for key in ('gradient_tolerance', 'function_tolerance', 'stationarity_tolerance'):
                if not isinstance(options.get(key), (int, float)) or not math.isfinite(options[key]) or options[key] <= 0:
                    raise ValueError(f'Reference {key} must be finite and positive')
        profile = solver['profile']; _boolean(profile, 'enabled')
        for key, minimum in (('batch_size', 1), ('warmup_batches', 0), ('measured_batches', 1)):
            if type(profile.get(key)) is not int or profile[key] < minimum:
                raise ValueError(f'Research profiling {key} is invalid')
    if robust['enabled']:
        conditions = robust['conditions']
        if not isinstance(conditions, list) or not conditions:
            raise ValueError('Robustness requires explicit corruption conditions')
        identifiers = set()
        for item in conditions:
            if not isinstance(item, dict) or item.get('kind') not in KINDS:
                raise ValueError('Unknown robustness corruption kind')
            severity = item.get('severity')
            if type(severity) not in (int, float) or not math.isfinite(severity) or severity < 0:
                raise ValueError('Corruption severity must be finite and nonnegative')
            if item['kind'] != 'image_blur' and severity > 1:
                raise ValueError('Normalized corruption severities must be at most one')
            if item['kind'] == 'image_jpeg' and severity > 0 and (type(item.get('jpeg_quality')) is not int or not 1 <= item['jpeg_quality'] <= 100):
                raise ValueError('JPEG quality must be explicitly configured in [1,100]')
            identity = item['kind'], float(severity)
            if identity in identifiers:
                raise ValueError('Duplicate robustness condition')
            identifiers.add(identity)
        if type(robust['seed']) is not int or not 0 <= robust['seed'] < 2**32:
            raise ValueError('Robustness seed must be uint32')
        for key in ('margin_edges', 'disagreement_edges'):
            edges = robust[key]
            if (not isinstance(edges, list) or len(edges) < 2
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in edges)
                    or any(a >= b for a, b in zip(edges, edges[1:]))):
                raise ValueError(f'{key} must contain increasing finite validation-prespecified edges')
        if set(robust['reference_variants']) != {'text', 'image'} or type(robust['reference_seed']) is not int:
            raise ValueError('Fixed modality references require variant names and one declared seed')
        if type(robust['reference_fusion_threshold']) not in (int,float) or not 0<robust['reference_fusion_threshold']<1:
            raise ValueError('Fixed reference fusion threshold must lie strictly within (0,1)')
        weights=robust['auc_weights']
        if (not isinstance(weights,dict) or set(weights)!={c['kind'] for c in conditions}
                or any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in weights.values())
                or not math.isclose(sum(weights.values()),1.,abs_tol=1e-10)):
            raise ValueError('Robustness AUC weights must cover configured kinds and sum to one')
    statistics = settings['statistics']; _boolean(statistics, 'enabled')
    if statistics['enabled']:
        confidence = statistics['confidence']
        if type(confidence) not in (int, float) or not 0 < confidence < 1:
            raise ValueError('Statistical confidence must lie in (0,1)')


def research_settings(cfg):
    settings = cfg['evaluation'].get('research')
    validate_research_settings(settings)
    return settings if settings and settings['enabled'] else None
