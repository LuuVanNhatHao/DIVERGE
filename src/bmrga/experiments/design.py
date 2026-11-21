"""Validated declarative scientific controls and sensitivity designs."""
from __future__ import annotations

import copy
import itertools
import math
import re


def _override(cfg, dotted, value):
    if not isinstance(dotted, str) or '.' not in dotted:
        raise ValueError('Variant overrides require section.key names')
    section,*keys=dotted.split('.');key='.'.join(keys)
    if section not in ('model','geometry') and dotted not in ('training.auxiliary_losses.eta_base','training.auxiliary_losses.eta_modality'):
        raise ValueError(f'Unknown or forbidden scientific variant override: {dotted}')
    current=cfg[section]
    for part in keys[:-1]:
        if not isinstance(current,dict) or part not in current:raise ValueError(f'Unknown scientific variant override: {dotted}')
        current=current[part]
    if keys[-1] not in current and (section,key) not in (('model','fusion_hidden_dim'),('geometry','regularization_space')):
        raise ValueError(f'Unknown scientific variant override: {dotted}')
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f'Nonfinite scientific variant override: {dotted}')
    # Full field validation still uses the production YAML reader after creation.
    if isinstance(value, (dict, list, tuple, set)):
        raise ValueError('Scientific variant overrides must be scalar values')
    return section, key, copy.deepcopy(value)


def custom_design(cfg, definitions):
    """Return named overrides without allowing split, path or budget mutations."""
    if not isinstance(definitions, dict) or not definitions or definitions.get('full') != {}:
        raise ValueError('Custom variants require a full reference with empty overrides')
    result = []
    for name, overrides in definitions.items():
        if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', name):
            raise ValueError('Variant names must be lowercase letters/digits/underscores')
        if not isinstance(overrides, dict):
            raise ValueError(f'Variant {name} overrides must be a mapping')
        for dotted, value in overrides.items():
            _override(cfg, dotted, value)
        result.append((name, copy.deepcopy(overrides)))
    # The complete reference is executed before the controls on a fresh plan.
    return sorted(result, key=lambda item: item[0] != 'full')


def sensitivity_design(cfg, grid, interactions):
    """One-at-a-time settings and explicit Cartesian interactions from YAML."""
    if not isinstance(grid, dict) or not grid:
        raise ValueError('sensitivity_grid must be a nonempty mapping')
    result = [('full', {})]
    for dotted, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f'Sensitivity values must be a nonempty list: {dotted}')
        encoded = []
        for value in values:
            _override(cfg, dotted, value)
            if value in encoded:
                raise ValueError(f'Repeated sensitivity value: {dotted}')
            encoded.append(value)
            tag = str(value).replace('.', 'p').replace('-', 'm')
            result.append((f'{dotted.replace(".", "_")}_{tag}', {dotted: value}))
    if not isinstance(interactions, list):
        raise ValueError('sensitivity_interactions must be a list of grid-key lists')
    seen = set()
    for keys in interactions:
        if (not isinstance(keys, list) or len(keys) < 2 or len(set(keys)) != len(keys)
                or any(key not in grid for key in keys)):
            raise ValueError('Sensitivity interactions require distinct declared grid keys')
        identity = tuple(sorted(keys))
        if identity in seen:
            raise ValueError('Repeated sensitivity interaction')
        seen.add(identity)
        for values in itertools.product(*(grid[key] for key in keys)):
            name = '__'.join(f'{key.replace(".", "_")}_{str(value).replace(".", "p").replace("-", "m")}'
                             for key, value in zip(keys, values))
            result.append((name, dict(zip(keys, values))))
    return result


def apply_base_overrides(cfg, overrides=None):
    """Declared study regimes; data membership and training budgets stay fixed."""
    result=copy.deepcopy(cfg)
    if overrides is None:return result
    if not isinstance(overrides,dict):raise ValueError('Study base_overrides must be a mapping')
    flags={'evaluation.research.mechanism.enabled','evaluation.research.solver.enabled',
           'evaluation.research.robustness.enabled','evaluation.research.statistics.enabled'}
    for dotted,value in overrides.items():
        if dotted=='evaluation.research':
            from ..engine.research_settings import validate_research_settings
            validate_research_settings(value)
        elif dotted=='evaluation.profile':
            from ..engine.profiling import validate_profile_settings
            validate_profile_settings(value)
        elif dotted in flags:
            if type(value) is not bool:raise ValueError('Research stage override must be boolean')
        elif dotted=='evaluation.research.statistics.primary_controls':
            if not isinstance(value,list) or not value or any(not isinstance(x,str) for x in value) or len(set(value))!=len(value):
                raise ValueError('Study primary_controls must be distinct nonempty names')
        else:_override(result,dotted,value)
        keys=dotted.split('.'); section=result
        for key in keys[:-1]:
            if key not in section:raise ValueError(f'Study override has no declared base section: {dotted}')
            section=section[key]
        section[keys[-1]]=copy.deepcopy(value)
    return result


def declared_design(custom_variants=None, sensitivity_grid=None, sensitivity_interactions=None,base_overrides=None):
    """Stable plan metadata: old callers omit it and preserve legacy identities."""
    values = {'variants': custom_variants, 'sensitivity_grid': sensitivity_grid,
              'sensitivity_interactions': sensitivity_interactions,'base_overrides':base_overrides}
    return {key: copy.deepcopy(value) for key, value in values.items() if value is not None}
