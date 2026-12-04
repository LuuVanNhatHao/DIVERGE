"""Prespecified development arms and post-decision core/external cohorts."""
from __future__ import annotations

import copy
from .model import principal_variant
from .provenance import (root_of, source_manifest, config_identity, digest, sealed,
    write_immutable, read_sealed, file_hash)


def development_arms(cfg):
    principal=principal_variant(cfg)
    local={**principal,'transfer':'none','coupling':'none','coupling_maximum':0.,'dynamic':'fixed'}
    arms={
        'A0':{**principal,'kind':'static'},
        'A1':{**local,'kind':'legacy_independent'},
        'A2':{**local,'objective':'affine_class'},
        'A3':{**local,'anchor_mix':0.},
        'A4':local,
        'A5':{**local,'transfer':'fixed'},
        'A6':principal,
        'A7':{**principal,'coupling':'conditional','coupling_maximum':cfg['geometry']['screening_coupling']},
        'A8':{**principal,'dynamic':'radius'},
        'A9':{**principal,'dynamic':'cost'},
        'A10':{**principal,'kind':'direct_logit'},
        'A11':{**principal,'kind':'metric_gate'},
    }
    for trial in cfg['execution']['explicitly_registered_trials']:
        if set(trial)!={'id','overrides'} or trial['id'] in arms:raise ValueError('Duplicate or malformed explicit development trial')
        value=copy.deepcopy(principal)
        if set(trial['overrides'])-set(value):raise ValueError('Unknown explicit mechanism override')
        value.update(trial['overrides']);arms[trial['id']]=value
    return arms


def core_arms(cfg,candidate):
    arms={
        'B0':{**candidate,'kind':'legacy_full'},
        'B1':{**candidate,'kind':'legacy_independent'},
        'B2':{**candidate,'kind':'static'},
        'B3':{**candidate,'kind':'evidence_only','transfer':'none'},
        'B4':{**candidate,'kind':'geometry','objective':'affine_class'},
        'B5':{**candidate,'kind':'geometry','anchor_mix':0.},
        'B6':{**candidate,'kind':'geometry','transfer':'none'},
        'B7':{**candidate,'kind':'geometry','transfer':'fixed'},
        'B8':candidate,
        'B9':{**candidate,'kind':'direct_logit'},
        'B10':{**candidate,'kind':'metric_gate'},
    }
    if candidate['coupling']!='none' and candidate['coupling_maximum']>0:
        arms['B_no_coupling']={**candidate,'coupling':'none','coupling_maximum':0.}
        arms['B_constant_coupling']={**candidate,'coupling':'constant'}
    if candidate['dynamic']!='fixed':
        arms['B_fixed_budget']={**candidate,'dynamic':'fixed'}
        if candidate['dynamic']=='both':
            arms['B_radius_only']={**candidate,'dynamic':'radius'}
            arms['B_cost_only']={**candidate,'dynamic':'cost'}
    if candidate['nonharm']>0:arms['B_no_utility_loss']={**candidate,'nonharm':0.}
    return arms


def effective_identity(variant):
    value=copy.deepcopy(variant)
    # Only exact numerical identities are aliased. Do not alias different
    # information/auxiliary-loss policies merely because a branch is inactive.
    if value['kind'].startswith('legacy_'):
        value={k:v for k,v in value.items() if k in ('kind','degraded')}
    return digest(value)


def build_plan(cfg,base,phase,*,candidate=None):
    if phase not in ('development','core','external'):raise ValueError('Unknown experimental phase')
    if phase=='development':
        arms=development_arms(cfg);seeds=cfg['development_seeds']
        if len(arms)*len(seeds)>cfg['execution']['maximum_development_trials']:
            raise ValueError('Explicit development trial budget exceeded; no Cartesian expansion is permitted')
    else:
        if candidate is None:raise ValueError('A researcher-approved, development-bound selection lock is required')
        arms=core_arms(cfg,candidate);seeds=cfg['seeds']
        if phase=='external':
            mandatory={'B1','B2','B3','B4','B6','B8','B9'}
            arms={k:v for k,v in arms.items() if k in mandatory or k.startswith('B_')}
    definitions=[];canonical={};aliases={}
    # Prefer B8 as canonical for any genuinely identical selected/local recipe.
    order=sorted(arms,key=lambda k:(k!='B8',list(arms).index(k))) if phase!='development' else list(arms)
    for arm in order:
        variant=arms[arm];key=effective_identity(variant)
        if key in canonical:
            aliases[arm]=canonical[key]
        else:
            canonical[key]=arm
            for seed in seeds:
                definitions.append({'arm':arm,'seed':seed,'run_id':f'{arm}__seed_{seed}',
                    'variant':variant,'numerical_recipe_sha256':key,'dependencies':[],
                    'mechanism':'diverge_v2','status':'pending','phase':phase})
    for item in definitions:
        item['dependencies']=[{'kind':'official_train_roles','path':'data_roles.json'},
            {'kind':'source_bound_preflight','phase':phase}]
        if phase!='development':item['dependencies'].append({'kind':'researcher_selection_lock','test_selection':False})
        if item['variant']['kind'] in ('direct_logit','metric_gate'):
            reference='A6' if phase=='development' else 'B8';reference=aliases.get(reference,reference)
            item['dependencies'].append({'kind':'post_training_development_matching',
                'reference_run_id':f'{reference}__seed_{item["seed"]}',
                'blocks_native_training':False,'blocks_checkpoint_retirement':True})
    return {'phase':phase,'arms':arms,'aliases':aliases,'runs':definitions,'run_count':len(definitions),
            'seed_roster':seeds,'official_test_allowed':phase!='development',
            'automatic_test_evaluation':False,'scientific_status':'exploratory_no_empirical_claim',
            'primary_estimand':'four_OOD_split_macro_f1_mean' if base['data']['dataset']=='mirage_news' else 'test_macro_f1',
            'dataset':base['data']['dataset'],
            'H2_scope':'not_supported_selected_recipe_has_no_directed_transfer' if candidate is not None and candidate['transfer']=='none' else 'unverified_until_controlled_results',
            'PR_DGO_label_eligible':candidate is not None and candidate['kind']=='geometry' and candidate['objective']=='anchor'}


def recipe_lock(cfg):
    path=cfg['selection']['external_recipe_lock']
    return root_of(cfg)/'selection_lock.json' if path is None else __import__('pathlib').Path(path)


def register(cfg,base,phase):
    if phase=='external' and base['data']['dataset']!='mm_health':raise ValueError('External validation uses the locked MM-Health config')
    if phase in ('development','core') and base['data']['dataset']!='mirage_news':raise ValueError('Primary development/core selection belongs to MiRAGeNews')
    root=root_of(cfg);selection=None
    if phase!='development':
        path=recipe_lock(cfg)
        if not path.is_absolute():
            from .provenance import ROOT
            path=ROOT/path
        selection=read_sealed(path)
        if selection['status']!='researcher_frozen_from_development' or selection['mechanism']!='diverge_v2':
            raise ValueError('No qualified researcher selection lock')
        if selection['numerical_sha256']!=source_manifest()['numerical_sha256']:
            raise ValueError('Selected recipe numerical source changed')
        settings={name:cfg[name] for name in ('geometry','evidence','transfer','dynamic','solver','reference','calibration','degradation')}
        settings['training']={k:v for k,v in cfg['training'].items() if k!='runtime_overrides'}
        if selection['recipe_settings']!=settings:raise ValueError('Locked mechanism/schedule cannot be changed on the external or core benchmark')
    source=source_manifest()
    body=build_plan(cfg,base,phase,candidate=selection['selected_variant'] if selection else None)
    body.update(schema_version=2,protocol_id=cfg['protocol_id'],config_sha256=config_identity(cfg,base),
                numerical_sha256=source['numerical_sha256'],
                selection_lock_sha256=selection['sha256'] if selection else None,
                role_policy=cfg['roles'],training_budget=cfg['training'],
                selection_policy=cfg['selection'],threshold_policy=base['training']['threshold'],
                statistics=cfg['statistics'],retention=cfg['retention'])
    document=sealed(body)
    write_immutable(root/phase/'plan.json',document)
    write_immutable(root/'source_manifests'/(source['numerical_sha256']+'.json'),
        {k:source[k] for k in ('mechanism','numerical_sha256','files','legacy_inventory_sha256')})
    print(f'V2 {phase} plan: {len(body["arms"])} declared arms, {len(body["aliases"])} exact aliases, '
          f'{body["run_count"]} unique runs; no encoders initialized or training dispatched',flush=True)
    return document
