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


def core_arms(cfg,candidate,*,approved_b11=None,approved_extras=None,core_amendment=None):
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
    if 'phase_b' in cfg:
        # B11 and optional controls require a prospective approval in the lock.
        settings=cfg['phase_b'];lock=recipe_lock(cfg)
        approval=read_sealed(lock) if lock.is_file() else None
        amendment=core_amendment if core_amendment is not None else (approval.get('core_amendment') if approval else None)
        include_b11=approval.get('b11_approved',False) if approved_b11 is None and approval else approved_b11
        if include_b11:
            selected=approval['candidate'] if approval else ('A7' if candidate['coupling']=='conditional' else 'A6')
            other='A6' if selected=='A7' else 'A7'
            arms['B11']=development_arms(cfg)[other]
        allowed=approved_extras if approved_extras is not None else ([] if approval is None else approval.get('approved_extra_controls',[]))
        if allowed!=settings['extra_controls']:raise ValueError('Optional control roster differs from approved lock')
        for name in allowed:
            if name=='constant_coupling':arms['B_constant_coupling']={**candidate,'coupling':'constant'}
            elif name=='fixed_budget':arms['B_fixed_budget']={**candidate,'dynamic':'fixed'}
            elif name=='no_utility_loss':arms['B_no_utility_loss']={**candidate,'nonharm':0.}
            else:raise ValueError('Uniform reliability is an inference intervention; a trained CAR-removal architecture is not implemented')
        if amendment is not None:
            if amendment!='exact_a2_reference':raise ValueError('Unknown prospective core amendment')
            if candidate!=development_arms(cfg)['A7'] or not include_b11 or allowed:
                raise ValueError('The exact-A2 amendment requires A7 principal, A6 as B11 and no unregistered extra controls')
            arms['B_A2_reference']=development_arms(cfg)['A2']
        return arms
    if core_amendment is not None:raise ValueError('Core amendments require the separate Phase B protocol')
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


def build_plan(cfg,base,phase,*,candidate=None,approved_b11=None,approved_extras=None,core_amendment=None):
    if phase not in ('development','core','external'):raise ValueError('Unknown experimental phase')
    if core_amendment is not None and phase!='core':raise ValueError('A core amendment is restricted to phase core')
    if phase=='development':
        if core_amendment is not None:raise ValueError('A core amendment cannot expand the completed development plan')
        arms=development_arms(cfg);seeds=cfg['development_seeds']
        if len(arms)*len(seeds)>cfg['execution']['maximum_development_trials']:
            raise ValueError('Explicit development trial budget exceeded; no Cartesian expansion is permitted')
    else:
        if candidate is None:raise ValueError('A researcher-approved, development-bound selection lock is required')
        arms=core_arms(cfg,candidate,approved_b11=approved_b11,approved_extras=approved_extras,core_amendment=core_amendment);seeds=cfg['seeds']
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
    result={'phase':phase,'arms':arms,'aliases':aliases,'runs':definitions,'run_count':len(definitions),
            'seed_roster':seeds,'official_test_allowed':phase!='development',
            'automatic_test_evaluation':False,'scientific_status':'exploratory_no_empirical_claim',
            'primary_estimand':'four_OOD_split_macro_f1_mean' if base['data']['dataset']=='mirage_news' else 'test_macro_f1',
            'dataset':base['data']['dataset'],
            'H2_scope':'not_supported_selected_recipe_has_no_directed_transfer' if candidate is not None and candidate['transfer']=='none' else 'unverified_until_controlled_results',
            'PR_DGO_label_eligible':candidate is not None and candidate['kind']=='geometry' and candidate['objective']=='anchor'}
    if 'B_A2_reference' in arms:
        result.update(core_amendment='exact_a2_reference',development_winner_reference='B_A2_reference',
            reference_is_fresh_core_training=True,reference_reuses_development_weights=False)
    return result


def recipe_lock(cfg):
    path=cfg['selection']['external_recipe_lock']
    return root_of(cfg)/'selection_lock.json' if path is None else __import__('pathlib').Path(path)


def register(cfg,base,phase,*,persist=True):
    from .provenance import bound_source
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
        if selection['numerical_sha256']!=bound_source(cfg)['numerical_sha256']:
            raise ValueError('Selected recipe numerical source changed')
        settings={name:cfg[name] for name in ('geometry','evidence','transfer','dynamic','solver','reference','calibration','degradation')}
        settings['training']={k:v for k,v in cfg['training'].items() if k!='runtime_overrides'}
        if selection['recipe_settings']!=settings:raise ValueError('Locked mechanism/schedule cannot be changed on the external or core benchmark')
        if selection.get('core_amendment') is not None:
            from .phase_b import require_core_amendment
            require_core_amendment(cfg,base,selection)
    source=bound_source(cfg)
    body=build_plan(cfg,base,phase,candidate=selection['selected_variant'] if selection else None)
    body.update(schema_version=2,protocol_id=cfg['protocol_id'],config_sha256=config_identity(cfg,base),
                numerical_sha256=source['numerical_sha256'],
                selection_lock_sha256=selection['sha256'] if selection else None,
                role_policy=cfg['roles'],training_budget=cfg['training'],
                selection_policy=cfg['selection'],threshold_policy=base['training']['threshold'],
                statistics=cfg['statistics'],retention=cfg['retention'])
    if 'phase_b' in cfg:
        body.update(phase_b=True,official_test_allowed=False,source_scope='training')
        if selection is not None:body['comparison_families']=selection['comparison_families']
    document=sealed(body)
    if persist:
        if (root/phase/'plan.json').is_file():
            original=read_sealed(root/phase/'plan.json')
            if original!=document:
                ignored={'numerical_sha256','sha256'}
                if {k:v for k,v in original.items() if k not in ignored}=={k:v for k,v in document.items() if k not in ignored}:
                    from .provenance import source_continuation
                    receipt=source_continuation(original['numerical_sha256'],root,source)
                    if receipt is None or receipt['phase']!=phase:raise ValueError('Diagnostic continuation phase differs')
                    document=original
        write_immutable(root/phase/'plan.json',document)
        write_immutable(root/'source_manifests'/(source['numerical_sha256']+'.json'),
            {k:source[k] for k in ('mechanism','numerical_sha256','files','legacy_inventory_sha256')})
        print(f'V2 {phase} plan: {len(body["arms"])} declared arms, {len(body["aliases"])} exact aliases, '
              f'{body["run_count"]} unique runs; no encoders initialized or training dispatched',flush=True)
    return document


def repair_diagnostics(cfg,base,phase):
    """Authorize the exact probe hotfix without editing trained evidence/locks.

    Only unfinished development evidence may continue. The model/optimizer/RNG
    bytes keep their original source binding and get a separate execution-source
    receipt. No optimizer step, checkpoint rewrite or source-independent load.
    """
    import json
    from .provenance import (writer_lock,regular_path,probe_precision_patch,
        source_continuation)
    if phase!='development':raise ValueError('Probe repair is restricted to unfinished development')
    root=root_of(cfg);current=source_manifest()
    with writer_lock(root):
        plan_path=regular_path(root/phase/'plan.json',root);plan=read_sealed(plan_path)
        candidate=register(cfg,base,phase,persist=False)
        ignored={'numerical_sha256','sha256'}
        if {k:v for k,v in plan.items() if k not in ignored}!={k:v for k,v in candidate.items() if k not in ignored}:
            raise ValueError('Configuration or scientific protocol differs; diagnostic repair refused')
        expected=plan['numerical_sha256']
        if expected==current['numerical_sha256']:return {'status':'already_current','files_changed':False}
        destination=root/'source_continuations'/(expected+'_to_'+current['numerical_sha256']+'.json')
        portable=root/phase/'source_continuations'/destination.name
        if destination.exists():
            record=source_continuation(expected,root,current)
            write_immutable(portable,record)
            return record
        source_path=regular_path(root/'source_manifests'/(expected+'.json'),root)
        original=json.loads(source_path.read_text(encoding='utf8'))
        descriptor=probe_precision_patch(original,current)
        role_path=regular_path(root/'data_roles.json',root);roles=read_sealed(role_path)
        preflight_path=regular_path(root/phase/'preflight.json',root);preflight=read_sealed(preflight_path)
        if (preflight['status']!='production_preflight_passed' or
            preflight['plan_sha256']!=plan['sha256'] or preflight['config_sha256']!=plan['config_sha256'] or
            preflight['numerical_sha256']!=expected or preflight['roles_sha256']!=roles['sha256'] or
            roles['settings']!=cfg['roles']):
            raise ValueError('Original preflight/roles/configuration binding differs')
        if (root/'selection_lock.json').exists() or any((root/p).exists() for p in ('core','external','official_test_locks')):
            raise ValueError('Frozen or officially evaluated evidence requires a new research protocol')
        verified={};failures={}
        for item in plan['runs']:
            run=root/phase/item['run_id']
            if not run.exists():continue
            print('Verify unfinished probe-repair evidence: '+item['run_id'],flush=True)
            if (run/'completion.json').exists():raise ValueError('Completed diagnostic evidence cannot be retroactively replaced')
            effective=json.loads(regular_path(run/'effective_config.json',root).read_text(encoding='utf8'))
            binding=effective['binding']
            wanted={'mechanism':'diverge_v2','numerical_sha256':expected,'config_sha256':plan['config_sha256'],
                'plan_sha256':plan['sha256'],'roles_sha256':roles['sha256'],'run_id':item['run_id'],
                'variant_sha256':item['numerical_recipe_sha256'],'seed':item['seed'],'phase':phase,'evidence_status':'measured'}
            if any(binding.get(k)!=v for k,v in wanted.items()):raise ValueError('Unfinished run binding differs')
            saved_source=json.loads(regular_path(run/'source_manifest.json',root).read_text(encoding='utf8'))
            if saved_source['numerical_sha256']!=expected or saved_source['files']!=original['files']:
                raise ValueError('Original run numerical inventory differs')
            for stage in ('base','evidence','joint'):
                directory=run if stage=='joint' else run/'stages'/stage
                marker=directory/'stage_completion.json'
                if not marker.exists():continue
                record=read_sealed(marker);checkpoint=regular_path(directory/'best.pt',root)
                print('Hash retained '+item['run_id']+'/'+stage+'/best.pt',flush=True)
                if record['binding']!=binding or record['checkpoint_sha256']!=file_hash(checkpoint):
                    raise ValueError('Selected stage checkpoint or binding differs')
                verified[marker.relative_to(root).as_posix()]={'marker_sha256':file_hash(marker),
                    'checkpoint_sha256':record['checkpoint_sha256'],'completed_epochs':record['completed_epochs']}
            failure=run/'failure.json'
            if failure.exists():failures[failure.relative_to(root).as_posix()]={
                'file_sha256':file_hash(failure),'original_utf8':failure.read_bytes().decode('utf8')}
        record=sealed({'kind':'post_training_probe_precision','phase':phase,'mechanism':'diverge_v2',
            'status':'approved_explicit_diagnostic_continuation','patch_sha256':descriptor['sha256'],
            'original_source_sha256':expected,'execution_source_sha256':current['numerical_sha256'],
            'original_inventory_file_sha256':file_hash(source_path),'original_inventory':original,
            'patch_descriptor':descriptor,'plan_sha256':plan['sha256'],
            'roles_sha256':roles['sha256'],'preserved_locks':{p.relative_to(root).as_posix():file_hash(p)
                for p in (plan_path,role_path,preflight_path)},'verified_stages':verified,'prior_failures':failures,
            'checkpoint_bytes_modified':False,'optimizer_steps_executed':0,
            'scope':'FP64 confidence-logit diagnostics; training mechanism and protocol unchanged'})
        write_immutable(root/'source_manifests'/(current['numerical_sha256']+'.json'),
            {k:current[k] for k in ('mechanism','numerical_sha256','files','legacy_inventory_sha256')})
        write_immutable(destination,record)
        # Phase exports include this self-contained copy, so a portable report
        # retains the exact old inventory and the approved execution patch.
        write_immutable(portable,record)
        print('Probe precision continuation recorded; original locks/checkpoints unchanged. Resume the registered run.',flush=True)
        return record


_ROLE_JSON_SOURCE='c969bd57d6b3024030111adb4e1c11a7a4a7601bd5278197b65f999443926028'
_ROLE_JSON_FILE_BEFORE='af1aa9bea38b8508e95291c9b598f27c5c2efc74e624b6489279dfcbc094bc7c'
_ROLE_JSON_FILE_AFTER='344dd3a338ef5bcfa0f144d75999516af5fcc6ae2e995b5b977e0f2e1fc60cab'


def repair_preflight(cfg,base,phase):
    """Explicit one-patch metadata migration, only before any run exists.

    The original c84acc6 protocol serialized integer label-count keys to JSON
    strings. The correction changes metadata key types only, yet correctly
    receives a new byte-based source identity. Preserve the role lock and all
    original plan/preflight bytes; a new real preflight is still mandatory.
    This is not an allow-source-change option for trained checkpoints.
    """
    import json
    from .provenance import write_json,writer_lock,regular_path
    if phase!='development':raise ValueError('This metadata repair is restricted to an unstarted development protocol')
    root=root_of(cfg);source=source_manifest()
    with writer_lock(root):
        plan_path=regular_path(root/phase/'plan.json',root)
        old=read_sealed(plan_path);new=register(cfg,base,phase,persist=False)
        repair_root=root/'metadata_repairs'/('json_label_keys_'+_ROLE_JSON_SOURCE[:12]+'_to_'+source['numerical_sha256'][:12])
        intent_path=repair_root/'intent.json';receipt_path=repair_root/'receipt.json'
        roles_path=regular_path(root/'data_roles.json',root)
        roles=read_sealed(roles_path);roles_bytes_sha=file_hash(roles_path)
        if old==new:
            if intent_path.exists():
                intent=read_sealed(intent_path)
                if intent['replacement_plan']!=new or intent['roles_file_sha256']!=roles_bytes_sha:
                    raise ValueError('Existing metadata repair no longer matches the plan/roles')
                receipt=sealed({'status':'applied_requires_fresh_preflight','mechanism':'diverge_v2',
                    'intent_sha256':intent['sha256'],'new_plan_sha256':new['sha256'],
                    'new_numerical_sha256':source['numerical_sha256'],'roles_sha256':roles['sha256'],
                    'roles_file_sha256':roles_bytes_sha,'training_started':False,
                    'next_action':'preflight; the old hardware/environment receipt is not promoted'})
                write_immutable(receipt_path,receipt)
                return receipt
            return {'status':'already_current','plan_sha256':new['sha256'],'roles_sha256':roles['sha256'],'files_changed':False}
        if old.get('numerical_sha256')!=_ROLE_JSON_SOURCE:
            raise ValueError('Unrecognized source revision; this command cannot relax scientific locks')
        old_source_path=regular_path(root/'source_manifests'/(_ROLE_JSON_SOURCE+'.json'),root)
        previous=json.loads(old_source_path.read_text(encoding='utf8'))
        if (previous.get('numerical_sha256')!=_ROLE_JSON_SOURCE or digest(previous.get('files'))!=_ROLE_JSON_SOURCE or
            previous.get('legacy_inventory_sha256')!=source['legacy_inventory_sha256']):
            raise ValueError('Original numerical source inventory is invalid')
        before,after=previous['files'],source['files']
        changed={name for name in set(before)|set(after) if before.get(name)!=after.get(name)}
        name='src/diverge_v2/data.py'
        if (changed!={name} or before[name]!=_ROLE_JSON_FILE_BEFORE or after[name]!=_ROLE_JSON_FILE_AFTER):
            raise ValueError('Source changes exceed the verified JSON label-key correction')
        ignored={'numerical_sha256','sha256'}
        if {k:v for k,v in old.items() if k not in ignored}!={k:v for k,v in new.items() if k not in ignored}:
            raise ValueError('Configuration or scientific protocol changed; repair refused')
        preflight_path=regular_path(root/phase/'preflight.json',root)
        previous_preflight=read_sealed(preflight_path)
        if (previous_preflight.get('status')!='production_preflight_passed' or
            previous_preflight.get('numerical_sha256')!=_ROLE_JSON_SOURCE or
            previous_preflight.get('plan_sha256')!=old['sha256'] or
            previous_preflight.get('config_sha256')!=new['config_sha256'] or
            previous_preflight.get('roles_sha256')!=roles['sha256'] or roles.get('settings')!=cfg['roles']):
            raise ValueError('Original successful preflight/config/role binding differs')
        for current_phase in ('development','core','external'):
            directory=root/current_phase
            if directory.exists() and any(p.is_dir() for p in directory.iterdir()):
                raise ValueError('Run directories already exist; an unstarted protocol is required')
        if (root/'selection_lock.json').exists():raise ValueError('A selected protocol cannot be migrated')
        for path in root.rglob('*'):
            if path.is_file() and (path.suffix in ('.pt','.pth','.safetensors','.csv','.npz') or
                                  path.name in ('completion.json','stage_completion.json','history.json')):
                raise ValueError('Training/evaluation artifacts already exist; metadata repair refused')
        original={}
        for path in (plan_path,preflight_path):
            original[path.relative_to(root).as_posix()]={'file_sha256':file_hash(path),'original_utf8':path.read_bytes().decode('utf8')}
        intent=sealed({'mechanism':'diverge_v2','kind':'JSON_label_count_key_types_only',
            'old_numerical_sha256':_ROLE_JSON_SOURCE,'new_numerical_sha256':source['numerical_sha256'],
            'source_file_change':{'path':name,'before':before[name],'after':after[name]},
            'roles_sha256':roles['sha256'],'roles_file_sha256':roles_bytes_sha,
            'original_files':original,'replacement_plan':new,'training_started':False})
        write_immutable(intent_path,intent)
        write_immutable(root/'source_manifests'/(source['numerical_sha256']+'.json'),
            {k:source[k] for k in ('mechanism','numerical_sha256','files','legacy_inventory_sha256')})
        write_json(plan_path,new)
        if file_hash(roles_path)!=roles_bytes_sha:raise ValueError('Role lock changed during metadata repair')
        receipt=sealed({'status':'applied_requires_fresh_preflight','mechanism':'diverge_v2',
            'intent_sha256':intent['sha256'],'new_plan_sha256':new['sha256'],
            'new_numerical_sha256':source['numerical_sha256'],'roles_sha256':roles['sha256'],
            'roles_file_sha256':roles_bytes_sha,'training_started':False,
            'next_action':'preflight; the old hardware/environment receipt is not promoted'})
        write_immutable(receipt_path,receipt)
        print('V2 metadata repair applied: original plan/preflight archived; data_roles.json unchanged. Run preflight again before training.',flush=True)
        return receipt
