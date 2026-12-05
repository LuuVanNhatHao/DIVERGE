"""Explicit researcher-controlled phases; planning never dispatches a model."""
from __future__ import annotations

import copy
import importlib.metadata
import json
from pathlib import Path
import shutil
import zipfile

from .config import load
from .provenance import (ROOT,root_of,source_manifest,config_identity,digest,sealed,read_sealed,
    write_json,write_immutable,write_csv,file_hash,verify_files,writer_lock,regular_path)
from .registry import register,recipe_lock


def audit(cfg,base):
    inventory=json.loads((ROOT/'docs/verification/diverge_v2_preservation.json').read_text(encoding='utf8'))
    mismatches=[];unavailable=[]
    historical_deferred='phase_b' in cfg
    for name,expected in inventory['protected_files'].items():
        if historical_deferred and name.startswith('outputs/'):continue
        path=ROOT/name
        if not path.is_file():unavailable.append(name)
        elif file_hash(path)!=expected:mismatches.append(name)
    packages={}
    for name in ('torch','transformers','numpy','scipy','scikit-learn','Pillow','PyYAML','tqdm'):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    deferred=sum(name.startswith('outputs/') for name in inventory['protected_files']) if historical_deferred else 0
    return {'mechanism':'diverge_v2','protected_files':len(inventory['protected_files']),
        'protected_files_checked':len(inventory['protected_files'])-deferred,'historical_files_deferred':deferred,
        'v1_preserved':None if historical_deferred else not mismatches and not unavailable,
        'v1_source_preserved':not mismatches and not unavailable,
        'historical_artifact_hashes_deferred_to_Vast_ai':historical_deferred,
        'mismatches':mismatches,'unavailable_protected_files':unavailable,
        'historical_export_availability':('not_checked_in_local_scope; run audit-phase-a on Vast.ai' if historical_deferred else
            'complete_local_copy' if not any(p.startswith('outputs/') for p in unavailable) else 'report_export_not_present; unrelated_v2_work_is_not_blocked'),
        'numerical_files_preserved':not any(p.startswith(('src/','scripts/','config/','tools/')) or p=='requirements.txt' for p in mismatches+unavailable),
        'source':source_manifest(),
        'packages':packages,'encoder_execution':'unverified_by_audit','official_test_used_for_selection':False,
        'research_status':cfg['selection']['test_status'],'historical_v1_report':cfg['historical_v1_report'],
        'authoritative_spec_sha256':file_hash(ROOT/'DIVERGE_V2_MAJOR_UPDATE.md')}


def prepare_roles(cfg,base,tokenizer=None,processor=None):
    from .data import official_dataset,build_roles
    dataset=official_dataset(base,'train',tokenizer,processor)
    return build_roles(dataset,cfg,base,root_of(cfg)/'data_roles.json')


def preflight(cfg,base,phase):
    from bmrga.utils.environment import inspect_environment
    from bmrga.utils.runtime import init_runtime
    plan=register(cfg,base,phase);root=root_of(cfg)
    runtime=copy.deepcopy(base);runtime['project'].update(output_dir=str(root),run_name='preflight')
    init_runtime(runtime,'DIVERGE V2 PREFLIGHT')
    environment=inspect_environment(runtime,probe=True)
    if environment['problems']:
        write_json(root/phase/'preflight_failed.json',{'status':'blocked_environment','problems':environment['problems']})
        raise RuntimeError('Environment compatibility failed: '+'; '.join(environment['problems']))
    import torch
    if cfg['execution']['require_cuda'] and not torch.cuda.is_available():raise RuntimeError('Configured production CUDA is unavailable')
    encoder_cache=None
    if 'phase_b' in cfg:
        from .phase_b_preflight import cached_encoders
        encoder_cache=cached_encoders(base)
    _,roles=prepare_roles(cfg,base)
    free=shutil.disk_usage(root).free;required=int(cfg['execution']['minimum_free_gib']*2**30)
    existing=[p.stat().st_size for p in root.rglob('*.pt') if p.is_file()]
    if existing:required=max(required,4*max(existing))
    if free<required:raise RuntimeError('Insufficient disk for configured reserve / measured checkpoint estimate')
    record=sealed({'mechanism':'diverge_v2','status':'production_preflight_passed','plan_sha256':plan['sha256'],
        'config_sha256':config_identity(cfg,base),'numerical_sha256':plan['numerical_sha256'],
        'execution_source_sha256':source_manifest()['numerical_sha256'],
        'roles_sha256':roles['sha256'],'environment':environment,'encoder_cache':encoder_cache,'free_bytes':free,'required_free_bytes':required,
        'storage_estimate_source':'max(configured reserve, four times largest measured v2 checkpoint)' if existing else 'configured reserve; no measured v2 checkpoint yet',
        'pretrained_encoder_execution':'pending_first_researcher_run','official_test_opened':False})
    if 'phase_b' in cfg:
        from .phase_b_retention import storage_plan,estimate_storage_layout
        storage=storage_plan(cfg,plan,layout=estimate_storage_layout(cfg,base,plan))
        record=sealed({**{k:v for k,v in record.items() if k!='sha256'},'phase_b_storage':storage,
            'required_free_bytes':storage['required_free_bytes'],'storage_estimate_source':storage['estimate_source'],
            'status':'production_preflight_passed' if storage['status']=='passed' else 'blocked_storage'})
    write_json(root/phase/'preflight.json',record)
    if record['status']!='production_preflight_passed':
        storage=record['phase_b_storage'];gib=2**30
        raise RuntimeError(f'Phase B storage blocked: free={storage["free_bytes"]/gib:.2f} GiB, '
            f'required={storage["required_free_bytes"]/gib:.2f} GiB, shortfall={storage["shortfall_bytes"]/gib:.2f} GiB, '
            f'remaining_runs={storage["remaining_runs"]}, keep_completed_resume_states='
            f'{not storage["resume_state_retirement_approved_in_configuration"]}. '
            f'Estimate: {storage["estimate_source"]}. Details: {root/phase/"preflight.json"}. '
            'Use a prospectively approved compact/archive policy in a new protocol; do not bypass this guard or edit an existing lock.')
    print(f'V2 preflight passed | roles={roles["counts"]} | free={free/2**30:.2f} GiB | no model downloaded',flush=True)
    return record


def _authorized(cfg,base,phase):
    plan=register(cfg,base,phase);root=root_of(cfg)
    record=read_sealed(root/phase/'preflight.json')
    if (record['status']!='production_preflight_passed' or record['plan_sha256']!=plan['sha256'] or
        record['numerical_sha256']!=plan['numerical_sha256'] or record['config_sha256']!=config_identity(cfg,base)):
        raise ValueError('Run requires a current source/config/plan-bound production preflight')
    return plan,record


def selected_runs(plan,run_ids=None,seeds=None):
    ids=set(run_ids or []);roster=set(seeds or [])
    if ids-set(r['run_id'] for r in plan['runs']):raise ValueError('Requested run ID is absent from the immutable plan')
    if roster-set(plan['seed_roster']):raise ValueError('Requested seed is absent from the immutable plan')
    chosen=[r for r in plan['runs'] if (not ids or r['run_id'] in ids) and (not roster or r['seed'] in roster)]
    if not chosen:raise ValueError('No explicitly selected runs match')
    return chosen


def _match(cfg,base,item,plan,roles,run_root,model=None,*,smoke=False):
    if item['variant']['kind'] not in ('direct_logit','metric_gate'):return None
    reference_arm='A6' if plan['phase']=='development' else 'B8'
    canonical=plan['aliases'].get(reference_arm,reference_arm)
    reference_root=root_of(cfg)/plan['phase']/(canonical+f'__seed_{item["seed"]}')
    if not (reference_root/'completion.json').exists():return {'status':'pending_reference','reference_arm':canonical}
    target=read_sealed(reference_root/'completion.json');verify_files(reference_root,target['files'])
    reference=json.loads((reference_root/'diagnostics/development_reference.json').read_text(encoding='utf8'))
    own=read_sealed(run_root/'completion.json');destination=run_root/'matching'
    if any(target['binding'][key]!=own['binding'][key] for key in ('plan_sha256','roles_sha256','seed','numerical_sha256')):
        raise ValueError('Reference/control plan, roles, seed or numerical source differs')
    if (destination/'matching.json').exists():
        receipt=read_sealed(destination/'matching.json')
        if receipt['completion_sha256']!=own['sha256'] or receipt['reference_sha256']!=digest(reference):raise ValueError('Stale control matching receipt')
        return receipt
    from .model import DIVERGEv2
    from .checkpoint import load as load_checkpoint,inspect as inspect_checkpoint
    from .data import role_loader
    from .diagnostics import encode
    from .matching import match_control
    from bmrga.utils.runtime import resolve_device
    base=copy.deepcopy(base);phase_b='phase_b' in cfg
    if phase_b:
        bundle=read_sealed(run_root/'evaluation_bundle.json')
        base['training'].update(eval_batch_size=bundle['eval_batch_size'],precision=bundle['precision'])
    else:
        saved=inspect_checkpoint(run_root/'best.pt',own['binding'])
        base['training'].update(saved['resolved_runtime']['training'])
    device=resolve_device(base)
    model=DIVERGEv2(cfg,base,item['variant']) if model is None else model
    model.to(device)
    if phase_b:
        from .canonical import load_bundle
        load_bundle(run_root,model,expected_binding=own['binding'])
        reference_bundle=read_sealed(reference_root/'evaluation_bundle.json');epoch=reference_bundle['selected_epoch']
    else:load_checkpoint(run_root/'best.pt',model,own['binding'],payload=saved);epoch=0
    model.configure_stage('joint')
    encoded,rows=encode(model,role_loader(roles['development'],cfg,base,item['seed'],epoch,views=cfg['selection']['views']),base,device,'development')
    return match_control(model,encoded,rows,cfg,base,own['threshold'],reference,destination,
                         completion_sha256=own['sha256'],smoke=smoke)


def execute(cfg,base,phase,*,run_ids=None,seeds=None,resume=False,evaluate=False,evaluate_after=False):
    if 'phase_b' in cfg and evaluate_after:raise ValueError('Phase B trains separately from researcher-authorized official evaluation')
    if (evaluate or evaluate_after) and phase=='development':raise ValueError('Development never opens official validation/test')
    plan,preflight_record=_authorized(cfg,base,phase);root=root_of(cfg)
    if 'phase_b' in cfg:
        from .phase_b import require_training,require_evaluation
        chosen=selected_runs(plan,run_ids,seeds)
        if evaluate:
            for item in chosen:require_evaluation(cfg,plan,item)
        else:require_training(cfg,base,phase,chosen)
    from bmrga.models.encoders import load_processors
    from bmrga.utils.runtime import progress
    from .training import train_run
    from .evaluation import evaluate_run
    from .retention import retire
    with writer_lock(root):
        tokenizer,processor=load_processors(base);roles,role_record=prepare_roles(cfg,base,tokenizer,processor)
        if role_record['sha256']!=preflight_record['roles_sha256']:raise ValueError('Official train/roles changed after preflight')
        results=[]
        for item in progress(selected_runs(plan,run_ids,seeds),base,desc='DIVERGE v2 '+phase,unit='run'):
            run_root=root/phase/item['run_id']
            if shutil.disk_usage(root).free<cfg['execution']['minimum_free_gib']*2**30:
                raise RuntimeError('Configured free-disk reserve unavailable before next run; inspect retention, never delete historical results')
            attempt=None
            if 'phase_b' in cfg:
                from .phase_b_lifecycle import begin,finish
                attempt=begin(cfg,item,'evaluate' if evaluate else 'train',resume)
            try:
                if evaluate:
                    result=evaluate_run(cfg,base,item,plan,run_root,tokenizer,processor)
                else:
                    result=train_run(cfg,base,item,plan,roles,role_record,run_root,resume=resume)
                    _match(cfg,base,item,plan,roles,run_root)
                    if evaluate_after:result=evaluate_run(cfg,base,item,plan,run_root,tokenizer,processor)
                retire(run_root,item,cfg,require_test=phase!='development')
                (run_root/'failure.json').unlink(missing_ok=True)
                state=('evaluated_pending_reporting' if evaluate else 'trained_pending_evaluation') if 'phase_b' in cfg else 'complete'
                if attempt is not None:finish(attempt,state)
                results.append({'run_id':item['run_id'],'status':state,'sha256':result['sha256']})
            except BaseException as exc:
                if attempt is not None:finish(attempt,'interrupted' if isinstance(exc,(KeyboardInterrupt,SystemExit)) else 'failed',exc)
                write_json(run_root/'failure.json',sealed({'mechanism':'diverge_v2','run_id':item['run_id'],
                    'phase':phase,'plan_sha256':plan['sha256'],'action':'evaluate' if evaluate else 'run',
                    'status':'failed','exception':type(exc).__name__,'message':str(exc)}))
                if not isinstance(exc,Exception) or not cfg['execution']['continue_on_error']:raise
                results.append({'run_id':item['run_id'],'status':'failed','exception':str(exc)})
        # A subset executed before its reference is left pending; no dependent
        # training/evaluation is launched. A later explicit resume retries matching.
        return {'phase':phase,'action':'evaluate' if evaluate else 'run-evaluate' if evaluate_after else 'run','runs':results}


def development_summary(cfg,base):
    plan=register(cfg,base,'development');root=root_of(cfg);rows=[]
    for arm,variant in plan['arms'].items():
        canonical=plan['aliases'].get(arm,arm);scores=[];worst=[];qualified=[];receipts=[];states=[];per_view={v:[] for v in cfg['selection']['views']}
        for seed in plan['seed_roster']:
            path=root/'development'/f'{canonical}__seed_{seed}'
            if (path/'completion.json').is_file():
                record=read_sealed(path/'completion.json');verify_files(path,record['files'])
                if record['binding']['plan_sha256']!=plan['sha256'] or record['evidence_status']!='measured':raise ValueError('Invalid scientific development evidence')
                selected=json.loads((path/'selected_development.json').read_text(encoding='utf8'))
                scores.append(selected['score']['mean_macro_f1']);worst.append(selected['score']['worst_view_macro_f1'])
                for view in per_view:per_view[view].append(selected['score']['views'][view]['macro_f1'])
                qualified.append(record['qualified_transfer']);receipts.append(record['sha256']);states.append('complete')
            else:states.append('failed' if (path/'failure.json').exists() else 'pending')
        import numpy as np
        rows.append({'arm':arm,'canonical_arm':canonical,'status':'complete' if all(v=='complete' for v in states) else 'partial_or_failed',
            'seed_states':states,'mean_macro_f1':float(np.mean(scores)) if scores else None,
            'worst_view_macro_f1':min(float(np.mean(values)) for values in per_view.values()) if worst else None,
            'per_view_seed_means':{view:float(np.mean(values)) if values else None for view,values in per_view.items()},
            'seeds_measured':len(scores),'expected_seeds':len(plan['seed_roster']),
            'all_transfer_qualified':bool(qualified) and all(qualified),'completion_sha256':receipts,
            'solver_steps':cfg['solver']['steps'] if variant['kind']=='geometry' else 0,
            'variant':variant,'estimand':'mean of per-view macro F1, then mean of two development seeds','test_selection':False})
    complete=[r for r in rows if r['status']=='complete' and r['arm'] in cfg['selection']['eligible_arms']]
    tol=cfg['selection']['tie_tolerance'];recommendation=None
    if complete:
        best=max(r['mean_macro_f1'] for r in complete);tied=[r for r in complete if r['mean_macro_f1']>=best-tol]
        worst=max(r['worst_view_macro_f1'] for r in tied);tied=[r for r in tied if r['worst_view_macro_f1']>=worst-tol]
        recommendation=min(tied,key=lambda r:(r['solver_steps'],r['arm']))['arm']
    result=sealed({'mechanism':'diverge_v2','plan_sha256':plan['sha256'],'rows':rows,'recommendation':recommendation,
        'automatic_freeze':False,'complete_candidates':len(complete),'declared_candidates':len(plan['arms']),
        'scientific_status':'exploratory_development_only; no superiority claim'})
    write_json(root/'development/selection_summary.json',result);write_csv(root/'development/selection_summary.csv',rows)
    return result


def freeze(cfg,base,candidate):
    if 'phase_b' in cfg:raise ValueError('Phase B freeze requires a sealed evidence request and explicit researcher approval via phase_b.freeze')
    if base['data']['dataset']!='mirage_news':raise ValueError('External benchmark may not select or modify the MiRAGeNews recipe')
    summary=development_summary(cfg,base)
    if any('pending' in row['seed_states'] for row in summary['rows']):raise ValueError('Pending registered development arms must be run or explicitly recorded failed before freezing')
    chosen=next((row for row in summary['rows'] if row['arm']==candidate),None)
    if chosen is None or chosen['status']!='complete' or candidate not in cfg['selection']['eligible_arms']:raise ValueError('Candidate has incomplete or ineligible development evidence')
    uses_directed=chosen['variant']['transfer']=='directed' and chosen['variant']['kind'] in ('geometry','direct_logit','metric_gate')
    if uses_directed and not chosen['all_transfer_qualified']:raise ValueError('Directed candidate has unavailable calibrated estimators; choose an honest simpler qualified comparator')
    recipe_settings={name:cfg[name] for name in ('geometry','evidence','transfer','dynamic','solver','reference','calibration','degradation')}
    recipe_settings['training']={k:v for k,v in cfg['training'].items() if k!='runtime_overrides'}
    controls={row['arm']:row['mean_macro_f1'] for row in summary['rows'] if row['arm'] in ('A0','A2','A10','A11') and row['status']=='complete'}
    differences={arm:chosen['mean_macro_f1']-value for arm,value in controls.items()}
    record=sealed({'mechanism':'diverge_v2','status':'researcher_frozen_from_development',
        'candidate':candidate,'selected_variant':chosen['variant'],'recipe_settings':recipe_settings,
        'source_dataset':'mirage_news','numerical_sha256':source_manifest()['numerical_sha256'],
        'config_sha256':config_identity(cfg,base),'development_summary_sha256':summary['sha256'],
        'development_completion_sha256':chosen['completion_sha256'],'researcher_explicit_selection':True,
        'agrees_with_registered_tie_rule':candidate==summary['recommendation'],
        'development_effects_vs_strong_controls':differences,
        'screening_mean_gain_exceeds_declared_minimum':len(differences)==4 and all(v>=cfg['selection']['minimum_meaningful_delta'] for v in differences.values()),
        'prototype_resolved_method':chosen['variant']['kind']=='geometry' and chosen['variant']['objective']=='anchor',
        'learned_anchor_component_retained':chosen['variant']['anchor_mix']>0,
        'development_screening_is_not_empirical_confirmation':True,
        'scientific_status':cfg['selection']['test_status'],'test_predictions_used':False})
    write_immutable(root_of(cfg)/'selection_lock.json',record);return record


def status(cfg,base,phase):
    plan=register(cfg,base,phase);root=root_of(cfg);rows=[]
    for item in plan['runs']:
        path=root/phase/item['run_id'];state='pending'
        if (path/'completion.json').exists():
            receipt=read_sealed(path/'completion.json');verify_files(path,receipt['files'])
            if receipt['binding']['plan_sha256']!=plan['sha256']:raise ValueError('Run status source/plan mismatch')
            state='complete'
        elif (path/'failure.json').exists():state='failed'
        elif path.exists():state='in_progress'
        rows.append({'run_id':item['run_id'],'status':state,'test_complete':(path/'evaluation/manifest.json').exists(),
            'checkpoint_available':(path/'best.pt').is_file()})
    return {'phase':phase,'planned':len(rows),'complete':sum(r['status']=='complete' for r in rows),'runs':rows,'aliases':plan['aliases']}


def export(cfg,base,phase):
    root=root_of(cfg);pointer=json.loads((root/'reports'/phase/'latest.json').read_text(encoding='utf8'))
    report=regular_path(root/pointer['relative_path']/'report_index.json',root)
    index=read_sealed(report);verify_files(report.parent,index['files'])
    names={p.relative_to(root).as_posix() for p in report.parent.rglob('*') if p.is_file()}
    for path in (root/phase).rglob('*'):
        if path.is_file() and path.suffix in ('.json','.csv','.npz'):names.add(path.relative_to(root).as_posix())
    for path in (root/'selection_lock.json',root/'data_roles.json'):
        if path.is_file():names.add(path.relative_to(root).as_posix())
    if 'phase_b' in cfg:
        for folder in ('source_manifests','approval_requests','approval_responses','approvals',
            'recovery','selection_evidence','historical_replays','numerical_verification',
            'membership_audit','attempts','official_test_locks','development'):
            for path in (root/folder).rglob('*'):
                if path.is_file() and path.suffix in ('.json','.csv','.npz'):
                    names.add(path.relative_to(root).as_posix())
        path=root/'official_evaluation_authorization.json'
        if path.is_file():names.add(path.relative_to(root).as_posix())
    members={name:regular_path(root/name,root) for name in names}
    if phase=='combined':
        provenance=json.loads((report.parent/'provenance.json').read_text(encoding='utf8'))
        for dataset,value in provenance['benchmarks'].items():
            benchmark=Path(value['root'])
            for path in (benchmark/value['phase']).rglob('*'):
                if path.is_file() and path.suffix in ('.json','.csv','.npz'):
                    members['raw/'+dataset+'/'+path.relative_to(benchmark).as_posix()]=regular_path(path,benchmark)
            for name in ('data_roles.json','selection_lock.json'):
                if (benchmark/name).is_file():members['raw/'+dataset+'/'+name]=regular_path(benchmark/name,benchmark)
    destination=root/'exports'/f'{phase}_{index["sha256"]}.zip';destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,path in sorted(members.items()):archive.write(path,name)
    receipt=sealed({'mechanism':'diverge_v2','phase':phase,'zip':destination.name,'sha256_zip':file_hash(destination),
        'files':{name:file_hash(path) for name,path in sorted(members.items())},'checkpoint_included':False})
    write_json(destination.with_suffix('.json'),receipt);return receipt
