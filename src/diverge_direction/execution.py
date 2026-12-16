"""Researcher-side execution, source-bound preflight and explicit OOD gates."""
from __future__ import annotations
import copy
import gc
import json
import shutil
from pathlib import Path
import torch

from diverge_v2.provenance import (root_of,read_sealed,sealed,write_json,write_immutable,
    file_hash,verify_files,config_identity,source_manifest,digest,writer_lock)
from .protocol import (registered,extension_source,request,qualify_run,remote_only)


def membership(study,cfg,base):
    remote_only(); registered(study,cfg,base)
    from diverge_v2.controller import prepare_roles
    from diverge_v2.phase_b_membership import audit_membership
    prepare_roles(cfg,base)
    return audit_membership(cfg,base)


def require_membership(cfg,base):
    root = root_of(cfg)
    pointer = json.loads((root/'membership_audit/latest.json').read_text(encoding='utf-8'))
    record = read_sealed(root/pointer['path'])
    if (record['config_sha256'] != config_identity(cfg,base) or record['roles_sha256'] != read_sealed(root/'data_roles.json')['sha256']
        or record['material_overlap_count'] or record['cross_role_group_count']
        or record['status'] not in ('passed','passed_with_coverage_limitations')):
        raise ValueError('Membership/role audit is not qualified for this protocol')
    for name,sha in record['input_files'].items():
        if file_hash(Path(name)) != sha: raise ValueError('Prepared dataset changed after membership audit')
    return record


def storage(study,cfg,base):
    from diverge_v2.phase_b_retention import estimate_storage_layout,storage_plan
    plan = registered(study,cfg,base)
    native = copy.deepcopy(plan)
    for row in native['runs']:
        row['variant'] = {k:v for k,v in row['variant'].items() if k not in ('recipient','direction')}
    native['arms'] = {k:{a:b for a,b in v.items() if a not in ('recipient','direction')} for k,v in native['arms'].items()}
    layout = estimate_storage_layout(cfg,base,native)
    return storage_plan(cfg,plan,layout=layout,retention=cfg['phase_b']['retention'])


def preflight(study,cfg,base):
    remote_only(); plan = registered(study,cfg,base)
    from bmrga.utils.environment import inspect_environment
    from diverge_v2.phase_b_preflight import cached_encoders
    if not torch.cuda.is_available(): raise RuntimeError('Production training requires CUDA on Vast')
    environment = inspect_environment(base,probe=True)
    if environment['problems']: raise RuntimeError('Environment problems: '+str(environment['problems']))
    cache = cached_encoders(base)
    audit = require_membership(cfg,base)
    space = storage(study,cfg,base)
    record = sealed({'kind':'direction_preflight','plan_sha256':plan['sha256'],
        'extension_source_sha256':plan['extension_source_sha256'],
        'config_sha256':config_identity(cfg,base),'membership_sha256':audit['sha256'],
        'roles_sha256':audit['roles_sha256'],'environment':environment,'encoder_cache':cache,
        'storage':space,'status':'passed' if space['status']=='passed' else 'blocked_storage',
        'pretrained_weights_loaded':False,'official_test_opened':False})
    write_json(root_of(cfg)/'core/preflight.json',record)
    if record['status'] != 'passed':
        raise RuntimeError(f'Storage needs {space["required_free_bytes"]/2**30:.2f} GiB free; available {space["free_bytes"]/2**30:.2f} GiB. See core/preflight.json. Historical files are not deleted automatically.')
    return record


def require_preflight(study,cfg,base):
    plan = registered(study,cfg,base)
    record = read_sealed(root_of(cfg)/'core/preflight.json')
    if record['status'] != 'passed' or record['plan_sha256'] != plan['sha256'] or record['extension_source_sha256'] != plan['extension_source_sha256']:
        raise ValueError('A current-source production preflight is required')
    require_membership(cfg,base)
    return plan,record


def model_for(cfg,base,item):
    from bmrga.utils.runtime import init_runtime
    from .model import RecipientModel
    runtime = copy.deepcopy(base)
    runtime['project'].update(seed=item['seed'],output_dir=str(root_of(cfg)/'core'),run_name=item['run_id'])
    init_runtime(runtime,'DIVERGE RECIPIENT '+item['run_id'])
    return RecipientModel(cfg,runtime,item['variant'])


def match(study,cfg,base,item,plan,roles,model=None):
    if item['variant']['kind'] != 'metric_gate': return []
    from diverge_v2.canonical import load_bundle
    from diverge_v2.diagnostics import encode
    from diverge_v2.data import role_loader
    from diverge_v2.matching import match_control
    from bmrga.utils.runtime import resolve_device
    run = root_of(cfg)/'core'/item['run_id']
    own = read_sealed(run/'completion.json')
    metadata = read_sealed(run/'evaluation_bundle.json')
    runtime = copy.deepcopy(base)
    runtime['training'].update(eval_batch_size=metadata['eval_batch_size'],precision=metadata['precision'])
    device = resolve_device(runtime)
    model = model_for(cfg,runtime,item) if model is None else model
    model.to(device); load_bundle(run,model,expected_binding=own['binding'],cfg=cfg,base=base)
    results = []
    for target in ('D8','D1'):
        reference_root = root_of(cfg)/'core'/f'{target}__seed_{item["seed"]}'
        reference_complete = read_sealed(reference_root/'completion.json')
        verify_files(reference_root,reference_complete['files'])
        ref = json.loads((reference_root/'diagnostics/development_reference.json').read_text(encoding='utf-8'))
        destination = run/('matching' if target=='D8' else 'matching_D1')
        if (destination/'matching.json').is_file():
            saved = read_sealed(destination/'matching.json')
            if saved['completion_sha256'] != own['sha256'] or saved['reference_sha256'] != digest(ref):
                raise ValueError('Stale matching cannot be reused')
            results.append(saved); continue
        epoch = read_sealed(reference_root/'evaluation_bundle.json')['selected_epoch']
        encoded,rows = encode(model,role_loader(roles['development'],cfg,runtime,item['seed'],epoch,
            views=cfg['selection']['views']),runtime,device,'development')
        results.append(match_control(model,encoded,rows,cfg,runtime,own['threshold'],ref,destination,
                                      completion_sha256=own['sha256']))
    return results


def train(study,cfg,base):
    remote_only(); plan,pre = require_preflight(study,cfg,base)
    from bmrga.models.encoders import load_processors
    from diverge_v2.controller import prepare_roles
    from diverge_v2.training import train_run
    from diverge_v2.phase_b_retention import retire
    from diverge_v2.phase_b_lifecycle import begin,finish
    from bmrga.utils.runtime import progress
    root = root_of(cfg); results = []
    with writer_lock(root):
        tokenizer,processor = load_processors(base)
        roles,role_record = prepare_roles(cfg,base,tokenizer,processor)
        if role_record['sha256'] != pre['roles_sha256']: raise ValueError('Role partition changed')
        for item in progress(plan['runs'],base,desc='Recipient study: 45 sequential runs',unit='run'):
            if shutil.disk_usage(root).free < cfg['execution']['minimum_free_gib']*2**30:
                raise RuntimeError('Free disk below approved reserve before next run')
            run = root/'core'/item['run_id']; attempt = begin(cfg,item,'train',True)
            model = None
            try:
                # No encoders are initialized for a fully qualified skipped run.
                if (run/'completion.json').is_file():
                    saved = read_sealed(run/'completion.json')
                    from diverge_v2.checkpoint import verified_completion
                    verified_completion(run,saved['binding'])
                    if saved['binding']['plan_sha256'] != plan['sha256']:
                        raise ValueError('Completed run belongs to another plan')
                    result = saved
                else:
                    model = model_for(cfg,base,item)
                    from diverge_v2.canonical import state_hash
                    shared={k:v for k,v in model.state_dict().items() if not k.startswith('control.') and k!='_direction_recipe'}
                    write_immutable(run/'direction_initialization.json',sealed({'plan_sha256':plan['sha256'],
                        'seed':item['seed'],'shared_initial_state_sha256':state_hash(shared),
                        'excludes':['control head','recipe fingerprint'],'scope':'fresh model before configure_support/stage loading'}))
                    result = train_run(cfg,base,item,plan,roles,role_record,run,model=model,resume=True)
                match(study,cfg,base,item,plan,roles,model)
                qualify_run(run,plan,item)
                retire(run,item,cfg,require_test=True)
                (run/'failure.json').unlink(missing_ok=True)
                finish(attempt,'trained_pending_evaluation')
                results.append({'run_id':item['run_id'],'completion_sha256':result['sha256']})
            except BaseException as exc:
                finish(attempt,'failed',exc)
                write_json(run/'failure.json',sealed({'run_id':item['run_id'],'status':'failed','message':str(exc)}))
                raise
            finally:
                del model; gc.collect(); torch.cuda.empty_cache()
    return {'trained':len(results),'required':45,'official_test_opened':False,'runs':results}


def numerics(study,cfg,base):
    remote_only(); plan = registered(study,cfg,base)
    if (root_of(cfg)/'numerical_verification/direction_latest.json').is_file():
        saved = require_numerics(cfg,plan)
        return {'directory':saved['directory'],'summary':saved['result'],'reused_verified_numerics':True}
    for item in plan['runs']: qualify_run(root_of(cfg)/'core'/item['run_id'],plan,item)
    from diverge_v2.phase_b_verification import verify_numerics
    result = verify_numerics(cfg,base,results=root_of(cfg)/'core',phase='core')
    record = sealed({'kind':'direction_remote_numerics','plan_sha256':plan['sha256'],
        'extension_source_sha256':plan['extension_source_sha256'],'result':result['summary'],
        'directory':result['directory'],'covered_run_ids':sorted({Path(k).parts[0] for k in result['summary']['input_files']}),
        'not_applicable_run_ids':[r['run_id'] for r in plan['runs'] if r['variant']['kind']!='geometry']})
    write_json(root_of(cfg)/'numerical_verification/direction_latest.json',record)
    require_numerics(cfg,plan)
    return result


def require_numerics(cfg,plan):
    record = read_sealed(root_of(cfg)/'numerical_verification/direction_latest.json')
    expected={r['run_id'] for r in plan['runs'] if r['variant']['kind']=='geometry'}
    inventory=record.get('result',{}).get('input_files',{})
    covered={Path(k).parts[0] for k in inventory}
    if (record['plan_sha256'] != plan['sha256'] or record['extension_source_sha256'] != plan['extension_source_sha256']
        or set(record['covered_run_ids']) != expected or covered != expected
        or any(Path(k).parts[1:] != ('diagnostics','frozen_problems.npz') for k in inventory)):
        raise ValueError('FP64 verification must cover all 35 iterative-geometry development archives; 10 metric-gate runs have no PR-DGO solve')
    if record['result']['derivative_failures'] or record['result']['cases'] < len(inventory):
        raise ValueError('Numerical derivative verification failed or has no cases')
    origin = root_of(cfg)/'core'
    for name,sha in record['result']['input_files'].items():
        if file_hash(origin/name) != sha: raise ValueError('Verified frozen problem archive changed')
    return record


def prepare_evaluation(study,cfg,base):
    plan = registered(study,cfg,base); require_membership(cfg,base)
    numeric = require_numerics(cfg,plan)
    completed = {item['run_id']:qualify_run(root_of(cfg)/'core'/item['run_id'],plan,item)['sha256'] for item in plan['runs']}
    return request(study,cfg,base,'evaluation',{'plan_sha256':plan['sha256'],
        'selection_lock_sha256':plan['selection_lock_sha256'],'run_ids':list(completed),
        'completion_sha256':completed,'numerical_verification_sha256':numeric['sha256'],
        'test_splits':base['data']['test_splits'],'no_test_fitting':True,'official_test_authorized':True})


def authorize(study,cfg,base):
    plan = registered(study,cfg,base); require_membership(cfg,base)
    numeric = require_numerics(cfg,plan)
    consent = read_sealed(root_of(cfg)/'approvals/evaluation.json'); req = consent['request']; scope = req['scope']
    if (not consent['response']['approved'] or req['extension_source_sha256'] != plan['extension_source_sha256']
        or scope['plan_sha256'] != plan['sha256'] or scope['numerical_verification_sha256'] != numeric['sha256']):
        raise ValueError('Evaluation consent is not bound to these actual completed runs/numerics')
    for item in plan['runs']:
        complete = qualify_run(root_of(cfg)/'core'/item['run_id'],plan,item)
        if scope['completion_sha256'].get(item['run_id']) != complete['sha256']: raise ValueError('Approved model changed')
    record = sealed({'kind':'phase_b_official_evaluation_authorization',**scope,
        'approval_sha256':consent['sha256'],'extension_source_sha256':plan['extension_source_sha256'],
        'evaluation_source_sha256':source_manifest()['evaluation_sha256'],'test_opened_by_authorization':False})
    write_immutable(root_of(cfg)/'official_evaluation_authorization.json',record)
    return record


def evaluate(study,cfg,base):
    remote_only(); plan,_ = require_preflight(study,cfg,base); require_numerics(cfg,plan)
    from .protocol import require_evaluation
    for item in plan['runs']: require_evaluation(cfg,plan,item)
    from bmrga.models.encoders import load_processors
    from .evaluation import evaluate_run
    from diverge_v2.phase_b_lifecycle import begin,finish
    from bmrga.utils.runtime import progress
    results = []
    with writer_lock(root_of(cfg)):
        tokenizer,processor = load_processors(base)
        for item in progress(plan['runs'],base,desc='Recipient official evaluation',unit='run'):
            run = root_of(cfg)/'core'/item['run_id']
            if (run/'evaluation/manifest.json').is_file():
                saved = read_sealed(run/'evaluation/manifest.json'); verify_files(run/'evaluation',saved['files'])
                if saved['training_sha256'] != qualify_run(run,plan,item)['sha256']: raise ValueError('Stale evaluation')
                if saved['authorization_sha256'] != require_evaluation(cfg,plan,item)['sha256']: raise ValueError('Stale evaluation approval')
                results.append(saved['sha256']); continue
            model = model_for(cfg,base,item)
            attempt=begin(cfg,item,'evaluate',True)
            try:
                result = evaluate_run(cfg,base,item,plan,run,tokenizer,processor,model=model)
                finish(attempt,'evaluated_pending_reporting')
                (run/'failure.json').unlink(missing_ok=True)
                results.append(result['sha256'])
            except BaseException as exc:
                finish(attempt,'failed',exc)
                write_json(run/'failure.json',sealed({'run_id':item['run_id'],'status':'failed','action':'evaluate','message':str(exc)}))
                raise
            finally:
                del model; gc.collect(); torch.cuda.empty_cache()
    return {'evaluated':len(results),'required':45}
