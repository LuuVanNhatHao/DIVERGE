"""Explicit, model-only historical replay; never optimizer resume or retraining."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import torch

from . import checkpoint
from .canonical import capture,parity,state_hash
from .config import load
from .provenance import (ROOT,root_of,read_sealed,read_csv,write_csv,write_immutable,sealed,
                         source_manifest,file_hash,digest,verify_files,write_json)


def prepare(cfg,base,run_ids,results=None):
    from .phase_b import _request
    if not run_ids:raise ValueError('Historical replay requires explicit --run-id entries; no automatic cohort replay')
    origin=Path(results or cfg['phase_b']['historical_results']);origin=origin if origin.is_absolute() else ROOT/origin
    plan=read_sealed(origin/'development/plan.json');lookup={r['run_id']:r for r in plan['runs']}
    if set(run_ids)-lookup.keys():raise ValueError('Requested historical run is absent from its original plan')
    inputs={}
    for run_id in run_ids:
        complete=read_sealed(origin/'development'/run_id/'completion.json')
        inputs[run_id]=complete['sha256']
    return _request(cfg,base,'development',{'action':'historical_model_only_replay','run_ids':list(run_ids),
        'historical_root':str(origin.resolve()),'historical_plan_sha256':plan['sha256'],'completion_sha256':inputs,
        'optimizer_steps_authorized':0,'official_test_authorized':False,
        'geometry_training_repair_is_not_satisfied_by_replay':True})


def replay(cfg,base,run_ids,approval=None,results=None):
    from .phase_b import approved
    consent=approved(cfg,base,'development',approval);scope=consent['request']['scope']
    if scope.get('action')!='historical_model_only_replay' or not run_ids or set(run_ids)-set(scope['run_ids']):
        raise ValueError('An explicit source-bound historical replay approval is required')
    origin=Path(results or scope['historical_root']).resolve()
    if str(origin)!=scope['historical_root']:raise ValueError('Historical replay root differs from approval')
    old_cfg,old_base=load(cfg['phase_b']['historical_config']);old_plan=read_sealed(origin/'development/plan.json')
    if old_plan['sha256']!=scope['historical_plan_sha256']:raise ValueError('Historical plan changed')
    old_roles=read_sealed(origin/'data_roles.json');rows=[]
    from bmrga.models.encoders import load_processors
    from bmrga.utils.runtime import init_runtime,resolve_device
    from .controller import prepare_roles
    from .data import official_dataset,build_roles,role_loader
    from .model import DIVERGEv2
    # No model is initialized for a missing checkpoint. Missing evidence is a
    # durable blocked receipt, never a substitute seed or a fabricated state.
    tokenizer=processor=roles=None
    for run_id in run_ids:
        item=next(r for r in old_plan['runs'] if r['run_id']==run_id);run=origin/'development'/run_id
        completion=read_sealed(run/'completion.json');verify_files(run,completion['files'])
        if completion['sha256']!=scope['completion_sha256'][run_id]:raise ValueError('Historical completion differs from approval')
        path=Path(cfg['phase_b']['historical_checkpoints'])/run_id/'best.pt';path=path if path.is_absolute() else ROOT/path
        destination=root_of(cfg)/'historical_replays'/run_id
        if not path.is_file():
            record=sealed({'run_id':run_id,'status':'replay_blocked_missing_artifact','expected_checkpoint_sha256':completion['checkpoint_sha256'],
                'approval_sha256':consent['sha256'],'optimizer_steps':0,'selection_qualified':False})
            write_immutable(destination/(record['sha256']+'.json'),record);rows.append(record);continue
        if file_hash(path)!=completion['checkpoint_sha256']:raise ValueError('Authentic historical checkpoint digest differs')
        saved=torch.load(path,map_location='cpu',weights_only=False)
        if saved.get('binding')!=completion['binding'] or saved.get('resumable') is not True:raise ValueError('Historical assembled state belongs to another run')
        execution=saved.get('execution_source_sha256',saved['binding']['numerical_sha256'])
        inventory_path=run/'execution_sources'/(execution+'.json')
        if not inventory_path.is_file():inventory_path=origin/'source_manifests'/(execution+'.json')
        if not inventory_path.is_file() and execution==saved['binding']['numerical_sha256']:inventory_path=run/'source_manifest.json'
        inventory=json.loads(inventory_path.read_text(encoding='utf8'))
        if digest(inventory['files'])!=execution or inventory['legacy_inventory_sha256']!=source_manifest()['legacy_inventory_sha256']:
            raise ValueError('Historical numerical source inventory cannot be authenticated')
        known=json.loads((ROOT/'docs/verification/diverge_v2_phase_b_initial_audit.json').read_text(encoding='utf8'))['source']
        if execution!=known['numerical_sha256'] or inventory['files']!=known['files']:
            raise ValueError('Historical execution source is not the audited preserved Phase A implementation')
        runtime=copy.deepcopy(old_base);runtime['training'].update(saved['resolved_runtime']['training'])
        runtime['project'].update(seed=item['seed'],output_dir=str(destination.parent),run_name=destination.name)
        init_runtime(runtime,'EXPLICIT HISTORICAL MODEL-ONLY REPLAY');device=resolve_device(runtime)
        if cfg['execution']['require_cuda'] and device.type!='cuda':raise ValueError('Researcher historical replay requires configured CUDA')
        if tokenizer is None:tokenizer,processor=load_processors(runtime)
        if roles is None:
            dataset=official_dataset(runtime,'train',tokenizer,processor)
            roles,role_record=build_roles(dataset,old_cfg,runtime,root_of(cfg)/'historical_replay_roles.json')
            if role_record['sha256']!=old_roles['sha256']:raise ValueError('Historical role membership/content differs')
        model=DIVERGEv2(old_cfg,runtime,item['variant']).to(device)
        model.load_state_dict(saved['model'],strict=True);model.configure_stage(saved['stage'])
        if checkpoint.main_snapshot(model)!=saved['main_snapshot_sha256']:raise ValueError('Historical main/local assembled state differs')
        if saved['auxiliary'] is not None and saved['auxiliary']['main_snapshot_sha256']!=saved['main_snapshot_sha256']:
            raise ValueError('Historical calibrators belong to another selected state')
        actual=capture(model,role_loader(roles['development'],old_cfg,runtime,item['seed'],saved['epoch'],views=old_cfg['selection']['views']),
            runtime,device,adapt=True,role='development',threshold=saved['threshold'])
        expected=read_csv(run/'development_predictions.csv')
        # Legacy CSVs have no input hashes/logits. Do not pretend they do.
        projected=[{k:v for k,v in r.items() if k in expected[0]} for r in actual]
        result=parity(expected,projected,cfg['phase_b']['parity'],precision=runtime['training']['precision'],require_inputs=False)
        from .metrics import score_records
        scores={view:score_records([r for r in actual if r['view']==view],base['data']['labels'],saved['threshold'])[0]
                for view in old_cfg['selection']['views']}
        selection_reuse=item['variant']['kind']!='geometry' and result['status']=='passed'
        record=sealed({'run_id':run_id,**result,'historical_checkpoint_sha256':completion['checkpoint_sha256'],
            'historical_completion_sha256':completion['sha256'],'approval_sha256':consent['sha256'],
            'historical_source_sha256':execution,'replay_source_sha256':source_manifest()['evaluation_sha256'],
            'assembled_state_sha256':state_hash(model.state_dict()),'selected_epoch':saved['epoch'],
            'optimizer_steps':0,'historical_files_written':0,'input_hash_status':'new_replay_only; absent_in_historical_export',
            'selection_qualified':selection_reuse,'training_numerical_repair_required':item['variant']['kind']=='geometry',
            'roles_sha256':old_roles['sha256'],'variant_sha256':item['numerical_recipe_sha256'],
            'qualified_transfer':completion['qualified_transfer'],
            'score':{'mean_macro_f1':float(sum(s['macro_f1'] for s in scores.values())/len(scores)),
                'worst_view_macro_f1':min(s['macro_f1'] for s in scores.values()),'views':scores},
            'training_equivalence_scope':'unchanged V1 source or V2 branch without PR-DGO optimization; bounded gradient regression required',
            'evidence_scope':'replayed historical development control; NEVER a Phase B core training run'})
        revision=destination/record['sha256'];write_csv(revision/'canonical_predictions.csv',actual)
        write_immutable(revision/'replay.json',record)
        write_json(destination/'latest.json',{'path':str((revision/'replay.json').relative_to(root_of(cfg)).as_posix())})
        rows.append(record)
    return {'runs':rows,'official_test_opened':False,'automatic_retraining':False}
