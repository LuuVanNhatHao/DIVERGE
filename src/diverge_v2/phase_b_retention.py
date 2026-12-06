"""Prospectively approved inference retention and measured storage accounting."""
from __future__ import annotations
import os
import math
from pathlib import Path
import shutil

from .provenance import ROOT,root_of,file_hash,read_sealed,sealed,write_json,write_immutable,verify_files,regular_path


def available_bundle(root):
    root=Path(root);path=root/'evaluation_bundle.pt'
    if path.is_file():return regular_path(path,root)
    receipt=read_sealed(root/'bundle_archive.json');archive=Path(receipt['archive_path'])
    metadata=read_sealed(root/'evaluation_bundle.json')
    if receipt['bundle_sha256']!=metadata['bundle_file_sha256'] or file_hash(archive)!=receipt['bundle_sha256']:
        raise ValueError('Archived inference bundle differs')
    return archive


def retention_policy(cfg,plan):
    """Use only the signed core archive override; development policy is unchanged."""
    policy=cfg['phase_b']['retention']
    if plan['phase']!='core':return policy
    root=root_of(cfg);path=root/'selection_lock.json'
    if not path.is_file():return policy
    lock=read_sealed(path)
    if 'core_storage_policy' not in lock:return policy
    consent=read_sealed(root/'approvals'/('selection_'+lock['approval_sha256']+'.json'))
    scope=consent['request']['scope'];proposed=lock['core_storage_policy']
    if (lock.get('core_amendment')!='exact_a2_reference' or consent['response'].get('approved') is not True or
        scope.get('core_storage_policy')!=proposed or scope.get('retention')!=policy or
        consent['request']['config_sha256']!=lock['config_sha256'] or
        plan.get('config_sha256')!=lock['config_sha256'] or set(proposed)!=set(policy) or
        {k:v for k,v in proposed.items() if k!='archive_root'}!={k:v for k,v in policy.items() if k!='archive_root'}):
        raise ValueError('Core storage override is not the exact approved retention policy')
    return proposed


def model_storage_layout(model):
    """Count serialization payloads from shapes, never tensor values or a forward.

    AdamW has two parameter-shaped states. Reserve all auxiliary Adam states in
    every stage, plus 15% and 16 MiB for serialization/RNG/history metadata.
    These are prospective estimates, not measured checkpoint sizes.
    """
    state=model.state_dict()
    model_bytes=sum(t.numel()*t.element_size() for t in state.values())
    auxiliary={id(p):p for group in model.auxiliary_parameters().values() for p in group}
    auxiliary_bytes=sum(p.numel()*p.element_size() for p in auxiliary.values())
    padded=lambda n:math.ceil(n*1.15)+16*2**20
    stages={};raw={}
    flags=[(p,p.requires_grad) for p in model.parameters()]
    modes=[(module,module.training,getattr(module,'stage',None)) for module in model.modules()]
    try:
        for name in ('base','evidence','joint'):
            model.configure_stage(name)
            active=[p for p in model.parameters() if p.requires_grad]
            optimizer_bytes=2*sum(p.numel()*p.element_size() for p in active)
            optimizer_bytes+=2*auxiliary_bytes+8*(len(active)+len(auxiliary))
            raw[name]={'model_bytes':model_bytes,'optimizer_state_bytes':optimizer_bytes}
            stages[name]=padded(model_bytes+optimizer_bytes)
    finally:
        for p,enabled in flags:p.requires_grad_(enabled)
        for module,training,stage in modes:
            module.training=training
            if stage is not None:module.stage=stage
    return {'bundle_bytes':padded(model_bytes),'stage_bytes':stages,'raw_stage_bytes':raw,
        'serialization_padding_fraction':.15,'metadata_reserve_bytes':16*2**20}


def estimate_storage_layout(cfg,base,plan):
    """Cache-only architecture metadata on meta device; no pretrained weights.

    Unsupported cache/API cases preserve the conservative historical fallback.
    This routine does not open a dataset, run a forward or create a checkpoint.
    """
    import copy
    import torch
    from transformers import AutoConfig,AutoModel
    from bmrga.models.encoders import DualEncoders
    from bmrga.utils.config import path_of
    from .model import DIVERGEv2
    details={}
    try:
        settings=base['model'];configs={}
        for modality in ('text','vision'):
            value=AutoConfig.from_pretrained(settings[modality+'_id'],revision=settings[modality+'_revision'],
                cache_dir=str(path_of(settings['cache_dir'])),local_files_only=True,trust_remote_code=False)
            if modality=='vision' and value.model_type=='siglip':value=value.vision_config
            allowed=('deberta-v2','roberta') if modality=='text' else ('siglip_vision_model','vit')
            if value.model_type not in allowed:raise ValueError('Unsupported cached architecture: '+value.model_type)
            configs[modality]=value
        actual=copy.deepcopy(base);g=cfg['geometry']
        actual['model'].update(embed_dim=g['dim'],num_classes=g['classes'],
            subprototypes_per_class=g['prototypes'],metric_rank=g['rank'])
        # No CPU/CUDA parameter storage and no change to training RNG.
        with torch.random.fork_rng(devices=[]),torch.device('meta'):
            options={'add_pooling_layer':False} if configs['text'].model_type=='roberta' else {}
            text=AutoModel.from_config(configs['text'],torch_dtype=torch.float32,trust_remote_code=False,**options)
            vision=AutoModel.from_config(configs['vision'],torch_dtype=torch.float32,trust_remote_code=False)
            encoders=DualEncoders(actual,text,vision)
            for arm,variant in plan['arms'].items():
                model=DIVERGEv2(cfg,actual,variant,encoders=encoders)
                if any(p.device.type!='meta' for p in model.parameters()):raise ValueError('Architecture estimate allocated real parameter storage')
                details[arm]=model_storage_layout(model)
        return {'status':'estimated_from_cached_meta_shapes','measured_checkpoint_sizes':False,
            'bundle_bytes':max(r['bundle_bytes'] for r in details.values()),
            'stage_bytes':{stage:max(r['stage_bytes'][stage] for r in details.values()) for stage in ('base','evidence','joint')},
            'per_arm':details,'pretrained_weights_loaded':False,'optimizer_steps':0,'data_samples':0}
    except (OSError,ValueError,RuntimeError,TypeError,KeyError,ImportError) as error:
        return {'status':'historical_conservative_fallback','reason':type(error).__name__+': '+str(error),
            'pretrained_weights_loaded':False,'optimizer_steps':0,'data_samples':0}


def storage_plan(cfg,plan,*,layout=None,retention=None):
    root=root_of(cfg);root.mkdir(parents=True,exist_ok=True)
    reserve=int(cfg['execution']['minimum_free_gib']*2**30)
    measured_stages={name:[] for name in ('base','evidence','joint')}
    for path in root.rglob('*.pt'):
        if path.name not in ('best.pt','last.pt') or not path.is_file():continue
        stage=path.parent.name if path.parent.name in ('base','evidence') else 'joint'
        measured_stages[stage].append(path.stat().st_size)
    checkpoint_sizes=[size for values in measured_stages.values() for size in values]
    bundle_sizes=[p.stat().st_size for p in root.rglob('evaluation_bundle.pt') if p.is_file()]
    # Historical measured archive size is an estimate until the first V2 B bundle.
    estimated=layout is not None and layout['status']=='estimated_from_cached_meta_shapes'
    # A partial or small file must never lower an unqualified historical bound.
    fallback=max([3_330_000_000,*checkpoint_sizes])
    stages={name:max([layout['stage_bytes'][name] if estimated else fallback,*measured_stages[name]]) for name in measured_stages}
    full=max(stages.values())
    bundle=max([layout['bundle_bytes'] if estimated else full,*bundle_sizes])
    pending=[r for r in plan['runs'] if not (root/plan['phase']/r['run_id']/'completion.json').is_file()]
    # Three stages each retain best+last. Allow one atomic checkpoint write
    # and one atomic bundle write in addition to the retained set.
    retention=retention_policy(cfg,plan) if retention is None else retention;completed_resume=2*sum(stages.values())
    working=completed_resume+full+2*bundle
    growth=len(pending)*(bundle if retention['delete_resume_states'] else completed_resume+bundle)
    archive=retention['archive_root'];archive_free=None;archive_separate=False
    if archive is not None:
        path=Path(archive);path=path if path.is_absolute() else ROOT/path
        if not path.is_dir():raise ValueError('Approved archive root must already exist on researcher-provided storage')
        archive_free=shutil.disk_usage(path).free
        archive_separate=os.stat(path).st_dev!=os.stat(root).st_dev
        # Archival is performed only by the prospectively approved compaction
        # branch. A different mount alone never removes retained local states.
        if archive_separate and retention['delete_resume_states']:growth=0
    required=reserve+working+growth;free=shutil.disk_usage(root).free
    archive_required=len(pending)*bundle+reserve if archive_separate and retention['delete_resume_states'] else None
    return {'status':'passed' if free>=required and (archive_required is None or archive_free>=archive_required) else 'blocked_storage',
        'free_bytes':free,'required_free_bytes':required,'remaining_runs':len(pending),'working_set_bytes':working,
        'future_retained_bytes':len(pending)*bundle,'per_full_checkpoint_bytes':full,'per_inference_bundle_bytes':bundle,
        'completed_resume_archives_per_run':6,'atomic_write_reserve_included':True,
        'per_stage_checkpoint_bytes':stages,'retained_resume_bytes_per_completed_run':completed_resume,
        'shortfall_bytes':max(0,required-free),'configured_reserve_bytes':reserve,
        'estimate_source':'cached architecture shapes plus measured file-size lower bounds' if estimated else
            'measured current archives' if bundle_sizes and checkpoint_sizes else 'historical conservative estimate; no architecture-qualified bundle estimate',
        'architecture_layout':layout,
        'archive_is_separate_filesystem':archive_separate,'archive_free_bytes':archive_free,'archive_required_bytes':archive_required,
        'resume_state_retirement_approved_in_configuration':retention['delete_resume_states'],
        'default_is_nondestructive':not retention['delete_resume_states']}


def retire(root,item,cfg,*,require_test):
    root=Path(root).resolve();protocol=root_of(cfg).resolve()
    if not root.is_relative_to(protocol):raise ValueError('Phase B retirement is confined to its new protocol root')
    complete=read_sealed(root/'completion.json');verify_files(root,complete['files'])
    if complete.get('status')!='complete':raise ValueError('Active or unfinished run cannot retire resume checkpoints')
    if complete['binding']['run_id']!=item['run_id']:raise ValueError('Compaction run identity differs')
    policy=retention_policy(cfg,{'phase':complete['binding']['phase'],'config_sha256':complete['binding']['config_sha256']})
    if not policy['delete_resume_states']:
        return {'status':'nondestructive_preservation','run_id':item['run_id'],'deleted_bytes':0,
                'bundle_preserved':True,'report_and_intervention_dependencies_preserved':True}
    phase=complete['binding']['phase'];kind='development' if phase=='development' else 'selection'
    consents=[]
    for path in (protocol/'approvals').glob(kind+'_*.json'):
        consent=read_sealed(path);scope=consent['request']['scope']
        consent_policy=scope.get('core_storage_policy',scope.get('retention')) if phase=='core' else scope.get('retention')
        if (consent['response']['approved'] is True and consent_policy==policy and
            consent['request']['config_sha256']==complete['binding']['config_sha256'] and
            consent['request']['training_sha256']==complete['binding']['numerical_sha256'] and
            (kind=='selection' or item['run_id'] in scope['run_ids'])):consents.append(consent)
    if not consents:raise ValueError('No prospective researcher approval for completed-run optimizer-state retirement')
    if not policy['compact_completed']:raise ValueError('Optimizer retirement requires the approved compact-inference policy')
    parent=None
    for name in ('base','evidence','joint'):
        stage_root=root if name=='joint' else root/'stages'/name
        stage=read_sealed(stage_root/'stage_completion.json')
        if (stage['binding']!=complete['binding'] or stage['stage']!=name or
            stage.get('parent_checkpoint_sha256')!=parent):
            raise ValueError('Stage handoff dependency is incomplete or belongs to another run')
        parent=stage['checkpoint_sha256']
    for name in ('prediction_parity.json','diagnostic_prediction_parity.json'):
        parity=read_sealed(root/name)
        if parity['status']!='passed' or parity.get('decision_disagreements')!=0:
            raise ValueError('Cannot compact before strict reload/diagnostic parity')
    metadata=read_sealed(root/'evaluation_bundle.json');bundle=available_bundle(root)
    if metadata['binding']!=complete['binding'] or metadata['threshold']!=complete['threshold']:
        raise ValueError('Inference bundle belongs to another selected state')
    if read_sealed(root/'prediction_parity.json').get('bundle_sha256')!=metadata['sha256']:
        raise ValueError('Reload parity does not qualify the preserved inference bundle')
    if file_hash(bundle)!=metadata['bundle_file_sha256']:raise ValueError('Compact inference archive failed checksum')
    import torch
    from .canonical import state_hash
    inference=torch.load(bundle,map_location='cpu',weights_only=False)
    if (inference.get('kind')!=metadata['kind'] or state_hash(inference['model'])!=metadata['state_sha256']):
        raise ValueError('Preserved full model/auxiliary/calibration state failed strict archive reload')
    del inference
    if policy['archive_root'] is not None:
        archive=Path(policy['archive_root']);archive=archive if archive.is_absolute() else ROOT/archive
        if not archive.is_dir():raise ValueError('Researcher archive destination is unavailable')
        destination=archive/cfg['protocol_id']/phase/item['run_id']/'evaluation_bundle.pt'
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists() and file_hash(destination)!=metadata['bundle_file_sha256']:raise ValueError('Archive path already contains another bundle')
        if not destination.exists():shutil.copy2(bundle,destination)
        if file_hash(destination)!=metadata['bundle_file_sha256']:raise ValueError('Archive copy verification failed')
        import torch
        from .canonical import state_hash
        copied=torch.load(destination,map_location='cpu',weights_only=False)
        if state_hash(copied['model'])!=metadata['state_sha256']:raise ValueError('Archived assembled model/calibration reload differs')
        del copied
        write_immutable(root/'bundle_archive.json',sealed({'archive_path':str(destination.resolve()),
            'bundle_sha256':metadata['bundle_file_sha256'],'state_reload_verified':True,'approval_sha256':consents[-1]['sha256']}))
    paths=[]
    for path in sorted(root.rglob('*.pt')):
        regular_path(path,root)
        if path.name=='evaluation_bundle.pt':continue
        if path.name not in ('best.pt','last.pt'):raise ValueError('Unregistered checkpoint file cannot be retired')
        stage=read_sealed(path.parent/'stage_completion.json')
        if stage['binding']!=complete['binding']:raise ValueError('Checkpoint parent stage has another binding')
        if path.name=='best.pt' and file_hash(path)!=stage['checkpoint_sha256']:raise ValueError('Selected optimizer checkpoint changed')
        paths.append({'path':str(path.relative_to(root).as_posix()),'sha256':file_hash(path),'bytes':path.stat().st_size})
    receipt=sealed({'kind':'phase_b_completed_resume_state_retirement','run_id':item['run_id'],
        'approval_sha256':consents[-1]['sha256'],'completion_sha256':complete['sha256'],'files':paths,
        'inference_bundle_sha256':metadata['sha256'],'inference_bundle_retired':False,
        'active_run_resume_state_retired':False,'all_inference_dependencies_preserved':True,
        'stage_handoff_dependencies_closed':True,'inference_state_reload_verified':True,
        'matching_evaluation_diagnostic_model_state_preserved':True,
        'require_test_before_inference_retirement':require_test,'status':'prepared'})
    write_immutable(root/'retirement_receipts'/(receipt['sha256']+'.json'),receipt)
    for entry in paths:
        path=regular_path(root/entry['path'],root)
        if file_hash(path)!=entry['sha256']:raise ValueError('Optimizer checkpoint changed during approved retirement')
        path.unlink();print(f'Phase B retired completed optimizer archive: {path} | bytes={entry["bytes"]}',flush=True)
    local_bundle_bytes=0
    if policy['archive_root'] is not None and (root/'evaluation_bundle.pt').exists():
        # Archive copy and immutable locator were verified first. Required model
        # state remains accessible; only its local duplicate is removed.
        local_bundle_bytes=(root/'evaluation_bundle.pt').stat().st_size
        (root/'evaluation_bundle.pt').unlink()
    deleted=sum(x['bytes'] for x in paths)+local_bundle_bytes
    finished=sealed({'kind':'phase_b_completed_resume_state_retirement_result','prepared_sha256':receipt['sha256'],
        'completion_sha256':complete['sha256'],'status':'completed','deleted_bytes':deleted,
        'retired_best_last_files':[x['path'] for x in paths],'inference_bundle_preserved':True,
        'active_run_resume_state_retired':False})
    write_immutable(root/'retirement_receipts'/(receipt['sha256']+'_completed.json'),finished)
    print(f'Phase B completed run {item["run_id"]}: removed {len(paths)} best/last files; '
          f'freed {deleted/2**30:.3f} GiB; full inference bundle retained for reuse',flush=True)
    return {'status':'completed_resume_states_compacted','deleted_bytes':deleted,
            'inference_bundle_preserved':True,'receipt_sha256':receipt['sha256'],'result_sha256':finished['sha256']}
