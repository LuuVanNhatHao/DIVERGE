"""Prospectively approved inference retention and measured storage accounting."""
from __future__ import annotations
import os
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


def storage_plan(cfg,plan):
    root=root_of(cfg);root.mkdir(parents=True,exist_ok=True)
    reserve=int(cfg['execution']['minimum_free_gib']*2**30)
    checkpoint_sizes=[p.stat().st_size for p in root.rglob('best.pt') if p.is_file()]
    bundle_sizes=[p.stat().st_size for p in root.rglob('evaluation_bundle.pt') if p.is_file()]
    # Historical measured archive size is an estimate until the first V2 B bundle.
    full=max(checkpoint_sizes,default=3_330_000_000);bundle=max(bundle_sizes,default=full)
    pending=[r for r in plan['runs'] if not (root/plan['phase']/r['run_id']/'completion.json').is_file()]
    # Three stages each retain best+last. Allow one atomic checkpoint write
    # and one atomic bundle write in addition to the retained set.
    retention=cfg['phase_b']['retention'];completed_resume=6*full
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
        'estimate_source':'measured current archives' if bundle_sizes and checkpoint_sizes else 'historical measured-size estimate; remeasure after first completed run',
        'archive_is_separate_filesystem':archive_separate,'archive_free_bytes':archive_free,'archive_required_bytes':archive_required,
        'resume_state_retirement_approved_in_configuration':retention['delete_resume_states'],
        'default_is_nondestructive':not retention['delete_resume_states']}


def retire(root,item,cfg,*,require_test):
    root=Path(root).resolve();protocol=root_of(cfg).resolve()
    if not root.is_relative_to(protocol):raise ValueError('Phase B retirement is confined to its new protocol root')
    complete=read_sealed(root/'completion.json');verify_files(root,complete['files'])
    if complete['binding']['run_id']!=item['run_id']:raise ValueError('Compaction run identity differs')
    policy=cfg['phase_b']['retention']
    if not policy['delete_resume_states']:
        return {'status':'nondestructive_preservation','run_id':item['run_id'],'deleted_bytes':0,
                'bundle_preserved':True,'report_and_intervention_dependencies_preserved':True}
    phase=complete['binding']['phase'];kind='development' if phase=='development' else 'selection'
    consents=[]
    for path in (protocol/'approvals').glob(kind+'_*.json'):
        consent=read_sealed(path);scope=consent['request']['scope']
        if (consent['response']['approved'] is True and scope.get('retention')==policy and
            consent['request']['config_sha256']==complete['binding']['config_sha256'] and
            consent['request']['training_sha256']==complete['binding']['numerical_sha256'] and
            (kind=='selection' or item['run_id'] in scope['run_ids'])):consents.append(consent)
    if not consents:raise ValueError('No prospective researcher approval for completed-run optimizer-state retirement')
    if not policy['compact_completed']:raise ValueError('Optimizer retirement requires the approved compact-inference policy')
    for name in ('prediction_parity.json','diagnostic_prediction_parity.json'):
        parity=read_sealed(root/name)
        if parity['status']!='passed':raise ValueError('Cannot compact before strict reload/diagnostic parity')
    metadata=read_sealed(root/'evaluation_bundle.json');bundle=available_bundle(root)
    if file_hash(bundle)!=metadata['bundle_file_sha256']:raise ValueError('Compact inference archive failed checksum')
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
        'require_test_before_inference_retirement':require_test,'status':'prepared'})
    write_immutable(root/'retirement_receipts'/(receipt['sha256']+'.json'),receipt)
    for entry in paths:
        path=regular_path(root/entry['path'],root)
        if file_hash(path)!=entry['sha256']:raise ValueError('Optimizer checkpoint changed during approved retirement')
        path.unlink();print(f'Phase B retired completed optimizer archive: {path} | bytes={entry["bytes"]}',flush=True)
    if policy['archive_root'] is not None and (root/'evaluation_bundle.pt').exists():
        # Archive copy and immutable locator were verified first. Required model
        # state remains accessible; only its local duplicate is removed.
        (root/'evaluation_bundle.pt').unlink()
    return {'status':'completed_resume_states_compacted','deleted_bytes':sum(x['bytes'] for x in paths),
            'inference_bundle_preserved':True,'receipt_sha256':receipt['sha256']}
