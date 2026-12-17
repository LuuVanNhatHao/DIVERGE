"""Remote PTS-0 snapshot inventory and common-panel evaluation."""
from __future__ import annotations
import copy
import json
from pathlib import Path
from diverge_v2.provenance import read_sealed,read_csv,write_json,write_csv,file_hash,digest,sealed,write_immutable
from .protocol import context,policies,save_receipt,read_receipt


def checked_file(run,complete,name):
    path=run/name
    if complete['files'].get(name)!=file_hash(path):raise ValueError('Historical artifact changed: '+str(path))
    return path


def inventory(path):
    spec,study,cfg,base,origin,mrv,dest,plan,index,mrv_receipts,binding=context(path)
    folder=dest/'inventory'
    if (folder/'receipt.json').is_file():return read_receipt(folder,binding)
    source_report=(origin/json.loads((origin/'reports/latest.json').read_text(encoding='utf-8'))['path']).parent
    provenance=json.loads((source_report/'provenance.json').read_text(encoding='utf-8'))
    from diverge_v2.phase_b_retention import available_bundle
    from bmrga.utils.runtime import progress
    snapshots=[];missing=[];required=[]
    for item in progress(plan['runs'],base,desc='PTS-0 snapshot inventory',unit='run'):
        run=origin/'core'/item['run_id'];complete=read_sealed(run/'completion.json')
        if complete['sha256']!=provenance['completed_training'][item['run_id']]:raise ValueError('Completion differs from measured source report')
        needed=item['arm'] in ['D8','D4','D5']
        meta=read_sealed(checked_file(run,complete,'evaluation_bundle.json'))
        if meta['binding']!=complete['binding'] or meta['binding']['plan_sha256']!=plan['sha256']:raise ValueError('Final bundle binding differs')
        try:bundle=available_bundle(run);exists=bundle.is_file()
        except FileNotFoundError:exists=False;bundle=run/'evaluation_bundle.pt'
        if needed:
            required.append(item['run_id'])
            if not exists:missing.append(item['run_id'])
        snapshots.append({'run_id':item['run_id'],'stage':'final_joint','required_for_pts0':needed,
            'bundle_available':exists,'path':str(bundle),'format':'assembled_inference_bundle',
            'content_verified_now':False,'strict_load_required_before_execution':True,
            'expected_bundle_sha256':meta['bundle_file_sha256'],'selected_epoch':meta['selected_epoch'],
            'threshold':meta['threshold'],'new_before_after_comparison_executed':False})
        for stage in ['base','evidence']:
            stage_root=run/'stages'/stage
            marker=read_sealed(checked_file(run,complete,f'stages/{stage}/stage_completion.json'))
            if marker['binding']!=complete['binding']:raise ValueError('Stage receipt belongs to another model')
            for name in ['best.pt','last.pt']:
                candidate=stage_root/name;present=candidate.is_file()
                snapshots.append({'run_id':item['run_id'],'stage':stage,'required_for_pts0':False,
                    'bundle_available':present,'path':str(candidate),'format':'optimizer_checkpoint_candidate',
                    'content_verified_now':False,'strict_load_required_before_execution':True,
                    'expected_bundle_sha256':marker['checkpoint_sha256'] if name=='best.pt' else None,
                    'selected_epoch':marker['best_epoch'] if name=='best.pt' else None,
                    'new_before_after_comparison_executed':False,
                    'status':'candidate_requires_strict_assembly' if present else 'absent_not_reconstructed'})
    write_csv(folder/'snapshots.csv',snapshots)
    d8_pre=[r for r in snapshots if r['run_id'].startswith('D8__') and r['stage']=='evidence']
    return save_receipt(folder,binding,{'kind':'pts0_inventory','status':'ready' if not missing else 'missing_required_bundles',
        'required_models':required,'missing_required_bundles':missing,
        'D8_pre_joint_checkpoint_candidates':sum(r['bundle_available'] for r in d8_pre),
        'pre_joint_comparison_executed':False,'stage_snapshots_reconstructed':False,
        'inventory_scope':'presence and bound metadata; candidate checkpoint contents are not loaded or certified',
        'new_training_runs':0,'official_test_inference_executed':False,'historical_artifacts_modified':False})


def model_roster(plan):
    # All D8 references finish before the separate-backbone strong controls.
    return [r for arm in ['D8','D4','D5'] for r in plan['runs'] if r['arm']==arm]


def evaluate(path):
    spec,study,cfg,base,origin,mrv,dest,plan,index,mrv_receipts,binding=context(path)
    if (dest/'evaluation/receipt.json').is_file():return read_receipt(dest/'evaluation',binding)
    inv=read_receipt(dest/'inventory',binding)
    if inv['status']!='ready':raise FileNotFoundError('Required retained bundles missing: '+str(inv['missing_required_bundles']))
    from diverge_refinement.development import dataset,loaded
    from diverge_v2.data import role_loader
    from .panel import encode_canonical,lock_panel,versions,prediction_rows,native_parity,frozen_forward
    from .metrics import baseline_rows,threshold_specs,measure
    from bmrga.utils.runtime import progress
    roles=dataset(cfg,base,origin);completed=[]
    for item in progress(model_roster(plan),base,desc='PTS-0 retained models: 0 training',unit='model'):
        run=origin/'core'/item['run_id'];folder=dest/'runs'/item['run_id']
        complete=read_sealed(run/'completion.json')
        ref_run=origin/'core'/f'D8__seed_{item["seed"]}'
        ref_complete=read_sealed(ref_run/'completion.json');ref_meta=read_sealed(checked_file(ref_run,ref_complete,'evaluation_bundle.json'))
        if ref_meta['binding']['seed']!=item['seed']:raise ValueError('D8 threshold reference has another seed')
        if (folder/'receipt.json').is_file():
            saved=read_receipt(folder,binding)
            if saved['completion_sha256']!=complete['sha256'] or saved['reference_metadata_sha256']!=ref_meta['sha256']:
                raise ValueError('Resumed PTS result has another model/reference threshold')
            if saved['panel_sha256']!=read_sealed(dest/'panel_manifest.json')['sha256']:raise ValueError('Resumed model uses another input panel')
            completed.append(saved);continue
        with loaded(item,cfg,base,origin,dest) as (model,runtime,device,meta,complete):
            before_versions=versions(model);original_variant=copy.deepcopy(model.variant)
            encoded,native=encode_canonical(model,role_loader(roles['development'],cfg,runtime,spec['panel_seed'],spec['panel_epoch'],views=spec['views']),
                                            runtime,device,meta['threshold'])
            panel=lock_panel(native,dest,binding,spec)
            metric_control=item['arm']!='D8'
            controls={}
            if not metric_control:
                ref_path=checked_file(run,complete,'diagnostics/development_reference.json')
                controls=json.loads(ref_path.read_text(encoding='utf-8'))['bias_controls']
                fit_hash=digest(sorted(r['id'] for r in roles['fit'].rows))
                for name in ['bias_only','scalar_margin']:
                    if controls[name]['fit_role']!='fit' or controls[name]['fit_ids_sha256']!=fit_hash:
                        raise ValueError('Score control was not fit on the original authorized fit role')
                registry=policies();reference=baseline_rows(native)
            else:
                registry=[{'policy_id':item['arm']+'_native','kind':'metric_gate','separate_trained_backbone':True}]
                reference=read_csv(dest/'runs'/f'D8__seed_{item["seed"]}'/'predictions/base.csv')
            metrics=[];policy_results=[];parity_record=None
            for policy in progress(registry,runtime,desc='PTS fixed-checkpoint policies',unit='readout'):
                output=frozen_forward(model,encoded,runtime,policy,controls)
                predictions=prediction_rows(native,output,ref_meta['threshold'],policy['policy_id'])
                if policy['policy_id']=='D8_native' or metric_control:
                    # Canonical native capture uses the model's own saved threshold.
                    check=prediction_rows(native,output,meta['threshold'],policy['policy_id'])
                    parity_record=native_parity(native,check,cfg,meta['precision'])
                settings=threshold_specs(predictions,ref_meta['threshold'],meta['threshold'],runtime,metric_control=metric_control)
                measured=measure(predictions,settings,runtime['data']['labels'],reference_base=reference)
                common={'run_id':item['run_id'],'arm':item['arm'],'seed':item['seed'],'policy_id':policy['policy_id'],
                    'separate_trained_backbone':metric_control,'panel_sha256':panel['sha256'],
                    'reference_threshold_metadata_sha256':ref_meta['sha256'],'new_training_runs':0,
                    'matching_status':'native_unmatched; MRV matching qualifications are not transferred to this panel'}
                metrics.extend({**common,**m} for m in measured)
                name='predictions/'+policy['policy_id']+'.csv';write_csv(folder/name,predictions)
                policy_results.append({'policy':policy,'thresholds':settings,'predictions_file':name})
            if versions(model)!=before_versions or model.variant!=original_variant:raise ValueError('PTS readouts mutated model parameters, buffers or recipe')
            if parity_record is None or parity_record['status']!='passed':raise ValueError('Native cached head parity was not measured')
            write_csv(folder/'metrics.csv',metrics)
            write_json(folder/'policy_results.json',{'policies':policy_results,'canonical_native_parity':parity_record})
            completed.append(save_receipt(folder,binding,{'kind':'pts0_model_readouts','completion_sha256':complete['sha256'],
                'bundle_metadata_sha256':meta['sha256'],'loaded_state_sha256':meta['state_sha256'],
                'reference_metadata_sha256':ref_meta['sha256'],'panel_sha256':panel['sha256'],
                'canonical_native_parity':parity_record,'parameter_buffer_versions_unchanged':True,
                'recipe_unchanged':True,'optimizer_steps':0,'model_state_cryptographically_rehashed_after_readouts':False,
                'run_id':item['run_id'],'policies':len(registry),'source_threshold':ref_meta['threshold'],
                'model_source_threshold':meta['threshold']}))
    if len(completed)!=15 or sum(r['policies'] for r in completed)!=50:raise ValueError('PTS-0 requires 15 retained bundles and 50 policy evaluations')
    if file_hash(origin/'data_roles.json')!=binding['roles_file_sha256']:raise ValueError('Historical data roles changed during PTS execution')
    write_json(dest/'evaluation/models.json',{'models':{r['run_id']:r['sha256'] for r in completed}})
    return save_receipt(dest/'evaluation',binding,{'kind':'pts0_evaluation','retained_models':15,'policy_evaluations':50,
        'new_training_runs':0,'optimizer_steps':0,'official_test_inference_executed':False,
        'panel_sha256':read_sealed(dest/'panel_manifest.json')['sha256'],
        'source_roles_unchanged':file_hash(origin/'data_roles.json')==binding['roles_file_sha256'],
        'new_stage_before_after_comparison_executed':False})
