"""Unchanged J1 kernels; train-only fits; exact-snapshot authorized official scoring."""
import copy
import gc
import json
import os
import shutil
import statistics as stats
import time
import zipfile
from contextlib import contextmanager
import numpy as np
import torch
import yaml
from tools.diverge_core.common import file_hash, read_sealed, sealed, write_json, write_immutable, digest, project_path
from diverge_v2.provenance import root_of, config_identity, numerical_environment, write_csv, read_csv, verify_files
from diverge_v2 import checkpoint
from diverge_v2.canonical import load_bundle, state_hash, capture, parity
from diverge_v2.data import role_loader, official_dataset
from diverge_v2.metrics import choose_threshold
from diverge_pts1 import training as stages
from diverge_pts1.data import input_panel
from diverge_closure.model import ClosureModel
from diverge_closure.metrics import paired_test, holm
from diverge_external.cache import PanelCache
from diverge_external.matching import fit_scales
from diverge_external.numerics import archive, check_archive
from diverge_external.evaluation import scaled, stamp
from diverge_external import metrics as saved_metrics
from bmrga.utils.runtime import init_runtime, resolve_device, progress
from . import protocol as p


def binding(values,item):
    spec,cfg,base,_,_,reg=values
    return {'mechanism':'diverge_v2','source_scope':'training','numerical_sha256':reg['source']['training_sha256'],
        'config_sha256':config_identity(cfg,base),'numerical_environment':reg['numerical_environment'],
        'mirage_final_registration_sha256':reg['sha256'],'roles_sha256':reg['roles_sha256'],
        'run_id':item['run_id'],'variant_sha256':digest(item['variant']),'seed':item['seed'],
        'phase':'mirage_final_official_completion','evidence_status':'measured'}


def run_root(values,item): return root_of(values[1])/'runs'/item['run_id']


def completed(values,item):
    return checkpoint.verified_completion(run_root(values,item),binding(values,item))


def training_proof(values):
    reg=values[-1]; records=[]
    from diverge_external.training import qualification
    for item in reg['runs']:
        done=completed(values,item)
        if done is None: raise ValueError('Unfinished final Mirage model: '+item['run_id'])
        folder=run_root(values,item); meta=read_sealed(folder/'evaluation_bundle.json')
        proof=read_sealed(folder/'prediction_parity.json')
        if proof['status']!='passed' or meta['state_sha256']!=done['state_sha256'] or meta['binding']!=binding(values,item):
            raise ValueError('Canonical training bundle/parity identity differs')
        records.append({'run_id':item['run_id'],'completion_sha256':done['sha256'],
            'state_sha256':done['state_sha256'],'bundle_metadata_sha256':meta['sha256'],**qualification(item,done,meta)})
    if len(records)!=25: raise ValueError('All 25 original arms/seeds are mandatory')
    result=sealed({'registration_sha256':reg['sha256'],'models':records,'all_native_bundles_qualified':True})
    write_immutable(root_of(values[1])/'training_verification.json',result); return result


def preflight(path):
    p.remote_only(); values=p.registered(path); spec,cfg,base,_,variants,reg=values; root=root_of(cfg)
    if not torch.cuda.is_available(): raise RuntimeError('Final Mirage training/evaluation requires CUDA on Vast')
    from bmrga.utils.environment import inspect_environment
    from diverge_v2.phase_b_preflight import cached_encoders
    from diverge_v2.phase_b_retention import estimate_storage_layout
    env=inspect_environment(base,probe=True)
    if env['problems']: raise RuntimeError('Resolve pinned dependencies/precision: '+str(env['problems']))
    cache=cached_encoders(base)
    layout=estimate_storage_layout(cfg,base,{'arms':{a:{k:v for k,v in variant.items() if k not in ('recipient','direction')} for a,variant in variants.items()}})
    if layout['status']!='estimated_from_cached_meta_shapes': raise RuntimeError('Pinned meta-shape storage estimate unavailable')
    pending=[r for r in reg['runs'] if completed(values,r) is None]; sizes=layout['stage_bytes']
    working=max(3*sizes['base'],2*sizes['base']+3*sizes['evidence'],2*sizes['base']+2*sizes['evidence']+3*sizes['joint']) if pending else 0
    retained=sum(layout['per_arm'][r['arm']]['bundle_bytes'] for r in pending)
    reserve=int(max(24,cfg['execution']['minimum_free_gib'])*2**30); required=int(working+retained+reserve+2*2**30)
    result=sealed({'registration_sha256':reg['sha256'],'remaining_fresh_models':len(pending),'layout':layout,
        'environment':env,'encoder_cache':cache,'free_bytes':shutil.disk_usage(root).free,'required_free_bytes':required,
        'status':'passed' if shutil.disk_usage(root).free>=required else 'blocked_storage','official_test_opened':False})
    write_json(root/'preflight.json',result)
    if result['status']!='passed': raise RuntimeError(f'Final Mirage needs {required/2**30:.1f} GiB free; available {result["free_bytes"]/2**30:.1f} GiB. No old experiment was deleted.')
    return result


def joint_plan(values,seed):
    item=next(r for r in values[-1]['runs'] if r['arm']=='PR' and r['seed']==seed)
    done=completed(values,item)
    if done is None: raise ValueError('Complete same-seed PR before its controls')
    relative='stages/joint/resolved_runtime.json'; file=run_root(values,item)/relative
    if file_hash(file)!=done['files'][relative]: raise ValueError('Frozen PR joint batch plan changed')
    return json.loads(file.read_text(encoding='utf-8'))


def train(path):
    p.remote_only(); values=p.registered(path); spec,cfg,base,_,_,reg=values; root=root_of(cfg)
    pre=read_sealed(root/'preflight.json')
    if pre['registration_sha256']!=reg['sha256'] or pre['status']!='passed': raise ValueError('Current CUDA/cache/storage preflight required')
    p.validate_inputs(root,reg,images=True)
    roles,allocation=p.roles(values[:5],processors=True)
    if allocation['sha256']!=reg['roles_sha256']: raise ValueError('Final train roles changed')
    for item in progress(reg['runs'],base,desc='Final Mirage: 25 models, sequential',unit='run'):
        run=run_root(values,item); bound=binding(values,item)
        if completed(values,item) is not None:
            stages.retire_resume_states(run,bound); continue
        if shutil.disk_usage(root).free<cfg['execution']['minimum_free_gib']*2**30: raise RuntimeError('Free disk below registered reserve')
        runtime=copy.deepcopy(base); runtime['project'].update(seed=item['seed'],output_dir=str(run.parent),run_name=run.name)
        init_runtime(runtime,'FINAL MIRAGE '+item['run_id']); device=resolve_device(runtime)
        if device.type!='cuda': raise RuntimeError('No silent CPU fallback')
        model=ClosureModel(cfg,runtime,item['variant']).to(device)
        model.configure_support([sum(r['label']==c for r in roles['fit'].rows) for c in range(model.classes)])
        opts=stages._aux_optimizers(model,runtime); auxiliary=None; records={}; t0=None; started=time.perf_counter()
        for stage in ('base','evidence','joint'):
            for key in ('batch_size','eval_batch_size','accumulation_steps'): runtime['training'][key]=base['training'][key]
            pair=joint_plan(values,item['seed']) if stage=='joint' and item['arm']!='PR' else None
            selected,record=stages.run_stage(model,run/'stages'/stage,stage,bound,cfg,runtime,roles,spec,device,opts,
                auxiliary=auxiliary,paired_plan=pair,reference_t0=t0)
            auxiliary=selected['auxiliary']; t0=selected['threshold']; records[stage]=record
            write_immutable(run/'stages'/stage/'resolved_runtime.json',selected['resolved_runtime'])
            if pair is not None and digest(pair)!=record['resolved_runtime_sha256']: raise ValueError('Control/PR joint exposure plan differs')
        runtime['training'].update(selected['resolved_runtime']['training'])
        stages.finalize(run,run/'stages/joint',model,selected,bound,cfg,base,runtime,roles,spec,device)
        counts={'total':sum(x.numel() for x in model.parameters()),'non_encoder':sum(x.numel() for k,x in model.named_parameters() if not k.startswith('encoders.')),
            'trainable_joint':sum(x.numel() for x in model.parameters() if x.requires_grad)}
        write_json(run/'efficiency.json',{'training_and_bundle_seconds':time.perf_counter()-started,'parameter_counts':counts})
        files=[f for f in run.rglob('*') if f.is_file() and f.name not in ('best.pt','last.pt','completion.json') and f.suffix in ('.json','.csv','.pt')]
        checkpoint.completion(run,bound,files,state_sha256=state_hash(model.state_dict()),stage_records=records,
            qualified_transfer=bool(auxiliary['qualified_transfer']),parameter_counts=counts,fresh_restoration=True,official_test_used=False)
        stages.retire_resume_states(run,bound)
        del model,opts,selected; gc.collect(); torch.cuda.empty_cache()
    return training_proof(values)


@contextmanager
def loaded(values,item,folder):
    done=completed(values,item)
    if done is None: raise ValueError('Incomplete final model')
    cfg,base=values[1:3]; meta=read_sealed(run_root(values,item)/'evaluation_bundle.json'); runtime=copy.deepcopy(base)
    runtime['training'].update(eval_batch_size=meta['eval_batch_size'],precision=meta['precision'])
    runtime['project'].update(seed=item['seed'],output_dir=str(folder/'runtime'),run_name=item['run_id'])
    init_runtime(runtime,'FINAL MIRAGE EVALUATE '+item['run_id']); device=resolve_device(runtime)
    if device.type!='cuda': raise RuntimeError('Final evaluation requires CUDA')
    model=ClosureModel(cfg,runtime,item['variant']).to(device)
    load_bundle(run_root(values,item),model,expected_binding=binding(values,item),cfg=cfg,base=base)
    try: yield model,runtime,device,meta,done
    finally:
        del model; gc.collect(); torch.cuda.empty_cache()


def numerical_gate(summary,expected_models,expected_cases):
    if (summary['iterative_models']!=expected_models or summary['cases']!=expected_cases or summary['derivative_failures']
            or summary['acceptance_criteria_weakened'] is not False):
        raise ValueError('Current numerical/derivative coverage must pass before official inference')


def request(values):
    spec,cfg,base,_,_,reg=values; root=root_of(cfg); training=training_proof(values)
    dev=p.receipt(root/'development',reg); audit=p.receipt(root/'validation_audit',reg); num=p.receipt(root/'numerical',reg)
    expected=min(cfg['diagnostics']['reference_samples'],2*len(read_sealed(root/'data_roles.json')['roles']['development']))
    numerical_gate(num,15,15*expected)
    matches=[]
    for item in reg['runs']:
        done=completed(values,item); selected=p.receipt(root/'development'/item['run_id'],reg)
        if selected['source_completion_sha256']!=done['sha256'] or selected['native_state_sha256']!=done['state_sha256']:
            raise ValueError('Final selected snapshot/state binding differs')
        if item['arm']!='PR':
            info=read_sealed(root/'development'/item['run_id']/'matching.json')
            matches.append({'run_id':item['run_id'],'qualified':info['qualified'],'scope':info.get('scope','reference')})
    return sealed({'kind':'final_mirage_exact_snapshot_test_request','registration_sha256':reg['sha256'],
        'training_verification_sha256':training['sha256'],'development_receipt_sha256':dev['sha256'],
        'audit_receipt_sha256':audit['sha256'],'numerical_receipt_sha256':num['sha256'],'models':training['models'],
        'matching':matches,'matching_qualified':sum(r['qualified'] for r in matches),'matching_required':20,
        'unqualified_references_preserved':num['cases']-num['qualified_references'],
        'test_splits':p.SPLITS,'views':spec['views'],'test_status':spec['test_status'],
        'all_thresholds_and_scales_frozen':True,'test_fitting':False,'automatic_approval':False,
        'failures_limit_matched_or_reference_claims':True,'scientific_superiority_claimed':False})


def prepare_evaluation(path):
    values=p.registered(path); root=root_of(values[1]); current=request(values)
    write_immutable(root/'evaluation_request.json',current)
    target=root/'approve_evaluation.yaml'
    if not target.exists(): target.write_bytes(yaml.safe_dump({'action':'approve_evaluation','specification':str(path),
        'request_sha256':current['sha256'],'accept':False,'researcher':'luuvannhathao',
        'rationale':'Approve official Mirage inference of these 25 frozen snapshots on five already inspected splits; no test fitting or failed-qualification override.'},sort_keys=False).encode('utf-8'))
    return {'models':25,'approval_yaml':str(target),'request_sha256':current['sha256'],
        'matching_qualified':current['matching_qualified'],'matching_required':20,'official_test_opened':False}


def approve_evaluation(path,job):
    values=p.registered(path); root=root_of(values[1]); current=request(values)
    if current!=read_sealed(root/'evaluation_request.json'): raise ValueError('Concrete official test request changed')
    value=p.consent(job,current['sha256'],'mirage_final_test_consent'); write_immutable(root/'evaluation_approval.json',value)
    return {'official_test_authorized':True,'approval_sha256':value['sha256']}


def require_authorization(values):
    root=root_of(values[1]); current=request(values)
    stored=read_sealed(root/'evaluation_request.json'); value=read_sealed(root/'evaluation_approval.json')
    if (current!=stored or value['request_sha256']!=current['sha256'] or value['approved'] is not True
            or value['kind']!='mirage_final_test_consent' or value['official_test_authorized'] is not True):
        raise ValueError('Exact-snapshot researcher approval required before any official test dataset/model')
    return value


def group_ids(values,split):
    rows=read_sealed(root_of(values[1])/'membership/inputs.json')['records']
    return {r['id']:digest([r['text_sha256'],r['image_sha256']]) for r in rows if r['split']==split}


def evaluate_panel(values,item,role,role_name,model,runtime,device,meta,done,authorization=None):
    """Fit only on development; every other panel reads immutable settings."""
    spec,cfg,base,_,_,reg=values; root=root_of(cfg); target=root/role_name/item['run_id']; target.mkdir(parents=True,exist_ok=True)
    if (target/'receipt.json').exists():
        saved=p.receipt(target,reg)
        if saved['source_completion_sha256']!=done['sha256'] or saved['test_approval_sha256']!=(authorization or {}).get('sha256'):
            raise ValueError('Partial panel resume snapshot/authorization differs')
        return saved
    development=role_name=='development'; before=state_hash(model.state_dict())
    reference=root/'development'/f'PR__seed_{item["seed"]}'; selected=root/'development'/item['run_id']
    t0=float(meta['threshold']) if item['arm']=='PR' else read_sealed(reference/'thresholds.json')['conditions']['native']['PR_shared']
    cache=PanelCache(target,cfg,device); started=time.perf_counter()
    canonical=cache.capture(model,role_loader(role,cfg,runtime,spec['panel_seed'],spec['panel_epoch'],views=spec['views']),runtime,role=role_name,threshold=t0)
    if len(canonical)!=2*len(role): raise ValueError('Every original ID in both declared views is mandatory')
    panel=sealed({'role':role_name,'input_panel_sha256':input_panel(canonical),'observations':len(canonical),'views':spec['views']})
    write_immutable(target.parent/'panel_manifest.json',panel)
    native=cache.rows(model,canonical,t0,[1.,1.],condition='native')
    proof=parity(canonical,native,cfg['phase_b']['parity'],precision=runtime['training']['precision'])
    if proof['status']!='passed': raise ValueError('Native cached/canonical parity failed')
    if development:
        expected=read_csv(run_root(values,item)/'development_predictions.csv')
        if parity(expected,stamp(native,meta['threshold']),cfg['phase_b']['parity'],precision=runtime['training']['precision'])['status']!='passed':
            raise ValueError('Development inference differs from frozen selected training snapshot')
        if item['arm']=='PR':
            info={'qualified':True,'status':'reference','scales':[1.,1.],'scope':'reference','criteria':['reference']}
            write_json(target/'reference.json',sealed({'input_panel_sha256':panel['input_panel_sha256'],'budgets':cache.distribution(model,[1.,1.])}))
        else:
            ref=read_sealed(reference/'reference.json')
            if ref['input_panel_sha256']!=panel['input_panel_sha256']: raise ValueError('PR/control fitting inputs differ')
            info=fit_scales(lambda x:cache.distribution(model,x),ref['budgets'],cfg['diagnostics'],role='development',dimensions=1 if item['arm']=='SCALAR' else 2)
            info.update(scope='logit_mean_only' if item['arm']=='SCALAR' else 'weight_anchor_logit_means',
                reference_distribution=ref['budgets'],achieved_distribution=cache.distribution(model,info['scales']),
                fit_role='development',uses_labels=False,acceptance_criteria_weakened=False,capacity_matched=False)
        settings={'conditions':{},'source_completion_sha256':done['sha256'],'test_used_for_fit':False}
        write_json(target/'matching.json',sealed(info))
    else:
        settings=read_sealed(selected/'thresholds.json'); info=read_sealed(selected/'matching.json')
        if settings['source_completion_sha256']!=done['sha256']: raise ValueError('Frozen selection settings belong to another snapshot')
    groups=group_ids(values,'train' if role_name in ('development','validation_audit') else role_name)
    proofs={'native':proof}; reports=[]
    from bmrga.engine.metrics import report_and_metrics
    for condition in ('native','matched'):
        rows=native if condition=='native' else cache.rows(model,canonical,t0,info['scales'],condition=condition)
        if condition=='matched':
            with scaled(model,info['scales']):
                replay=capture(model,role_loader(role,cfg,runtime,spec['panel_seed'],spec['panel_epoch'],views=spec['views']),runtime,device,adapt=True,role=role_name,threshold=t0)
            proofs[condition]=parity(rows,replay,cfg['phase_b']['parity'],precision=runtime['training']['precision'])
            if proofs[condition]['status']!='passed': raise ValueError('Matched cached/canonical parity failed')
        if development:
            own=float(meta['threshold']) if condition=='native' else choose_threshold(rows,runtime['training']['threshold'],runtime)[0]
            settings['conditions'][condition]={'selection_refit':own,'PR_shared':t0,'fixed_05':.5}
        threshold=settings['conditions'][condition]['selection_refit']
        rows=[{**r,'group_id':groups[r['id']]} for r in stamp(rows,threshold)]
        saved_metrics.check(rows,cfg,role=role_name,threshold=threshold)
        write_csv(target/(condition+'_predictions.csv'),rows)
        for view in spec['views']:
            current=[r for r in rows if r['view']==view]
            _,report,_,_=report_and_metrics([int(r['target']) for r in current],np.asarray([[r['prob_0'],r['prob_1']] for r in current]),base['data']['labels'],threshold,4)
            reports.append(f'{item["run_id"]} | {role_name}/{view} | {condition}\n'+report)
    if development:
        base_rows=[{**r,'prob_0':r['base_prob_0'],'prob_1':r['base_prob_1']} for r in native]
        settings['base_threshold']=choose_threshold(base_rows,runtime['training']['threshold'],runtime)[0]
        write_json(target/'thresholds.json',sealed(settings))
        if item['arm'] in ('PR','AFFINE','FIXED'): archive(cache,canonical,cfg,target/'numerics',model)
    cache.clear(); (target/'classification_reports.txt').write_bytes(('\n\n'.join(reports)+'\n').encode('utf-8'))
    write_json(target/'parity.json',sealed(proofs))
    write_json(target/'efficiency.json',{'canonical_native_cached_and_matched_seconds':time.perf_counter()-started,'observations':len(canonical),
        'scope':'complete native/cached/matched panel; includes matching fit on development; not per-head latency'})
    if state_hash(model.state_dict())!=before or before!=done['state_sha256']: raise ValueError('Evaluation/fitting changed native weights/buffers')
    return p.save_receipt(target,reg,source_completion_sha256=done['sha256'],native_state_sha256=before,panel_sha256=panel['sha256'],
        test_approval_sha256=(authorization or {}).get('sha256'),native_and_matched_parity='passed',test_used_for_fitting=False)


def phase(path,official=False):
    p.remote_only(); values=p.registered(path); spec,cfg,base,_,_,reg=values; root=root_of(cfg)
    authorization=require_authorization(values) if official else None  # before processors/dataset/model
    training=training_proof(values); p.validate_inputs(root,reg,images=True)
    roles,allocation=p.roles(values[:5],processors=True)
    if allocation['sha256']!=reg['roles_sha256']: raise ValueError('Evaluation roles changed')
    phases=p.SPLITS if official else ['development','validation_audit']; snapshots={name:{} for name in phases}
    if official:
        from bmrga.models.encoders import load_processors
        local=copy.deepcopy(base); local['model']['local_files_only']=True; tokenizer,processor=load_processors(local)
        for name in phases:
            roles[name]=official_dataset(base,name,tokenizer,processor); roles[name].role=name
    for item in progress(reg['runs'],base,desc='Final Mirage '+('official five splits' if official else 'development/audit'),unit='model'):
        all_done=all((root/name/item['run_id']/'receipt.json').exists() for name in phases)
        if all_done:
            for name in phases:
                done=p.receipt(root/name/item['run_id'],reg)
                if done['test_approval_sha256']!=(authorization or {}).get('sha256'): raise ValueError('Panel authority differs on resume')
                snapshots[name][item['run_id']]=done['sha256']
            continue
        with loaded(values,item,root/'runtime_eval'/item['run_id']) as (model,runtime,device,meta,done):
            for name in phases:
                receipt=evaluate_panel(values,item,roles[name],name,model,runtime,device,meta,done,authorization)
                snapshots[name][item['run_id']]=receipt['sha256']
        del model
    result={}
    for name in phases:
        result[name]=p.save_receipt(root/name,reg,snapshots=snapshots[name],training_verification_sha256=training['sha256'],
            test_approval_sha256=(authorization or {}).get('sha256'),test_used_for_fitting=False)['sha256']
    return result


def numerics(path):
    values=p.registered(path); root=root_of(values[1]); cfg,reg=values[1],values[-1]
    development=p.receipt(root/'development',reg); training=training_proof(values); target=root/'numerical'
    if (target/'receipt.json').exists(): return p.receipt(target,reg)
    summaries=[]
    for item in progress(reg['runs'],values[2],desc='Final Mirage FP64/derivatives',unit='model'):
        if item['arm'] in ('PR','AFFINE','FIXED'):
            records=check_archive(root/'development'/item['run_id']/'numerics',cfg)
            expected=min(cfg['diagnostics']['reference_samples'],2*len(read_sealed(root/'data_roles.json')['roles']['development']))
            if len(records)!=expected: raise ValueError('Original FP64 case budget incomplete')
            write_csv(target/item['run_id']/'references.csv',records)
            summaries.append({'run_id':item['run_id'],'cases':len(records),'qualified_references':sum(r['qualified'] for r in records),
                'derivative_failures':sum(not r['derivatives_qualified'] for r in records)})
        else: summaries.append({'run_id':item['run_id'],'cases':0,'qualified_references':0,'derivative_failures':0})
    write_csv(target/'summary.csv',summaries)
    return p.save_receipt(target,reg,development_receipt_sha256=development['sha256'],training_verification_sha256=training['sha256'],
        iterative_models=15,cases=sum(r['cases'] for r in summaries),qualified_references=sum(r['qualified_references'] for r in summaries),
        derivative_failures=sum(r['derivative_failures'] for r in summaries),acceptance_criteria_weakened=False,test_used=False)


def seed_scores(metrics,arm,condition,view,role):
    wanted=p.SPLITS[1:] if role=='OOD_mean_four_splits' else [role]
    by_seed={}
    for seed in p.SEEDS:
        rows=[r for r in metrics if r['arm']==arm and r['seed']==seed and r['condition']==condition and r['threshold_mode']=='selection_refit' and r['view']==view and r['role'] in wanted]
        if len(rows)!=len(wanted) or {r['role'] for r in rows}!=set(wanted):
            raise ValueError('Every seed/split/condition is required exactly once for final mean')
        by_seed[seed]=stats.mean(r['macro_f1'] for r in rows)
    return by_seed


def verify_report(path):
    values=p.registered(path); spec,cfg,base,_,_,reg=values; root=root_of(cfg); authorization=require_authorization(values)
    training_proof(values); metrics=[]; matches=[]
    for name in ['development','validation_audit',*p.SPLITS]:
        whole=p.receipt(root/name,reg)
        for item in reg['runs']:
            folder=root/name/item['run_id']; proof=p.receipt(folder,reg); complete=completed(values,item)
            if proof['sha256']!=whole['snapshots'][item['run_id']] or proof['source_completion_sha256']!=complete['sha256'] or proof['native_state_sha256']!=complete['state_sha256']:
                raise ValueError('Final raw output/snapshot/state coverage differs')
            if name in p.SPLITS and proof['test_approval_sha256']!=authorization['sha256']: raise ValueError('Official scoring authority differs')
            selection=root/'development'/item['run_id']; settings=read_sealed(selection/'thresholds.json'); info=read_sealed(selection/'matching.json')
            if name=='development': matches.append({'run_id':item['run_id'],'arm':item['arm'],'seed':item['seed'],'qualified':info['qualified'],'scope':info.get('scope')})
            reference=read_csv(root/name/f'PR__seed_{item["seed"]}'/'native_predictions.csv')
            for condition in ('native','matched'):
                rows=read_csv(folder/(condition+'_predictions.csv')); threshold=settings['conditions'][condition]['selection_refit']
                saved_metrics.check(rows,cfg,role=name,threshold=threshold)
                metrics.extend(saved_metrics.measure(rows,reference,settings['conditions'][condition],item=item,condition=condition,role=name))
            rows=read_csv(folder/'native_predictions.csv')
            base_rows=[{**r,**{f'{prefix}_{c}':r[f'base_{prefix}_{c}'] for prefix in ('prob','logit') for c in (0,1)}} for r in rows]
            metrics.extend(saved_metrics.measure(base_rows,reference,{'selection_refit':settings['base_threshold'],
                'PR_shared':settings['conditions']['native']['PR_shared'],'fixed_05':.5},item=item,condition='base',role=name))
    for row in metrics: row['official_test_scored']=row['role'] in p.SPLITS
    write_csv(root/'verification/metrics.csv',metrics); write_csv(root/'verification/matching.csv',matches)
    scores=[]
    for role in ['development','validation_audit',*p.SPLITS,'OOD_mean_four_splits']:
        for arm in p.ARMS:
            for condition in ('native','matched','base'):
                for view in ('clean','stress'):
                    by_seed=seed_scores(metrics,arm,condition,view,role)
                    scores.append({'role':role,'arm':arm,'condition':condition,'view':view,'mean_macro_f1':stats.mean(by_seed.values()),
                        'sample_sd':stats.stdev(by_seed.values()),'per_seed':by_seed,'primary_estimand':role=='OOD_mean_four_splits' and condition=='native' and view=='clean'})
    contrasts=[]
    def score(arm,condition): return next(r for r in scores if r['role']=='OOD_mean_four_splits' and r['arm']==arm and r['condition']==condition and r['view']=='clean')
    for condition in ('native','matched'):
        rows=[]; ref=score('PR',condition)
        for arm in p.ARMS[1:]:
            control=score(arm,condition)
            rows.append({'contrast':'PR-'+arm,'condition':condition,**paired_test([ref['per_seed'][s]-control['per_seed'][s] for s in p.SEEDS]),
                'all_five_matches_qualified':all(r['qualified'] for r in matches if r['arm']==arm),
                'family':'primary_native_four' if condition=='native' else 'matched_four', 'effect_unit':'fraction',
                'wins':sum(ref['per_seed'][s]>control['per_seed'][s] for s in p.SEEDS),
                'losses':sum(ref['per_seed'][s]<control['per_seed'][s] for s in p.SEEDS),
                'ties':sum(ref['per_seed'][s]==control['per_seed'][s] for s in p.SEEDS),
                'capacity_matched':False,'test_fitting':False,'scientific_superiority_claimed':False})
        adjusted=holm([r['two_sided_exact_p'] for r in rows])
        contrasts.extend([{**r,'holm_p_four_contrasts':v,'matched_claim_eligible':condition=='matched' and r['all_five_matches_qualified']} for r,v in zip(rows,adjusted)])
    write_csv(root/'reports/scores.csv',scores); write_csv(root/'reports/contrasts.csv',contrasts)
    numerical=p.receipt(root/'numerical',reg); controls=[r for r in matches if r['arm']!='PR']
    summary=sealed({'kind':'final_mirage_PR_official_results','registration_sha256':reg['sha256'],
        'parent_recipe_lock_sha256':reg['parent_recipe_lock_sha256'],'models':25,'test_splits':p.SPLITS,
        'test_approval_sha256':authorization['sha256'],'test_status':spec['test_status'],'native_outputs_verified':True,
        'matching_qualified':sum(r['qualified'] for r in controls),'matching_required':20,
        'numerical_cases':numerical['cases'],'qualified_references':numerical['qualified_references'],'derivative_failures':numerical['derivative_failures'],
        'REMOTE_EXPERIMENT_VERIFIED':all(r['qualified'] for r in controls) and numerical['cases']==numerical['qualified_references'] and not numerical['derivative_failures'],
        'LOCAL_IMPLEMENTATION_READY':True,'scientific_superiority_claimed':False,'official_test_used_for_fitting':False,
        'primary':'four clean OOD splits mean per seed; ID excluded','fresh_restoration_not_old_checkpoint_replay':True})
    write_immutable(root/'reports/summary.json',summary)
    lines=['# Final Mirage PR: official exploratory results','','25 freshly restored models; original five arms/seeds; no test fitting.','',
        '| Arm | Clean OOD MF1 | Seed SD | Stress OOD MF1 |','|---|---:|---:|---:|']
    for arm in p.ARMS:
        clean=score(arm,'native'); stress=next(r for r in scores if r['role']=='OOD_mean_four_splits' and r['arm']==arm and r['condition']=='native' and r['view']=='stress')
        lines.append('| '+arm+' | '+f'{100*clean["mean_macro_f1"]:.2f}%'.replace('.',',')+' | '+f'{100*clean["sample_sd"]:.2f}%'.replace('.',',')+' | '+f'{100*stress["mean_macro_f1"]:.2f}%'.replace('.',',')+' |')
    lines+=['','Matching failures and unqualified references remain claim limits. No independent confirmatory or superiority claim.']
    (root/'reports/summary.md').write_bytes(('\n'.join(lines)+'\n').encode('utf-8'))
    p.save_receipt(root/'verification',reg,test_approval_sha256=authorization['sha256'],native_outputs_verified=True,
        metrics_rows=len(metrics),report_sha256=summary['sha256'],acceptance_criteria_weakened=False)
    return summary


def export_files(root):
    files={}
    for name in ['registration.json','training_approval.json','data_roles.json','training_verification.json','evaluation_request.json','evaluation_approval.json']:
        files[name]=root/name
    for name in ('development','validation_audit',*p.SPLITS,'numerical','verification','reports','membership'):
        for f in (root/name).rglob('*'):
            if f.is_file() and f.suffix in ('.json','.csv','.md','.txt') and 'runtime' not in f.parts and 'cache' not in f.parts:
                files[f.relative_to(root).as_posix()]=f
    return files


def export(path):
    summary=verify_report(path); values=p.registered(path); root=root_of(values[1]); archive_path=root/'exports/mirage_final_PR_results_only.zip'
    archive_path.parent.mkdir(parents=True,exist_ok=True); temporary=archive_path.with_suffix('.zip.tmp'); files=export_files(root)
    for name in values[-1]['source']['files']: files['source/'+name]=project_path(name)
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,f in sorted(files.items()): z.write(f,'mirage_final_PR_results_only/'+name)
        z.writestr('mirage_final_PR_results_only/inventory.json',json.dumps(sealed({'files':{n:file_hash(f) for n,f in files.items()},
            'checkpoints_included':False,'training_directories_included':False}),indent=2))
    os.replace(temporary,archive_path)
    result=sealed({'zip':str(archive_path),'sha256_zip':file_hash(archive_path),'bytes':archive_path.stat().st_size,
        'report_sha256':summary['sha256'],'checkpoints_included':False,'training_directories_included':False,
        'native_outputs_verified':True,'REMOTE_EXPERIMENT_VERIFIED':summary['REMOTE_EXPERIMENT_VERIFIED']})
    write_json(root/'exports/mirage_final_PR_results_only.json',result); return result
