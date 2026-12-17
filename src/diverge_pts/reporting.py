"""Raw-output verification, descriptive PTS tables and results-only export."""
from __future__ import annotations
import collections
import html
import json
import math
import statistics
import zipfile
import numpy as np
from diverge_v2.provenance import read_csv,read_sealed,write_json,write_csv,file_hash,sealed,write_immutable,verify_files
from .protocol import context,save_receipt,read_receipt
from .panel import identities
from .metrics import measure


def check_predictions(rows,reference_threshold,cfg):
    identities(rows)
    for r in rows:
        p=np.array([float(r['prob_0']),float(r['prob_1'])]);z=np.array([float(r['logit_0']),float(r['logit_1'])])
        bp=np.array([float(r['base_prob_0']),float(r['base_prob_1'])]);bz=np.array([float(r['base_logit_0']),float(r['base_logit_1'])])
        if not np.isfinite(np.concatenate([p,z,bp,bz])).all() or (p<0).any() or (p>1).any() or (bp<0).any() or (bp>1).any():
            raise ValueError('Nonfinite/invalid saved PTS outputs')
        for prob,logits in [(p,z),(bp,bz)]:
            ex=np.exp(logits-logits.max());expected=ex/ex.sum()
            if not np.allclose(expected,prob,atol=cfg['phase_b']['parity']['fp32_atol'],rtol=cfg['phase_b']['parity']['fp32_rtol']):
                raise ValueError('Saved probabilities do not match logits within original FP32 tolerances')
        if float(r['threshold'])!=reference_threshold or int(r['prediction'])!=int(p[1]>=reference_threshold):
            raise ValueError('Saved canonical PTS decision/threshold differs')


def compare_rows(actual,reported):
    if len(actual)!=len(reported):raise ValueError('PTS metric row coverage differs')
    expected={(r['threshold_mode'],r['view']):r for r in actual}
    saved={(r['threshold_mode'],r['view']):r for r in reported}
    if len(saved)!=len(reported) or expected.keys()!=saved.keys():raise ValueError('PTS metric keys duplicate or differ')
    for key,row in expected.items():
        for name,value in row.items():
            other=saved[key].get(name)
            if value is None:
                if other not in ('',None):raise ValueError('Nullable metric changed: '+name)
            elif isinstance(value,bool):
                if str(value)!=str(other):raise ValueError('PTS metric flag changed: '+name)
            elif isinstance(value,(int,float,np.number)):
                if other in ('',None) or not math.isclose(float(value),float(other),abs_tol=1e-12,rel_tol=1e-9):
                    raise ValueError('PTS raw metric mismatch: '+str(key)+'/'+name)
            elif value!=other:raise ValueError('PTS metric identity changed: '+name)


def verify(path):
    spec,study,cfg,base,origin,mrv,dest,plan,index,mrv_receipts,binding=context(path)
    folder=dest/'verification'
    if (folder/'receipt.json').is_file():return read_receipt(folder,binding)
    evaluation=read_receipt(dest/'evaluation',binding);panel=read_sealed(dest/'panel_manifest.json')
    if panel['sha256']!=evaluation['panel_sha256']:raise ValueError('PTS evaluation/panel binding differs')
    recorded=json.loads((dest/'evaluation/models.json').read_text(encoding='utf-8'))['models']
    from .workflow import model_roster
    expected_ids={r['run_id'] for r in model_roster(plan)}
    if set(recorded)!=expected_ids:raise ValueError('Missing/extra PTS model receipt')
    rows=[];metric_count=0
    from bmrga.utils.runtime import progress
    for run_id in progress(sorted(recorded),base,desc='Verify saved PTS raw outputs',unit='model'):
        run=dest/'runs'/run_id;receipt=read_receipt(run,binding)
        if receipt['sha256']!=recorded[run_id] or receipt['panel_sha256']!=panel['sha256']:raise ValueError('PTS model binding differs')
        if receipt['canonical_native_parity']['status']!='passed' or not receipt['parameter_buffer_versions_unchanged']:
            raise ValueError('PTS native parity/state guard failed')
        reference=read_csv(dest/'runs'/('D8__seed_'+run_id.split('__seed_')[1])/'predictions/base.csv')
        reference_receipt=read_receipt(dest/'runs'/('D8__seed_'+run_id.split('__seed_')[1]),binding)
        if receipt['source_threshold']!=reference_receipt['source_threshold']:raise ValueError('Controls do not use the same D8 threshold')
        policy_results=json.loads((run/'policy_results.json').read_text(encoding='utf-8'))['policies'];saved_metrics=read_csv(run/'metrics.csv')
        for result in policy_results:
            policy=result['policy']['policy_id'];raw=read_csv(run/result['predictions_file'])
            if identities(raw)!=panel['members']:raise ValueError('Saved policy changed panel inputs/labels')
            check_predictions(raw,receipt['source_threshold'],cfg)
            settings=result['thresholds'];modes={r['mode'] for r in settings}
            required={'source_D8','fixed_05','policy_refit'} | ({'source_model'} if not run_id.startswith('D8__') else set())
            if modes!=required or len(settings)!=len(required):raise ValueError('Threshold-mode coverage differs')
            for t in settings:
                common=t['mode'] in ['source_D8','fixed_05']
                if t['common_operating_point'] is not common or t['fitted_on_current_panel'] is not (t['mode']=='policy_refit'):
                    raise ValueError('Common versus fitted threshold provenance flags differ')
                if t['mode']=='source_D8' and (t['threshold']!=receipt['source_threshold'] or t['fitted_on_current_panel']):raise ValueError('Common D8 threshold was changed/refitted')
                if t['mode']=='fixed_05' and (t['threshold']!=.5 or t['fitted_on_current_panel']):raise ValueError('Fixed threshold was changed/refitted')
                if not 0<=float(t['threshold'])<=1:raise ValueError('Invalid saved threshold')
                if t['mode']=='source_model' and t['threshold']!=receipt['model_source_threshold']:raise ValueError('Native control threshold differs')
            computed=measure(raw,settings,base['data']['labels'],reference_base=reference)
            reported=[r for r in saved_metrics if r['policy_id']==policy]
            compare_rows(computed,reported);metric_count+=len(computed)
            rows.append({'run_id':run_id,'policy_id':policy,'samples':len(raw),'metric_rows_verified':len(computed),
                'status':'passed','raw_probabilities_logits_checked':True,'thresholds_refitted_during_verification':False})
    if len(rows)!=50 or metric_count!=320:raise ValueError('PTS-0 policy/metric coverage incomplete')
    write_csv(folder/'coverage.csv',rows)
    return save_receipt(folder,binding,{'kind':'pts0_raw_verification','status':'passed',
        'evaluation_sha256':evaluation['sha256'],'policies_verified':50,'metric_rows_verified':320,
        'native_parity_models':15,'raw_metric_mismatches':0,'raw_output_scope':'current PTS outputs, not historical OOD predictions',
        'thresholds_refitted_during_verification':False,'pretrained_encoders_loaded':False,
        'new_training_runs':0,'official_test_inference_executed':False,'REMOTE_PTS0_VERIFIED':True})


def descriptive_tables(all_rows):
    groups=collections.defaultdict(list)
    for r in all_rows:groups[r['policy_id'],r['threshold_mode'],int(r['seed'])].append(r)
    per_seed=[]
    fields=['macro_f1','base_macro_f1','macro_f1_gain','roc_auc','roc_auc_gain','nll','nll_gain','binary_brier','brier_gain']
    for (policy,mode,seed),rr in sorted(groups.items()):
        if len(rr)!=2 or {r['view'] for r in rr}!={'clean','stress'}:raise ValueError('PTS summary needs clean and stress for every policy/seed')
        entry={'policy_id':policy,'threshold_mode':mode,'seed':seed,'threshold':float(rr[0]['threshold'])}
        for field in fields:entry[field]=statistics.mean(float(r[field]) for r in rr)
        per_seed.append(entry)
    summary=[]
    for policy,mode in sorted({(r['policy_id'],r['threshold_mode']) for r in per_seed}):
        rr=[r for r in per_seed if r['policy_id']==policy and r['threshold_mode']==mode]
        if len(rr)!=5:raise ValueError('PTS summary requires all five seeds')
        summary.append({'policy_id':policy,'threshold_mode':mode,'paired_seeds':5,
            **{name:statistics.mean(r[name] for r in rr) for name in fields},
            'sample_sd_macro_f1':statistics.stdev(r['macro_f1'] for r in rr),'unit':'fraction',
            'claim':'descriptive; shared development examples; no independent confirmation'})
    contrasts=[]
    comparisons=[('D8_native','base'),('D8_native','anchor_none_10'),('D8_native','anchor_fixed_10'),
        ('anchor_none_20','anchor_none_10'),('anchor_none_20','affine_none_20'),('D8_native','bias_only'),('D8_native','scalar_margin')]
    lookup={(r['policy_id'],r['threshold_mode'],r['seed']):r for r in per_seed}
    for mode in ['source_D8','fixed_05']:
        for left,right in comparisons:
            delta=[lookup[left,mode,s]['macro_f1']-lookup[right,mode,s]['macro_f1'] for s in [7,13,42,44,46]]
            contrasts.append({'candidate':left,'comparator':right,'threshold_mode':mode,'mean_delta':statistics.mean(delta),
                'sample_sd_delta':statistics.stdev(delta),'seed_deltas':delta,'wins':sum(d>1e-12 for d in delta),
                'losses':sum(d < -1e-12 for d in delta),'unit':'fraction','hypothesis_tests_performed':False})
    return per_seed,summary,contrasts


def report(path):
    spec,study,cfg,base,origin,mrv,dest,plan,index,mrv_receipts,binding=context(path)
    verified=read_receipt(dest/'verification',binding)
    if verified['status']!='passed' or not verified['REMOTE_PTS0_VERIFIED']:raise ValueError('Raw verification must pass before reporting')
    inv=read_receipt(dest/'inventory',binding);rows=[]
    for model in [r for arm in ['D8','D4','D5'] for r in plan['runs'] if r['arm']==arm]:
        read_receipt(dest/'runs'/model['run_id'],binding)
        rows.extend(read_csv(dest/'runs'/model['run_id']/'metrics.csv'))
    seeds,summary,contrasts=descriptive_tables(rows);folder=dest/'reports'
    write_csv(folder/'all_metrics.csv',rows);write_csv(folder/'per_seed.csv',seeds)
    write_csv(folder/'threshold_comparison.csv',summary);write_csv(folder/'fixed_threshold_contrasts.csv',contrasts)
    result={'kind':'pts0_report','registration_sha256':binding['sha256'],'verification_sha256':verified['sha256'],
        'LOCAL_IMPLEMENTATION_READY':True,'REMOTE_PTS0_VERIFIED':True,'REMOTE_EXPERIMENT_VERIFIED':False,
        'scope':'common-panel readouts on historical trained bundles, not a new independent validation set',
        'retained_models':15,'policy_evaluations':50,'new_training_runs':0,'optimizer_steps':0,
        'panel_seed':spec['panel_seed'],'panel_epoch':spec['panel_epoch'],'panel_views':spec['views'],
        'stage_before_after_comparison_executed':False,'D8_pre_joint_candidates_present':inv['D8_pre_joint_checkpoint_candidates'],
        'missing_stage_weights_reconstructed':False,'fresh_pts1_pilot_authorized':False,'phase_c_authorized':False,
        'architecture_freeze_authorized':False,'official_test_inference_executed':False,'scientific_superiority_claimed':False,
        'mrv_matching_qualified':mrv_receipts['matching']['qualified'],'mrv_matching_required':mrv_receipts['matching']['required'],
        'mrv_numerical_unqualified_retained':mrv_receipts['numerics']['unqualified_after_same_settings_retry'],
        'source_grouping_status':binding['source_grouping_status'],'threshold_refit_results_are_secondary':True,
        'new_validation_split_created':False,'next_step':'Review common-threshold effects and stage availability before separately registering a paired joint-training pilot.'}
    write_json(folder/'summary.json',result)
    page='<!doctype html><html lang="en"><meta charset="utf-8"><title>DIVERGE PTS-0</title><style>body{font:16px/1.7 system-ui;max-width:1150px;margin:30px auto;padding:18px}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:9px}pre{white-space:pre-wrap}</style><h1>DIVERGE PTS-0: common-panel diagnostics</h1>'
    for p in ['No new training or official test inference. All readouts use the same fixed input panel. Primary results use the saved D8 threshold for each seed; fixed 0.5 is a second common operating point.',
        'Policy-refitted thresholds are secondary, fitted and scored on this same development panel. Native metric-gate controls have separately trained backbones; common thresholds alone do not establish geometry-specific superiority.',
        'This report inventories stage checkpoints; it does not reconstruct missing weights or claim a pre/post-joint representation comparison. PTS-1 training and Phase C require a separate reviewed protocol.',
        'MRV matching failures and unqualified numerical references remain unchanged. No ranking winner, hypothesis test, architecture replacement or independent validation claim is generated.']:
        page+='<p>'+html.escape(p)+'</p>'
    for mode in ['source_D8','fixed_05','policy_refit','source_model']:
        page+='<h2>'+html.escape(mode)+'</h2><table><tr><th>Policy</th><th>MF1 mean ± SD %</th><th>Base MF1 %</th><th>Gain pp</th><th>NLL gain</th></tr>'
        for r in summary:
            if r['threshold_mode']!=mode:continue
            page+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['policy_id'],f'{100*r["macro_f1"]:.4f} ± {100*r["sample_sd_macro_f1"]:.4f}',f'{100*r["base_macro_f1"]:.4f}',f'{100*r["macro_f1_gain"]:+.4f}',f'{r["nll_gain"]:+.6f}'])+'</tr>'
        page+='</table>'
    page+='<h2>Readiness and limitations</h2><pre>'+html.escape(json.dumps(result,indent=2))+'</pre><ul>'
    for name in ['all_metrics.csv','per_seed.csv','threshold_comparison.csv','fixed_threshold_contrasts.csv','summary.json']:page+='<li><a href="'+name+'">'+name+'</a></li>'
    page+='</ul></html>';(folder/'summary.html').write_text(page,encoding='utf-8')
    return {'directory':str(folder),'summary':result}


def export(path):
    spec,study,cfg,base,origin,mrv,dest,plan,index,mrv_receipts,binding=context(path)
    target=dest/'pts0_results_only.zip';export_record=dest/'export_receipt.json'
    if export_record.exists():
        saved=read_sealed(export_record)
        verified=read_receipt(dest/'verification',binding)
        if (saved['registration_sha256']!=binding['sha256'] or saved['verification_sha256']!=verified['sha256']
            or file_hash(target)!=saved['zip_sha256']):raise ValueError('Completed PTS ZIP binding/digest differs')
        verify_files(dest,saved['input_files'])
        return {'directory':str(dest/'reports'),'summary':json.loads((dest/'reports/summary.json').read_text(encoding='utf-8')),
            'results_only_zip':str(target),'zip_sha256':saved['zip_sha256'],'reused_verified_export':True,
            'checkpoints_included':False,'training_logs_included':False,'raw_pts_predictions_included':True}
    result=report(path);files={}
    for folder in ['inventory','runs','evaluation','verification','reports']:
        for p in (dest/folder).rglob('*'):
            if p.is_file():files[p.relative_to(dest).as_posix()]=p
    for name in ['pts0_registration.json','panel_manifest.json']:files[name]=dest/name
    if any(p.suffix in ['.pt','.pth','.safetensors'] for p in files.values()):raise ValueError('Checkpoint cannot enter results-only export')
    from diverge_v2.provenance import ROOT
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for name,p in sorted(files.items()):archive.write(p,name)
        for name,sha in binding['execution_source'].items():
            if file_hash(ROOT/name)!=sha:raise ValueError('PTS source changed during export')
            archive.write(ROOT/name,'source/'+name)
    sha=file_hash(target)
    write_immutable(export_record,sealed({'kind':'pts0_results_export','registration_sha256':binding['sha256'],
        'verification_sha256':read_receipt(dest/'verification',binding)['sha256'],'zip_sha256':sha,
        'input_files':{name:file_hash(p) for name,p in files.items()},'checkpoints_included':False}))
    return {**result,'results_only_zip':str(target),'zip_sha256':sha,
        'checkpoints_included':False,'training_logs_included':False,'raw_pts_predictions_included':True}
