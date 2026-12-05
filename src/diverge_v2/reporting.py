"""Twelve v2 tables recomputed from verified raw records, without model loads."""
from __future__ import annotations

from collections import defaultdict
import copy
import json
from pathlib import Path
import numpy as np

from bmrga.utils.runtime import progress
from .metrics import score_records
from .provenance import (root_of,read_sealed,sealed,write_json,write_immutable,write_csv,read_csv,
                         file_hash,digest,verify_files,source_manifest)
from .registry import register
from .statistics import paired,holm,group_bootstrap

TABLES={'T1':'Protocol and variant definitions','T2':'MiRAGeNews locked core cohort',
    'T3':'MM-Health external retraining cohort','T4':'Trained ablations and paired effects',
    'T5':'Strong controls, active capacity and development matching','T6':'Fixed-checkpoint interventions and transitions',
    'T7':'Domain robustness and directed transfer','T8':'Efficiency and numerical convergence',
    'S1':'All registered development candidates','S2':'Per-seed results and multiplicity',
    'S3':'Prototype geometry and FP64 reference qualification','S4':'Correctness, utility and actionability'}


def predictions(path):
    records=read_csv(path)
    for row in records:
        for key in ('target','prediction'):
            if key in row:row[key]=int(row[key])
        for key in ('prob_0','prob_1','threshold'):
            if key in row:row[key]=float(row[key])
    if len({(r.get('split',''),r['id'],r['view']) for r in records})!=len(records):raise ValueError('Duplicate raw evaluation predictions')
    return records


def recompute(run_root,base,completion,evaluation):
    root=Path(run_root)/'evaluation';verify_files(root,evaluation['files'])
    if evaluation['training_sha256']!=completion['sha256']:raise ValueError('Raw evaluation belongs to a different trained snapshot')
    summaries=read_csv(root/'summary.csv');metrics=[];all_rows=[]
    if len({(r['split'],r['condition']) for r in summaries})!=len(summaries):raise ValueError('Duplicate split/condition summaries')
    for split in base['data']['test_splits']:
        rows=predictions(root/('predictions_'+split+'.csv'))
        if {r['threshold'] for r in rows}!={evaluation['threshold']}:raise ValueError('Raw threshold differs from selected development threshold')
        if any(r['role']!='test:'+split for r in rows):raise ValueError('Raw test role changed')
        expected=evaluation['split_fingerprints'][split]
        if {(r['id'],r['target']) for r in rows}!={(r['id'],r['label']) for r in expected}:raise ValueError('Test membership/labels changed')
        values,predicted,confusion=score_records(rows,base['data']['labels'],evaluation['threshold'])
        if not np.array_equal(predicted,[r['prediction'] for r in rows]):raise ValueError('Stored predictions disagree with probabilities/threshold')
        summary=next((r for r in summaries if r['split']==split and r['condition']=='native'),None)
        if summary is None:raise ValueError('Evaluation summary is missing a configured split')
        for key,value in values.items():
            stored=summary.get(key)
            if value is None:
                if stored not in ('',None):raise ValueError('Undefined metric was reported as a number: '+split+'/'+key)
            elif stored in ('',None) or not np.isfinite(float(stored)) or abs(float(stored)-value)>1e-9:
                raise ValueError('Summary/raw recomputation mismatch: '+split+'/'+key)
        if evaluation.get('bundle_sha256'):
            from .canonical import parity
            from .provenance import read_csv as raw_csv
            fields=('id','view','role','target','prob_0','prob_1','logit_0','logit_1','prediction','threshold','input_sha256')
            full=[r for r in raw_csv(root/'diagnostics'/split/'predictions.csv') if r['condition']=='full']
            result=parity([{k:r[k] for k in fields} for r in rows],full,
                evaluation['parity_settings'],precision=evaluation['precision'])
            if result['status']!='passed':raise ValueError('Official canonical/full diagnostic parity failed: '+split)
            logits=np.asarray([[r['logit_0'],r['logit_1']] for r in rows],dtype=float)
            if not np.isfinite(logits).all():raise ValueError('Nonfinite raw official logits')
            exponent=np.exp(logits-logits.max(-1,keepdims=True));probabilities=exponent/exponent.sum(-1,keepdims=True)
            saved=np.asarray([[r['prob_0'],r['prob_1']] for r in rows],dtype=float)
            if not np.allclose(probabilities,saved,atol=1e-6,rtol=1e-5):raise ValueError('Official logits/probabilities disagree')
            saved_confusion=raw_csv(root/('confusion_'+split+'.csv'))
            if len(saved_confusion)!=2 or any(saved_confusion[i]['true_label']!=base['data']['labels'][i] or
                any(int(saved_confusion[i][label])!=int(confusion[i,j]) for j,label in enumerate(base['data']['labels'])) for i in range(2)):
                raise ValueError('Confusion matrix differs from raw predictions')
        metrics.append({'split':split,**values});all_rows.extend(rows)
    return metrics,all_rows


def _aggregate(values):
    values=np.asarray(values,dtype=float)
    return {'mean':float(values.mean()),'sample_sd':float(values.std(ddof=1)) if len(values)>1 else None,
        'median':float(np.median(values)),'n_seeds':len(values),'unit':'fraction'}


def _pending(table,phase):return {'status':'pending','evidence_level':'none','phase':phase,'table':table,'reason':'No qualified measured v2 records for this estimand'}


def report(cfg,base,phase,*,fixture_plan=None):
    if fixture_plan is not None and fixture_plan.get('evidence_status')!='smoke':raise ValueError('Plan injection is restricted to explicitly labeled smoke fixtures')
    plan=register(cfg,base,phase) if fixture_plan is None else fixture_plan
    root=root_of(cfg);inventory=[];seed_rows=[];raw={};diagnostics={};sources={}
    tables={name:[] for name in TABLES};matching_rows=[];failures=[];run_records={}
    for item in progress(plan['runs'],base,desc='Verify v2 report provenance',unit='run'):
        path=root/phase/item['run_id'];state='pending';completion=None;evaluation=None
        if (path/'completion.json').exists():
            completion=read_sealed(path/'completion.json');verify_files(path,completion['files'])
            if completion['binding']['plan_sha256']!=plan['sha256']:raise ValueError('Run does not belong to this immutable plan')
            state='smoke_excluded' if completion['evidence_status']=='smoke' else 'training_complete'
            if state!='smoke_excluded':
                run_records[item['run_id']]=completion
                if phase!='development' and (path/'evaluation/manifest.json').exists():
                    evaluation=read_sealed(path/'evaluation/manifest.json')
                    if evaluation['evidence_status']!='measured':raise ValueError('Smoke evaluation cannot qualify a scientific run')
                    metric,rows=recompute(path,base,completion,evaluation);raw[item['run_id']]=rows;state='measured'
                    chosen=[r for r in metric if r['split'] in base['data']['test_splits'][1:]] if base['data']['dataset']=='mirage_news' else metric
                    if not chosen:raise ValueError('Missing primary OOD splits')
                    primary=float(np.mean([r['macro_f1'] for r in chosen]))
                    seed_rows.append({'arm':item['arm'],'seed':item['seed'],'run_id':item['run_id'],'primary_macro_f1':primary,
                        'worst_domain_macro_f1':min(r['macro_f1'] for r in chosen),'split_macro_f1':{r['split']:r['macro_f1'] for r in metric},
                        'checkpoint_sha256':completion['checkpoint_sha256'],'completion_sha256':completion['sha256'],
                        'threshold':completion['threshold'],'unit':'fraction','evidence_level':'measured',
                        'primary_estimand':plan['primary_estimand'],'same_checkpoint_base_is_not_retrained_static':True})
                    for r in metric:tables['T7'].append({'arm':item['arm'],'seed':item['seed'],**r,'evidence_level':'measured'})
                    if 'phase_b' in cfg:
                        mapping=cfg['phase_b']['split_domains']
                        for field in ('source','generator_condition'):
                            scores=[]
                            for value in sorted({mapping[s][field] for s in base['data']['test_splits'][1:]}):
                                subset=[r for r in rows if r['split'] in base['data']['test_splits'][1:] and mapping[r['split']][field]==value]
                                grouped_metric,_,_=score_records(subset,base['data']['labels'],completion['threshold'])
                                tables['T7'].append({'arm':item['arm'],'seed':item['seed'],'split':'pooled_OOD_'+field+'_'+value,
                                    **grouped_metric,'pooling_unit':field,'evidence_level':'measured','primary_estimand':False})
                                scores.append(grouped_metric['macro_f1'])
                            if field=='generator_condition':seed_rows[-1]['worst_pooled_generator_macro_f1']=min(scores)
                        seed_rows[-1]['ID_macro_f1']=metric[0]['macro_f1']
                    # Pooled OOD MF1 is explicitly a different estimand.
                    pooled=[r for r in rows if r['split'] in {x['split'] for x in chosen}]
                    pooled_metric,_,_=score_records(pooled,base['data']['labels'],completion['threshold'])
                    tables['T7'].append({'arm':item['arm'],'seed':item['seed'],'split':'pooled_OOD' if base['data']['dataset']=='mirage_news' else 'pooled_test',
                        **pooled_metric,'evidence_level':'measured','primary_estimand':False})
                if phase=='development':
                    selected=json.loads((path/'selected_development.json').read_text(encoding='utf8'))
                    tables['S1'].append({'arm':item['arm'],'seed':item['seed'],**selected,'evidence_level':'measured_development_only'})
                sources[item['run_id']]={'completion_sha256':completion['sha256'],'checkpoint_sha256':completion['checkpoint_sha256'],
                    'binding':completion['binding'],'files':completion['files'],'evaluation_sha256':evaluation['sha256'] if evaluation else None,
                    'evaluation_files':evaluation['files'] if evaluation else None,
                    'matching_sha256':file_hash(path/'matching/matching.json') if (path/'matching/matching.json').exists() else None}
                tables['T5'].append({'arm':item['arm'],'seed':item['seed'],**completion['parameter_counts'],
                    'optimizer_updates':completion['optimizer_updates'],'evidence_level':'measured',
                    'fake_parameter_padding':False,'equal_budget_policy':plan['training_budget']})
                ef=path/'efficiency.json'
                if ef.exists():tables['T8'].append({'arm':item['arm'],'seed':item['seed'],**json.loads(ef.read_text(encoding='utf8')),'evidence_level':'measured'})
                diagnostic_roots=[path/'diagnostics']
                if evaluation:diagnostic_roots += sorted((path/'evaluation/diagnostics').iterdir())
                for diagnostic in diagnostic_roots:
                    manifest=read_sealed(diagnostic/'manifest.json');verify_files(diagnostic,manifest['files'])
                    if manifest['checkpoint_sha256']!=completion['checkpoint_sha256']:raise ValueError('Diagnostic checkpoint differs')
                    diagnostics[str(diagnostic.relative_to(root))]=manifest['sha256']
                    common={'arm':item['arm'],'seed':item['seed'],'role':manifest['role'],'evidence_level':'measured_diagnostic'}
                    for name,table in [('utility.csv','T6'),('geometry.csv','S3'),('reference.csv','S3'),
                        ('prototype_usage.csv','S3'),('solver.csv','T8'),('flops.csv','T8'),
                        ('calibration.csv','S4'),('utility_bins.csv','S4'),('subgroups.csv','S4'),('correctness_baselines.csv','S4')]:
                        for row in read_csv(diagnostic/name):tables[table].append({**common,**row,'record_type':name.removesuffix('.csv')})
                    if (diagnostic/'teacher_usage.csv').exists():
                        tables['S3'] += [{**common,**row,'record_type':'teacher_usage'} for row in read_csv(diagnostic/'teacher_usage.csv')]
                    if (diagnostic/'gradient_ownership.csv').exists():
                        tables['S3'] += [{**common,**row,'record_type':'gradient_ownership'} for row in read_csv(diagnostic/'gradient_ownership.csv')]
                    if evaluation and diagnostic.parent.name=='diagnostics' and diagnostic.parent.parent.name=='evaluation':
                        matching_summary=[r for r in read_csv(path/'evaluation/summary.csv')
                            if r['condition']=='post_training_matched_control' and r['split']==diagnostic.name]
                        for row in matching_summary:
                            matched_rows=predictions(path/'evaluation'/('matched_predictions_'+diagnostic.name+'.csv'))
                            measured,decisions,_=score_records(matched_rows,base['data']['labels'],completion['threshold'])
                            members=evaluation['split_fingerprints'][diagnostic.name]
                            if {(r['id'],r['target']) for r in matched_rows}!={(r['id'],r['label']) for r in members}:
                                raise ValueError('Matched control changed test membership')
                            if {r['threshold'] for r in matched_rows}!={completion['threshold']}:raise ValueError('Matched control used another threshold')
                            if not np.array_equal(decisions,[r['prediction'] for r in matched_rows]):raise ValueError('Matched raw predictions disagree')
                            for key,value in measured.items():
                                if value is not None and abs(value-float(row[key]))>1e-9:raise ValueError('Matched metrics disagree with raw predictions: '+key)
                            tables['T5'].append({**common,**row,'record_type':'post_training_matched_test',
                                'matched_claim_qualified':row.get('matched_claim_qualified')=='True'})
                    tables['T8'].append({**common,'record_type':'reference_coverage','requested':manifest['reference_requested'],
                        'qualified':manifest['reference_qualified'],'all_reference_qualified':manifest['all_reference_qualified']})
                if (path/'matching/matching.json').exists():
                    receipt=read_sealed(path/'matching/matching.json')
                    if receipt['completion_sha256']!=completion['sha256']:raise ValueError('Matching receipt bound to another control')
                    matching_rows.append({'arm':item['arm'],'seed':item['seed'],**receipt,'evidence_level':'measured_development_matching'})
                elif item['variant']['kind'] in ('direct_logit','metric_gate'):
                    matching_rows.append({'arm':item['arm'],'seed':item['seed'],'status':'pending','qualified':False,'evidence_level':'none'})
        elif (path/'failure.json').exists():
            state='failed';failure=read_sealed(path/'failure.json');failures.append(failure)
            tables['S1'].append({'arm':item['arm'],'seed':item['seed'],'status':'failed','exception':failure['message'],'evidence_level':'failed_record'})
        inventory.append({'run_id':item['run_id'],'arm':item['arm'],'seed':item['seed'],'status':state,
            'checkpoint_available':(path/'best.pt').is_file(),'evidence_level':'smoke' if state=='smoke_excluded' else 'measured' if state=='measured' else 'none'})
    tables['T1']=[{'arm':arm,'variant':variant,'phase':phase,'dataset':plan['dataset'],'seeds':plan['seed_roster'],
        'canonical_arm':plan['aliases'].get(arm,arm),'role_policy':plan['role_policy'],'selection_lock_sha256':plan['selection_lock_sha256'],
        'scientific_status':cfg['selection']['test_status'],'evidence_level':'registered_protocol'} for arm,variant in plan['arms'].items()]
    roles=read_sealed(root/'data_roles.json') if (root/'data_roles.json').exists() else None
    for row in tables['T1']:
        row.update(actual_role_counts=roles['counts'] if roles else None,
            roles_sha256=roles['sha256'] if roles else None,source_grouping_status=roles['source_grouping_status'] if roles else 'pending')
    by_arm=defaultdict(list)
    for row in seed_rows:by_arm[row['arm']].append(row)
    for arm,rows in by_arm.items():
        tables['T2' if plan['dataset']=='mirage_news' else 'T3'].append({'arm':arm,**_aggregate([r['primary_macro_f1'] for r in rows]),
            'expected_seeds':len(plan['seed_roster']),'status':'complete' if len(rows)==len(plan['seed_roster']) else 'incomplete',
            'evidence_level':'measured','estimand':plan['primary_estimand']})
        if 'phase_b' in cfg:
            for key in ('ID_macro_f1','worst_pooled_generator_macro_f1'):
                tables['T7'].append({'arm':arm,'estimand':key,**_aggregate([r[key] for r in rows]),'evidence_level':'measured_derived'})
    if 'phase_b' in cfg:
        for arm in plan['arms']:
            if plan['aliases'].get(arm,arm) not in by_arm:
                tables['T2'].append({'arm':arm,'status':'pending','n_seeds':0,'expected_seeds':len(plan['seed_roster']),
                                    'evidence_level':'none','estimand':plan['primary_estimand']})
    canonical=lambda arm:plan['aliases'].get(arm,arm)
    selected={r['seed']:r for r in by_arm.get(canonical('B8'),[])}
    family=cfg['statistics']['primary_external_controls' if phase=='external' else 'primary_core_controls']
    if 'phase_b' in cfg and phase=='core':family=plan['comparison_families']['primary']
    effects=[];paired_raw=[];grouped=[]
    for control in family:
        other={r['seed']:r for r in by_arm.get(canonical(control),[])};shared=sorted(set(selected)&set(other))
        values=[selected[s]['primary_macro_f1']-other[s]['primary_macro_f1'] for s in shared]
        eligible=len(shared)==len(cfg['seeds']) and canonical(control)!=canonical('B8')
        row={'control':control,'candidate':'B8','eligible_for_holm':eligible,
            'status':'pending' if not values else 'complete' if eligible else 'incomplete_or_exact_alias'}
        if values:row.update(paired(values,cfg['statistics']['confidence']))
        effects.append(row)
        for seed,value in zip(shared,values):
            paired_raw.append({'control':control,'candidate':'B8','seed':seed,'delta_macro_f1':value,'unit':'fraction','evidence_level':'measured'})
            left=raw[selected[seed]['run_id']];right=raw[other[seed]['run_id']]
            splits=base['data']['test_splits'][1:] if plan['dataset']=='mirage_news' else base['data']['test_splits']
            left=[r for r in left if r['split'] in splits];right=[r for r in right if r['split'] in splits]
            grouped.append({'control':control,'seed':seed,**group_bootstrap(left,right,cfg['statistics'],splits=splits),'evidence_level':'measured_conditional'})
    adjusted=holm(effects,family,cfg['statistics']['alpha'])
    tables['T4']=adjusted;tables['S2']=seed_rows+[{**r,'record_type':'paired_effect'} for r in adjusted]
    tables['T5']+=matching_rows
    # S1 remains the entire development search even when a core/external
    # report is requested. No official predictions enter this ledger.
    if phase!='development':
        development_root=root/'development'
        if (development_root/'plan.json').exists():
            development_plan=read_sealed(development_root/'plan.json')
            for item in development_plan['runs']:
                path=development_root/item['run_id'];row={'arm':item['arm'],'seed':item['seed'],'phase':'development','status':'pending','evidence_level':'none'}
                if (path/'completion.json').exists():
                    receipt=read_sealed(path/'completion.json');verify_files(path,receipt['files'])
                    if receipt['binding']['plan_sha256']!=development_plan['sha256']:raise ValueError('Development evidence source differs')
                    if receipt['evidence_status']=='measured':
                        values=predictions(path/'development_predictions.csv')
                        view_scores=[score_records([r for r in values if r['view']==view],base['data']['labels'],receipt['threshold'])[0]['macro_f1']
                                     for view in cfg['selection']['views']]
                        row.update(status='complete',evidence_level='measured_development_only',mean_macro_f1=float(np.mean(view_scores)),
                            worst_view_macro_f1=min(view_scores),completion_sha256=receipt['sha256'])
                elif (path/'failure.json').exists():row.update(status='failed',evidence_level='failed_record',failure=read_sealed(path/'failure.json'))
                tables['S1'].append(row)
        else:tables['S1'].append({'status':'pending','evidence_level':'none','reason':'Development provenance is in the primary benchmark root, or is not executed'})
    factorial=[]
    for seed in cfg['seeds']:
        left=root/phase/f'{canonical("B8")}__seed_{seed}'
        right=root/phase/f'{canonical("B2")}__seed_{seed}'
        subpaths=['diagnostics'] if phase=='development' else ['evaluation/diagnostics/'+split for split in base['data']['test_splits']]
        for subpath in subpaths:
            a,b=left/subpath,right/subpath
            if not (a/'manifest.json').exists() or not (b/'manifest.json').exists():continue
            ma,mb=read_sealed(a/'manifest.json'),read_sealed(b/'manifest.json')
            if ma['evidence_status']!='measured' or mb['evidence_status']!='measured':continue
            if ma['source_ids_sha256']!=mb['source_ids_sha256']:raise ValueError('Factorial sample identities differ')
            aa={r['condition']:r for r in read_csv(a/'utility.csv')};bb={r['condition']:r for r in read_csv(b/'utility.csv')}
            if not {'base','full'}<=set(aa) or not {'base','solver_on_static'}<=set(bb):continue
            changed_full=float(aa['full']['macro_f1'])-float(aa['base']['macro_f1'])
            changed_static=float(bb['solver_on_static']['macro_f1'])-float(bb['base']['macro_f1'])
            factorial.append({'seed':seed,'split':Path(subpath).name,'train_adaptation_inference_effect':changed_full,
                'static_train_solver_inference_effect':changed_static,'descriptive_interaction':changed_full-changed_static,
                'static_solver_is_train_test_mismatch':True,'fixed_threshold_within_each_checkpoint':True,
                'cross_checkpoint_thresholds_identical':ma['threshold']==mb['threshold'],'evidence_level':'measured_descriptive'})
    measured=sum(r['status']=='measured' for r in inventory)
    consistency={'mechanism':'diverge_v2','phase':phase,'planned_unique_runs':len(inventory),'exact_aliases':plan['aliases'],
        'measured_test_runs':measured,'smoke_excluded':sum(r['status']=='smoke_excluded' for r in inventory),
        'missing_test_runs':[r['run_id'] for r in inventory if r['status']!='measured'],
        'failed_runs':[r['run_id'] for r in inventory if r['status']=='failed'],
        'raw_metric_mismatches':0,'recomputed_measured_runs':measured,'raw_recomputation':'verified for every measured run; inconsistent artifacts raise',
        'matching_qualified':sum(r.get('qualified',False) for r in matching_rows),
        'matching_unqualified_or_pending':sum(not r.get('qualified',False) for r in matching_rows),
        'status':'complete_artifacts' if measured==len(inventory) else 'incomplete',
        'scientific_status':cfg['selection']['test_status'],'no_empirical_superiority_asserted':True}
    if 'phase_b' in cfg:
        from .phase_b_reporting import enrich
        phase_b_extra=enrich(cfg,base,plan,root,tables,inventory,run_records,raw,adjusted)
        consistency.update(phase_b_extra['coverage'])
        if not consistency['G7_passed']:consistency['status']='incomplete'
    payload={'plan_sha256':plan['sha256'],'sources':sources,'diagnostics':diagnostics,'inventory':inventory,'matching':matching_rows,
        'development_ledger':tables['S1'],'factorial':factorial,
        'reporter_sha256':source_manifest()['reporter_sha256'],'statistics':cfg['statistics']}
    if 'phase_b' in cfg:payload['phase_b']=phase_b_extra
    # Presentation enrichment below mutates table rows. Freeze the provenance
    # payload first so the content-addressed revision hashes exactly the bytes
    # represented by provenance.json, rather than a shared mutable S1 list.
    payload=copy.deepcopy(payload)
    revision=digest(payload);destination=root/'reports'/phase/revision;destination.mkdir(parents=True,exist_ok=True)
    for table,rows in progress(tables.items(),base,desc='Export DIVERGE v2 twelve tables',unit='table'):
        rows=rows or [_pending(table,phase)]
        for row in rows:
            row.setdefault('dataset',plan['dataset']);row.setdefault('evidence_level','none' if row.get('status')=='pending' else 'measured_derived')
        tables[table]=rows
        write_csv(destination/('Table_'+table+'.csv'),rows)
    write_csv(destination/'seed_metrics.csv',seed_rows or [_pending('seed_metrics',phase)])
    write_csv(destination/'run_inventory.csv',inventory)
    write_csv(destination/'paired_seed_effects.csv',paired_raw or [_pending('paired_seed_effects',phase)])
    write_csv(destination/'grouped_sample_effects.csv',grouped or [_pending('grouped_sample_effects',phase)])
    write_csv(destination/'validation_matching_audit.csv',matching_rows or [_pending('matching',phase)])
    write_csv(destination/'train_inference_factorial.csv',factorial or [_pending('factorial',phase)])
    write_json(destination/'consistency_report.json',consistency)
    write_json(destination/'provenance.json',sealed({**payload,'report_revision':revision,'mechanism':'diverge_v2'}))
    write_json(destination/'statistical_plan.json',{'primary_metric':plan['primary_estimand'],'unit':'fraction','family':family,
        'training_seed_uncertainty':True,'holm':'fixed family; missing/ineligible members retain p=1 for ordering',
        'exact_sign_flip_minimum_five_nonzero_pairs':.0625,'test_status':cfg['selection']['test_status']})
    if 'phase_b' in cfg:
        from .phase_b_reporting import exports
        exports(cfg,root,destination,phase_b_extra)
    prose=['# DIVERGE v2 report',f'Phase: {phase}. Status: {consistency["status"]}.',
        'Metrics are fractions. Smoke evidence is excluded. Historical v1 tables are unchanged.']
    for table,title in TABLES.items():prose.append(f'- {table}: {title} — Table_{table}.csv')
    (destination/'tables.md').write_text('\n\n'.join(prose)+'\n',encoding='utf8')
    render(destination,tables)
    files={p.name:file_hash(p) for p in destination.iterdir() if p.is_file() and p.name!='report_index.json'}
    index=sealed({'mechanism':'diverge_v2','phase':phase,'revision':revision,'status':consistency['status'],'files':files,
        'provenance_sha256':file_hash(destination/'provenance.json'),'evidence_level':'measured_and_explicit_pending_only'})
    write_immutable(destination/'report_index.json',index)
    write_json(root/'reports'/phase/'latest.json',{'relative_path':destination.relative_to(root).as_posix(),'index_sha256':index['sha256']})
    print(f'V2 report: {destination} | {measured}/{len(inventory)} measured official runs | {consistency["status"]}',flush=True)
    return {'directory':str(destination),'index':index,'consistency':consistency}


def render(destination,tables):
    """Reuse stable OOXML/LaTeX writers; full numerical fields remain in CSV."""
    from bmrga.reporting.export import _write_tex,_write_docx
    preferred=['dataset','arm','seed','control','condition','split','role','mean','sample_sd',
        'primary_macro_f1','macro_f1','mean_delta','t_ci_low','t_ci_high','holm_adjusted_p',
        'status','evidence_level','qualified','task_rank','task_effective_rank','ece','brier']
    presentations={}
    for table,rows in tables.items():
        fields=[key for key in preferred if any(row.get(key) is not None for row in rows)]
        fields=fields[:9]
        if not fields:fields=['status','evidence_level']
        values=[['N/A' if row.get(key) is None else str(row[key]) for key in fields] for row in rows]
        presentations[table]=fields,values
    settings={'score_scale':1.,'table_precision':4,'method_display_name':'DIVERGE v2'}
    _write_tex(destination/'tables.tex',tables,settings,presentations=presentations)
    _write_docx(destination/'tables.docx',tables,settings,presentations=presentations)
    prose=['# DIVERGE v2 tables','Values are fractions; full precision fields and provenance are in the corresponding CSVs.']
    def escape(value):return str(value).replace('|','\\|').replace('\n','<br>')
    for name,(fields,values) in presentations.items():
        prose += ['## '+name+' — '+TABLES[name],
            '| '+' | '.join(map(escape,fields))+' |','| '+' | '.join('---' for _ in fields)+' |']
        prose += ['| '+' | '.join(map(escape,row))+' |' for row in values]
        prose.append('')
    (destination/'tables.md').write_text('\n\n'.join(prose)+'\n',encoding='utf8')


def combined(cfg,base,external_cfg,external_base):
    main=report(cfg,base,'core');external=report(external_cfg,external_base,'external')
    main_plan=read_sealed(root_of(cfg)/'core/plan.json');other_plan=read_sealed(root_of(external_cfg)/'external/plan.json')
    if main_plan['selection_lock_sha256']!=other_plan['selection_lock_sha256']:raise ValueError('Two benchmarks do not share a frozen recipe')
    revision=digest({'main':main['index']['sha256'],'external':external['index']['sha256']})
    root=root_of(cfg);destination=root/'reports/combined'/revision;destination.mkdir(parents=True,exist_ok=True)
    tables={}
    for table in TABLES:
        rows=read_csv(Path(main['directory'])/('Table_'+table+'.csv'))+read_csv(Path(external['directory'])/('Table_'+table+'.csv'))
        tables[table]=rows;write_csv(destination/('Table_'+table+'.csv'),rows)
    render(destination,tables)
    for name in ('seed_metrics.csv','run_inventory.csv','paired_seed_effects.csv','grouped_sample_effects.csv','validation_matching_audit.csv'):
        rows=[]
        for result,dataset in ((main,'mirage_news'),(external,'mm_health')):
            rows += [{**r,'dataset':dataset} for r in read_csv(Path(result['directory'])/name)]
        write_csv(destination/name,rows)
    write_json(destination/'provenance.json',{'mechanism':'diverge_v2','main_report':main['index'],
        'external_report':external['index'],'selection_lock_sha256':main_plan['selection_lock_sha256'],
        'benchmarks':{'mirage_news':{'root':str(root_of(cfg)),'phase':'core'},'mm_health':{'root':str(root_of(external_cfg)),'phase':'external'}}})
    write_json(destination/'consistency_report.json',{'main':main['consistency'],'external':external['consistency'],
        'status':'complete_artifacts' if main['consistency']['status']==external['consistency']['status']=='complete_artifacts' else 'incomplete'})
    (destination/'tables.md').write_text('# DIVERGE v2 combined reports\n\nTwo separately trained benchmarks, one frozen recipe. Fractions; no smoke evidence.\n',encoding='utf8')
    index=sealed({'mechanism':'diverge_v2','phase':'combined','revision':revision,
        'files':{p.name:file_hash(p) for p in destination.iterdir() if p.is_file() and p.name!='report_index.json'}})
    write_immutable(destination/'report_index.json',index)
    write_json(root/'reports/combined/latest.json',{'relative_path':destination.relative_to(root).as_posix(),'index_sha256':index['sha256']})
    return {'directory':str(destination),'index':index}
