"""Deterministic 12-table DIVERGE export, with fail-closed evidence import."""
from __future__ import annotations
import copy
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from ..utils.config import read_config,path_of
from ..utils.io import write_csv,dump_yaml
from ..utils.runtime import progress
from ..engine.checkpoint import source_identity
from .diverge_loading import load_sources,file_hash,verify_inventory,matching_qualification
from .diverge_tables import build_tables,TITLES,selected_splits
from .diverge_validation import verify_diagnostics,verify_paired_table_identity
from .diverge_metrics import scope_scores,cohort,GENERATORS
from .export import _write_docx,_write_tex

FILENAMES={table:'Table_0'+table[1]+'.csv' if table.startswith('T') else 'Table_'+table+'.csv' for table in TITLES}


def _json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf8')


def _write_rows(path,rows):
    fields=list(dict.fromkeys(key for row in rows for key in row))
    if not fields:raise ValueError('Tables must have an explicit pending row, never an empty file')
    scalar=[{key:json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False) if isinstance(value,(dict,list,tuple)) else value
             for key,value in row.items()} for row in rows]
    write_csv(path,scalar,fieldnames=fields)


def _published(configurations,inputs):
    path=path_of(configurations[0]['experiments']['diverge']['reporting']['published_manifest'])
    if not path.is_file():raise FileNotFoundError('Published-reference manifest is required, including unavailable candidates')
    value=yaml.safe_load(path.read_text(encoding='utf8'));inputs[str(path.resolve())]=file_hash(path)
    entries=value['references']
    for entry in entries:
        if entry['evidence_status']=='published_verified':
            for key in ('url','title','authors','year','source_locator','protocol','metrics','comparability'):
                if entry.get(key) in (None,'',{}):raise ValueError('Verified published result lacks primary provenance')
        elif entry.get('metrics'):raise ValueError('Unverified published numbers cannot enter measured tables')
    return entries


def _seed_records(runs,configurations):
    records=[]
    for cfg in configurations:
        dataset=cfg['data']['dataset'];scope=cfg['experiments']['diverge']['primary_estimand']
        scopes=list(dict.fromkeys([scope,'ood_pooled',*GENERATORS,*cfg['data']['test_splits']])) if dataset=='mirage_news' else ['test']
        for (name,variant,seed),run in runs.items():
            if name!=dataset:continue
            for selected in scopes:
                scores=scope_scores(run['predictions'],selected)
                if scores is not None:records.append({'benchmark':dataset,'variant':variant,'seed':seed,'scope':selected,
                    'checkpoint_sha256':run['identity']['checkpoint_sha256'],'threshold':run['identity']['threshold'],
                    'evidence_status':'measured',**matching_qualification(run,variant,cfg),**scores})
    return records


def _grouped(runs,configurations):
    from ..experiments.seed_statistics import compare_split_mean_predictions
    rows=[]
    for cfg in configurations:
        dataset=cfg['data']['dataset'];splits=selected_splits(cfg);settings=cfg['diverge']['statistics']
        for seed in cfg['experiments']['diverge']['seeds']:
            for control in ('jde_only','direct_logit','displacement_matched_gating'):
                left=runs.get((dataset,'full',seed));right=runs.get((dataset,control,seed))
                if left is None or right is None:continue
                groups={record['group_pair_sha256'] for split in splits for record in left['predictions'][split]}
                if len(groups)<2:
                    rows.append({'benchmark':dataset,'control':control,'seed':seed,'status':'unavailable_fewer_than_two_pair_groups'});continue
                paths=lambda run:[run['root']/cfg['evaluation']['output_subdir']/f'predictions_{split}.csv' for split in splits]
                result=compare_split_mean_predictions(paths(left),paths(right),split_names=list(splits),group_column='group_pair_sha256',
                    iterations=settings['bootstrap_iterations'],rng_seed=settings['bootstrap_seed'],confidence=settings['confidence'])
                for metric in result['metrics']:
                    rows.append({'benchmark':dataset,'control':control,'seed':seed,'groups':result['groups'],
                        'uncertainty_unit':'exact_pair_group_conditional_on_fitted_models','source_level_grouping':'not_certified',
                        'status':'measured_conditional_sample_uncertainty',**matching_qualification(right,control,cfg),
                        'interpretation':'Numerical sample uncertainty; a failed matching receipt cannot establish a matched-control advantage',**metric})
    return rows


def presentations(tables,precision):
    labels={'full':'DIVERGE (Full)','text_only':'Text Only','image_only':'Image Only','late_fusion':'Late Fusion',
        'concat_mlp':'Concat MLP','capacity_matched_mlp':'Capacity-matched MLP','cross_attention':'Cross-Attention',
        'static':'Supervised Static','conditional_gating':'Conditional Gating','jde_only':'JDE-only',
        'displacement_matched_gating':'Displacement-matched Gating','direct_logit':'Direct Logit Correction',
        'no_joint_base':'w/o Joint Base Supervision','no_unimodal':'w/o Unimodal Supervision','no_car':'w/o CAR',
        'entropy_reliability':'Entropy Reliability','text_evidence':'Text Evidence Only','image_evidence':'Image Evidence Only',
        'fixed_evidence':'Fixed Evidence','alignment':'Alignment Objective','independent':'Independent DGO',
        'no_preservation':'w/o Margin Preservation','utility_0_10':'Utility Loss (0.10)','base':'Disable Adaptation',
        'uniform_evidence_budget_matched':'Uniform Evidence (validation logit budget)',
        'mean_evidence_budget_matched':'Mean Evidence (validation logit budget)',
        'shuffled_evidence_budget_matched':'Shuffled Evidence (validation logit budget)'}
    columns={
      'T1':['benchmark','partition','negative_support','positive_support','entries','status'],
      'T2':['method','regime','accuracy','positive_f1','macro_f1'],
      'T3':['method','regime','published_reliable_group_mf1','published_unreliable_group_mf1','accuracy','negative_f1','positive_f1','macro_f1'],
      'T4':['benchmark','text_encoder','vision_encoder','regime','initial','matched_logit','diverge','delta_vs_initial_pp','delta_vs_matched_logit_pp'],
      'T5':['variant','mirage_news_mf1','mirage_news_paired_delta_pp','mm_health_mf1','mm_health_paired_delta_pp'],
      'T6':['benchmark','class','N','CC','CW','WC','WW','ECR_pct','PPR_pct','WC_CW_ratio','net_gain_pp'],
      'T7':['intervention','macro_f1','delta_vs_full_pp','WC','CW','net_gain_pp'],
      'T8':['method','DALL_E','SDXL','worst_generator_mean_pct','absolute_generator_gap_pp'],
      'S1':['benchmark','control','n','mean_difference','sample_sd_difference','wins','ties','losses','ci_low','ci_high','effect_size_dz','raw_p','holm_p','status'],
      'S2':['benchmark','solver_steps','macro_f1','absolute_objective_gap_mean','projected_residual_mean','exact_affine_mae_mean','median_ms_mean','qualified_reference_samples'],
      'S3':['benchmark','regime','condition','hyperparameter','value','radius','proximal','preservation','evidence_temperature','macro_f1','status'],
      'S4':['benchmark','modality','estimator','auroc','average_precision','brier','ece','status']}
    result={}
    for table,rows in tables.items():
        names=columns[table];display=[]
        ranking={}
        if table in ('T2','T3'):
            for metric in ('accuracy','positive_f1','negative_f1','macro_f1'):
                ranking[metric]=sorted({row[metric+'_mean_pct'] for row in rows if row.get('status')=='measured' and row.get('comparable') is True and row.get(metric+'_mean_pct') is not None},reverse=True)
        for row in rows:
            cells=[]
            for name in names:
                mean=row.get(name+'_mean_pct',row.get(name+'_mean'));sd=row.get(name+'_sd_pct',row.get(name+'_sd'))
                if mean is not None:
                    show_sd=sd is not None and (table!='T2' or row['method']=='full')
                    text=f'{mean:.{precision}f}'+(f' ± {sd:.{precision}f}' if show_sd else '')
                    ranks=ranking.get(name,[])
                    cells.append({'text':text,'bold':bool(row.get('comparable') and ranks and mean==ranks[0]),
                        'underline':bool(row.get('comparable') and len(ranks)>1 and mean==ranks[1])} if ranks else text)
                else:
                    value=row.get(name)
                    if name in ('method','variant','intervention','control') and isinstance(value,str):
                        value=labels.get(value,value)
                        if row.get('matching_required') and row.get('matching_claim_eligible') is False:value+=' [matching unqualified]'
                        if row.get('uncertainty_unit')=='single_seed_exploratory':value+=' [single seed]'
                    if name=='WC_CW_ratio' and row.get('ratio_status')=='infinite':text='∞'
                    elif value is None or value=='':text='—'
                    elif isinstance(value,float):text=f'{value:.{precision}g}'
                    else:text=str(value)
                    cells.append(text)
                if table=='S3' and row.get('default') is True and name in ('value','radius','proximal','preservation','evidence_temperature'):
                    if cells[-1]!='—':cells[-1]={'text':cells[-1],'bold':True}
            display.append(cells)
        result[table+' — '+TITLES[table]]=(names,display)
    return result


def export_tables(cfg):
    settings=cfg['experiments']['diverge']['reporting']
    configurations=[read_config(value) for value in settings['source_configs']]
    if {item['data']['dataset'] for item in configurations}!={'mirage_news','mm_health'}:
        raise ValueError('The joint 12-table suite requires both benchmark declarations')
    if any(item['experiments']['diverge']['seeds']!=cfg['experiments']['diverge']['seeds'] for item in configurations):
        raise ValueError('Cross-benchmark primary analysis requires the declared matched seed roster')
    runs,inventory,inputs,checks=load_sources(configurations)
    for source in settings['source_configs']:inputs[str(path_of(source))]=file_hash(path_of(source))
    published=_published(configurations,inputs)
    checks.extend(verify_diagnostics(runs,configurations))
    tables,support=build_tables(runs,configurations,inputs)
    checks.extend(verify_paired_table_identity(tables))
    for row in tables['T1']:
        checks.append({'check':'dataset_parent_child_integrity_inventory','benchmark':row['benchmark'],'partition':row['partition'],
            'status':'pass' if row['status'].startswith('measured') and not row['overlap_audit_status'].startswith('pending') else 'pending_dataset_or_role_audit',
            'manifest_sha256':row['manifest_sha256'],'source_level_isolation_claim':False})
    # Published rows have separate task/estimand provenance; unverified or
    # incompatible F1 remains unavailable, never inferred from accuracy alone.
    for entry in published:
        table='T2' if entry['benchmark']=='mirage_news' else 'T3'
        row={'method':entry['method']+(' ‡' if entry.get('comparability')=='not_comparable' else ''),'regime':entry.get('regime','published'),
             'evidence_status':entry['evidence_status'],'status':entry['evidence_status'],
             'comparable':entry.get('comparability')=='matched','reference_id':entry['id'],
             'accuracy_mean_pct':None,'positive_f1_mean_pct':None,'macro_f1_mean_pct':None,
             'pending_reason':entry.get('reason','protocol_reproduction_pending')}
        if entry['evidence_status']=='published_verified':
            metrics=entry['metrics']
            row.update({key:metrics.get(key) for key in ('accuracy_mean_pct','positive_f1_mean_pct','negative_f1_mean_pct','macro_f1_mean_pct',
                'published_reliable_group_mf1','published_unreliable_group_mf1')})
        tables[table].append(row)
    for table in ('T2','T3'):
        tables[table].sort(key=lambda row:(row.get('accuracy_mean_pct') is None,row.get('accuracy_mean_pct') or 0,row['method']))
    # S1 primary table uses percentage points. Raw paired vectors remain
    # lossless proportions and are explicitly labeled in supporting exports.
    support['paired_seed_effects_raw.csv']=copy.deepcopy(tables['S1'])
    for row in tables['S1']:
        for key in ('mean_difference','sample_sd_difference','ci_low','ci_high'):
            if row[key] is not None:row[key]*=100
        row['effect_units']='percentage_points; dz and p dimensionless'
    support['seed_metrics.csv']=_seed_records(runs,configurations)
    support['measured_run_metadata.csv']=[{**run['definition'],**run['identity'],**run['summary'][0],**run['matching'],
        'summary_metrics_scope':run['summary'][0]['split'],
        'validation_calibration':run['manifest'].get('validation_calibration'),
        'training_matching':run['manifest'].get('training_matching'),
        'training_environment':run['manifest'].get('training_versions'),
        'resolved_training_batching':run['manifest'].get('resolved_training_batching'),
        'training_reproducibility':run['manifest'].get('training_reproducibility')} for run in runs.values()]
    support['validation_matching_audit.csv']=[{'benchmark':dataset,'variant':variant,'seed':seed,
        'checkpoint_sha256':run['identity']['checkpoint_sha256'],**run['matching']} for (dataset,variant,seed),run in runs.items()]
    from .diverge_records import curriculum_records
    support['curriculum_stage_metrics.csv']=curriculum_records(runs,inputs)
    complete=all(item['status']=='measured' for item in inventory)
    local_tables_complete=all(row.get('status','').startswith('measured') for rows in tables.values() for row in rows
        if row.get('evidence_status') not in ('published_verified','published_unverified'))
    consistency={'status':'complete' if complete and local_tables_complete and all(check['status']=='pass' for check in checks) else 'incomplete',
        'measured_runs':len(runs),'required_runs':len(inventory),'checks':checks,
        'validation_matching_counts':dict(Counter(run['matching']['matching_status'] for run in runs.values()
            if run['matching']['matching_required'])),
        'table_status':{table:{'rows':len(rows),'pending_rows':sum(not row.get('status','').startswith('measured') for row in rows)} for table,rows in tables.items()},
        'check_status_counts':dict(Counter(check['status'] for check in checks)),
        'unqualified_reference_samples':sum(check['requested_samples']-check['qualified_samples'] for check in checks
            if check['check']=='independent_FP64_reference_coverage' and 'requested_samples' in check),
        'unverified':(['complete registered cohorts'] if not complete else [])+
            (['reference coverage: inspect per-split qualification counts'] if any(check['status']=='pending_unqualified_or_missing_reference' for check in checks) else [])+
            (['dataset/source isolation: inspect partition audits'] if any(check['status']=='pending_dataset_or_role_audit' for check in checks) else [])+
            (['matched-control claims: inspect validation_matching_audit.csv'] if any(check['status'] in
                ('pending_failed_validation_matching','pending_missing_full_reference') for check in checks) else []),
        'research_readiness':'not_certified_by_software_or_pilot_scores'}
    evidence={'method':'DIVERGE','report_source_sha256':source_identity(),'inputs':inputs,'settings':settings,
        'run_inventory':inventory,'published_references':published,'primary_estimand':'MiRAGeNews ood_split_mean; Health test',
        'units':'CSV/compact scores percent except Brier, p, dz and numerical quantities; supporting seed metrics in proportions',
        'evidence_isolation':'historical_measured/synthetic_test/engineering_budget excluded from current measured results',
        'consistency':consistency}
    revision=hashlib.sha256(json.dumps(evidence,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    destination=path_of(settings['output_dir']);destination.mkdir(parents=True,exist_ok=True);target=destination/revision
    if target.exists():
        prior=json.loads((target/'provenance.json').read_text(encoding='utf8'))
        if prior['evidence']!=evidence:raise ValueError('Existing report revision has different provenance')
        verify_inventory(target,prior['files'],{})
        return {'output_dir':str(target),'status':consistency['status'],'measured_runs':len(runs)}
    support['grouped_sample_effects.csv']=_grouped(runs,configurations)
    render=presentations(tables,settings['precision'])
    with TemporaryDirectory(prefix='.diverge_render_',dir=destination) as temporary:
        stage=Path(temporary)
        for table,rows in progress(tables.items(),cfg,desc='Export DIVERGE 12-table suite',unit='table'):
            _write_rows(stage/FILENAMES[table],rows)
        for name,rows in support.items():
            _write_rows(stage/name,rows or [{'status':'pending_missing_measured_records','evidence_status':'pending'}])
        _write_rows(stage/'run_inventory.csv',inventory)
        _json(stage/'consistency_report.json',consistency)
        _json(stage/'statistical_plan.json',{'settings':cfg['diverge']['statistics'],'seed_roster':cfg['experiments']['diverge']['seeds'],
            'family':'Full vs JDE-only/direct-logit/matched gating on both benchmarks; six contrasts','confirmatory_status':'pending_new_plan_after_pilot'})
        _write_docx(stage/'tables.docx',{}, {'score_scale':100,'method_display_name':'DIVERGE'},presentations=render)
        _write_tex(stage/'tables.tex',{}, {'score_scale':100},presentations=render)
        markdown=['# DIVERGE research tables','',f'Evidence consistency: {consistency["status"]}. Missing values are unavailable, not zero.',
            'Scores use percentages except Brier, p-values, effect sizes and numerical diagnostics.','']
        for title,(headings,rows) in render.items():
            markdown.extend(['## '+title,'','| '+' | '.join(headings)+' |','| '+' | '.join('---' for _ in headings)+' |'])
            for row in rows:
                markdown.append('| '+' | '.join(('**'+cell['text']+'**' if cell.get('bold') else '<u>'+cell['text']+'</u>' if cell.get('underline') else cell['text']) if isinstance(cell,dict) else str(cell) for cell in row)+' |')
            markdown.append('')
        (stage/'tables.md').write_text('\n'.join(markdown),encoding='utf8')
        _json(stage/'report_index.json',{'method':'DIVERGE','revision':revision,
            'read_first':['consistency_report.json','seed_metrics.csv','validation_matching_audit.csv','measured_run_metadata.csv',
                          'evidence_budget_seed_metrics.csv','intervention_seed_metrics.csv','solver_seed_metrics.csv',
                          'curriculum_stage_metrics.csv','calibration_seed_metrics.csv'],
            'cohort_tables':FILENAMES,'supporting_files':sorted(support),
            'single_seed_diagnostics_are_not_cohort_means':True,
            'download':'Preserve this entire immutable report directory, including provenance.json.'})
        files={path.name:file_hash(path) for path in stage.iterdir()}
        _json(stage/'provenance.json',{'evidence':evidence,'files':files,'revision':revision})
        stage.rename(target)
    dump_yaml(destination/'latest.yaml',{'revision':revision,'output_dir':str(target),'status':consistency['status']})
    print(f'DIVERGE twelve tables: {target}; {len(runs)}/{len(inventory)} measured runs; consistency={consistency["status"]}',flush=True)
    print(f'Validation matching: {consistency["validation_matching_counts"]}; failed/missing matching cannot support matched-control claims',flush=True)
    if settings['require_complete'] and consistency['status']!='complete':raise RuntimeError('Required experimental cohort/consistency is incomplete; pending report retained')
    return {'output_dir':str(target),'status':consistency['status'],'measured_runs':len(runs)}
