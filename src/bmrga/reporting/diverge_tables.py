"""Twelve scientific questions derived from keyed, verified prediction stores."""
from __future__ import annotations
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml

from ..utils.config import path_of
from ..utils.diverge_config import seeds_for_variant
from .diverge_loading import file_hash,read_csv,assert_matched,matching_cohort
from .diverge_metrics import OOD,GENERATORS,binary_scores,scope_scores,cohort,transitions,keyed
from .diverge_statistics import paired_analysis,holm_family,required_pairs

TITLES={'T1':'Dataset statistics and protocol','T2':'MiRAGeNews comparative performance',
    'T3':'MM-Health comparative performance','T4':'Backbone and training regime',
    'T5':'Independently retrained component ablations','T6':'Same-checkpoint adaptation utility',
    'T7':'Fixed-checkpoint mechanism interventions','T8':'Generator robustness',
    'S1':'Paired seed effects','S2':'Numerical fidelity and efficiency',
    'S3':'Conditional sensitivity and retraining','S4':'Correctness estimation and calibration'}


def selected_splits(cfg):return OOD if cfg['data']['dataset']=='mirage_news' else ('test',)


def run_metric(runs,dataset,variant,seed,scope,metric):
    run=runs.get((dataset,variant,seed))
    if run is None:return None
    result=scope_scores(run['predictions'],scope)
    return result[metric] if result is not None else None


def metric_cohort(runs,cfg,variant,metric='macro_f1',scope=None):
    suite=cfg['experiments']['diverge'];dataset=cfg['data']['dataset'];scope=scope or suite['primary_estimand']
    seeds=seeds_for_variant(cfg,variant)
    values={seed:value for seed in seeds if (value:=run_metric(runs,dataset,variant,seed,scope,metric)) is not None}
    return cohort(values,seeds)


def _metric_fields(row,name,values):
    row[name+'_mean_pct']=None if values['mean'] is None else values['mean']*100
    row[name+'_sd_pct']=None if values['sample_sd'] is None else values['sample_sd']*100
    row[name+'_seed_values']=values['seed_values']
    row.update(seed_count=values['n'],missing_seeds=values['missing_seeds'],status=values['status'])


def dataset_table(configurations,inputs,runs=None):
    result=[]
    for cfg in configurations:
        data=cfg['data'];prepared=path_of(data['prepared_dir']);dataset=data['dataset'];all_rows={}
        integrity=prepared/'integrity_report.yaml';integrity_value=None
        if integrity.is_file():
            integrity_value=yaml.safe_load(integrity.read_text(encoding='utf8'));inputs[str(integrity.resolve())]=file_hash(integrity)
        for split in data['required_splits']:
            path=prepared/(split+'.jsonl')
            row={'benchmark':dataset,'partition':split,'purpose':'official_parent_partition','negative_support':None,'positive_support':None,
                'entries':None,'retained':None,'excluded':None,'manifest_sha256':None,'protocol_id':data.get('split_protocol','official'),
                'status':'pending_missing_prepared_manifest','overlap_audit_status':'pending','source_level_isolation_claim':False}
            if path.is_file():
                records=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
                ids=[value['id'] for value in records]
                if len(set(ids))!=len(ids):raise ValueError('T1 duplicate sample identity')
                if any(type(value['label']) is not int or value['label'] not in (0,1) for value in records):
                    raise ValueError('T1 canonical label mapping differs')
                counts=Counter(value['label'] for value in records)
                checksum=file_hash(path);inputs[str(path.resolve())]=checksum;all_rows[split]=records
                row.update(negative_support=counts[0],positive_support=counts[1],entries=len(records),retained=len(records),
                    manifest_sha256=checksum,status='measured_manifest_statistics',
                    overlap_audit_status='existing_preparation_audit' if integrity_value is not None else 'pending_integrity_audit')
                if integrity_value is not None and integrity_value['split_samples'][split]!=len(records):raise ValueError('T1 integrity audit count differs')
                if integrity_value is not None and data.get('split_protocol','official')=='official':
                    row.update(excluded=0,official_parent_entries=len(records),
                        official_negative_support=counts[0],official_positive_support=counts[1])
                if split in data['test_splits']:
                    expected={item['id']:item for item in records}
                    for (name,_,_),run in (runs or {}).items():
                        if name!=dataset:continue
                        observed={item['id']:item for item in run['predictions'][split]}
                        if expected.keys()!=observed.keys() or any(int(observed[sample]['target'])!=item['label'] for sample,item in expected.items()):
                            raise ValueError('T1 prepared test membership/labels differ from measured predictions')
                        if any(item.get('pair_sha256') is not None and item['pair_sha256']!=observed[sample]['group_pair_sha256'] for sample,item in expected.items()):
                            raise ValueError('T1 prepared test pairing differs from measured predictions')
                if cfg['project'].get('evidence_status')!='measured' or data['max_samples_per_split'] is not None:
                    row['status']='engineering_manifest_statistics_not_benchmark_evidence'
            result.append(row)
        cleaning=prepared/'cleaning_report.yaml'
        if cleaning.is_file():
            from ..data.cleaning import validate_clean_preparation
            clean=validate_clean_preparation(cfg);inputs[str(cleaning.resolve())]=file_hash(cleaning)
            snapshot=prepared/'preparation_config.yaml';inputs[str(snapshot.resolve())]=file_hash(snapshot)
            for split,records in all_rows.items():validate_clean_preparation(cfg,rows=records,split=split)
            excluded=Counter(item['official_split'] for item in clean['exclusions'])
            for row in result:
                if row['benchmark']==dataset and row['partition'] in data['required_splits']:
                    split=row['partition']
                    row.update(excluded=excluded[split],official_parent_entries=clean['input_counts'][split],
                        official_negative_support=clean['input_class_counts'][split].get(0,clean['input_class_counts'][split].get('0')),
                        official_positive_support=clean['input_class_counts'][split].get(1,clean['input_class_counts'][split].get('1')))
                    if row['retained'] is not None and row['retained']+row['excluded']!=row['official_parent_entries']:
                        raise ValueError('T1 retained/excluded count conservation failed')
        partition=path_of(cfg['training']['curriculum']['partition_file'])
        if partition.is_file():
            value=yaml.safe_load(partition.read_text(encoding='utf8'));inputs[str(partition.resolve())]=file_hash(partition)
            unsigned={key:item for key,item in value.items() if key!='sha256'}
            if hashlib.sha256(json.dumps(unsigned,sort_keys=True,allow_nan=False).encode()).hexdigest()!=value['sha256']:
                raise ValueError('T1 role lock hash differs from its inventory')
            body=value['fingerprints'];samples={sample['id']:sample for sample in body['samples']}
            if len(samples)!=len(body['samples']):raise ValueError('T1 role lock repeats a sample identity')
            assigned=[sample for ids in body['roles'].values() for sample in ids]
            if len(set(assigned))!=len(assigned) or set(assigned)!=set(samples):raise ValueError('T1 fit/CAR roles do not partition train exactly once')
            if 'train' in all_rows and {sample:entry['label'] for sample,entry in samples.items()}!={row['id']:row['label'] for row in all_rows['train']}:
                raise ValueError('T1 role labels/membership differ from prepared train')
            for role,ids in body['roles'].items():
                counts=Counter(samples[sample]['label'] for sample in ids)
                result.append({'benchmark':dataset,'partition':'train/'+role,'purpose':'child_of_official_train',
                    'negative_support':counts[0],'positive_support':counts[1],'entries':len(ids),'retained':len(ids),'excluded':None,
                    'manifest_sha256':value['sha256'],'protocol_id':data.get('split_protocol','official'),
                    'status':'measured_role_inventory','overlap_audit_status':'grouped_exact_image_roles','source_level_isolation_claim':False})
            suite_root=path_of(cfg['experiments']['diverge']['output_dir'])
            selected=suite_root/'runs'/f'full__seed_{cfg["experiments"]["diverge"]["pilot_seed"]}'/cfg['diverge']['correctness']['output_subdir']/'estimators.yaml'
            if selected.is_file():
                from ..engine.correctness import digest
                estimator=yaml.safe_load(selected.read_text(encoding='utf8'));inputs[str(selected.resolve())]=file_hash(selected)
                for role,ids in (('estimator_fit',estimator['fit_ids']),('probability_calibration',estimator['calibration_ids'])):
                    if not set(ids).issubset(body['roles']['calibration']):raise ValueError('S4 role lies outside authorized CAR train role')
                    counts=Counter(samples[sample]['label'] for sample in ids)
                    result.append({'benchmark':dataset,'partition':'train/calibration/'+role,'purpose':'child_of_official_train_CAR_role',
                        'negative_support':counts[0],'positive_support':counts[1],'entries':len(ids),'retained':len(ids),'excluded':None,
                        'manifest_sha256':digest(ids),'protocol_id':data.get('split_protocol','official'),
                        'status':'measured_role_inventory','overlap_audit_status':'group_disjoint_estimator_fit_calibration','source_level_isolation_claim':False})
        required_roles=['train/fit','train/calibration']
        if 'diverge' in cfg:required_roles+=['train/calibration/estimator_fit','train/calibration/probability_calibration']
        existing={row['partition'] for row in result if row['benchmark']==dataset}
        for role in required_roles:
            if role not in existing:result.append({'benchmark':dataset,'partition':role,'purpose':'pending_official_train_child_inventory',
                'negative_support':None,'positive_support':None,'entries':None,'retained':None,'excluded':None,'manifest_sha256':None,
                'protocol_id':data.get('split_protocol','official'),'status':'pending_missing_role_inventory','overlap_audit_status':'pending',
                'source_level_isolation_claim':False})
    return result


def comparisons(runs,cfg,variants):
    rows=[]
    for variant in variants:
        row={'method':variant,'regime':'supervised_FT','benchmark':cfg['data']['dataset'],
             'scope':cfg['experiments']['diverge']['primary_estimand'],'comparable':True,'evidence_status':'pending'}
        for metric in ('accuracy','positive_f1','negative_f1','macro_f1','positive_recall','average_precision'):
            _metric_fields(row,metric,metric_cohort(runs,cfg,variant,metric))
        row['evidence_status']='measured' if row['status']=='measured' else 'pending'
        row.update(matching_cohort(runs,cfg,variant))
        expected=seeds_for_variant(cfg,variant)
        row.update(expected_seeds=expected,uncertainty_unit='single_seed_exploratory' if len(expected)==1 else 'training_seed_cohort')
        row['comparable']=row['matching_claim_eligible'] and expected==seeds_for_variant(cfg,'full')
        if cfg['data']['dataset']=='mm_health':row.update(published_reliable_group_mf1=None,published_unreliable_group_mf1=None)
        rows.append(row)
    rows.sort(key=lambda row:(row['accuracy_mean_pct'] is None,row['accuracy_mean_pct'] if row['accuracy_mean_pct'] is not None else 0,row['method']))
    distinct=sorted({row['accuracy_mean_pct'] for row in rows if row['status']=='measured' and row['comparable']},reverse=True)
    for row in rows:
        score=row['accuracy_mean_pct'];row['rank_style']=('best' if distinct and score==distinct[0] else 'second' if len(distinct)>1 and score==distinct[1] else None) if row['comparable'] else None
    return rows


def diagnostic_predictions(run,condition,splits,*,validation=False):
    source={'validation':run['validation']} if validation and run['validation'] is not None else run['diagnostics']
    predictions={}
    for split in splits:
        if split not in source:return None
        records=[row for row in source[split].get('predictions.csv',[]) if row['condition']==condition]
        if not records:return None
        predictions[split]=records
    return predictions


def _diagnostic_vector(runs,cfg,condition,variant='full',metric='macro_f1',validation=False):
    values={};dataset=cfg['data']['dataset'];scope=cfg['experiments']['diverge']['primary_estimand'];splits=selected_splits(cfg)
    if validation:scope='validation';splits=('validation',)
    for seed in cfg['experiments']['diverge']['seeds']:
        run=runs.get((dataset,variant,seed))
        if run is None:continue
        prediction=diagnostic_predictions(run,condition,splits,validation=validation)
        if prediction is not None:values[seed]=scope_scores(prediction,scope)[metric]
    return values


def backbone_table(runs,configurations):
    rows=[]
    for cfg in configurations:
        for variant in ('full','original_frozen','alternative_ft','alternative_frozen'):
            seeds=seeds_for_variant(cfg,variant);row={'benchmark':cfg['data']['dataset'],'configuration':variant,'paired_delta_direction':'adapted_minus_comparator',
                'expected_seeds':seeds,'uncertainty_unit':'single_seed_exploratory' if len(seeds)==1 else 'training_seed_cohort'}
            declared=cfg['experiments']['diverge']['variants'][variant]['overrides']
            row.update(text_encoder=declared.get('model.text_id',cfg['model']['text_id']),
                vision_encoder=declared.get('model.vision_id',cfg['model']['vision_id']),
                regime='Frozen' if declared.get('model.freeze_text',False) else 'FT')
            if len(seeds)==1:row['regime']+=f' (seed {seeds[0]})'
            measured=next((runs[cfg['data']['dataset'],variant,s] for s in seeds if (cfg['data']['dataset'],variant,s) in runs),None)
            if measured is not None:
                row.update({name:measured['summary'][0].get(name) for name in ('parameters_total','parameters_trainable','parameters_head')})
                row['checkpoint_hashes']=json.dumps([runs[cfg['data']['dataset'],variant,s]['identity']['checkpoint_sha256'] for s in seeds if (cfg['data']['dataset'],variant,s) in runs])
            vectors={name:_diagnostic_vector(runs,cfg,condition,variant) for name,condition in
                     (('initial','base'),('matched_logit','matched_logit'),('diverge','full'))}
            for name,vector in vectors.items():_metric_fields(row,name,cohort(vector,seeds))
            for name in ('initial','matched_logit'):
                differences={s:vectors['diverge'][s]-vectors[name][s] for s in set(vectors['diverge'])&set(vectors[name])}
                stats=cohort(differences,seeds);row['delta_vs_'+name+'_pp']=None if stats['mean'] is None else stats['mean']*100
                row['delta_vs_'+name+'_sd_pp']=None if stats['sample_sd'] is None else stats['sample_sd']*100
                row['delta_vs_'+name+'_seed_values']=stats['seed_values']
            rows.append(row)
    return rows


def ablation_table(runs,configurations):
    variants=list(dict.fromkeys(name for cfg in configurations for name,item in cfg['experiments']['diverge']['variants'].items() if 'T5' in item['tables']))
    rows=[]
    for variant in variants:
        row={'variant':variant,'delta_direction':'variant_minus_full','status':'pending'}
        complete=True
        for cfg in configurations:
            dataset=cfg['data']['dataset'];seeds=seeds_for_variant(cfg,variant);values={};differences={}
            row[dataset+'_expected_seeds']=seeds
            row[dataset+'_uncertainty_unit']='single_seed_exploratory' if len(seeds)==1 else 'training_seed_cohort'
            qualification=matching_cohort(runs,cfg,variant)
            row.update({dataset+'_'+key:value for key,value in qualification.items()})
            for seed in seeds:
                value=run_metric(runs,dataset,variant,seed,cfg['experiments']['diverge']['primary_estimand'],'macro_f1')
                reference=run_metric(runs,dataset,'full',seed,cfg['experiments']['diverge']['primary_estimand'],'macro_f1')
                if value is not None:values[seed]=value
                if value is not None and reference is not None:
                    assert_matched(runs[dataset,variant,seed],runs[dataset,'full',seed],selected_splits(cfg));differences[seed]=value-reference
            scores=cohort(values,seeds);delta=cohort(differences,seeds)
            row.update({dataset+'_mf1_mean_pct':None if scores['mean'] is None else scores['mean']*100,
                dataset+'_mf1_sd_pct':None if scores['sample_sd'] is None else scores['sample_sd']*100,
                dataset+'_paired_delta_pp':None if delta['mean'] is None else delta['mean']*100,
                dataset+'_paired_sd_pp':None if delta['sample_sd'] is None else delta['sample_sd']*100,
                dataset+'_paired_seed_values':delta['seed_values'],dataset+'_missing_seeds':delta['missing_seeds']})
            complete=complete and scores['status']=='measured' and delta['status']=='measured'
        row.update(matching_required=variant in ('direct_logit','displacement_matched_gating'),
            matching_claim_eligible=all(row[cfg['data']['dataset']+'_matching_claim_eligible'] for cfg in configurations))
        counts=[len(row[cfg['data']['dataset']+'_expected_seeds']) for cfg in configurations]
        row['uncertainty_unit']=('single_seed_exploratory' if all(count==1 for count in counts) else
                                 'training_seed_cohort' if all(count>1 for count in counts) else 'mixed_seed_coverage')
        row['status']='measured' if complete else 'pending_incomplete_cohort';rows.append(row)
    return rows


def utility_table(runs,configurations):
    rows=[];supporting=[]
    for cfg in configurations:
        dataset=cfg['data']['dataset'];seeds=cfg['experiments']['diverge']['seeds'];collected=[];available=[]
        for seed in seeds:
            run=runs.get((dataset,'full',seed))
            if run is None:continue
            prediction=diagnostic_predictions(run,'full',selected_splits(cfg))
            if prediction is None:continue
            values=[row for split in selected_splits(cfg) for row in prediction[split]];collected.extend(values);available.append(seed)
            for label in (None,0,1):
                from sklearn.metrics import accuracy_score,f1_score
                selected=[row for row in values if label is None or int(row['target'])==label]
                y=[int(row['target']) for row in selected];before=[int(row['base_prediction']) for row in selected];after=[int(row['prediction']) for row in selected]
                extra={'initial_accuracy_or_class_recall':float(accuracy_score(y,before)) if y else None,
                    'final_accuracy_or_class_recall':float(accuracy_score(y,after)) if y else None,
                    'initial_macro_f1':float(f1_score(y,before,labels=[0,1],average='macro',zero_division=0)) if y and label is None else None,
                    'final_macro_f1':float(f1_score(y,after,labels=[0,1],average='macro',zero_division=0)) if y and label is None else None}
                if selected and all(row.get('logits_final') for row in selected):
                    from scipy.special import softmax
                    for name,key in (('initial','logits_base'),('final','logits_final')):
                        scores=np.asarray([json.loads(row[key]) for row in selected]);p=softmax(scores,axis=-1)
                        extra[name+'_mean_confidence']=float(p.max(-1).mean());extra[name+'_mean_logit_margin']=float(np.abs(scores[:,1]-scores[:,0]).mean())
                    for modality in ('text','vision'):
                        a=np.asarray([json.loads(row[f'logits_{modality}_base']) for row in selected]).argmax(-1)
                        b=np.asarray([json.loads(row[f'logits_{modality}_final']) for row in selected]).argmax(-1)
                        extra[modality+'_argmax_preserved_fraction']=float((a==b).mean())
                supporting.append({'benchmark':dataset,'seed':seed,'class':'overall' if label is None else cfg['data']['labels'][label],**transitions(values,label),**extra})
        for label in (None,0,1):
            row={'benchmark':dataset,'class':'overall' if label is None else cfg['data']['labels'][label],
                'count_unit':'sample_seed_evaluations_not_independent_observations','seed_count':len(available),
                'missing_seeds':json.dumps(sorted(set(seeds)-set(available))),**transitions(collected,label)}
            for original,renamed in (('ECR','ECR_pct'),('PPR','PPR_pct'),('net_accuracy_or_recall_gain','net_gain_pp')):
                value=row.pop(original);row[renamed]=None if value is None else 100*value
            row['status']='measured' if set(available)==set(seeds) else 'pending_incomplete_cohort';rows.append(row)
    return rows,supporting


def intervention_table(runs,cfg,*,validation=False):
    ordinary=['base','uniform_evidence','shuffled_evidence','text_evidence','vision_evidence','uniform_reliability',
        'entropy_reliability','disable_preservation','text_side_only','vision_side_only','independent','jde_only','matched_logit','full']
    names=['full','base','oracle_reliability','oracle_evidence','oracle_evidence_and_reliability','oracle_expanded'] if validation else ordinary
    if not validation and cfg['evaluation']['discriminative']['settings'].get('evidence_matching',{}).get('enabled',False):
        names=ordinary+[name+'_budget_matched' for name in cfg['evaluation']['discriminative']['settings']['evidence_matching']['conditions']]
    seeds=cfg['experiments']['diverge']['seeds'];full=_diagnostic_vector(runs,cfg,'full',validation=validation);rows=[]
    for condition in names:
        vector=_diagnostic_vector(runs,cfg,condition,validation=validation);stats=cohort(vector,seeds)
        # Budget controls are separately labeled post-geometry score diagnostics.
        # Their validation status is independent of their observed test score.
        delta=cohort({s:vector[s]-full[s] for s in set(vector)&set(full)},seeds)
        values=[]
        for seed in seeds:
            run=runs.get((cfg['data']['dataset'],'full',seed))
            if run is not None:
                prediction=diagnostic_predictions(run,condition,('validation',) if validation else selected_splits(cfg),validation=validation)
                if prediction is not None:values.extend(row for split in prediction for row in prediction[split])
        row={'benchmark':cfg['data']['dataset'],'intervention':condition,'scope':'validation_oracle_diagnostic' if validation else cfg['experiments']['diverge']['primary_estimand'],
            'diagnostic_only':validation,'delta_vs_full_pp':None if delta['mean'] is None else delta['mean']*100,
            'delta_sd_pp':None if delta['sample_sd'] is None else delta['sample_sd']*100,**transitions(values)}
        if condition.endswith('_budget_matched'):
            statuses=sorted({value['evidence_matching_status'] for value in values if value.get('evidence_matching_status')})
            row.update(diagnostic_only=True,matching_required=True,matching_statuses=statuses,
                matching_claim_eligible=bool(values) and statuses==['matched'] and all(
                    str(value.get('evidence_matching_informative')).lower()=='true' for value in values),
                score_definition='post-geometry logit interpolation; fixed validation magnitude budget')
        for original,renamed in (('ECR','ECR_pct'),('PPR','PPR_pct'),('net_accuracy_or_recall_gain','net_gain_pp')):
            value=row.pop(original);row[renamed]=None if value is None else value*100
        _metric_fields(row,'macro_f1',stats);rows.append(row)
    return rows


def robustness_table(runs,cfg):
    variants=['static','conditional_gating','concat_mlp','cross_attention','displacement_matched_gating','direct_logit','full'];rows=[]
    for variant in variants:
        row={'method':variant,'worst_generator_definition':'minimum_of_generator_seed_means'}
        expected=seeds_for_variant(cfg,variant)
        row.update(expected_seeds=expected,uncertainty_unit='single_seed_exploratory' if len(expected)==1 else 'training_seed_cohort')
        row.update(matching_cohort(runs,cfg,variant))
        for generator in GENERATORS:_metric_fields(row,generator,metric_cohort(runs,cfg,variant,scope=generator))
        left,right=row['DALL_E_mean_pct'],row['SDXL_mean_pct']
        row.update(worst_generator_mean_pct=min(left,right) if left is not None and right is not None else None,
                   absolute_generator_gap_pp=abs(left-right) if left is not None and right is not None else None)
        rows.append(row)
    return rows


def statistics_table(runs,configurations):
    rows=[];planning=[]
    for cfg in configurations:
        dataset=cfg['data']['dataset'];suite=cfg['experiments']['diverge'];settings=cfg['diverge']['statistics']
        for control in ('jde_only','direct_logit','displacement_matched_gating'):
            left={};right={}
            for seed in suite['seeds']:
                a=run_metric(runs,dataset,'full',seed,suite['primary_estimand'],'macro_f1')
                b=run_metric(runs,dataset,control,seed,suite['primary_estimand'],'macro_f1')
                if a is not None:left[seed]=a
                if b is not None:right[seed]=b
                if a is not None and b is not None:assert_matched(runs[dataset,'full',seed],runs[dataset,control,seed],selected_splits(cfg))
            result=paired_analysis(left,right,suite['seeds'],settings)
            row={'benchmark':dataset,'reference':'full','control':control,'scope':suite['primary_estimand'],
                'delta_direction':'full_minus_control',**result,**matching_cohort(runs,cfg,control),
                'registered_control_seeds':seeds_for_variant(cfg,control),
                'interpretation':'Numerical paired differences retained; matched-control claims additionally require successful validation matching'};rows.append(row)
            sd=result['sample_sd_difference']
            design=required_pairs(settings['planning_effect_pp']/100,sd,settings['alpha']/6,settings['power'],settings['maximum_pairs'])
            planning.append({'benchmark':dataset,'control':control,'effect_pp':settings['planning_effect_pp'],
                'paired_sd_pp':sd*100 if sd is not None else None,'alpha':settings['alpha']/6,'target_power':settings['power'],
                'test_null':'zero_mean_difference; not superiority_above_margin','seed_expansion':'requires_new_locked_confirmatory_plan',**design})
    adjusted=holm_family(rows)
    for row in adjusted:row['holm_matched_claim_family_eligible']=all(item['matching_claim_eligible'] for item in adjusted)
    return adjusted,planning


def numerical_table(runs,cfg):
    rows=[];seeds=cfg['experiments']['diverge']['seeds']
    for steps in cfg['diverge']['diagnostics']['solver_steps']:
        vector=_diagnostic_vector(runs,cfg,f'pgd_{steps}');stats=cohort(vector,seeds)
        baseline=_diagnostic_vector(runs,cfg,'pgd_0');delta=cohort({s:vector[s]-baseline[s] for s in set(vector)&set(baseline)},seeds)
        values=[];profiles=[]
        for seed in seeds:
            run=runs.get((cfg['data']['dataset'],'full',seed))
            if run is None:continue
            for split in selected_splits(cfg):
                diagnostic=run['diagnostics'].get(split,{})
                values.extend(row for row in diagnostic.get('solver_traces.csv',[]) if row['condition']==f'pgd_{steps}' and int(row['iteration'])==steps)
                profiles.extend(row for row in diagnostic.get('solver_profile.csv',[]) if int(row['solver_steps'])==steps)
        row={'benchmark':cfg['data']['dataset'],'solver_steps':steps,'delta_vs_zero_pp':None if delta['mean'] is None else delta['mean']*100,
            'diagnostic_samples':len(values),'qualified_reference_samples':sum(row.get('reference_status')=='qualified' for row in values)}
        for field in ('objective','reference_objective','absolute_objective_gap','projected_residual','exact_affine_mae','hard_bound_violation','soft_anchor_drift_violation',
                      'normalized_objective_gap','normalized_residual'):
            selected=[float(value[field]) for value in values if value.get(field) not in (None,'') and (field!='absolute_objective_gap' or value.get('reference_status')=='qualified')]
            row[field+'_mean']=float(np.mean(selected)) if selected else None
        row['reference_investigation_cases']=sum(value.get('reference_status')=='negative_gap_investigate_reference' for value in values)
        row['converged_fraction']=float(np.mean([value['converged'] in ('True','true','1') for value in values])) if values else None
        for field in ('median_ms','peak_allocated_bytes','peak_reserved_bytes'):
            selected=[float(value[field]) for value in profiles if value.get(field) not in (None,'')]
            row[field+'_mean']=float(np.mean(selected)) if selected else None
        row['timing_scope']='frozen_DGO_solve_only; per-profile hardware/batch/repetitions retained'
        _metric_fields(row,'macro_f1',stats);rows.append(row)
    return rows


def sensitivity_table(runs,cfg):
    from ..engine.diverge_diagnostics import conditions
    inference,inventory=conditions(cfg);rows=[];seeds=cfg['experiments']['diverge']['seeds']
    vectors={'full':_diagnostic_vector(runs,cfg,'full')}
    for name,_ in inference:vectors[name]=_diagnostic_vector(runs,cfg,name)
    for item in inventory['configuration_to_condition']:
        condition=item['condition'];stats=cohort(vectors[condition],seeds)
        row={'benchmark':cfg['data']['dataset'],'regime':'fixed_checkpoint_inference','condition':condition,
             **item['configuration'],'default':condition=='full'}
        difference=cohort({s:vectors[condition][s]-vectors['full'][s] for s in set(vectors[condition])&set(vectors['full'])},seeds)
        row.update(paired_delta_vs_default_pp=None if difference['mean'] is None else difference['mean']*100,
                   paired_sd_vs_default_pp=None if difference['sample_sd'] is None else difference['sample_sd']*100)
        changes=[];displacements=[];objectives=[]
        for seed in seeds:
            run=runs.get((cfg['data']['dataset'],'full',seed))
            if run is None:continue
            full=diagnostic_predictions(run,'full',selected_splits(cfg));candidate=diagnostic_predictions(run,condition,selected_splits(cfg))
            if full is None or candidate is None:continue
            for split in selected_splits(cfg):
                original=keyed(full[split]);modified=keyed(candidate[split])
                if original.keys()!=modified.keys():raise ValueError('S3 changes sample membership')
                for key,value in modified.items():
                    changes.append({**value,'base_prediction':original[key]['prediction']})
                    if value.get('weights_text'):
                        displacements.append([float(np.abs(np.asarray(json.loads(value['weights_'+m]))-np.asarray(json.loads(value['base_weights_'+m]))).mean()) for m in ('text','vision')])
                objectives.extend(float(value['mean_objective']) for value in run['diagnostics'][split].get('utility.csv',[]) if value['condition']==condition and value.get('mean_objective') not in ('',None))
        row.update({key:value for key,value in transitions(changes).items() if key in ('N','WC','CW')})
        row['changed_predictions']=sum(value['base_prediction']!=value['prediction'] for value in changes)
        row['text_mean_absolute_weight_displacement']=float(np.mean(displacements,axis=0)[0]) if displacements else None
        row['vision_mean_absolute_weight_displacement']=float(np.mean(displacements,axis=0)[1]) if displacements else None
        row['mean_conditional_objective']=float(np.mean(objectives)) if objectives else None
        _metric_fields(row,'macro_f1',stats);rows.append(row)
    for parameter,variants in (('rank',[(8,'rank_8'),(16,'full'),(32,'rank_32')]),
                               ('utility_loss',[(0.,'full'),(.1,'utility_0_10'),(.25,'utility_0_25')])):
        for value,variant in variants:
            row={'benchmark':cfg['data']['dataset'],'regime':'independent_retraining','hyperparameter':parameter,
                 'value':value,'training_variant':variant,'default':variant=='full'}
            paired={}
            for seed in seeds:
                observed=run_metric(runs,cfg['data']['dataset'],variant,seed,cfg['experiments']['diverge']['primary_estimand'],'macro_f1')
                reference=run_metric(runs,cfg['data']['dataset'],'full',seed,cfg['experiments']['diverge']['primary_estimand'],'macro_f1')
                if observed is not None and reference is not None:paired[seed]=observed-reference
            delta=cohort(paired,seeds)
            row['paired_delta_vs_default_pp']=None if delta['mean'] is None else delta['mean']*100
            row['paired_sd_vs_default_pp']=None if delta['sample_sd'] is None else delta['sample_sd']*100
            _metric_fields(row,'macro_f1',metric_cohort(runs,cfg,variant));rows.append(row)
    return rows


def calibration_table(runs,configurations):
    from ..engine.metrics import correctness_calibration_metrics
    rows=[];support=[]
    for cfg in configurations:
        dataset=cfg['data']['dataset'];seeds=cfg['experiments']['diverge']['seeds'];values={}
        for seed in seeds:
            run=runs.get((dataset,'full',seed))
            if run is None:continue
            for modality in ('text','vision'):
                for estimator in ('calibrated_confidence','linear_correctness_probe','actual_car'):
                    records=[]
                    for split in selected_splits(cfg):
                        records.extend(row for row in run['diagnostics'].get(split,{}).get('correctness_probabilities.csv',[])
                            if row['modality']==modality and row['estimator_id']==estimator)
                    expected=sum(len(run['predictions'][split]) for split in selected_splits(cfg))
                    if not records:continue
                    if len(records)!=expected:raise ValueError('S4 estimator comparison membership incomplete')
                    composite={(r['split'],r['sample_id']) for r in records}
                    if len(composite)!=expected:raise ValueError('S4 duplicate correctness keys')
                    normal={key:row for split in selected_splits(cfg) for key,row in keyed(run['predictions'][split]).items()}
                    full={key:row for split in selected_splits(cfg) for key,row in keyed(run['diagnostics'][split]['predictions.csv'],condition='full').items()}
                    if composite!=set(normal):raise ValueError('S4 classification/correctness membership differs')
                    for record in records:
                        key=record['split'],record['sample_id'];target=int(normal[key]['target'])
                        base_pred=int(full[key]['pred_'+modality+'_base'])
                        if int(record['base_pred'])!=base_pred or int(record['correctness_label'])!=int(base_pred==target):
                            raise ValueError('S4 correctness target differs from base modality argmax')
                    quality=correctness_calibration_metrics([int(r['correctness_label']) for r in records],
                        [float(r['calibrated_probability']) for r in records],15);quality.pop('bins')
                    values[modality,estimator,seed]=quality
                    support.append({'benchmark':dataset,'seed':seed,'modality':modality,'estimator':estimator,
                        'scope':'ood_pooled_repeated_entries' if dataset=='mirage_news' else 'test',**quality})
        for modality in ('text','vision'):
            for estimator in ('calibrated_confidence','linear_correctness_probe','actual_car'):
                row={'benchmark':dataset,'modality':modality,'estimator':estimator,'scope':'ood_pooled' if dataset=='mirage_news' else 'test'}
                for metric in ('auroc','average_precision','brier','ece','prevalence'):
                    vector={seed:values[modality,estimator,seed][metric] for seed in seeds if (modality,estimator,seed) in values and values[modality,estimator,seed][metric] is not None}
                    stats=cohort(vector,seeds);scale=1 if metric=='brier' else 100
                    row[metric+'_mean']=None if stats['mean'] is None else stats['mean']*scale
                    row[metric+'_sd']=None if stats['sample_sd'] is None else stats['sample_sd']*scale
                    row[metric+'_seed_values']=stats['seed_values']
                    row[metric+'_missing_seeds']=stats['missing_seeds']
                row['status']='measured' if all((modality,estimator,seed) in values for seed in seeds) else 'pending_incomplete_estimator_cohort';rows.append(row)
        for modality in ('text','vision'):
            for reference in ('calibrated_confidence','linear_correctness_probe'):
                for metric in ('auroc','average_precision','brier','ece'):
                    sign=-1 if metric in ('brier','ece') else 1;differences={}
                    for seed in seeds:
                        car=values.get((modality,'actual_car',seed));control=values.get((modality,reference,seed))
                        if car is not None and control is not None and car[metric] is not None and control[metric] is not None:
                            differences[seed]=sign*(car[metric]-control[metric])
                    stats=cohort(differences,seeds)
                    support.append({'benchmark':dataset,'modality':modality,'reference':reference,'metric':metric,
                        'kind':'paired_absolute_improvement_positive_favors_car',**stats})
    return rows,support


def build_tables(runs,configurations,inputs):
    by_dataset={cfg['data']['dataset']:cfg for cfg in configurations}
    mirage=by_dataset['mirage_news'];health=by_dataset['mm_health']
    main=['text_only','image_only','late_fusion','concat_mlp','cross_attention','static','full']
    health_controls=main[:-1]+['capacity_matched_mlp','conditional_gating','jde_only','displacement_matched_gating','direct_logit','full']
    utility,transition_seed=utility_table(runs,configurations);statistics,power=statistics_table(runs,configurations)
    calibration,calibration_seed=calibration_table(runs,configurations)
    from .diverge_records import diagnostic_seed_records
    intervention_seed,solver_seed=diagnostic_seed_records(runs,configurations)
    tables={'T1':dataset_table(configurations,inputs,runs),'T2':comparisons(runs,mirage,main),'T3':comparisons(runs,health,health_controls),
        'T4':backbone_table(runs,configurations),'T5':ablation_table(runs,configurations),'T6':utility,
        'T7':intervention_table(runs,mirage),'T8':robustness_table(runs,mirage),'S1':statistics,
        'S2':[row for cfg in configurations for row in numerical_table(runs,cfg)],
        'S3':[row for cfg in configurations for row in sensitivity_table(runs,cfg)],'S4':calibration}
    supporting={'transition_seed_metrics.csv':transition_seed,'power_planning.csv':power,
        'intervention_seed_metrics.csv':intervention_seed,'solver_seed_metrics.csv':solver_seed,
        'evidence_budget_seed_metrics.csv':[{**row,'benchmark':dataset,'variant':variant,'seed':seed,
            'checkpoint_sha256':run['identity']['checkpoint_sha256']}
            for (dataset,variant,seed),run in runs.items() for diagnostic in run['diagnostics'].values()
            for row in diagnostic.get('evidence_matching.csv',[])],
        'calibration_seed_metrics.csv':calibration_seed,'validation_oracle_diagnostics.csv':
            [row for cfg in configurations for row in intervention_table(runs,cfg,validation=True)]}
    return tables,supporting
