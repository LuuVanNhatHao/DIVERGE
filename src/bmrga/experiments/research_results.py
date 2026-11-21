"""CSV-only research tables after immutable checkpoint-bound evidence exists.

These stages require retained predictions, not weights, so they can finish after
disk-safe checkpoint retirement. Shared reference decisions never vary by model.
"""
from __future__ import annotations
import csv
import json
import math
from pathlib import Path
from collections import Counter

import yaml

from ..utils.config import path_of,dataset_path
from ..utils.io import write_csv,dump_yaml,read_jsonl
from ..utils.runtime import progress
from ..engine.research_settings import research_settings
from ..engine.robustness import disagreement_rows,operating_region_rows
from .seed_statistics import write_seed_statistics,stratified_seed_intervals


def _csv(path):
    if path.is_symlink() or not path.is_file():raise ValueError(f'Research input is not a regular file: {path}')
    with path.open(encoding='utf-8-sig',newline='') as handle:return list(csv.DictReader(handle))


def _predictions(run,subdir,splits):
    return [row for split in splits for row in _csv(run/subdir/f'predictions_{split}.csv')]


def _write(path,rows):
    if rows:
        encoded=[{key:json.dumps(value,sort_keys=True) if isinstance(value,(dict,list,tuple)) else value for key,value in row.items()} for row in rows]
        write_csv(path,encoded)


def write_research_tables(root,plan,entries,summary_rows,completed,cfg):
    settings=research_settings(cfg)
    if settings is None:return None
    root=Path(root); destination=root/settings['suite_output_subdir']
    if destination.is_symlink():raise ValueError('Research report destination cannot be a symlink')
    destination.mkdir(exist_ok=True)
    write_seed_statistics(summary_rows,destination,settings['statistics'])
    finished=set(completed)
    collected={name:[] for name in ('adaptation_effectiveness','geometry_diagnostics','solver_sweep','profiling','robustness_summary','sensitivity_summary')}
    candidates=[]; within=[]; dataset=[]
    splits=cfg['data']['test_splits']; labels=cfg['data']['labels']
    for entry in progress(entries,cfg,desc='Collect measured research tables',unit='run'):
        if entry['id'] not in finished:
            collected['sensitivity_summary'].append({'variant':entry['variant'],'run_name':entry['id'],'seed':entry['seed'],
                'status':'pending_or_failed','overrides':json.dumps(entry['overrides'],sort_keys=True)})
            continue
        run=Path(entry['run_dir']); evaluation=run/cfg['evaluation']['output_subdir']
        directory=evaluation/settings['output_subdir']
        by_split={row['split']:row for row in summary_rows if row['run_name']==entry['id']}
        effects=_csv(directory/'adaptation_effectiveness.csv')
        for kind in ('adaptation_effectiveness','geometry_diagnostics','solver_sweep','profiling','robustness_summary'):
            collected[kind].extend({'variant':entry['variant'],**row} for row in _csv(directory/(kind+'.csv')))
        profile=evaluation/'inference_profile.yaml'
        if profile.is_file():
            value=yaml.safe_load(profile.read_text(encoding='utf8'))
            collected['profiling'].append({'variant':entry['variant'],'run_name':entry['id'],'seed':entry['seed'],
                'checkpoint_sha256':by_split[splits[0]]['checkpoint_sha256'],'condition':'end_to_end_clean',**value})
        for split,row in by_split.items():
            effect=next((item for item in effects if item.get('split')==split and item.get('condition')=='full'),{})
            collected['sensitivity_summary'].append({'variant':entry['variant'],'run_name':entry['id'],'seed':entry['seed'],
                'split':split,'status':'measured','overrides':json.dumps(entry['overrides'],sort_keys=True),
                'checkpoint_sha256':row['checkpoint_sha256'],'threshold':row['threshold'],
                'accuracy':row['accuracy'],'macro_f1':row['macro_f1'],
                'net_gain_pp':effect.get('net_gain_pp'),'harmful_fraction':float(effect['correct_to_wrong_pct'])/100 if effect else None})
        predictions=_predictions(run,cfg['evaluation']['output_subdir'],splits)
        samples=[row for row in _csv(directory/'per_sample_predictions.csv') if row.get('condition')=='full']
        candidates.append((entry,predictions,samples))
        modality=_csv(directory/'modality_diagnostics.csv')
        indexed={(r.get('split'),r.get('id')):r for r in modality if r.get('id')}
        own=[]
        for row in samples:
            if row.get('base_logit_0') in (None,'') or cfg['model']['num_classes']!=2:continue
            modal=indexed[row['split'],row['id']]
            theta=float(row['threshold']);boundary=math.log(theta/(1-theta))
            own.append({**row,'base_prediction':int(row['base_prediction']),
                'base_confidence_margin':abs(float(row['base_logit_1'])-float(row['base_logit_0'])-boundary),
                'baseline_disagreement':abs(float(modal['text_prob_1'])-float(modal['vision_prob_1'])),
                'delta_true_margin':float(row['decision_margin_change'])})
        if own and settings['robustness']['enabled']:
            within.extend({'variant':entry['variant'],'region_protocol':'within_checkpoint_own_base',**row}
                for row in operating_region_rows(own,labels,settings['robustness']['margin_edges'],settings['robustness']['disagreement_edges']))
        if not dataset:
            manifest=yaml.safe_load((evaluation/'evaluation_manifest.yaml').read_text(encoding='utf8'))
            for split,record in manifest.get('train_validation_fingerprints',{}).items():
                path=dataset_path(cfg,str(dataset_path(cfg,cfg['data']['prepared_dir'])/f'{split}.jsonl'),f'{split} statistics manifest')
                print(f'Read normalized {split} manifest for dataset statistics: {path}',flush=True)
                source=read_jsonl(path);counts=Counter(row['label'] for row in source)
                if len(source)!=record['records']:raise ValueError('Dataset statistics membership differs from checkpoint')
                dataset.append({'dataset':cfg['data']['dataset'],'data_protocol':cfg['data'].get('split_protocol','official'),
                    'split':split,'samples':record['records'],'records_images_sha256':record['sha256'],
                    **{f'class_{index}_support':counts[index] for index in range(len(labels))},
                    'source':'checkpoint_record_count_and_normalized_manifest_labels'})
            dataset.extend({'dataset':cfg['data']['dataset'],'data_protocol':cfg['data'].get('split_protocol','official'),
                'split':split,'samples':record['samples'],'class_0_support':record['class_0_support'],'class_1_support':record['class_1_support'],
                'source':'completed_test_summary'} for split,record in by_split.items())
    robust=settings['robustness']; subgroup_rows=[]; regions=[]
    reference_status='disabled'
    if robust['enabled']:
        reference_root=path_of(robust['reference_suite']).resolve()
        reference_runs={modality:reference_root/'runs'/f'{variant}__seed_{robust["reference_seed"]}'
            for modality,variant in robust['reference_variants'].items()}
        if all((run/cfg['evaluation']['output_subdir']/'evaluation_manifest.yaml').is_file() for run in reference_runs.values()):
            references={key:_predictions(run,cfg['evaluation']['output_subdir'],splits) for key,run in reference_runs.items()}
            from ..engine.research_artifacts import verify_research
            for modality,run in reference_runs.items():
                path=run/cfg['evaluation']['output_subdir']
                saved=yaml.safe_load((path/'evaluation_config.yaml').read_text(encoding='utf8'))
                manifest=yaml.safe_load((path/'evaluation_manifest.yaml').read_text(encoding='utf8'))
                expected=robust['reference_variants'][modality]+f'__seed_{robust["reference_seed"]}'
                if (manifest.get('status')!='complete' or saved['model']['fusion_mode']!=f'{modality}_only'
                        or any(row['run_name']!=expected or row['seed']!=str(robust['reference_seed'])
                               or row['fusion_mode']!=f'{modality}_only' or row['checkpoint_sha256']!=manifest['identity']['checkpoint_sha256']
                               for row in references[modality])):
                    raise ValueError('Declared shared reference is not the required completed unimodal checkpoint')
                verify_research(path,saved,manifest['identity'],manifest['test_fingerprints'])
            reference_status='measured_shared_fixed_references'
            ti={(row['split'],row['id']):row for row in references['text']}
            vi={(row['split'],row['id']):row for row in references['image']}
            for entry,predictions,samples in candidates:
                subgroup_rows.extend({'variant':entry['variant'],**row} for row in disagreement_rows(predictions,references['text'],references['image'],labels))
                records=[]; threshold=robust['reference_fusion_threshold']; edge=math.log(threshold/(1-threshold))
                for row in samples:
                    key=row['split'],row['id']; pt=float(ti[key]['prob_1']);pv=float(vi[key]['prob_1'])
                    p=(pt+pv)/2; clipped=min(max(p,1e-15),1-1e-15);margin=math.log(clipped/(1-clipped))-edge
                    model_edge=math.log(float(row['threshold'])/(1-float(row['threshold'])))
                    own=float(row['logit_1'])-float(row['logit_0'])-model_edge
                    sign=2*int(row['target'])-1
                    records.append({**row,'base_prediction':int(p>=threshold),'base_confidence_margin':abs(margin),
                        'baseline_disagreement':abs(pt-pv),'delta_true_margin':sign*(own-margin)})
                regions.extend({'variant':entry['variant'],'region_protocol':'shared_reference_probability_mean',
                    'reference_threshold':threshold,**row} for row in operating_region_rows(records,labels,robust['margin_edges'],robust['disagreement_edges']))
        else:reference_status='waiting_for_declared_reference_predictions'
    _write(destination/'modality_subsets.csv',subgroup_rows)
    _write(destination/'operating_regions.csv',regions)
    _write(destination/'operating_regions_within.csv',within)
    seed_reports=(
        ('modality_subsets_seed_statistics',subgroup_rows,('split','group'),('accuracy','macro_f1')),
        ('operating_regions_seed_statistics',regions,('split','region_protocol','margin_bin','disagreement_bin'),
            ('accuracy','macro_f1','delta_accuracy','wrong_to_correct_rate','correct_to_wrong_rate','mean_delta_true_margin')),
        ('operating_regions_within_seed_statistics',within,('split','region_protocol','margin_bin','disagreement_bin'),
            ('accuracy','macro_f1','delta_accuracy','wrong_to_correct_rate','correct_to_wrong_rate','mean_delta_true_margin')))
    if settings['statistics']['enabled']:
        for name,rows,strata,metrics in seed_reports:
            _write(destination/(name+'.csv'),stratified_seed_intervals(rows,strata=strata,metrics=metrics,
                confidence=settings['statistics']['confidence']))
    _write(destination/'dataset_statistics.csv',dataset)
    if robust['enabled']:
        grouped={}
        for row in collected['robustness_summary']:
            if row.get('condition','').endswith(':auc'):
                grouped.setdefault((row['run_name'],row['split']),{})[row['kind']]=row
        for items in grouped.values():
            if set(items)==set(robust['auc_weights']):
                source=next(iter(items.values()))
                collected['robustness_summary'].append({**source,'condition':'combined_auc','kind':'combined',
                    'normalized_auc':sum(weight*float(items[kind]['normalized_auc']) for kind,weight in robust['auc_weights'].items()),
                    'auc_weights':robust['auc_weights'],'integration':'fixed_weight_mean_of_modality_specific_normalized_areas'})
    for name,rows in collected.items():_write(destination/(name+'.csv'),rows)
    robust_measured=[row for row in collected['robustness_summary'] if row.get('split') and row.get('condition')]
    if settings['statistics']['enabled']:
        _write(destination/'robustness_seed_statistics.csv',stratified_seed_intervals(robust_measured,
            strata=('split','condition'),metrics=('accuracy','macro_f1','normalized_auc'),confidence=settings['statistics']['confidence']))
    result={'format_version':1,'plan_definition_sha256':plan['definition_sha256'],
        'plan_extension_sha256':plan.get('plan_extension_sha256'),'completed_runs':len(finished),'expected_runs':len(entries),
        'status':'complete' if len(finished)==len(entries) and reference_status!='waiting_for_declared_reference_predictions' else 'partial',
        'reference_status':reference_status,'settings':settings,
        'notes':['Weight-dependent evidence was sealed before checkpoint retirement.',
                 'Shared reference subsets are retrospective; labels never enter corruption, relation substitution or the solver.',
                 'Within-checkpoint regions and shared-reference regions have distinct baselines.',
                 'Exact pair hashes do not identify every article family or near-duplicate photograph.',
                 'No historical or published number is imported as a new measurement.']}
    dump_yaml(destination/'research_tables_manifest.yaml',result)
    return result
