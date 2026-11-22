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
from .seed_statistics import write_seed_statistics,stratified_seed_intervals,seed_contrasts
from .scientific_tables import write_scientific_tables


def _csv(path):
    if path.is_symlink() or not path.is_file():raise ValueError(f'Research input is not a regular file: {path}')
    with path.open(encoding='utf-8-sig',newline='') as handle:return list(csv.DictReader(handle))


def _predictions(run,subdir,splits):
    return [row for split in splits for row in _csv(run/subdir/f'predictions_{split}.csv')]


def _write(path,rows):
    if rows:
        encoded=[{key:json.dumps(value,sort_keys=True) if isinstance(value,(dict,list,tuple)) else value for key,value in row.items()} for row in rows]
        write_csv(path,encoded)


def _regime(cfg):
    project=cfg['project'];model=cfg['model']
    inferred='frozen' if model.get('freeze_text') and model.get('freeze_vision') else 'fine_tuned'
    return project.get('encoder_regime',project.get('regime',inferred))


def _shared_references(cfg,settings,seed,regime):
    """One fixed unimodal pair shared by all candidates at the same seed."""
    robust=settings['robustness'];root=path_of(robust['reference_suite']).resolve()
    runs={modality:root/'runs'/f'{variant}__seed_{seed}' for modality,variant in robust['reference_variants'].items()}
    if not all((run/cfg['evaluation']['output_subdir']/'evaluation_manifest.yaml').is_file() for run in runs.values()):
        return None
    from ..engine.research_artifacts import verify_research
    references={key:_predictions(run,cfg['evaluation']['output_subdir'],cfg['data']['test_splits']) for key,run in runs.items()}
    for modality,run in runs.items():
        path=run/cfg['evaluation']['output_subdir']
        saved=yaml.safe_load((path/'evaluation_config.yaml').read_text(encoding='utf8'))
        manifest=yaml.safe_load((path/'evaluation_manifest.yaml').read_text(encoding='utf8'))
        expected=robust['reference_variants'][modality]+f'__seed_{seed}'
        if (manifest.get('status')!='complete' or saved['model']['fusion_mode']!=f'{modality}_only'
                or _regime(saved)!=regime or saved['project']['seed']!=seed
                or saved['data']!=cfg['data']
                or any(row['run_name']!=expected or row['seed']!=str(seed)
                    or row['fusion_mode']!=f'{modality}_only'
                    or row['checkpoint_sha256']!=manifest['identity']['checkpoint_sha256'] for row in references[modality])):
            raise ValueError('Shared unimodal reference differs from the candidate seed/regime/protocol')
        verify_research(path,saved,manifest['identity'],manifest['test_fingerprints'])
    return references


def write_research_tables(root,plan,entries,summary_rows,completed,cfg):
    settings=research_settings(cfg)
    if settings is None:return None
    root=Path(root); destination=root/settings['suite_output_subdir']
    if destination.is_symlink():raise ValueError('Research report destination cannot be a symlink')
    destination.mkdir(exist_ok=True)
    write_seed_statistics(summary_rows,destination,settings['statistics'])
    finished=set(completed)
    collected={name:[] for name in ('adaptation_effectiveness','geometry_diagnostics','solver_sweep','profiling','robustness_summary',
        'sensitivity_summary','per_sample_predictions','intervention_diagnostics','adaptation_strata')}
    annotated_entries=[];annotated_summary=[]
    candidates=[]; within=[]; dataset=[]
    splits=cfg['data']['test_splits']; labels=cfg['data']['labels']
    for entry in progress(entries,cfg,desc='Collect measured research tables',unit='run'):
        if entry['id'] not in finished:
            annotated_entries.append({**entry,'regime':entry.get('regime',_regime(cfg)),'family':entry.get('family',plan.get('preset','main'))})
            if plan.get('preset')=='sensitivity' or entry.get('family')=='sensitivity':
                collected['sensitivity_summary'].append({'variant':entry['variant'],'run_name':entry['id'],'seed':entry['seed'],
                    'status':'pending_or_failed','overrides':json.dumps(entry['overrides'],sort_keys=True)})
            continue
        run=Path(entry['run_dir']); evaluation=run/cfg['evaluation']['output_subdir']
        directory=evaluation/settings['output_subdir']
        saved=yaml.safe_load((evaluation/'evaluation_config.yaml').read_text(encoding='utf8'))
        if saved['project']['seed']!=entry['seed'] or saved['project']['run_name']!=entry['id'] or saved['data']!=cfg['data']:
            raise ValueError('Measured run configuration differs from registered research identity')
        identity={'variant':entry['variant'],'regime':_regime(saved),'seed':entry['seed'],'run_name':entry['id'],
            'family':entry.get('family',plan.get('preset','main'))}
        annotated_entries.append({**entry,**identity,'status':'complete'})
        by_split={row['split']:row for row in summary_rows if row['run_name']==entry['id']}
        annotated_summary.extend({**row,**identity} for row in by_split.values())
        effects=_csv(directory/'adaptation_effectiveness.csv')
        for kind in collected:
            if kind=='sensitivity_summary':continue
            artifact=directory/(kind+'.csv')
            if artifact.is_file():collected[kind].extend({**row,**identity} for row in _csv(artifact))
        profile=evaluation/'inference_profile.yaml'
        if profile.is_file():
            value=yaml.safe_load(profile.read_text(encoding='utf8'))
            collected['profiling'].append({'variant':entry['variant'],'run_name':entry['id'],'seed':entry['seed'],
                'checkpoint_sha256':by_split[splits[0]]['checkpoint_sha256'],'condition':'end_to_end_clean',**value})
        for split,row in by_split.items() if identity['family']=='sensitivity' else []:
            effect=next((item for item in effects if item.get('split')==split and item.get('condition')=='full'),{})
            collected['sensitivity_summary'].append({**identity,
                'split':split,'status':'measured','overrides':json.dumps(entry['overrides'],sort_keys=True),
                'checkpoint_sha256':row['checkpoint_sha256'],'threshold':row['threshold'],
                'accuracy':row['accuracy'],'macro_f1':row['macro_f1'],
                'net_gain_pp':effect.get('net_gain_pp'),'harmful_fraction':float(effect['correct_to_wrong_pct'])/100 if effect else None})
        predictions=_predictions(run,cfg['evaluation']['output_subdir'],splits)
        samples=[row for row in _csv(directory/'per_sample_predictions.csv') if row.get('condition')=='full']
        candidates.append(({**entry,**identity},predictions,samples))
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
        references_by_seed={};missing_references=[]
        for entry,predictions,samples in candidates:
            seed=entry['seed'] if settings.get('reference_by_seed',False) else robust['reference_seed']
            key=seed,entry['regime']
            if key not in references_by_seed:references_by_seed[key]=_shared_references(cfg,settings,*key)
            references=references_by_seed[key]
            if references is None:
                missing_references.append({'seed':seed,'regime':entry['regime'],'status':'unexecuted'})
                continue
            ti={(row['split'],row['id']):row for row in references['text']}
            vi={(row['split'],row['id']):row for row in references['image']}
            subgroup_rows.extend({'variant':entry['variant'],'regime':entry['regime'],**row}
                for row in disagreement_rows(predictions,references['text'],references['image'],labels))
            records=[]; threshold=robust['reference_fusion_threshold']; edge=math.log(threshold/(1-threshold))
            for row in samples:
                pair=row['split'],row['id']; pt=float(ti[pair]['prob_1']);pv=float(vi[pair]['prob_1'])
                p=(pt+pv)/2; clipped=min(max(p,1e-15),1-1e-15);margin=math.log(clipped/(1-clipped))-edge
                model_edge=math.log(float(row['threshold'])/(1-float(row['threshold'])))
                own=float(row['logit_1'])-float(row['logit_0'])-model_edge
                sign=2*int(row['target'])-1
                records.append({**row,'base_prediction':int(p>=threshold),'base_confidence_margin':abs(margin),
                    'baseline_disagreement':abs(pt-pv),'delta_true_margin':sign*(own-margin)})
            if records:
                regions.extend({'variant':entry['variant'],'regime':entry['regime'],'region_protocol':'shared_reference_probability_mean',
                    'reference_seed':seed,'reference_threshold':threshold,**row}
                    for row in operating_region_rows(records,labels,robust['margin_edges'],robust['disagreement_edges']))
        reference_status=('waiting_for_declared_reference_predictions' if missing_references else
            'measured_shared_same_seed_references' if settings.get('reference_by_seed',False) else 'measured_shared_fixed_references')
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
    reporting=cfg.get('experiments',{}).get('scientific',{}).get('reporting',settings.get('reporting'))
    scientific=None
    if reporting and reporting.get('enabled',True):
        reporting=dict(reporting);reporting.pop('enabled',None);subdir=reporting.pop('output_subdir','scientific_tables')
        reporting['catalog_sha256']=plan['definition_sha256']
        if not isinstance(subdir,str) or Path(subdir).name!=subdir or subdir in ('.','..') or any(s in subdir for s in ('/','\\')):
            raise ValueError('Scientific reporting output_subdir must be a confined directory name')
        collected['dataset_statistics']=dataset
        statistics_file=destination/'seed_statistics.csv'
        collected['seed_statistics']=_csv(statistics_file) if statistics_file.is_file() else []
        scientific=write_scientific_tables(destination/subdir,summary_rows=annotated_summary,
            entries=annotated_entries,research_tables=collected,settings=reporting)
    result={'format_version':1,'plan_definition_sha256':plan['definition_sha256'],
        'plan_extension_sha256':plan.get('plan_extension_sha256'),'completed_runs':len(finished),'expected_runs':len(entries),
        'status':'complete' if len(finished)==len(entries) and reference_status!='waiting_for_declared_reference_predictions' else 'partial',
        'reference_status':reference_status,'settings':settings,'scientific_tables':scientific,
        'notes':['Weight-dependent evidence was sealed before checkpoint retirement.',
                 'Shared reference subsets are retrospective; labels never enter corruption, relation substitution or the solver.',
                 'Within-checkpoint regions and shared-reference regions have distinct baselines.',
                 'Exact pair hashes do not identify every article family or near-duplicate photograph.',
                 'No historical or published number is imported as a new measurement.']}
    dump_yaml(destination/'research_tables_manifest.yaml',result)
    return result


def write_scientific_family_tables(root,cfg,family_manifest):
    """Join verified family artifacts; repeated Full evidence is counted once.

    Post-checkpoint families reuse the same trained run. Their evaluation IDs
    differ, but the retained checkpoint, thresholds, inputs and predictions must
    agree wherever observations overlap. Missing families stay unexecuted.
    """
    from ..engine.adaptation_metrics import adaptation_utility
    from ..engine.research_artifacts import verify_research
    reporting=dict(cfg['experiments']['scientific']['reporting'])
    if reporting.pop('enabled',True) is not True:return None
    subdir=reporting.pop('output_subdir','scientific_tables')
    if not isinstance(subdir,str) or Path(subdir).name!=subdir or subdir in ('.','..') or '/' in subdir or '\\' in subdir:
        raise ValueError('Scientific output_subdir must remain confined to the registered root')
    if family_manifest.get('dataset')!=cfg['data']['dataset'] or not isinstance(family_manifest.get('families'),dict):
        raise ValueError('Scientific family manifest dataset/structure differs from the configured benchmark')
    artifacts={key:[] for key in ('per_sample_predictions','geometry_diagnostics','intervention_diagnostics',
        'adaptation_strata','adaptation_effectiveness','solver_sweep','profiling','sensitivity_summary','dataset_statistics','seed_statistics','family_status')}
    summary_index={};entry_index={};row_indices={name:{} for name in artifacts};dataset_index={}
    def merge(index,key,row,ignore=()):
        if key not in index:index[key]=dict(row);return
        previous=index[key]
        ignored={'evaluation_id','family','run_name','run_id',*ignore}
        for field,value in row.items():
            if field in ignored or value in (None,'') or previous.get(field) in (None,''):continue
            if str(previous[field])!=str(value):
                raise ValueError(f'Repeated scientific evidence disagrees in {field}: {key}')
        for field,value in row.items():
            if previous.get(field) in (None,''):previous[field]=value
    for family,record in progress(family_manifest['families'].items(),cfg,desc='Collect registered scientific families',unit='family'):
        artifacts['family_status'].append({'family':family,'status':record.get('status','unexecuted')})
        for entry in record.get('runs',[]):
            regime=entry.get('regime',record.get('regime','fine_tuned'));run=entry.get('run_id',entry.get('id'))
            # Separate independently trained suites with the same display name;
            # post-checkpoint families retain the original training directory.
            scientific_id=(str(Path(entry['run_dir']).resolve()) if entry.get('run_dir') else
                str(Path(root)/'unexecuted'/family/str(run)))
            identity={'run_id':scientific_id,'run_name':run,'variant':entry['variant'],'seed':entry['seed'],'regime':regime,'family':family}
            key=regime,scientific_id
            planned={**entry,**identity,'status':entry.get('status','unexecuted')}
            if key not in entry_index:entry_index[key]=planned
            if entry.get('status')!='complete':continue
            destination=Path(entry['evaluation_dir'])
            manifest=yaml.safe_load((destination/'evaluation_manifest.yaml').read_text(encoding='utf8'))
            saved=yaml.safe_load((destination/'evaluation_config.yaml').read_text(encoding='utf8'))
            if (manifest.get('status')!='complete' or manifest['identity'].get('checkpoint_kind')!='best'
                    or manifest['identity'].get('threshold_source')!='validation' or saved['project']['seed']!=entry['seed']
                    or saved['project']['run_name']!=run or saved['data']!=cfg['data'] or _regime(saved)!=regime):
                raise ValueError('Scientific family artifact differs from its selected run/seed/regime/protocol')
            verify_research(destination,saved,manifest['identity'],manifest['test_fingerprints'])
            entry_index[key]['status']='complete'
            directory=destination/saved['evaluation']['research']['output_subdir']
            current=_csv(destination/'summary.csv')
            for row in current:
                if (row.get('checkpoint_sha256')!=manifest['identity']['checkpoint_sha256']
                        or float(row['threshold'])!=float(manifest['identity']['threshold'])):
                    raise ValueError('Scientific summary differs from its selected checkpoint identity')
                merge(summary_index,(*key,row['split']),{**row,**identity},ignore=('test_loss',))
                split=row['split'];dataset_index.setdefault(split,{'dataset':cfg['data']['dataset'],
                    'data_protocol':cfg['data'].get('split_protocol','official'),'split':split,
                    'samples':row.get('samples',manifest['test_fingerprints'][split]['samples']),
                    'class_0_support':row['class_0_support'],'class_1_support':row['class_1_support'],
                    'source':'completed_selected_checkpoint_test_summary'})
            for split,bound in manifest.get('train_validation_fingerprints',{}).items():
                if split in dataset_index:continue
                source=dataset_path(cfg,str(dataset_path(cfg,cfg['data']['prepared_dir'])/f'{split}.jsonl'),f'{split} table manifest')
                rows=read_jsonl(source)
                if len(rows)!=bound['records']:raise ValueError('Dataset table membership differs from registered checkpoint')
                if saved['project'].get('scientific_framework',False):
                    from ..engine.evaluation import records_identity
                    measured=records_identity(rows,cfg,split)
                    if measured['sha256']!=bound['sha256']:
                        raise ValueError('Dataset table source bytes differ from registered checkpoint')
                counts=Counter(item['label'] for item in rows)
                dataset_index[split]={'dataset':cfg['data']['dataset'],'data_protocol':cfg['data'].get('split_protocol','official'),
                    'split':split,'samples':len(rows),'class_0_support':counts[0],'class_1_support':counts[1],
                    'records_images_sha256':bound['sha256'],'source':'retained_checkpoint_membership_and_normalized_labels'}
            loaded={}
            for name in ('per_sample_predictions','geometry_diagnostics','intervention_diagnostics','adaptation_strata','adaptation_effectiveness','solver_sweep','profiling'):
                path=directory/(name+'.csv')
                loaded[name]=[{**row,**identity} for row in _csv(path)] if path.is_file() else []
                for row in loaded[name]:
                    sample=row.get('sample_id',row.get('id',''))
                    rowkey=(*key,row.get('split'),row.get('condition','full'),sample,row.get('dimension'),row.get('stratum'))
                    merge(row_indices[name],rowkey,row,ignore=('latency_ms_per_sample','peak_vram_gib','profile_elapsed_seconds'))
            if family=='sensitivity':
                for row in current:
                    samples=[item for item in loaded['per_sample_predictions'] if item['split']==row['split'] and item.get('condition','full')=='full']
                    utility=adaptation_utility(samples,cfg['model']['num_classes'])
                    artifacts['sensitivity_summary'].append({**identity,'split':row['split'],'status':'measured',
                        'overrides':json.dumps(entry.get('overrides',{}),sort_keys=True),
                        'checkpoint_sha256':row['checkpoint_sha256'],'accuracy':row['accuracy'],'macro_f1':row['macro_f1'],
                        'net_gain_pp':utility['net_gain'],'harmful_fraction':utility['harmful_rate']/100 if utility['harmful_rate'] is not None else None})
    for name,index in row_indices.items():
        if index:artifacts[name]=list(index.values())
    artifacts['dataset_statistics']=list(dataset_index.values())
    summary=list(summary_index.values())
    sensitivity=family_manifest['families'].get('sensitivity',{})
    reference=sensitivity.get('shared_reference')
    if reference and artifacts['sensitivity_summary']:
        reference=str(Path(reference).resolve())
        for row in summary:
            if row['run_id']!=reference or row['variant']!='full':continue
            samples=[item for item in artifacts['per_sample_predictions'] if item['run_id']==reference and
                item['split']==row['split'] and item.get('condition','full')=='full']
            utility=adaptation_utility(samples,cfg['model']['num_classes'])
            artifacts['sensitivity_summary'].append({**row,'family':'sensitivity','status':'measured',
                'overrides':'{}','shared_reference':True,'net_gain_pp':utility['net_gain'],
                'harmful_fraction':utility['harmful_rate']/100 if utility['harmful_rate'] is not None else None})
    statistics_settings=cfg['experiments']['research']['statistics']
    if statistics_settings['enabled']:
        for regime,family in sorted({(row['regime'],row['family']) for row in summary}):
            if family=='sensitivity':continue
            artifacts['seed_statistics'].extend({**row,'regime':regime,'family':family}
                for row in seed_contrasts([item for item in summary if item['regime']==regime and item['family']==family],statistics_settings))
        if artifacts['seed_statistics']:
            artifacts['family_status']=[row for row in artifacts['family_status'] if row['family']!='statistics']
            artifacts['family_status'].append({'family':'statistics','status':'complete'})
    return write_scientific_tables(Path(root)/subdir,summary_rows=summary,entries=list(entry_index.values()),
        research_tables=artifacts,settings=reporting)
