"""Load sealed research evidence without model construction or pickle loading."""
from __future__ import annotations

from collections import Counter,defaultdict
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml

from . import EvidenceBundle,EvidenceRecord,ExperimentKey
from ..utils.config import dataset_path,path_of,read_config
from ..utils.io import read_jsonl
from ..utils.runtime import progress
from ..engine.research_artifacts import digest,verify_research
from ..engine.adaptation_metrics import adaptation_utility,standardize_sample_record


def _yaml(path):
    if path.is_symlink() or not path.is_file():raise ValueError(f'Evidence must be a regular YAML file: {path}')
    value=yaml.safe_load(path.read_text(encoding='utf8'))
    if not isinstance(value,dict):raise ValueError(f'Evidence must be a YAML mapping: {path}')
    return value


def _csv(path):
    if path.is_symlink() or not path.is_file():raise ValueError(f'Evidence must be a regular CSV file: {path}')
    with path.open(encoding='utf-8-sig',newline='') as handle:
        reader=csv.DictReader(handle);rows=list(reader);fields=reader.fieldnames
    if not fields or len(set(fields))!=len(fields) or any(None in row or None in row.values() for row in rows):
        raise ValueError(f'Malformed evidence CSV: {path}')
    return rows


def _hash(path,cache):
    if path.is_symlink() or not path.is_file():raise ValueError(f'Evidence must be a regular file: {path}')
    state=path.stat();key=(str(path.resolve()),state.st_size,state.st_mtime_ns)
    if key not in cache:
        checksum=hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda:handle.read(1024*1024),b''):checksum.update(block)
        if path.stat().st_mtime_ns!=state.st_mtime_ns:raise RuntimeError('Evidence changed while being hashed')
        cache[key]=checksum.hexdigest()
    return cache[key]


def _number(value):
    if value in (None,''):return None
    if isinstance(value,str) and value in ('True','False'):return value=='True'
    try:number=float(value)
    except (TypeError,ValueError):return value
    if not math.isfinite(number):raise ValueError('Nonfinite number in measured evidence')
    return number


def mechanism_version(cfg):
    explicit=cfg['project'].get('mechanism_version')
    if explicit:return explicit,'declared_project_mechanism_version'
    if cfg['project'].get('scientific_framework'):
        return 'reliability_anchor_drift','task2_registered_scientific_study'
    if not cfg['geometry'].get('reliability',{}).get('enabled',False) and cfg['geometry'].get('preservation_mode','legacy_mean')=='legacy_mean':
        return 'symmetric_legacy','archived_symmetric_configuration'
    return 'unregistered_reliability','unregistered_configuration_not_relabelled_as_current_study'


def _dataset_rows(cfg,bundle,cache):
    """Actual prepared counts, with original/protocol-input counts kept distinct."""
    root=dataset_path(cfg,cfg['data']['prepared_dir']);reports={}
    for filename in ('integrity_report.yaml','cleaning_report.yaml','preparation_config.yaml'):
        path=root/filename
        if path.is_file():
            reports[filename]=_yaml(path)
            bundle.sources.append({'kind':'dataset_report','path':str(path),'sha256':_hash(path,cache)})
    clean=reports.get('cleaning_report.yaml')
    preparation=reports.get('preparation_config.yaml')
    if preparation and preparation.get('data')!=cfg['data']:
        raise ValueError('Paper dataset preparation snapshot differs from the declared protocol')
    if clean and (clean.get('status')!='complete' or clean.get('data_protocol')!=cfg['data'].get('split_protocol','official')):
        raise ValueError('Dataset cleaning report is incomplete or belongs to another protocol')
    if clean:
        from ..data.cleaning import validate_clean_preparation
        validate_clean_preparation(cfg)
    for split in progress(cfg['data']['required_splits'],cfg,desc='Read paper dataset counts',unit='split'):
        path=root/f'{split}.jsonl'
        row={'dataset':cfg['data']['dataset'],'data_protocol':cfg['data'].get('split_protocol','official'),
             'split':split,'labels':list(cfg['data']['labels']),'original_count':None,'retained_count':None,
             'original_class_counts':None,'retained_class_counts':None,'split_overlaps':None}
        if not path.is_file():
            row.update(status='unexecuted_missing_prepared_manifest',samples=None)
        else:
            records=read_jsonl(path);counts=Counter(record['label'] for record in records)
            if not records or len({record.get('id') for record in records})!=len(records):
                raise ValueError(f'Empty or duplicate-ID prepared manifest in dataset table: {split}')
            if any(type(record.get('label')) is not int or not 0<=record['label']<len(cfg['data']['labels']) or record.get('split')!=split for record in records):
                raise ValueError(f'Invalid prepared labels/membership in dataset table: {split}')
            row.update(status='measured',samples=len(records),retained_count=len(records),
                retained_class_counts={index:counts[index] for index in range(len(cfg['data']['labels']))},
                manifest_sha256=_hash(path,cache))
            row.update({f'class_{index}_support':counts[index] for index in range(len(cfg['data']['labels']))})
            if clean:
                validate_clean_preparation(cfg,rows=records,split=split)
                if len(records)!=clean['retained_counts'][split]:raise ValueError('Retained dataset count differs from cleaning report')
                row.update(original_count=clean['input_counts'][split],original_class_counts=clean['input_class_counts'][split],
                    excluded_count=clean['excluded_counts'][split],original_count_definition='input_to_declared_original_original_cleaning_protocol',
                    split_overlaps={'input_cross_split_pair_groups':len(clean['cross_split_groups']),
                        'excluded_from_this_split':clean['excluded_counts'][split],
                        'clean_report_sha256':_hash(root/'cleaning_report.yaml',cache)})
            elif cfg['data'].get('split_protocol','official')=='official' and cfg['data']['max_samples_per_split'] is None and 'preparation_config.yaml' in reports:
                row.update(original_count=len(records),original_class_counts=row['retained_class_counts'],excluded_count=0,
                    original_count_definition='published_prepared_official_membership_without_exclusion')
            if 'integrity_report.yaml' in reports:
                if reports['integrity_report.yaml'].get('split_samples',{}).get(split)!=len(records):
                    raise ValueError('Dataset integrity-report count differs from prepared membership')
                row['integrity_report']=reports['integrity_report.yaml']
                row['split_overlaps']={**(row['split_overlaps'] or {}),
                    'integrity_report_sha256':_hash(root/'integrity_report.yaml',cache),
                    'documented_test_pair_overlaps':reports['integrity_report.yaml']['documented_test_pair_overlaps']}
        bundle.dataset_statistics.append(row)


def _validate_variant(saved,expected,cfg,family,entry):
    """Bind a method label to its registered, actually saved head semantics."""
    method=entry.get('variant');overrides=entry.get('overrides')
    if saved['project'].get('variant')!=method or not isinstance(overrides,dict):
        raise ValueError('Paper variant attribution differs from the saved training configuration')
    definitions=cfg['experiments']['variants']
    if family=='sensitivity':
        from ..experiments.scientific import sensitivity_choices
        definitions=dict(sensitivity_choices(expected,cfg['experiments']['scientific']))
    if method not in definitions:raise ValueError('Paper variant is not registered in its experiment family')
    declared=copy.deepcopy(definitions[method])
    if method=='capacity_matched_mlp':
        # The controller resolves this width from measured head capacity. The
        # resolved scalar and actual parameter counts, rather than stale YAML
        # width, describe the trained control. Other overrides remain fixed.
        width=overrides.get('model.fusion_hidden_dim')
        if type(width) is not int or width<1:raise ValueError('Invalid resolved capacity-control width')
        declared['model.fusion_hidden_dim']=width
    if overrides!=declared:
        raise ValueError('Paper variant overrides differ from the registered architecture')
    from ..experiments.design import apply_base_overrides
    candidate=apply_base_overrides(expected,overrides)
    runtime_model_fields={'cache_dir','local_files_only'}
    model=lambda value:{key:item for key,item in value['model'].items() if key not in runtime_model_fields}
    if (model(saved)!=model(candidate) or saved['geometry']!=candidate['geometry'] or
            saved['training'].get('auxiliary_losses')!=candidate['training'].get('auxiliary_losses')):
        raise ValueError('Paper registered variant differs from its saved model, geometry or auxiliary objective')


def _verify_selected_checkpoint(run,saved,manifest,cache):
    checkpoint=run/'best.pt';identity=manifest['identity']
    if checkpoint.is_file():
        if _hash(checkpoint,cache)!=identity['checkpoint_sha256']:raise ValueError('Paper checkpoint SHA256 changed')
        return 'retained'
    from ..experiments.retention import verify_archived_result
    receipt=verify_archived_result(run,saved,{'config':saved,'manifest':manifest})
    if receipt is None:raise ValueError('Scientific reporting requires the selected checkpoint or a verified retirement receipt')
    return 'retired_with_verified_receipt'


def _evaluation_records(destination,cfg,family,entry,settings,cache,bundle):
    from .statistics import probability_metrics
    saved=_yaml(destination/'evaluation_config.yaml');manifest=_yaml(destination/'evaluation_manifest.yaml')
    identity=manifest['identity']
    if (manifest.get('status')!='complete' or identity.get('checkpoint_kind')!='best' or
            identity.get('threshold_source')!='validation' or saved['data']!=cfg['data'] or
            identity.get('dataset')!=cfg['data']['dataset'] or int(identity['seed'])!=int(entry['seed'])):
        raise ValueError('Paper evidence does not match a complete validation-selected run')
    if identity.get('run_name')!=entry.get('run_id',entry.get('id')) or saved['project']['run_name']!=identity['run_name']:
        raise ValueError('Paper evaluation belongs to a different registered training run')
    regime=identity['regime'];declared=cfg['experiments']['scientific']['regimes'].get(regime)
    if declared is None:raise ValueError('Paper evidence uses an unregistered encoder regime')
    expected=copy.deepcopy(cfg);expected['model'].update(declared['model_overrides'])
    expected['project']['encoder_regime']=regime
    from ..experiments.protocol import scientific_contract
    if scientific_contract(saved)!=scientific_contract(expected):
        raise ValueError('Paper evidence differs from its registered encoder, preprocessing or training/selection budget')
    if identity.get('variant')!=entry.get('variant'):
        raise ValueError('Paper variant attribution differs from the evaluation identity')
    _validate_variant(saved,expected,cfg,family,entry)
    version,version_source=mechanism_version(saved)
    if version not in settings['allowed_mechanism_versions']:
        raise ValueError(f'Paper evidence mechanism {version!r} is outside the declared study')
    if identity.get('mechanism_version',version)!=version:raise ValueError('Evaluation mechanism attribution differs from its configuration')
    research=verify_research(destination,saved,identity,manifest['test_fingerprints'])
    run=Path(entry['run_dir']).resolve();checkpoint=run/'best.pt'
    checkpoint_availability=_verify_selected_checkpoint(run,saved,manifest,cache)
    root=destination/saved['evaluation']['research']['output_subdir']
    summary={row['split']:row for row in _csv(destination/'summary.csv')}
    observations=_csv(root/'per_sample_predictions.csv');grouped=defaultdict(list)
    extra={};strata=defaultdict(list)
    for filename in ('solver_sweep.csv','intervention_diagnostics.csv','adaptation_effectiveness.csv'):
        for row in _csv(root/filename) if (root/filename).is_file() else []:
            if row.get('split') and row.get('condition'):
                extra.setdefault((row['split'],row['condition']),{}).update({key:_number(value) for key,value in row.items() if key not in identity})
    if (root/'adaptation_strata.csv').is_file():
        for row in _csv(root/'adaptation_strata.csv'):
            if row.get('split') and row.get('condition'):
                strata[row['split'],row['condition']].append({key:_number(value) for key,value in row.items()})
    for raw in observations:
        if raw.get('target') in (None,'') or raw.get('split') not in saved['data']['test_splits']:raise ValueError('Missing paper sample label or official test split')
        row=standardize_sample_record(raw,saved['model']['num_classes'],variant=entry['variant'],regime=identity['regime'])
        grouped[row['split'],row.get('condition','full')].append(row)
    protocol=identity.get('comparison_id') or digest({'data':saved['data'],'encoders':saved['model'],
        'training':saved['training'],'source':manifest['training_versions'].get('source_sha256')})
    for (split,condition),samples in sorted(grouped.items()):
        full=summary[split]
        for field in ('checkpoint_sha256','threshold_source','seed'):
            if str(full[field])!=str(identity[field]):raise ValueError(f'Paper summary attribution differs in {field}')
        threshold=float(identity['threshold'])
        probabilities=np.asarray([[row[f'prob_{index}'] for index in range(saved['model']['num_classes'])] for row in samples],dtype=np.float64)
        metrics=probability_metrics([row['target'] for row in samples],probabilities,threshold=threshold)
        utility=adaptation_utility(samples,saved['model']['num_classes'])
        metrics.update({key:value for key,value in utility.items() if key!='status'})
        metrics['adaptation_status']=utility['status']
        metrics.update({key:_number(value) for key,value in full.items() if key.startswith('parameters_')})
        if condition=='full':
            for key in ('accuracy','macro_f1','weighted_f1','roc_auc'):
                if full.get(key) not in (None,'') and metrics.get(key) is not None and not math.isclose(float(full[key]),metrics[key],
                        rel_tol=settings['consistency_rtol'],abs_tol=settings['consistency_atol']):
                    raise ValueError(f'Paper full probabilities disagree with measured summary {key}')
        diagnostics=extra.get((split,condition),{})
        diagnostics['adaptation_strata']=strata.get((split,condition),[])
        for name in ('reliability_t','reliability_v','base_margin_t','base_margin_v','adapted_margin_t','adapted_margin_v',
                     'text_displacement','vision_displacement','preservation_violation','projected_residual',
                     'initial_objective','final_objective','constraint_violation'):
            values=[float(row[name]) for row in samples if row.get(name) is not None]
            diagnostics.setdefault(name,float(np.mean(values)) if values else None)
        classes=saved['model']['num_classes']
        if all(all(row.get(f'{prefix}{index}') not in (None,'') for index in range(classes))
               for row in samples for prefix in ('base_logit_','logit_')):
            before=np.asarray([[float(row[f'base_logit_{index}']) for index in range(classes)] for row in samples])
            after=np.asarray([[float(row[f'logit_{index}']) for index in range(classes)] for row in samples])
            diagnostics['argmax_changes_pct']=100.*float(np.mean(before.argmax(1)!=after.argmax(1)))
        else:diagnostics['argmax_changes_pct']=None
        for side in ('t','v'):
            qualified=[row for row in samples if row.get(f'reliability_{side}') is not None and
                row.get(f'base_margin_{side}') is not None and row.get(f'adapted_margin_{side}') is not None and
                float(row[f'reliability_{side}'])>=settings['high_confidence_threshold'] and float(row[f'base_margin_{side}'])>0]
            diagnostics[f'high_confidence_margin_sign_preserved_{side}']=(float(np.mean(
                [float(row[f'adapted_margin_{side}'])>0 for row in qualified])) if qualified else None)
            diagnostics[f'high_confidence_margin_support_{side}']=len(qualified)
        diagnostics['high_confidence_margin_rule']='positive base margin remains strictly positive'
        solver_budget=int(condition.removeprefix('solver_')) if condition.startswith('solver_') and condition.removeprefix('solver_').isdigit() else None
        key=ExperimentKey(cfg['data']['dataset'],entry['variant'],identity['regime'],version,int(entry['seed']),split,
                          identity['checkpoint_sha256'],condition,solver_budget,protocol)
        provenance={'data_protocol':identity['data_protocol'],'family':family,'run_id':identity['run_name'],
            'source_id':str(destination),'evaluation_id':identity['evaluation_id'],'checkpoint':str(checkpoint),
            'checkpoint_availability':checkpoint_availability,
            'checkpoint_epoch':identity['checkpoint_epoch'],'checkpoint_sha256':identity['checkpoint_sha256'],
            'threshold':threshold,'decision_threshold':threshold,'threshold_source':'validation',
            'labels':list(saved['data']['labels']),'seed':int(entry['seed']),'seed_cohort':identity.get('seed_cohort'),
            'mechanism_version_source':version_source,'data_fingerprints':manifest['test_fingerprints'],
            'train_validation_fingerprints':manifest['train_validation_fingerprints'],
            'source_sha256':manifest['training_versions']['source_sha256'],
            'config_sha256':digest(saved),'research_manifest_sha256':research['definition_sha256'],
            'config':{key:saved[key] for key in ('model','geometry','training')},'overrides':entry.get('overrides',{}),
            'components':{},
            'evidence_type':'measured','status':'measured'}
        bundle.records.append(EvidenceRecord(key,metrics,provenance,tuple(samples),diagnostics))
    bundle.sources.append({'kind':'evaluation','path':str(destination),'config_sha256':digest(saved),
        'evaluation_manifest_sha256':_hash(destination/'evaluation_manifest.yaml',cache),
        'checkpoint_sha256':identity['checkpoint_sha256'],'research_manifest_sha256':research['definition_sha256']})


def load_evidence(config_path_or_cfg,*,strict=True):
    cfg=read_config(str(config_path_or_cfg)) if not isinstance(config_path_or_cfg,dict) else config_path_or_cfg
    settings=cfg['paper_reporting'];bundle=EvidenceBundle();cache={};seen=set()
    if type(strict) is not bool:raise ValueError('Reporting strict must be boolean')
    if not settings['source_configs']:raise ValueError('Paper reporting needs explicit source_configs')
    for source in progress(settings['source_configs'],cfg,desc='Read registered paper evidence',unit='benchmark'):
        source_cfg=read_config(str(source));dataset=source_cfg['data']['dataset']
        if dataset not in ('mirage_news','mm_health'):raise ValueError('Paper sources must name the two declared benchmarks')
        _dataset_rows(source_cfg,bundle,cache)
        scientific=source_cfg.get('experiments',{}).get('scientific')
        if scientific is None:
            bundle.statuses.append({'dataset':dataset,'status':'blocked_missing_registered_study',
                'reason':'Archived loaders remain reproducible but unregistered results are not renamed as current experiments'})
            continue
        root=path_of(scientific['root_dir']);path=root/'scientific_family_manifest.yaml'
        if not path.is_file():
            bundle.statuses.append({'dataset':dataset,'status':'blocked_missing_experiment_manifest','path':str(path)});continue
        manifest=_yaml(path);unsigned=dict(manifest);seal=unsigned.pop('definition_sha256',None)
        if seal!=digest(unsigned) or manifest.get('dataset')!=dataset:raise ValueError('Scientific family manifest checksum or dataset changed')
        # The physical manifest seal is checked above. Reporting bookkeeping is
        # a derived result, not measured evidence: hashing it would invalidate a
        # report immediately after its own statistics stage updates that file.
        # Preserve the logical input snapshot so older exports remain verifiable
        # after genuine experimental progress changes the live manifest.
        logical=copy.deepcopy(unsigned);logical['families'].pop('statistics',None)
        bundle.sources.append({'kind':'scientific_family_snapshot','path':str(path),
            'logical_sha256':digest(logical),'snapshot':logical})
        for family,record in progress(logical['families'].items(),source_cfg,desc=f'Normalize {dataset} experiments',unit='family'):
            if family not in scientific['families']:raise ValueError('Unknown registered experiment family in paper evidence')
            bundle.statuses.append({'dataset':dataset,'family':family,'status':record['status']})
            for entry in progress(record.get('runs',[]),source_cfg,
                    desc=f'Verify {dataset}/{family} runs',unit='run'):
                if entry.get('status')!='complete' or int(entry['seed']) not in set(settings['expected_seeds'])|{settings['matched_seed']}:continue
                destination=Path(entry['evaluation_dir']).resolve()
                if not destination.is_relative_to(Path(entry['run_dir']).resolve()):raise ValueError('Evaluation destination escaped its registered run')
                if destination in seen:continue
                seen.add(destination)
                old_records=len(bundle.records);old_sources=len(bundle.sources)
                try:_evaluation_records(destination,source_cfg,family,entry,settings,cache,bundle)
                except (ValueError,KeyError,OSError) as exc:
                    del bundle.records[old_records:];del bundle.sources[old_sources:]
                    if strict:raise
                    bundle.statuses.append({'dataset':dataset,'family':family,'run_id':entry['run_id'],'status':'failed_evidence_validation','error':str(exc)})
    # A repeated Full evaluation is a shared measurement, not another training seed.
    unique={}
    for record in bundle.records:
        old=unique.get(record.key)
        if old is not None:
            for key in ('accuracy','macro_f1','roc_auc','base_accuracy','base_macro_f1'):
                if old.metrics.get(key)!=record.metrics.get(key):raise ValueError('Repeated fixed-checkpoint evidence disagrees')
            fields=('sample_id','target','prediction','adapted_prediction','base_prediction','group_pair_sha256',
                'prob_0','prob_1','base_prob_0','base_prob_1','decision_threshold')
            paired=lambda rows:{row['sample_id']:tuple(row.get(key) for key in fields) for row in rows}
            if paired(old.samples)!=paired(record.samples):raise ValueError('Repeated fixed-checkpoint samples differ')
            diagnostics={**old.diagnostics,**record.diagnostics}
            record=EvidenceRecord(record.key,old.metrics,old.provenance,old.samples,diagnostics)
        unique[record.key]=record
    bundle.records=list(unique.values())
    if settings['include_published']:
        path=path_of(settings['publication_references']);references=_yaml(path);checksum=_hash(path,cache)
        if references.get('schema_version')!=1:raise ValueError('Unknown published-reference schema')
        for row in references['rows']:
            if row.get('evidence_type')!='published' or row.get('status')!='published_reference':raise ValueError('Published reference is not labelled as external evidence')
            source=references['sources'][row['source_id']]
            bundle.published.append({**source,**row,'source_url':source['url'],
                'source_table':source['table'],'data_protocol':source['protocol'],'reference_file_sha256':checksum})
        bundle.sources.append({'kind':'published_references','path':str(path),'sha256':checksum})
    return bundle
