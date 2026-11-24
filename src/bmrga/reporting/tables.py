"""Paper tables from one normalized, checkpoint-attributed experimental model.

All calculations retain score units in [0,1]. Percent and percentage-point fields
are explicitly named. Presentation rounding belongs to :mod:`export` only.
Published reference rows never participate in paired experimental statistics.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json
import math
import statistics

from ..engine.adaptation_metrics import adaptation_utility
from ..engine.interventions import MODES
from .statistics import aggregate_metric,paired_seed_comparison,holm_adjust


TABLE_IDS=tuple(f'T{index}' for index in range(1,9))+tuple(f'S{index}' for index in range(1,5))
TITLES={
    'T1':'Dataset statistics and integrity',
    'T2':'MiRAGeNews benchmark comparison',
    'T3':'Independently trained MM-Health comparison',
    'T4':'Backbone regimes and measured capacity',
    'T5':'Independently retrained mechanism ablations',
    'T6':'Within-checkpoint adaptation effectiveness',
    'T7':'Fixed-checkpoint inference interventions',
    'T8':'Generator robustness at matched seed 42',
    'S1':'Paired training-seed statistical comparisons',
    'S2':'Numerical optimization and measured profiling',
    'S3':'Independently retrained hyperparameter sensitivity',
    'S4':'Measured geometric behavior and reliability strata',
}
_METRICS=('accuracy','macro_f1','weighted_f1','positive_f1','negative_f1',
    'class_0_f1_score','class_1_f1_score','roc_auc','pr_auc')
_PARAMS=('parameters_total','parameters_trainable','parameters_encoders',
    'parameters_projections','parameters_head','parameters_head_trainable')


def _number(value):
    if value in (None,''):return None
    if isinstance(value,bool):return float(value)
    result=float(value)
    if not math.isfinite(result):raise ValueError('Paper artifacts contain a nonfinite numeric value')
    return result


def _json(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False)


def _group_key(record):
    key=record.key
    return (key.dataset,key.method,key.encoder_regime,key.mechanism_version,
        key.protocol_sha256,key.intervention,key.solver_budget)


def _display(method,table):
    if method!='full':return method
    return 'BMRGA-Net (Ours)' if table in ('T2','T3') else 'BMRGA-Net (Default)' if table=='S3' else 'BMRGA-Net (Full)'


def _scope_splits(records,settings):
    names=sorted({record.key.split for record in records})
    result={name:[name] for name in names}
    if records[0].key.dataset=='mirage_news':result['ood_mean']=list(settings['ood_splits'])
    return result


def _complete(records,splits):
    by_seed=defaultdict(set)
    for record in records:
        if record.key.split in splits:by_seed[record.key.seed].add(record.key.split)
    return sorted(seed for seed,seen in by_seed.items() if set(splits).issubset(seen))


def _metadata(records,scope,splits,settings,table):
    first=records[0];key=first.key;seeds=_complete(records,splits)
    chosen=[record for record in records if record.key.seed in seeds and record.key.split in splits]
    hashes={}
    for record in chosen:
        seed=str(record.key.seed)
        if seed in hashes and hashes[seed]!=record.key.checkpoint_sha256:
            raise ValueError('A seed-level scope mixes checkpoints across evaluation subsets')
        hashes[seed]=record.key.checkpoint_sha256
    protocols={record.provenance.get('data_protocol') for record in records}
    if len(protocols)!=1:raise ValueError('One paper comparison mixes data protocols')
    configurations=[]
    for record in records:
        config=record.provenance.get('config')
        if config:
            copied=json.loads(_json(config));model=copied.get('model',{})
            for transient in ('cache_dir','local_files_only'):model.pop(transient,None)
            training=copied.get('training',{})
            training.get('checkpoint',{}).pop('resume',None)
            # The reference is the paired Full run of this seed. Its path is
            # provenance, not a change of architecture or search budget.
            training.get('displacement_matching',{}).pop('reference_run',None)
            configurations.append(_json(copied))
    if len(set(configurations))>1:raise ValueError('One method/regime comparison changes architecture configuration across seeds')
    expected=list(settings['expected_seeds'])
    return {'dataset':key.dataset,'method':key.method,'display_name':_display(key.method,table),
        'encoder_regime':key.encoder_regime,'mechanism_version':key.mechanism_version,
        'protocol_sha256':key.protocol_sha256,'data_protocol':next(iter(protocols)),
        'scope':scope,'aggregation':'equal_ood_split_mean_then_seed_mean' if scope=='ood_mean' else 'single_split_then_seed_mean',
        'intervention':key.intervention,'solver_budget':key.solver_budget,
        'seed_ids':_json(seeds),'checkpoint_identities':_json(hashes),
        'completed_seeds':len(seeds),'expected_seeds':len(expected),
        'evidence_type':'measured','status':'measured' if set(seeds)==set(expected) else
            'measured_incomplete_seeds' if seeds else 'unexecuted_missing_required_splits'}


def _aggregate(records,metrics,settings,table):
    if 'multiseed_variants' in settings and records:
        methods={record.key.method for record in records}
        if len(methods)!=1:raise ValueError('One aggregate must contain exactly one method')
        if next(iter(methods)) not in settings['multiseed_variants']:
            settings={**settings,'expected_seeds':[settings['matched_seed']]}
    records=[record for record in records if record.key.seed in settings['expected_seeds']]
    if not records:return []
    result=[]
    for scope,splits in _scope_splits(records,settings).items():
        row=_metadata(records,scope,splits,settings,table)
        for metric in metrics:
            summary=aggregate_metric(records,metric,splits=splits,expected_seeds=settings['expected_seeds'],confidence=settings['confidence'])
            row[metric+'_mean']=summary['mean'];row[metric+'_sd']=summary['sample_sd']
            row[metric+'_n']=summary['completed_seeds']
        result.append(row)
    return result


def _with_metrics(record,metrics):return replace(record,metrics={**record.metrics,**metrics})


def _normalized(record):
    values={**record.diagnostics,**record.metrics}
    aliases={'positive_f1':('class_1_f1_score',),'negative_f1':('class_0_f1_score',),
        'parameters_projections':('parameters_projection','parameters_shared_projections'),
        'initial_objective':('objective_initial',),'final_objective':('objective_final',),
        'mean_projected_residual':('projected_residual',),
        'feasibility_violation':('constraint_violation',),
        'relative_optimality_gap':('relative_objective_gap_to_reference',),
        'reference_objective':('reference_mean_float64_objective',)}
    for target,sources in aliases.items():
        if values.get(target) in (None,''):
            values[target]=next((values[source] for source in sources if values.get(source) not in (None,'')),None)
    if values.get('class_1_f1_score') in (None,''):values['class_1_f1_score']=values.get('positive_f1')
    if values.get('class_0_f1_score') in (None,''):values['class_0_f1_score']=values.get('negative_f1')
    initial,final=_number(values.get('initial_objective')),_number(values.get('final_objective'))
    if initial is not None and final is not None:values['objective_reduction']=initial-final
    for name in _PARAMS:
        if values.get(name) in (None,''):values[name]=record.provenance.get(name)
    return _with_metrics(record,values)


def _utility(record):
    values={}
    if record.samples:
        labels=record.provenance.get('labels') or ['class_0','class_1']
        values=adaptation_utility(record.samples,len(labels))
    else:
        for name in ('base_accuracy','adapted_accuracy','base_macro_f1','adapted_macro_f1',
                'beneficial_rate','harmful_rate','net_gain','cc','cw','wc','ww'):
            values[name]=record.metrics.get(name)
        if values['adapted_accuracy'] is None:values['adapted_accuracy']=record.metrics.get('accuracy')
        if values['adapted_macro_f1'] is None:values['adapted_macro_f1']=record.metrics.get('macro_f1')
        if values['base_macro_f1'] is not None and values['adapted_macro_f1'] is not None:
            values['delta_macro_f1_pp']=100.*(_number(values['adapted_macro_f1'])-_number(values['base_macro_f1']))
    return _with_metrics(record,values)


def _components(record):
    supplied=record.provenance.get('components')
    config=record.provenance.get('config') or {}
    if supplied and not config.get('model'):
        return {'components':_json(supplied),'components_status':'retained_configuration',**supplied}
    model=config.get('model',{});geometry=config.get('geometry',{})
    if not model:return {'components':None,'components_status':'configuration_unavailable'}
    fusion=model.get('fusion_mode','bmrga');mode=model.get('geometry_mode')
    active=fusion=='bmrga';reliability=geometry.get('reliability',{})
    confidence=active and reliability.get('enabled',False)
    alignment=active and geometry.get('relation_mode','learned')!='disabled'
    values={'fusion_mode':fusion,'geometric_mode':mode if active else None,
        'joint_adaptation':alignment and mode not in ('static','no_joint','independent','conditional_gating',
            'text_to_vision','image_to_text','reliability_one_way'),
        'adaptation_direction':mode if mode in ('text_to_vision','image_to_text','reliability_one_way') else
            'independent_bidirectional' if mode=='independent' else
            'solver_free_bidirectional' if mode=='conditional_gating' else
            'none' if mode in ('static','no_joint') or not alignment else 'bidirectional',
        'solver_free_gating':active and mode=='conditional_gating',
        'reliability_enabled':confidence,
        'preservation_mode':geometry.get('preservation_mode','legacy_mean') if active else None,
        'preservation_disabled':mode=='no_preservation' if active else None,
        'relation_mode':geometry.get('relation_mode','learned') if active else None,
        'learned_relational_operator':active and mode not in ('static','no_joint','no_relation','conditional_gating') and geometry.get('relation_mode','learned')=='learned',
        'metric_rank':model.get('metric_rank') if active else None,
        'subprototypes_per_class':model.get('subprototypes_per_class') if active else None,
        'asymmetric_trust_regions':confidence and reliability.get('asymmetric_trust_regions',False),
        'reliability_proximal':confidence and reliability.get('reliability_proximal',False),
        'reliability_preservation':confidence and reliability.get('reliability_preservation',False),
        'reliability_alignment':confidence and reliability.get('reliability_alignment',False),
        'regularization_space':geometry.get('regularization_space','legacy') if active else None,
        'eta_base':config.get('training',{}).get('auxiliary_losses',{}).get('eta_base',0.),
        'eta_modality':config.get('training',{}).get('auxiliary_losses',{}).get('eta_modality',0.)}
    return {**values,'components':_json(values),'components_status':'retained_configuration'}


def _pending(table,bundle):
    return [{'status':'unexecuted','evidence_type':'not_measured','table':table,
        'reason':'Required attributed measurements are unavailable',
        'experiment_statuses':_json(bundle.statuses)}]


def _published_rows(bundle):
    rows=[]
    for reference in bundle.published:
        if reference.get('dataset')!='mirage_news':continue
        if reference.get('evidence_type','published')!='published' or not reference.get('source_url',reference.get('url')):
            raise ValueError('Published references require explicit primary-source attribution')
        metrics=reference.get('metrics',reference)
        rows.append({'dataset':'mirage_news','method':reference['method'],'display_name':reference['method'],
            'encoder_regime':reference.get('encoder_regime','published_FT'),
            'mechanism_version':'published_external','scope':reference.get('scope',reference.get('split')),
            'aggregation':'published_as_reported','evidence_type':'published','status':'published_reference',
            'completed_seeds':None,'expected_seeds':None,'seed_ids':None,'checkpoint_identities':None,
            'accuracy_mean':_number(metrics.get('accuracy')),'accuracy_sd':None,
            'positive_f1_mean':_number(metrics.get('positive_f1')),'positive_f1_sd':None,
            'source_url':reference.get('source_url',reference.get('url')),'source_id':reference.get('source_id'),
            'data_protocol':reference.get('data_protocol',reference.get('protocol')),
            'source_table':reference.get('source_table',reference.get('table')),
            'protocol_comparability':'published_original_protocol; not a matched retraining'})
    return rows


def _seed42(records,settings,table):
    selected=[record for record in records if record.key.seed==settings['matched_seed']]
    if not selected:return []
    local={**settings,'expected_seeds':[settings['matched_seed']]}
    rows=_aggregate(selected,(*_METRICS,'net_gain','harmful_rate'),local,table)
    for row in rows:
        row['seed']=settings['matched_seed'];row['is_default_configuration']=selected[0].key.method==settings['full_method']
        row['overrides']=_json(selected[0].provenance.get('overrides',{}))
        row['evaluation_kind']='structural_retraining' if row['overrides'] else 'shared_default_training_run'
    return rows


def _generator_rows(records,settings):
    if records[0].key.dataset!='mirage_news':return []
    selected=[record for record in records if record.key.seed==settings['matched_seed']]
    if not selected:return []
    local={**settings,'expected_seeds':[settings['matched_seed']]}
    row=_metadata(selected,'generator_comparison',list(settings['ood_splits']),local,'T8')
    row.update(seed=settings['matched_seed'],aggregation='generator_pair_means_single_seed')
    for generator,splits in settings['generator_splits'].items():
        for metric,label in (('macro_f1','MF1'),('positive_recall','fake_recall')):
            result=aggregate_metric(selected,metric,splits=splits,expected_seeds=[settings['matched_seed']],confidence=settings['confidence'])
            row[generator+'_'+label]=result['mean']
    dall,sdxl=row.get('DALL_E_MF1'),row.get('SDXL_MF1')
    row['worst_generator_mf1']=min(dall,sdxl) if dall is not None and sdxl is not None else None
    row['generator_gap']=abs(dall-sdxl) if dall is not None and sdxl is not None else None
    row['generator_gap_pp']=100.*row['generator_gap'] if row['generator_gap'] is not None else None
    return [row]


def _statistics(groups,settings):
    result=[];full=settings['full_method']
    primary=set(settings['primary_controls'])
    for identity,records in groups.items():
        dataset,method,regime,version,protocol,intervention,budget=identity
        if method!=full or intervention!='full' or budget is not None:continue
        scope='ood_mean' if dataset=='mirage_news' else 'test'
        splits=settings['ood_splits'] if dataset=='mirage_news' else ['test']
        base=aggregate_metric(records,'macro_f1',splits=splits,expected_seeds=settings['expected_seeds'],confidence=settings['confidence'])
        family=[]
        for control in settings['primary_controls']:
            matched=groups.get((dataset,control,regime,version,protocol,'full',None),[])
            other=aggregate_metric(matched,'macro_f1',splits=splits,expected_seeds=settings['expected_seeds'],confidence=settings['confidence']) if matched else {'seed_values':{}}
            comparison=paired_seed_comparison(base['seed_values'],other['seed_values'],expected_seeds=settings['expected_seeds'],confidence=settings['confidence'])
            family.append({'dataset':dataset,'method':full,'reference':full,'control':control,
                'encoder_regime':regime,'mechanism_version':version,'protocol_sha256':protocol,
                'scope':scope,'metric':'macro_f1','direction':'reference_minus_control',
                'aggregation':'paired_training_seed_differences_after_equal_split_mean',
                'reference_checkpoint_identities':_json(base.get('checkpoint_identities',{})),
                'control_checkpoint_identities':_json(other.get('checkpoint_identities',{})),
                'primary_family':control in primary,'evidence_type':'measured',**comparison})
        result.extend(holm_adjust(family,expected_controls=settings['primary_controls']))
    return result


def build_tables(bundle,settings):
    """Build all twelve tables, with incomplete states instead of fabricated scores."""
    required={'allowed_mechanism_versions','expected_seeds','ood_splits','generator_splits',
        'matched_seed','confidence','primary_controls','full_method','high_confidence_threshold'}
    if not required.issubset(settings):raise ValueError('paper_reporting lacks '+', '.join(sorted(required-set(settings))))
    if settings['matched_seed']!=42:raise ValueError('The prespecified generator/sensitivity reporting seed is 42')
    records=[_normalized(record) for record in bundle.records]
    seen=set()
    for record in records:
        if record.key in seen:raise ValueError('Normalized experimental identity is duplicated')
        seen.add(record.key)
        if record.key.mechanism_version not in settings['allowed_mechanism_versions']:
            raise ValueError('Historical and revised mechanisms cannot be silently mixed')
    groups=defaultdict(list)
    for record in records:groups[_group_key(record)].append(record)
    tables={table:[] for table in TABLE_IDS}
    for source in bundle.dataset_statistics:
        row=dict(source)
        row.setdefault('retained_count',row.get('samples'))
        row.setdefault('original_count',row.get('original_samples'))
        row.setdefault('status','measured' if row.get('retained_count') is not None else 'incomplete')
        row['original_count_status']='measured' if row.get('original_count') is not None else 'unavailable_not_inferred_from_retained_count'
        tables['T1'].append(row)
    full_index={(record.key.dataset,record.key.method,record.key.encoder_regime,record.key.mechanism_version,
        record.key.seed,record.key.split,record.key.checkpoint_sha256,record.key.protocol_sha256):record
        for record in records if record.key.intervention=='full' and record.key.solver_budget is None}
    for identity,group in sorted(groups.items(),key=lambda item:tuple(map(str,item[0]))):
        dataset,method,regime,version,protocol,intervention,budget=identity
        original=intervention=='full' and budget is None
        sensitivity=any(record.provenance.get('family')=='sensitivity' for record in group)
        if original and not sensitivity:
            table='T2' if dataset=='mirage_news' else 'T3'
            tables[table].extend(_aggregate(group,_METRICS,settings,table))
            tables['T4'].extend(_aggregate(group,(*_METRICS,*_PARAMS),settings,'T4'))
            components=_components(group[0])
            tables['T5'].extend({**row,**components,'comparison_kind':'independently_retrained'}
                for row in _aggregate(group,_METRICS,settings,'T5'))
            utility=[_utility(record) for record in group]
            if any(record.metrics.get('base_accuracy') is not None for record in utility):
                tables['T6'].extend(_aggregate(utility,('base_accuracy','adapted_accuracy','base_macro_f1',
                    'adapted_macro_f1','delta_macro_f1_pp','beneficial_rate','harmful_rate','net_gain'),settings,'T6'))
            tables['T8'].extend(_generator_rows(group,settings))
        if method==settings['full_method'] and intervention in MODES and budget is None:
            paired=[]
            for record in group:
                key=record.key
                baseline=full_index.get((dataset,method,regime,version,key.seed,key.split,key.checkpoint_sha256,protocol))
                row=_utility(record);values={}
                if baseline is not None:
                    left,right=_number(record.metrics.get('macro_f1')),_number(baseline.metrics.get('macro_f1'))
                    if left is not None and right is not None:values['delta_macro_f1_vs_full_pp']=100.*(left-right)
                paired.append(_with_metrics(row,values))
            tables['T7'].extend(_aggregate(paired,('accuracy','macro_f1','adapted_accuracy','adapted_macro_f1',
                'class_0_f1_score','class_1_f1_score','delta_macro_f1_vs_full_pp','delta_R','delta_b',
                'delta_weights_t','delta_weights_v','delta_logits','changed_predictions','changed_prediction_fraction_vs_full'),settings,'T7'))
        solver=budget is not None or intervention=='solver_reference' or any(record.provenance.get('family')=='solver' for record in group)
        if solver:
            tables['S2'].extend(_aggregate(group,('accuracy','macro_f1','initial_objective','final_objective',
                'objective_reduction','reference_objective','relative_optimality_gap','mean_projected_residual',
                'max_projected_residual','converged_fraction','feasibility_violation','latency_ms_per_sample','peak_vram_gib'),settings,'S2'))
        if original and (sensitivity or method==settings['full_method']):
            tables['S3'].extend(_seed42([_utility(record) for record in group],settings,'S3'))
        if original:
            tables['S4'].extend(_aggregate(group,('text_displacement','vision_displacement','preservation_violation',
                'constraint_violation','base_margin_t','base_margin_v','adapted_margin_t','adapted_margin_v',
                'argmax_changes_pct','high_confidence_margin_sign_preserved_t','high_confidence_margin_sign_preserved_v'),settings,'S4'))
            for record in group:
                for stratum in record.diagnostics.get('adaptation_strata',[]):
                    tables['S4'].append({**stratum,'dataset':dataset,'method':method,'encoder_regime':regime,
                        'mechanism_version':version,'seed':record.key.seed,'scope':record.key.split,
                        'protocol_sha256':protocol,'aggregation':'reliability_stratum_single_checkpoint',
                        'checkpoint_identities':_json({str(record.key.seed):record.key.checkpoint_sha256}),
                        'seed_ids':_json([record.key.seed]),'completed_seeds':1,'evidence_type':'measured',
                        'soft_preservation_and_hard_feasibility_are_distinct':True})
    tables['S1']=_statistics(groups,settings)
    if settings.get('include_published',True):tables['T2']=_published_rows(bundle)+tables['T2']
    for table in TABLE_IDS:
        if not tables[table]:tables[table]=_pending(table,bundle)
    return tables
