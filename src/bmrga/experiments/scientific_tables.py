"""T1--T8/S1--S4 from actual, provenance-validated experiment artifacts.

The caller supplies rows already checked by the suite/evaluation ledger. This
module never reads development DOCX numbers, invents missing scores, or treats
planned runs as measurements. Seed aggregation first averages required splits
within each seed. Missing artifacts and partial fields remain explicit.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

import yaml
from sklearn.metrics import f1_score

from ..engine.adaptation_metrics import adaptation_utility,generator_robustness
from ..utils.io import dump_yaml,write_csv
from ..engine.interventions import MODES


TABLE_FIELDS={
    'T1':('dataset','data_protocol','split','samples','class_0_support','class_1_support'),
    'T2':('variant','regime','scope','accuracy_mean','positive_f1_mean'),
    'T3':('variant','regime','scope','accuracy_mean','macro_f1_mean','class_0_f1_score_mean','class_1_f1_score_mean','roc_auc_mean'),
    'T4':('variant','regime','scope','parameters_total_mean','parameters_trainable_mean','parameters_head_mean','parameters_projection_mean','accuracy_mean','macro_f1_mean'),
    'T5':('variant','regime','scope','macro_f1_mean'),
    'T6':('variant','regime','scope','base_accuracy_mean','adapted_accuracy_mean','base_macro_f1_mean','adapted_macro_f1_mean','delta_macro_f1_pp_mean','beneficial_rate_mean','harmful_rate_mean','net_gain_mean'),
    'T7':('variant','regime','scope','condition','adapted_accuracy_mean','adapted_macro_f1_mean','delta_macro_f1_vs_full_pp_mean','class_0_f1_mean','class_1_f1_mean'),
    'T8':('variant','regime','seed','DALL_E_MF1','SDXL_MF1','DALL_E_fake_recall','SDXL_fake_recall','worst_generator_mf1','generator_gap_pp'),
    'S1':('reference','control','paired_seeds','delta_reference_minus_control','delta_sample_sd','ci_lower','ci_upper','p_paired_t','p_holm','effect_size_dz'),
    'S2':('variant','regime','scope','condition','macro_f1_mean','accuracy_mean','objective_initial_mean','objective_final_mean','objective_reduction_mean','objective_reduction_percent_mean','reference_mean_float64_objective_mean','relative_optimality_gap_mean','projected_residual_mean','max_projected_residual_mean','converged_fraction_mean','constraint_violation_mean','latency_ms_per_sample_mean','peak_vram_gib_mean'),
    'S3':('variant','regime','seed','scope','overrides','accuracy','macro_f1','net_gain_pp','harmful_fraction'),
    'S4':('variant','regime','scope','text_displacement_mean','vision_displacement_mean','preservation_violation_mean','argmax_changes_pct_mean','high_confidence_margin_sign_preserved_t_mean','high_confidence_margin_sign_preserved_v_mean'),
}


def _missing(value):
    return value is None or isinstance(value,str) and value==''


def _number(value):
    if _missing(value):return None
    if isinstance(value,bool):return float(value)
    try:result=float(value)
    except (TypeError,ValueError,OverflowError) as exc:raise ValueError('Scientific metric is not numeric') from exc
    if not math.isfinite(result):raise ValueError('Scientific metric must be finite')
    return result


def _run(row):return row.get('run_id') or row.get('run_name') or row.get('id')


def _reject_scenarios(rows):
    for row in rows:
        if any(str(row.get(key,'')).lower() in ('scenario','criterion','constructed','synthetic_benchmark')
               for key in ('evidence','measurement_type','provenance_type')):
            raise ValueError('Development scenarios/criteria are not measured experiment artifacts')


def _annotate(rows,entries):
    index=defaultdict(list)
    for entry in entries:index[_run(entry)].append(entry)
    result=[]
    for original in rows:
        row=dict(original);candidates=index.get(_run(row),[])
        if row.get('regime'):
            candidates=[item for item in candidates if item.get('regime','fine_tuned')==row['regime']]
        if len(candidates)>1:raise ValueError('Scientific artifact lacks an unambiguous run/regime identity')
        entry=candidates[0] if candidates else {}
        row['run_id']=_run(row);row['variant']=row.get('variant') or entry.get('variant')
        row['regime']=row.get('regime') or entry.get('regime','fine_tuned')
        row['family']=row.get('family') or entry.get('family')
        if row.get('seed') in (None,'') and entry.get('seed') is not None:row['seed']=entry['seed']
        if row.get('seed') not in (None,''):
            value=_number(row['seed'])
            if int(value)!=value or not 0<=value<2**32:raise ValueError('Scientific rows require uint32 seeds')
            row['seed']=int(value)
        result.append(row)
    _reject_scenarios(result)
    return result


def _aggregate(rows,metrics,entries,ood_splits,*,condition=False):
    """One row per variant/regime/scope, seed SD after equal split averaging."""
    grouped=defaultdict(dict)
    for row in rows:
        if not row.get('split') or not row.get('variant'):continue
        key=row['variant'],row.get('regime','fine_tuned'),row.get('family'),row.get('condition','full') if condition else 'full'
        identity=int(row['seed']),row['split']
        if identity in grouped[key]:raise ValueError('Repeated seed/split in one scientific condition')
        grouped[key][identity]=row
    expected=defaultdict(set)
    for entry in entries:
        expected[entry['variant'],entry.get('regime','fine_tuned')].add(int(entry['seed']))
    output=[]
    for (variant,regime,family,name),values in grouped.items():
        scopes={split:[split] for _,split in values}
        if ood_splits:scopes['ood_mean']=ood_splits
        for scope,wanted in scopes.items():
            seeds=sorted({seed for seed,_ in values})
            complete=[seed for seed in seeds if all((seed,split) in values for split in wanted)]
            row={'variant':variant,'regime':regime,'family':family,'scope':scope,
                'condition':name,'completed_seeds':len(complete),
                'expected_seeds':len(expected[variant,regime]) or len(seeds),
                'seed_ids':json.dumps(complete),'aggregation':'equal_weight_split_mean_then_training_seed',
                'status':'measured' if complete else 'blocked_missing_required_splits'}
            if len(complete)<row['expected_seeds'] and complete:row['status']='measured_partial; missing_registered_seeds'
            statuses={value.get('displacement_matching_status',value.get('validation_matching_status')) for value in values.values()}
            if 'outside_tolerance' in statuses:
                row.update(displacement_matching_status='outside_tolerance',status='measured_scores; failed_displacement_match')
            for metric in metrics:
                per_seed=[]
                for seed in complete:
                    scores=[_number(values[seed,split].get(metric)) for split in wanted]
                    if all(value is not None for value in scores):per_seed.append(statistics.mean(scores))
                row[metric+'_mean']=statistics.mean(per_seed) if per_seed else None
                row[metric+'_sample_sd']=statistics.stdev(per_seed) if len(per_seed)>1 else None
                row[metric+'_n']=len(per_seed)
            hashes=sorted({str(value['checkpoint_sha256']) for value in values.values() if value.get('checkpoint_sha256')})
            row['checkpoint_sha256s']=json.dumps(hashes)
            row['run_ids']=json.dumps(sorted({str(_run(value)) for value in values.values()}))
            output.append(row)
    return output


def _effect_rows(samples,classes):
    groups=defaultdict(list)
    for row in samples:
        if row.get('sample_id',row.get('id')) in (None,''):continue
        groups[row.get('regime','fine_tuned'),_run(row),row.get('condition','full'),row['split']].append(row)
    output=[]
    for (_,_,condition,split),records in groups.items():
        first=records[0];utility=adaptation_utility(records,classes)
        row={key:first.get(key) for key in ('dataset','data_protocol','variant','regime','family','seed','checkpoint_sha256','threshold','decision_threshold',
            'displacement_matching_status','validation_matching_status')}
        row.update(run_id=_run(first),split=split,condition=condition,**utility)
        if utility['status']=='measured':
            true=[int(item['target']) for item in records]
            pred=[int(item.get('adapted_prediction',item.get('prediction'))) for item in records]
            scores=f1_score(true,pred,labels=list(range(classes)),average=None,zero_division=0)
            row.update({f'class_{index}_f1':float(value) for index,value in enumerate(scores)})
        output.append(row)
    return output


def _geometry_rows(samples,confidence_threshold):
    groups=defaultdict(list)
    for row in samples:
        if row.get('condition','full')=='full':groups[row.get('regime','fine_tuned'),_run(row),row['split']].append(row)
    output=[]
    aliases={'text_displacement':('text_displacement','delta_t'),'vision_displacement':('vision_displacement','delta_v'),
        'preservation_violation':('preservation_violation','max_preservation_violation')}
    for (_,_,split),records in groups.items():
        first=records[0];row={key:first.get(key) for key in ('variant','regime','family','seed','checkpoint_sha256')}
        row.update(run_id=_run(first),split=split,samples=len(records))
        for metric,keys in aliases.items():
            values=[_number(next((item[key] for key in keys if not _missing(item.get(key))),None)) for item in records]
            measured=[value for value in values if value is not None]
            row[metric]=(max(measured) if metric=='preservation_violation' else statistics.mean(measured)) if len(measured)==len(records) else None
        flips=[item.get('argmax_flip') for item in records]
        if all(str(value).lower() in ('true','false','0','1') for value in flips):
            row['argmax_changes_pct']=100.*sum(str(value).lower() in ('true','1') for value in flips)/len(records)
        else:row['argmax_changes_pct']=None
        for suffix in ('t','v'):
            selected=[]
            for item in records:
                confidence=_number(item.get('reliability_'+suffix))
                before=_number(item.get('base_margin_'+suffix,item.get('base_classifier_margin_'+suffix)))
                after=_number(item.get('adapted_margin_'+suffix,item.get('adapted_base_winner_margin_'+suffix)))
                if confidence is not None and before is not None and after is not None and confidence>=confidence_threshold and before>0:
                    selected.append(after>0)
            row['high_confidence_support_'+suffix]=len(selected)
            row['high_confidence_margin_sign_preserved_'+suffix]=100.*sum(selected)/len(selected) if selected else None
        output.append(row)
    return output


def _pending(entries,reason):
    result=[]
    for entry in entries:
        status=entry.get('status','unexecuted')
        if status in ('complete','completed','measured'):status='blocked_missing_artifact'
        elif status not in ('failed','blocked','running'):status='unexecuted'
        result.append({'run_id':_run(entry),'variant':entry.get('variant'),'regime':entry.get('regime','fine_tuned'),
            'seed':entry.get('seed'),'status':status,'reason':reason})
    return result or [{'status':'unexecuted','reason':reason}]


def _sensitivity_rows(rows,ood_splits):
    groups=defaultdict(dict);pending=[]
    for row in rows:
        if not row.get('split'):
            pending.append(row);continue
        key=row.get('regime','fine_tuned'),_run(row),int(row['seed'])
        if row['split'] in groups[key]:raise ValueError('Repeated sensitivity split for one independently trained configuration')
        groups[key][row['split']]=row
    result=list(pending)
    for (_,run,seed),splits in groups.items():
        first=next(iter(splits.values()));wanted=ood_splits or list(splits)
        complete=set(wanted).issubset(splits)
        row={key:first.get(key) for key in ('variant','regime','overrides','checkpoint_sha256')}
        row.update(run_id=run,seed=seed,scope='ood_mean' if ood_splits else next(iter(splits)),
            status='measured' if complete else 'blocked_missing_required_splits',
            is_default_configuration=first.get('variant')=='full')
        for metric in ('accuracy','macro_f1','net_gain_pp','harmful_fraction'):
            values=[_number(splits[name].get(metric)) for name in wanted] if complete else []
            row[metric]=statistics.mean(values) if values and all(value is not None for value in values) else None
        result.append(row)
    return result


def _displacement_audit(samples):
    """Measure OOD mismatch without changing the validation-selected scale."""
    groups=defaultdict(dict)
    for row in samples:
        if row.get('condition','full')!='full' or row.get('family')=='sensitivity':continue
        key=row.get('regime','fine_tuned'),int(row['seed']),row['split'],row['variant'],row.get('family')
        sample=str(row.get('sample_id',row.get('id')))
        if sample in groups[key]:raise ValueError('Duplicate sample in displacement comparison')
        groups[key][sample]=row
    result=[]
    for (regime,seed,split,variant,family),candidate in groups.items():
        if variant!='displacement_matched_gating':continue
        declared={row.get('validation_matching_reference_checkpoint_sha256') for row in candidate.values()
            if row.get('validation_matching_reference_checkpoint_sha256')}
        if len(declared)>1:raise ValueError('One gating comparison mixes validation reference checkpoints')
        reference=None
        if declared:
            expected=next(iter(declared));choices=[value for key,value in groups.items()
                if key[:4]==(regime,seed,split,'full') and {item.get('checkpoint_sha256') for item in value.values()}=={expected}]
            if len(choices)==1:reference=choices[0]
        else:reference=groups.get((regime,seed,split,'full',family),groups.get((regime,seed,split,'full','main')))
        if reference is None and not declared:
            choices=[value for key,value in groups.items() if key[:4]==(regime,seed,split,'full')]
            if len(choices)==1:reference=choices[0]
        row={'variant':variant,'regime':regime,'family':family,'seed':seed,'split':split,
            'status':'blocked_missing_same_seed_full','scale_source':'validation_only; unchanged on test'}
        if reference is not None:
            if set(reference)!=set(candidate):raise ValueError('Displacement comparison changes test membership')
            for sample in reference:
                if (reference[sample].get('group_pair_sha256')!=candidate[sample].get('group_pair_sha256')
                        or str(reference[sample]['target'])!=str(candidate[sample]['target'])):
                    raise ValueError('Displacement comparison changes original inputs or labels')
            values={}
            for prefix,records in (('full',reference),('gating',candidate)):
                for modality in ('text','vision'):
                    measured=[_number(item.get(modality+'_displacement',item.get('delta_t' if modality=='text' else 'delta_v'))) for item in records.values()]
                    values[prefix+'_'+modality+'_displacement']=statistics.mean(measured) if all(value is not None for value in measured) else None
            row.update(values)
            if all(value is not None for value in values.values()):
                full=.5*(values['full_text_displacement']+values['full_vision_displacement'])
                gating=.5*(values['gating_text_displacement']+values['gating_vision_displacement'])
                row.update(status='measured',full_mean_displacement=full,gating_mean_displacement=gating,
                    absolute_mismatch=abs(gating-full),relative_mismatch=abs(gating-full)/full if full>0 else None,
                    relative_mismatch_status='defined' if full>0 else 'undefined_zero_reference',samples=len(candidate))
            else:row['status']='blocked_missing_actual_displacement'
        result.append(row)
    return result


def write_scientific_tables(destination, *, summary_rows, entries, research_tables=None, settings):
    """Publish all twelve table artifacts with real coverage, never placeholders.

    ``research_tables`` maps existing artifact stems to measured row lists. A
    missing table produces explicit non-measurement status rows, not fake metrics.
    Derived reports may refresh within one immutable declared run design; another
    design cannot overwrite an existing report directory.
    """
    required={'dataset','classes','ood_splits','generator_splits','matched_seed','high_confidence_threshold'}
    optional={'required_interventions','required_solver_steps','required_families','catalog_sha256'}
    if not isinstance(settings,dict) or not required.issubset(settings) or set(settings)-required-optional:raise ValueError('Scientific table settings differ from the declared schema')
    if settings['dataset'] not in ('mirage_news','mm_health') or type(settings['classes']) is not int or not 2<=settings['classes']<=4:
        raise ValueError('Scientific reporting requires a supported dataset/class count')
    if (not isinstance(settings['ood_splits'],list) or len(set(settings['ood_splits']))!=len(settings['ood_splits']) or
            type(settings['matched_seed']) is not int or not 0<=settings['matched_seed']<2**32 or
            type(settings['high_confidence_threshold']) not in (int,float) or not 0<=settings['high_confidence_threshold']<=1):
        raise ValueError('Invalid scientific scope, matched seed or confidence threshold')
    entries=list(entries);summary=_annotate(list(summary_rows),entries)
    if any(row.get('dataset')!=settings['dataset'] for row in summary):raise ValueError('Scientific tables cannot mix datasets')
    artifacts={key:_annotate(list(value),entries) for key,value in (research_tables or {}).items()}
    for row in artifacts.get('solver_sweep',[]):
        if _missing(row.get('objective_reduction')):
            initial,final=_number(row.get('objective_initial')),_number(row.get('objective_final'))
            row['objective_reduction']=initial-final if initial is not None and final is not None else None
        for destination_field,source_field in (('relative_optimality_gap','relative_objective_gap_to_reference'),
                ('reference_mean_float64_objective','reference_objective'),('projected_residual','mean_projected_residual')):
            if _missing(row.get(destination_field)):row[destination_field]=row.get(source_field)
    input_hash=hashlib.sha256(json.dumps({'summary_rows':summary,'research_tables':artifacts},
        sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf8')).hexdigest()
    metrics=('accuracy','macro_f1','positive_f1','roc_auc','class_0_f1_score','class_1_f1_score',
        'parameters_total','parameters_trainable','parameters_head','parameters_projection','parameters_encoders')
    for row in summary:
        if _missing(row.get('parameters_projection')):
            row['parameters_projection']=row.get('parameters_shared_projections',row.get('parameters_projections'))
    performance=_aggregate([row for row in summary if row.get('family')!='sensitivity'],metrics,entries,settings['ood_splits'])
    samples=artifacts.get('per_sample_predictions',[])
    measured_geometry={}
    for row in artifacts.get('geometry_diagnostics',[]):
        if not row.get('split') or row.get('sample_id',row.get('id')) in (None,''):continue
        key=row.get('regime','fine_tuned'),_run(row),row.get('condition','full'),row['split'],str(row.get('sample_id',row.get('id')))
        if key in measured_geometry:raise ValueError('Repeated per-sample geometry diagnostics')
        measured_geometry[key]=row
    if measured_geometry:
        samples=[{**row,**{key:value for key,value in measured_geometry.get((row.get('regime','fine_tuned'),_run(row),row.get('condition','full'),
            row['split'],str(row.get('sample_id',row.get('id')))),{}).items() if not _missing(value) and _missing(row.get(key))}} for row in samples]
    paired={}
    for row in samples:
        if row.get('condition','full')=='full':
            key=row.get('regime','fine_tuned'),_run(row),row['split']
            paired.setdefault(key,{})[str(row.get('sample_id',row.get('id')))]=row
    intervention_members=defaultdict(set)
    for row in samples:
        if row.get('condition','full')=='full' or row.get('condition') not in MODES:continue
        group=row.get('regime','fine_tuned'),_run(row),row['split']
        baseline_rows=paired.get(group)
        sample=str(row.get('sample_id',row.get('id')))
        intervention_members[group,row['condition']].add(sample)
        if baseline_rows is not None and (sample not in baseline_rows
                or str(baseline_rows[sample]['target'])!=str(row['target'])
                or baseline_rows[sample].get('group_pair_sha256')!=row.get('group_pair_sha256')):
            raise ValueError('Inference intervention changes Full targets or original input-pair membership')
    for (group,condition),members in intervention_members.items():
        if group in paired and members!=set(paired[group]):
            raise ValueError(f'Inference intervention omits Full original input-pair membership: {condition}')
    effects=_effect_rows(samples,settings['classes']) if samples else []
    summaries={(row.get('regime','fine_tuned'),_run(row),row['split']):row for row in summary}
    for row in effects:
        if row.get('condition')!='full' or row.get('status')!='measured':continue
        original=summaries.get((row.get('regime','fine_tuned'),_run(row),row['split']))
        if original is None:continue
        if row.get('checkpoint_sha256')!=original.get('checkpoint_sha256'):
            raise ValueError('Full per-sample evidence differs from its summary checkpoint')
        for source,metric in (('adapted_accuracy','accuracy'),('adapted_macro_f1','macro_f1')):
            expected,actual=_number(original.get(metric)),_number(row.get(source))
            if expected is not None and actual is not None and not math.isclose(expected,actual,abs_tol=1e-10,rel_tol=1e-9):
                raise ValueError('Full summary metrics disagree with measured per-sample predictions')
    if not effects:
        effects=artifacts.get('adaptation_effectiveness',[])
        for row in effects:
            for name,source in (('beneficial_rate','wrong_to_correct_pct'),('harmful_rate','correct_to_wrong_pct'),('net_gain','net_gain_pp')):
                if _missing(row.get(name)):row[name]=row.get(source)
    effect_metrics=('base_accuracy','adapted_accuracy','base_macro_f1','adapted_macro_f1','delta_macro_f1_pp',
        'beneficial_rate','harmful_rate','net_gain','class_0_f1','class_1_f1')
    additional={}
    for row in artifacts.get('adaptation_effectiveness',[])+artifacts.get('intervention_diagnostics',[]):
        if row.get('split'):
            additional[row.get('regime','fine_tuned'),_run(row),row.get('condition','full'),row['split']]=row
    delta_fields=('delta_R','delta_b','delta_weights_t','delta_weights_v','delta_logits','changed_prediction_fraction_vs_full',
        'displacement_matching_scale','displacement_relative_mismatch')
    for row in effects:
        measured=additional.get((row.get('regime','fine_tuned'),_run(row),row.get('condition','full'),row['split']),{})
        row.update({key:measured.get(key) for key in delta_fields if key in measured})
        if measured.get('displacement_matching_status') is not None:
            row['displacement_matching_status']=measured['displacement_matching_status']
    utility=_aggregate([row for row in effects if row.get('condition','full')=='full' and row.get('status','measured')=='measured'],effect_metrics,entries,settings['ood_splits'])
    baseline={(row.get('regime','fine_tuned'),_run(row),row['split']):row for row in effects if row.get('condition')=='full'}
    intervention=[]
    aliases={'base':'disable_adaptation','no_preservation':'disable_preservation','text_to_vision':'vision_side_only','image_to_text':'text_side_only'}
    for original in effects:
        name=aliases.get(original.get('condition'),original.get('condition'))
        if name not in MODES or original.get('status','measured')!='measured':continue
        row=dict(original);full=baseline.get((row.get('regime','fine_tuned'),_run(row),row['split']))
        if full:
            for key in ('checkpoint_sha256','threshold','decision_threshold'):
                if not _missing(row.get(key)) and not _missing(full.get(key)) and str(row[key])!=str(full[key]):
                    raise ValueError('Inference interventions changed the Full checkpoint or decision threshold')
        left,right=_number(row.get('adapted_macro_f1')),_number(full.get('adapted_macro_f1')) if full else None
        row['delta_macro_f1_vs_full_pp']=100.*(left-right) if left is not None and right is not None else None
        row['condition']=name
        intervention.append(row)
    solver_metrics=('macro_f1','accuracy','objective_initial','objective_final','objective_reduction','objective_reduction_percent',
        'reference_mean_float64_objective','relative_optimality_gap','projected_residual','max_projected_residual',
        'converged_fraction','constraint_violation','latency_ms_per_sample','peak_vram_gib')
    geometry=_geometry_rows(samples,settings['high_confidence_threshold'])
    tables={'T1':artifacts.get('dataset_statistics',[]),
        'T2':performance if settings['dataset']=='mirage_news' else [],
        'T3':performance if settings['dataset']=='mm_health' else [],'T4':performance,'T5':performance,
        'T6':utility,'T7':_aggregate(intervention,(*effect_metrics,'delta_macro_f1_vs_full_pp',*delta_fields),entries,settings['ood_splits'],condition=True),
        'T8':generator_robustness(summary,seed=settings['matched_seed'],generator_splits=settings['generator_splits']) if settings['dataset']=='mirage_news' else [],
        'S1':artifacts.get('seed_statistics',[]),
        'S2':_aggregate(artifacts.get('solver_sweep',[]),solver_metrics,entries,settings['ood_splits'],condition=True),
        'S3':_sensitivity_rows([row for row in artifacts.get('sensitivity_summary',[]) if row.get('family')=='sensitivity'],settings['ood_splits']),
        'S4':_aggregate(geometry,('text_displacement','vision_displacement','preservation_violation','argmax_changes_pct',
            'high_confidence_margin_sign_preserved_t','high_confidence_margin_sign_preserved_v'),entries,settings['ood_splits'])}
    root=Path(destination)
    if root.is_symlink():raise ValueError('Scientific table destination cannot be a symlink')
    if root.exists() and any(root.iterdir()) and not (root/'scientific_tables_manifest.yaml').is_file():
        raise FileExistsError('Existing scientific destination has no attributable manifest')
    root.mkdir(parents=True,exist_ok=True)
    design=[{key:entry.get(key) for key in ('id','run_id','variant','regime','seed')} for entry in entries]
    design_hash=hashlib.sha256(json.dumps({'settings':settings,'entries':design},sort_keys=True).encode()).hexdigest()
    marker=root/'scientific_tables_manifest.yaml'
    if marker.exists():
        old=yaml.safe_load(marker.read_text(encoding='utf8'))
        previous_design=old.get('entries') if isinstance(old,dict) else None
        append_only=(isinstance(previous_design,list) and old.get('settings')==settings and
            all(entry in design for entry in previous_design) and len(design)>=len(previous_design) and
            old.get('design_sha256')==hashlib.sha256(json.dumps({'settings':settings,'entries':previous_design},sort_keys=True).encode()).hexdigest())
        same_catalog=(append_only or isinstance(previous_design,list) and old.get('settings')==settings and
            isinstance(settings.get('catalog_sha256'),str) and len(settings['catalog_sha256'])==64 and
            old.get('design_sha256')==hashlib.sha256(json.dumps({'settings':settings,'entries':previous_design},sort_keys=True).encode()).hexdigest())
        if not isinstance(old,dict) or old.get('design_sha256')!=design_hash and not same_catalog:
            raise FileExistsError('Scientific destination belongs to a different declared design')
        for filename,checksum in old.get('files',{}).items():
            path=root/filename
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=checksum:
                raise ValueError('Previously published scientific table artifact changed')
        if old.get('status')=='complete' and old.get('input_sha256')!=input_hash:
            raise FileExistsError('Completed scientific evidence changed; use a fresh reporting destination')
    coverage={};inventory={};missing_conditions=[];missing_steps=[]
    for entry in entries:
        if entry.get('variant')!='full':continue
        regime=entry.get('regime','fine_tuned');run=_run(entry)
        wanted=settings['ood_splits'] or sorted({row.get('split') for row in summary if _run(row)==run and row.get('regime')==regime})
        for split in wanted:
            actual={row['condition'] for row in intervention if _run(row)==run and row.get('regime')==regime and row['split']==split}
            for condition in settings.get('required_interventions',[]):
                if condition not in actual:missing_conditions.append({'run_id':run,'regime':regime,'split':split,'condition':condition})
            actual_steps={int(float(row['steps'])) for row in artifacts.get('solver_sweep',[]) if _run(row)==run and row.get('regime')==regime and row.get('split')==split and not _missing(row.get('steps'))}
            for steps in settings.get('required_solver_steps',[]):
                if steps not in actual_steps:missing_steps.append({'run_id':run,'regime':regime,'split':split,'steps':steps})
    families={entry.get('family') for entry in entries if entry.get('status') in ('complete','completed','measured')}
    # Global collectors can supply family statuses, including post-checkpoint stages.
    families.update(row.get('family') for row in artifacts.get('family_status',[]) if row.get('status')=='complete')
    missing_families=sorted(set(settings.get('required_families',[]))-families)
    for name,required_fields in TABLE_FIELDS.items():
        rows=tables[name]
        applicable=not (name=='T2' and settings['dataset']!='mirage_news' or name=='T3' and settings['dataset']!='mm_health' or name=='T8' and settings['dataset']!='mirage_news')
        if not rows:rows=_pending(entries,'Required measured artifacts are absent') if applicable else [{'status':'not_applicable','reason':'Different benchmark table'}]
        missing=sorted(field for field in required_fields if not any(not _missing(row.get(field)) for row in rows))
        partial_rows=sum(any(_missing(row.get(field)) for field in required_fields) for row in rows)
        for row in rows:
            row.setdefault('status','measured')
            row.setdefault('evidence','measured' if row['status'].startswith('measured') else 'not_measured')
        state='not_applicable' if not applicable else 'complete' if not missing and not partial_rows and all(row['status'].startswith('measured') for row in rows) else 'partial_or_unexecuted'
        if name=='T7' and missing_conditions or name=='S2' and missing_steps:state='partial_or_unexecuted'
        coverage[name]={'status':state,'rows':len(rows),'required_fields':list(required_fields),'missing_fields':missing,
            'rows_with_missing_fields':partial_rows,
            'source':'actual suite artifacts only; development scenarios excluded'}
        filename='table_'+name+'.csv'
        print(f'Write scientific {name}: {state}; rows={len(rows)}',flush=True)
        write_csv(root/filename,rows)
        inventory[filename]=hashlib.sha256((root/filename).read_bytes()).hexdigest()
    audit=_displacement_audit(samples)
    if audit:
        write_csv(root/'displacement_matching_audit.csv',audit)
        inventory['displacement_matching_audit.csv']=hashlib.sha256((root/'displacement_matching_audit.csv').read_bytes()).hexdigest()
    failed_matches=[{'run_id':_run(row),'regime':row.get('regime'),'seed':row.get('seed'),'split':row.get('split'),'condition':row.get('condition','full')}
        for row in samples if row.get('displacement_matching_status',row.get('validation_matching_status'))=='outside_tolerance']
    manifest={'format_version':1,'status':'complete' if not failed_matches and not missing_families and all(value['status'] in ('complete','not_applicable') for value in coverage.values()) else 'partial',
        'design_sha256':design_hash,'input_sha256':input_hash,'settings':settings,'entries':design,'tables':coverage,'files':inventory,
        'summary_rows':len(summary),'missing_families':missing_families,'missing_interventions':missing_conditions,'missing_solver_steps':missing_steps,
        'failed_displacement_matches':failed_matches,
        'notes':['All score means use 0-1 units; *_pp and *_pct use percentage points/percent.',
            'OOD means average split metrics inside each training seed before seed uncertainty.',
            'Missing, failed, unexecuted and inapplicable artifacts are not numerical zeros.',
            'Published comparisons and development scenario numbers are never imported as measurements.',
            'Static checkpoint separation does not establish cross-seed prototype correspondence.']}
    dump_yaml(marker,manifest)
    return manifest
