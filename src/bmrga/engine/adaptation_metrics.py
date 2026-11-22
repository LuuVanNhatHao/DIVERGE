"""Retrospective adaptation utility under one locked classification rule.

These functions consume predictions and measured diagnostics. They never select
thresholds, fit reliability, alter inference, or manufacture missing geometry.
Accuracy scores use [0,1]; beneficial/harmful/net rates explicitly use percent.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math

import numpy as np
from sklearn.metrics import f1_score


def _number(value, name, *, optional=False):
    if optional and value in (None, ''):
        return None
    if isinstance(value, bool):
        raise ValueError(f'{name} must be numeric, not boolean')
    try:
        result=float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f'{name} must be numeric') from exc
    if not math.isfinite(result):raise ValueError(f'{name} must be finite')
    return result


def _integer(value, name):
    number=_number(value,name)
    if int(number)!=number:raise ValueError(f'{name} must be an integer')
    return int(number)


def _probabilities(row, prefix, classes, *, vector_key=None):
    value=row.get(vector_key) if vector_key else None
    if value is not None and (not isinstance(value,str) or value!=''):
        if isinstance(value,str):value=json.loads(value)
        array=np.asarray(value,dtype=np.float64)
    else:
        values=[row.get(f'{prefix}{index}') for index in range(classes)]
        if all(value in (None,'') for value in values):return None
        if any(value in (None,'') for value in values):raise ValueError(f'Partial {prefix} class-probability coverage')
        array=np.asarray([_number(value,prefix) for value in values])
    if (array.shape!=(classes,) or not np.isfinite(array).all() or (array<0).any()
            or (array>1).any() or not np.isclose(array.sum(),1.,rtol=1e-5,atol=1e-7)):
        raise ValueError(f'{prefix} must contain {classes} finite class probabilities summing to one')
    return array


def _decision(probabilities,threshold):
    return int(probabilities[1]>=threshold) if len(probabilities)==2 else int(probabilities.argmax())


def standardize_sample_record(row, classes, *, diagnostics=None, modality=None,
                              variant=None, regime=None):
    """Extend one actual prediction row with the common scientific contract.

    Class vectors are JSON arrays in class-index order, alongside explicit
    class-wise columns. ``modality`` supplies base text_prob_i/vision_prob_i.
    Geometric diagnostics absent for a conventional head remain None. The
    existing provenance/condition columns are retained without reinterpretation.
    """
    if not isinstance(row,dict) or type(classes) is not int or not 2<=classes<=4:
        raise ValueError('Adaptation records require a dictionary and 2..4 classes')
    record=dict(row); diagnostics=diagnostics or {};modality=modality or {}
    target=_integer(row.get('target'),'target')
    if not 0<=target<classes:raise ValueError('Target outside configured classes')
    threshold=_number(row.get('decision_threshold',row.get('threshold')),'decision_threshold')
    if not 0<=threshold<=1:raise ValueError('Decision threshold must lie in [0,1]')
    adapted=_probabilities(row,'prob_',classes,vector_key='adapted_probability')
    base=_probabilities(row,'base_prob_',classes,vector_key='base_probability')
    if adapted is None:raise ValueError('An evaluated sample requires adapted class probabilities')
    adapted_prediction=_decision(adapted,threshold)
    previous=row.get('adapted_prediction',row.get('prediction'))
    if previous not in (None,'') and _integer(previous,'prediction')!=adapted_prediction:
        raise ValueError('Saved prediction differs from the locked decision rule')
    base_prediction=_decision(base,threshold) if base is not None else None
    if base_prediction is not None and row.get('base_prediction') not in (None,''):
        if _integer(row['base_prediction'],'base_prediction')!=base_prediction:
            raise ValueError('Base prediction differs from the same locked decision rule')
    sample=row.get('sample_id',row.get('id'))
    if sample is None or not str(sample):raise ValueError('Sample ID is required')
    if row.get('id') not in (None,'') and str(row['id'])!=str(sample):
        raise ValueError('Conflicting sample ID aliases')
    record.update(run_id=row.get('run_id',row.get('run_name')),sample_id=str(sample),target=target,
        variant=row.get('variant') or variant,regime=row.get('regime') or regime,decision_threshold=threshold,
        base_probability=json.dumps(base.tolist()) if base is not None else None,
        adapted_probability=json.dumps(adapted.tolist()),base_prediction=base_prediction,
        adapted_prediction=adapted_prediction,
        adaptation_status='measured' if base is not None else 'not_applicable_to_configured_head')
    for index in range(classes):
        record[f'prob_{index}']=float(adapted[index])
        record[f'base_prob_{index}']=float(base[index]) if base is not None else None
    for prefix,name in (('text_prob_','text_probability'),('vision_prob_','vision_probability')):
        probabilities=_probabilities({**row,**modality},prefix,classes,vector_key=name)
        record[name]=json.dumps(probabilities.tolist()) if probabilities is not None else None
        for index in range(classes):record[f'{prefix}{index}']=float(probabilities[index]) if probabilities is not None else None
    aliases={
        'reliability_t':('reliability_t',),'reliability_v':('reliability_v',),
        'base_margin_t':('base_classifier_margin_t','base_margin_t'),
        'base_margin_v':('base_classifier_margin_v','base_margin_v'),
        'adapted_margin_t':('adapted_base_winner_margin_t','adapted_margin_t'),
        'adapted_margin_v':('adapted_base_winner_margin_v','adapted_margin_v'),
        'text_displacement':('delta_t','text_displacement'),
        'vision_displacement':('delta_v','vision_displacement'),
        'preservation_violation':('max_preservation_violation','preservation_violation'),
        'projected_residual':('projected_residual',),'initial_objective':('objective_initial','initial_objective'),
        'final_objective':('objective_final','final_objective'),'constraint_violation':('constraint_violation',)}
    for destination,choices in aliases.items():
        value=next((source[key] for source in (diagnostics,row) for key in choices if source.get(key) not in (None,'')),None)
        record[destination]=_number(value,destination,optional=True)
    if base_prediction is None:
        record.update(transition_type=None,base_correct=None,adapted_correct=adapted_prediction==target)
    else:
        before,after=base_prediction==target,adapted_prediction==target
        record.update(transition_type=('C' if before else 'W')+('C' if after else 'W'),
            base_correct=before,adapted_correct=after)
    record['probability_encoding']='JSON arrays and prob_<class_index> columns; class-index order'
    record['modality_probability_kind']='base_unimodal' if modality else 'unavailable_or_explicitly_supplied'
    return record


def adaptation_utility(records, classes):
    """Count mutually exclusive paired transitions without confusing MF1/ACC."""
    rows=list(records)
    if type(classes) is not int or not 2<=classes<=4:raise ValueError('Expected 2..4 classes')
    result={'samples':len(rows),'base_accuracy':None,'adapted_accuracy':None,'base_macro_f1':None,
        'adapted_macro_f1':None,'delta_macro_f1_pp':None,'beneficial_rate':None,'harmful_rate':None,
        'net_gain':None,'delta_accuracy_pp':None,'cc':None,'cw':None,'wc':None,'ww':None}
    if not rows:return {**result,'status':'empty_group','cc':0,'cw':0,'wc':0,'ww':0}
    identities={(row.get('run_id',row.get('run_name')),row.get('checkpoint_sha256'),
                 row.get('decision_threshold',row.get('threshold'))) for row in rows}
    if len(identities)!=1:raise ValueError('Paired utility cannot mix checkpoints/runs/thresholds')
    ids=[(row.get('split'),row.get('sample_id',row.get('id'))) for row in rows]
    if len(set(ids))!=len(ids):raise ValueError('Paired utility repeats a split/sample ID')
    if any(row.get('base_prediction') in (None,'') for row in rows):
        if not all(row.get('base_prediction') in (None,'') for row in rows):raise ValueError('Partial base prediction coverage')
        return {**result,'status':'not_applicable_to_configured_head'}
    true=np.asarray([_integer(row['target'],'target') for row in rows])
    base=np.asarray([_integer(row['base_prediction'],'base_prediction') for row in rows])
    adapted=np.asarray([_integer(row.get('adapted_prediction',row.get('prediction')),'adapted_prediction') for row in rows])
    if any((values<0).any() or (values>=classes).any() for values in (true,base,adapted)):
        raise ValueError('Utility class index outside the configured mapping')
    before,after=base==true,adapted==true
    cc,cw,wc,ww=(int(mask.sum()) for mask in (before&after,before&~after,~before&after,~before&~after))
    count=len(rows);net=100.*(wc-cw)/count
    if cc+cw+wc+ww!=count or not math.isclose(100.*(after.mean()-before.mean()),net,abs_tol=1e-10):
        raise ArithmeticError('Paired adaptation utility identities failed')
    f0=float(f1_score(true,base,labels=list(range(classes)),average='macro',zero_division=0))
    f1=float(f1_score(true,adapted,labels=list(range(classes)),average='macro',zero_division=0))
    return {**result,'status':'measured','cc':cc,'cw':cw,'wc':wc,'ww':ww,
        'base_accuracy':float(before.mean()),'adapted_accuracy':float(after.mean()),
        'base_accuracy_pct':100.*float(before.mean()),'adapted_accuracy_pct':100.*float(after.mean()),
        'base_macro_f1':f0,'adapted_macro_f1':f1,'delta_macro_f1_pp':100.*(f1-f0),
        'beneficial_rate':100.*wc/count,'harmful_rate':100.*cw/count,'net_gain':net,'delta_accuracy_pp':net}


def _bin(value,edges):
    value=_number(value,'stratification coordinate',optional=True)
    if value is None:return 'unavailable'
    if not isinstance(edges,list) or len(edges)<2:raise ValueError('Stratification requires explicit bin edges')
    limits=[-math.inf if item is None and index==0 else math.inf if item is None and index==len(edges)-1
            else _number(item,'bin edge') for index,item in enumerate(edges)]
    if any(a>=b for a,b in zip(limits,limits[1:])):raise ValueError('Bin edges must increase')
    for index,(lo,hi) in enumerate(zip(limits,limits[1:])):
        if lo<=value<hi or index==len(limits)-2 and value==hi:return str(index)
    raise ValueError('Configured bins do not cover an observation')


def stratified_utility(records, classes, settings):
    """Retrospective class/source/confidence strata using predeclared metadata."""
    fields={'split_metadata','reliability_edges','margin_edges','disagreement_edges'}
    if not isinstance(settings,dict) or set(settings)!=fields:
        raise ValueError('Stratification requires explicit split metadata and three bin-edge lists')
    rows=list(records);grouped=defaultdict(list)
    for row in rows:
        split=row['split'];metadata=settings['split_metadata'].get(split,{})
        qt=row.get('reliability_t');qv=row.get('reliability_v')
        margin=row.get('decision_margin_base')
        if margin not in (None,''):margin=abs(_number(margin,'baseline margin'))
        attributes={'class':str(_integer(row['target'],'target')),
            'publisher':metadata.get('publisher','unavailable'),'image_generator':metadata.get('image_generator','unavailable'),
            'modality_reliability':'text='+_bin(qt,settings['reliability_edges'])+';vision='+_bin(qv,settings['reliability_edges']),
            'baseline_margin':_bin(margin,settings['margin_edges']),
            'cross_modal_disagreement':_bin(row.get('disagreement',row.get('baseline_disagreement')),settings['disagreement_edges'])}
        for dimension,value in attributes.items():
            grouped[row.get('run_id',row.get('run_name')),row.get('condition','full'),split,dimension,value].append(row)
    result=[]
    for (run,condition,split,dimension,value),selected in sorted(grouped.items(),key=lambda item:tuple(map(str,item[0]))):
        first=selected[0]
        result.append({key:first.get(key) for key in ('run_id','dataset','variant','regime','seed','checkpoint_sha256')}|
            {'condition':condition,'split':split,'dimension':dimension,'stratum':value,**adaptation_utility(selected,classes)})
    return result


def generator_robustness(summary_rows, *, seed, generator_splits):
    """Equal BBC/CNN split means at the single prespecified matched seed."""
    if type(seed) is not int or not 0<=seed<2**32:raise ValueError('Matched seed must be uint32')
    if (not isinstance(generator_splits,dict) or set(generator_splits)!={'DALL_E','SDXL'} or
            any(not isinstance(values,list) or len(values)!=2 or len(set(values))!=2 for values in generator_splits.values()) or
            len(set(generator_splits['DALL_E']+generator_splits['SDXL']))!=4):
        raise ValueError('Generator robustness requires two distinct split names per generator')
    grouped=defaultdict(dict)
    wanted=set(sum(generator_splits.values(),[]))
    for row in summary_rows:
        if row.get('dataset')!='mirage_news' or _integer(row['seed'],'seed')!=seed or row['split'] not in wanted:continue
        run=row.get('run_id',row.get('run_name'))
        key=run,row.get('variant'),row.get('regime','fine_tuned')
        if row['split'] in grouped[key]:raise ValueError('Repeated generator evaluation split')
        grouped[key][row['split']]=row
    output=[]
    for (run,variant,regime),splits in grouped.items():
        identities={(row.get('checkpoint_sha256'),row.get('data_protocol'),row.get('threshold')) for row in splits.values()}
        if len(identities)!=1:raise ValueError('Generator summaries mix checkpoint/protocol/threshold identities')
        record={'run_id':run,'variant':variant,'regime':regime,'dataset':'mirage_news','seed':seed,
            'aggregation':'equal_weight_BBC_CNN_split_means','status':'measured' if set(splits)==wanted else 'blocked_missing_generator_splits'}
        for generator,names in generator_splits.items():
            mf1=[_number(splits[name].get('macro_f1'),'macro_f1') for name in names if name in splits]
            recall=[_number(splits[name].get('class_1_recall',splits[name].get('positive_recall')),'positive recall',optional=True)
                    for name in names if name in splits]
            if any(not 0<=value<=1 for value in mf1) or any(value is not None and not 0<=value<=1 for value in recall):
                raise ValueError('Generator metrics must lie within [0,1]')
            record[generator+'_MF1']=sum(mf1)/2 if len(mf1)==2 else None
            record[generator+'_fake_recall']=sum(recall)/2 if len(recall)==2 and all(value is not None for value in recall) else None
        scores=[record[key+'_MF1'] for key in ('DALL_E','SDXL')]
        record['worst_generator_mf1']=min(scores) if all(value is not None for value in scores) else None
        record['generator_gap']=abs(scores[0]-scores[1]) if all(value is not None for value in scores) else None
        record['generator_gap_pp']=100.*record['generator_gap'] if record['generator_gap'] is not None else None
        if record['status']=='measured' and any(record[key+'_fake_recall'] is None for key in ('DALL_E','SDXL')):
            record['status']='measured_partial; positive_recall_unavailable'
        output.append(record)
    return output
