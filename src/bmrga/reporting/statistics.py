"""Full-precision reporting statistics with distinct seed and sample units.

No development target is imported. A training seed contributes one value after
the required split metrics have been averaged, and incomplete matched cohorts
never acquire inferential statistics by silently discarding missing seeds.
"""
from __future__ import annotations

from collections import defaultdict
import math
from numbers import Real
from typing import Mapping

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)

from ..engine.metrics import apply_threshold
from ..experiments.seed_statistics import _confidence, _mean_sd


def _number(value, field):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'{field} must be a finite real number')
    return float(value)


def _seed(value):
    if isinstance(value, bool):raise ValueError('Seeds must be uint32 integers')
    if isinstance(value, str):
        if not value.isdigit():raise ValueError('Seeds must be uint32 integers')
        value=int(value)
    if not isinstance(value, (int,np.integer)) or not 0<=value<2**32:
        raise ValueError('Seeds must be uint32 integers')
    return int(value)


def _roster(values):
    result=[_seed(value) for value in values]
    if not result or len(set(result))!=len(result):
        raise ValueError('Expected seed roster must be nonempty and unique')
    return sorted(result)


def _field(value, name, default=None):
    return value.get(name,default) if isinstance(value,Mapping) else getattr(value,name,default)


def _key(record):
    value=_field(record,'key')
    if value is None:raise ValueError('Reporting records require a normalized experiment key')
    return value


def confusion_metrics(confusion):
    """Scores from a true-row/predicted-column count matrix, zero_division=0.

    Ranking metrics are intentionally unavailable here: a confusion matrix does
    not encode probability rankings or identify ROC/precision-recall areas.
    """
    matrix=np.asarray(confusion)
    if (matrix.ndim!=2 or matrix.shape[0]!=matrix.shape[1] or matrix.shape[0]<2 or
            matrix.dtype.kind not in 'iu' or (matrix<0).any() or matrix.sum()<=0):
        raise ValueError('Confusion matrix requires nonnegative integer counts and positive total')
    matrix=matrix.astype(np.int64,copy=False);support=matrix.sum(1);predicted=matrix.sum(0)
    tp=np.diag(matrix).astype(np.float64);denominator=support+predicted
    f1=np.divide(2*tp,denominator,out=np.zeros_like(tp),where=denominator!=0)
    precision=np.divide(tp,predicted,out=np.zeros_like(tp),where=predicted!=0)
    recall=np.divide(tp,support,out=np.zeros_like(tp),where=support!=0)
    total=int(matrix.sum())
    return {'samples':total,'accuracy':float(tp.sum()/total),'macro_f1':float(f1.mean()),
        'weighted_f1':float(np.dot(f1,support)/total),'macro_precision':float(precision.mean()),
        'macro_recall':float(recall.mean()),'positive_f1':float(f1[1]) if len(f1)==2 else None,
        'negative_f1':float(f1[0]) if len(f1)==2 else None,
        'positive_precision':float(precision[1]) if len(f1)==2 else None,
        'positive_recall':float(recall[1]) if len(f1)==2 else None,
        **{f'class_{index}_f1_score':float(value) for index,value in enumerate(f1)},
        **{f'class_{index}_precision':float(value) for index,value in enumerate(precision)},
        **{f'class_{index}_recall':float(value) for index,value in enumerate(recall)},
        **{f'class_{index}_support':int(value) for index,value in enumerate(support)},
        'confusion_matrix':matrix.tolist(),'roc_auc':None,'pr_auc':None,
        'ranking_metric_source':'unavailable_from_confusion_matrix'}


def probability_metrics(targets, probabilities, threshold=.5):
    """Recompute locked decisions and ranking scores from actual class vectors."""
    raw=np.asarray(probabilities)
    if raw.ndim!=2 or raw.shape[1]<2:raise ValueError('Class probabilities must have shape [N,C]')
    classes=raw.shape[1]
    # The production decision helper validates finite normalized probabilities
    # and performs binary threshold comparisons in float64.
    predicted=apply_threshold(raw,threshold,classes)
    true=np.asarray(targets)
    if (true.shape!=(len(predicted),) or true.dtype.kind not in 'iu' or
            (true<0).any() or (true>=classes).any()):
        raise ValueError('Targets must be paired integer class indices')
    result=confusion_metrics(confusion_matrix(true,predicted,labels=list(range(classes))))
    values=raw.astype(np.float64,copy=False)
    complete=len(np.unique(true))==classes
    if complete:
        if classes==2:
            result['roc_auc']=float(roc_auc_score(true,values[:,1]))
            precision,recall,_=precision_recall_curve(true,values[:,1])
            result['pr_auc']=float(auc(recall,precision))
            result['average_precision']=float(average_precision_score(true,values[:,1]))
        else:
            result['roc_auc']=float(roc_auc_score(true,values,average='macro',multi_class='ovr'))
            one_hot=np.eye(classes,dtype=np.int64)[true];areas=[]
            for index in range(classes):
                precision,recall,_=precision_recall_curve(one_hot[:,index],values[:,index])
                areas.append(float(auc(recall,precision)))
            result['pr_auc']=float(np.mean(areas))
            result['average_precision']=float(average_precision_score(one_hot,values,average='macro'))
    else:result['average_precision']=None
    result.update(predictions=predicted.tolist(),ranking_metric_source='exported_class_probabilities',
        ranking_status='measured' if complete else 'undefined_missing_target_class',
        pr_auc_definition='trapezoidal_precision_recall_curve',threshold=float(threshold))
    return result


def aggregate_metric(records, metric, *, splits, expected_seeds=None, confidence=.95):
    """Equal split mean within seed, then seed mean/sample SD (ddof=1)."""
    confidence=_confidence(confidence);records=list(records);splits=list(splits)
    if not splits or len(set(splits))!=len(splits):raise ValueError('Aggregation splits must be nonempty and distinct')
    if any(not isinstance(split,str) or not split for split in splits):raise ValueError('Invalid split name')
    wanted=set(splits);groups=defaultdict(dict);identities=set();checkpoints={}
    for record in records:
        key=_key(record)
        identity=tuple(_field(key,name) for name in ('dataset','method','encoder_regime','mechanism_version',
            'protocol_sha256','intervention','solver_budget'))
        identities.add(identity)
        if len(identities)>1:raise ValueError('Cannot aggregate different methods, regimes, mechanisms or protocols')
        seed=_seed(_field(key,'seed'));split=_field(key,'split')
        if split not in wanted:continue
        if split in groups[seed]:raise ValueError('Duplicate experiment for one seed/split')
        metrics=_field(record,'metrics',{})
        value=metrics.get(metric)
        groups[seed][split]=None if value is None else _number(value,metric)
        checksum=_field(key,'checkpoint_sha256')
        if seed in checkpoints and checkpoints[seed]!=checksum:
            raise ValueError('One seed scope must use the same selected checkpoint for every split')
        checkpoints[seed]=checksum
    roster=_roster(expected_seeds) if expected_seeds is not None else sorted(groups)
    if expected_seeds is not None and set(groups)-set(roster):
        raise ValueError('Observed seed is outside the registered cohort')
    values={seed:sum(groups[seed][split] for split in splits)/len(splits) for seed in roster
        if seed in groups and set(groups[seed])==wanted and all(value is not None for value in groups[seed].values())}
    missing={str(seed):[split for split in splits if groups.get(seed,{}).get(split) is None]
        for seed in roster if seed not in values}
    mean,sd=_mean_sd(list(values.values()));lo=hi=None
    complete=bool(roster) and set(values)==set(roster)
    if complete and len(values)>1:
        half=float(student_t.ppf((1+confidence)/2,len(values)-1))*sd/math.sqrt(len(values))
        lo,hi=mean-half,mean+half
    status=('measured' if complete else 'incomplete_seed_or_split_coverage') if values else 'unexecuted'
    return {'mean':mean,'sample_sd':sd,'completed_seeds':len(values),'expected_seeds':len(roster),
        'seed_ids':sorted(values),'seed_values':values,'missing_by_seed':missing,
        'checkpoint_identities':{str(seed):checkpoints[seed] for seed in sorted(values)},
        'ci_lower':lo,'ci_upper':hi,'confidence':confidence,'status':status,
        'aggregation':'equal_split_mean_then_seed_mean','uncertainty_unit':'training_seed'}


def paired_seed_comparison(reference,control,*,expected_seeds=None,confidence=.95):
    """Reference-minus-control differences; incomplete cohorts are descriptive."""
    confidence=_confidence(confidence)
    def normalized(values):
        if not isinstance(values,Mapping):raise ValueError('Seed comparison requires seed-to-score mappings')
        result={_seed(seed):_number(score,'paired score') for seed,score in values.items()}
        if len(result)!=len(values):raise ValueError('Repeated normalized seed identity')
        return result
    left,right=normalized(reference),normalized(control)
    roster=_roster(expected_seeds) if expected_seeds is not None else sorted(set(left)|set(right))
    if (set(left)|set(right))-set(roster):raise ValueError('Observed scores contain unregistered seeds')
    paired=sorted(set(left)&set(right));differences=[left[seed]-right[seed] for seed in paired]
    delta,sd=_mean_sd(differences);lo=hi=pvalue=tvalue=effect=None
    complete=bool(roster) and set(left)==set(right)==set(roster)
    status='incomplete_matched_cohort' if not complete else 'insufficient_paired_seeds'
    if complete and len(paired)>1:
        if sd==0:status='zero_variance_difference; inference_undefined'
        else:
            se=sd/math.sqrt(len(paired));half=float(student_t.ppf((1+confidence)/2,len(paired)-1))*se
            lo,hi=delta-half,delta+half;tvalue=delta/se;effect=delta/sd
            pvalue=float(2*student_t.sf(abs(tvalue),len(paired)-1));status='measured_paired_seeds'
    return {'reference_mean':_mean_sd([left[seed] for seed in paired])[0],
        'control_mean':_mean_sd([right[seed] for seed in paired])[0],
        'delta_reference_minus_control':delta,'delta_sample_sd':sd,'ci_lower':lo,'ci_upper':hi,
        'effect_size_dz':effect,'p_paired_t':pvalue,'p_holm':None,'t_statistic':tvalue,
        'paired_seeds':len(paired),'paired_seed_ids':paired,'expected_seeds':len(roster),
        'reference_wins':sum(value>0 for value in differences),'ties':sum(value==0 for value in differences),
        'confidence':confidence,'comparison_direction':'reference_minus_control','status':status}


def holm_adjust(rows,*,pvalue_key='p_paired_t',expected_controls=None):
    """Correct one prespecified contrast family only when every p-value exists."""
    result=[dict(row) for row in rows]
    controls=[row.get('control') for row in result]
    if len(set(controls))!=len(controls):raise ValueError('Holm family repeats a control; separate scopes/metrics first')
    expected=list(expected_controls) if expected_controls is not None else controls
    if len(set(expected))!=len(expected) or any(not isinstance(name,str) or not name for name in expected):
        raise ValueError('Holm requires distinct named prespecified controls')
    family=[row for row in result if row.get('control') in expected]
    complete=len(family)==len(expected) and bool(expected)
    for row in result:
        value=row.get(pvalue_key)
        if value is not None and not 0<=_number(value,pvalue_key)<=1:raise ValueError('p-value outside [0,1]')
        row.update(p_holm=None,holm_family_size=len(expected),
            holm_status='incomplete_or_undefined_primary_family' if row.get('control') in expected else 'not_in_primary_family')
    complete=complete and all(row.get(pvalue_key) is not None for row in family)
    if complete:
        maximum=0.
        for index,row in enumerate(sorted(family,key=lambda row:row[pvalue_key])):
            maximum=max(maximum,min(1.,(len(family)-index)*row[pvalue_key]))
            row.update(p_holm=maximum,holm_status='complete_prespecified_family')
    return result
