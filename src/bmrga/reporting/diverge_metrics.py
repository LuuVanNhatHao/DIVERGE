"""Independent integer-count recomputation for DIVERGE scientific exports."""
from __future__ import annotations
from collections import defaultdict
import json
import numpy as np
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,average_precision_score

OOD=('test2_bbc_dalle','test3_cnn_dalle','test4_bbc_sdxl','test5_cnn_sdxl')
GENERATORS={'DALL_E':OOD[:2],'SDXL':OOD[2:]}


def binary_scores(rows):
    if not rows:raise ValueError('Cannot compute metrics from missing predictions')
    y=np.asarray([int(row['target']) for row in rows]);pred=np.asarray([int(row['prediction']) for row in rows])
    p=np.asarray([float(row['prob_1']) for row in rows])
    if not np.isin(y,[0,1]).all() or not np.isin(pred,[0,1]).all():raise ValueError('Binary labels must be canonical 0/1')
    confusion=np.zeros((2,2),dtype=np.int64)
    np.add.at(confusion,(y,pred),1)
    tn,fp,fn,tp=map(int,confusion.ravel());n=len(y)
    divide=lambda numerator,denominator:numerator/denominator if denominator else 0.
    f0=divide(2*tn,2*tn+fp+fn);f1=divide(2*tp,2*tp+fp+fn)
    result={'samples':n,'accuracy':(tp+tn)/n,'negative_f1':f0,'positive_f1':f1,
        'macro_f1':(f0+f1)/2,'weighted_f1':((tn+fp)*f0+(tp+fn)*f1)/n,
        'positive_recall':divide(tp,tp+fn),'negative_recall':divide(tn,tn+fp),
        'positive_precision':divide(tp,tp+fp),'negative_support':tn+fp,'positive_support':tp+fn,
        'tn':tn,'fp':fp,'fn':fn,'tp':tp,
        'roc_auc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
        'average_precision':float(average_precision_score(y,p)) if y.any() else None}
    # Different implementation path: integer algebra vs sklearn metric routines.
    if not np.isclose(result['accuracy'],accuracy_score(y,pred),atol=1e-14,rtol=0):raise ValueError('Accuracy count identity failed')
    if not np.isclose(result['macro_f1'],f1_score(y,pred,labels=[0,1],average='macro',zero_division=0),atol=1e-14,rtol=0):
        raise ValueError('Macro-F1 count identity failed')
    return result


def scope_scores(predictions,scope):
    if scope in ('ood_mean','ood_split_mean'):
        if not set(OOD).issubset(predictions):return None
        values=[binary_scores(predictions[split]) for split in OOD]
        return {metric:float(np.mean([row[metric] for row in values])) if all(row[metric] is not None for row in values) else None
            for metric in ('accuracy','negative_f1','positive_f1','macro_f1','weighted_f1','positive_recall','negative_recall','average_precision')}
    splits=OOD if scope=='ood_pooled' else GENERATORS[scope] if scope in GENERATORS else (scope,)
    if not set(splits).issubset(predictions):return None
    return binary_scores([row for split in splits for row in predictions[split]])


def cohort(values,seeds):
    available=sorted(set(values)&set(seeds));missing=sorted(set(seeds)-set(values))
    vector=[float(values[seed]) for seed in available]
    if any(not np.isfinite(v) for v in vector):raise ValueError('Nonfinite cohort metric')
    return {'n':len(vector),'seed_ids':json.dumps(available),'missing_seeds':json.dumps(missing),
        'mean':float(np.mean(vector)) if vector and not missing else None,
        'sample_sd':float(np.std(vector,ddof=1)) if len(vector)>1 and not missing else None,
        'seed_values':json.dumps(dict(zip(available,vector)),sort_keys=True),
        'status':'measured' if not missing and vector else 'pending_incomplete_cohort'}


def transitions(rows,label=None):
    selected=[row for row in rows if label is None or int(row['target'])==label]
    counts=defaultdict(int)
    for row in selected:
        before=int(row['base_prediction'])==int(row['target']);after=int(row['prediction'])==int(row['target'])
        counts['CC' if before and after else 'CW' if before else 'WC' if after else 'WW']+=1
    cc,cw,wc,ww=(counts[key] for key in ('CC','CW','WC','WW'));n=len(selected)
    if cc+cw+wc+ww!=n:raise ValueError('Transition conservation failed')
    return {'N':n,'CC':cc,'CW':cw,'WC':wc,'WW':ww,
        'ECR':wc/(wc+ww) if wc+ww else None,'PPR':cc/(cc+cw) if cc+cw else None,
        'WC_CW_ratio':wc/cw if cw else None,'ratio_status':'finite' if cw else 'infinite' if wc else 'undefined_no_changes',
        'net_accuracy_or_recall_gain':(wc-cw)/n if n else None,
        'correct_before':cc+cw,'correct_after':cc+wc}


def keyed(rows,*,condition=None):
    result={}
    for row in rows:
        if condition is not None and row.get('condition')!=condition:continue
        key=row['split'],row.get('id',row.get('sample_id'))
        if key in result:raise ValueError('Duplicate split/sample composite key')
        result[key]=row
    return result
