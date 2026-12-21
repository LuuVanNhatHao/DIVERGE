"""Development-only threshold fitting and unchanged sklearn report primitives."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score
from diverge.core.scores import report_and_metrics
from diverge.execution import progress


def choose_threshold(records,settings,base):
    if not records or {r['role'] for r in records}!={'development'}:
        raise ValueError('Threshold fitting is authorized only on the held-out train development role')
    if settings['objective']!='macro_f1':raise ValueError('DIVERGE development threshold objective is macro F1')
    views=sorted({r['view'] for r in records});scores=[]
    grid=np.linspace(settings['min'],settings['max'],settings['num_steps']) if settings['enabled'] else [.5]
    for threshold in progress(grid,base,desc='Fit development clean/stress threshold',unit='threshold'):
        per_view=[]
        for view in views:
            rows=[r for r in records if r['view']==view]
            per_view.append(f1_score([r['target'] for r in rows],[r['prob_1']>=threshold for r in rows],
                                     labels=[0,1],average='macro',zero_division=0))
        scores.append((float(np.mean(per_view)),float(threshold)))
    best=max(value for value,_ in scores)
    tied=[threshold for value,threshold in scores if abs(value-best)<=1e-12]
    if settings['tie_break']=='closest_to_0.5':chosen=min(tied,key=lambda v:(abs(v-.5),v))
    elif settings['tie_break']=='lowest':chosen=min(tied)
    elif settings['tie_break']=='highest':chosen=max(tied)
    else:raise ValueError('Unknown threshold tie policy')
    return chosen,best


def score_records(records,labels,threshold,*,print_report=False,title='DIVERGE VALIDATION'):
    if not records:raise ValueError('Cannot score an empty split')
    probabilities=np.asarray([[r['prob_0'],r['prob_1']] for r in records],dtype=float)
    truth=np.asarray([r['target'] for r in records],dtype=np.int64)
    predicted,report,metrics,confusion=report_and_metrics(truth,probabilities,labels,threshold,4)
    metrics['nll']=float(-np.log(np.maximum(probabilities[np.arange(len(truth)),truth],1e-12)).mean())
    if print_report:
        print(f'=== {title} classification_report | threshold={threshold:.8f} ===',flush=True)
        print(report,flush=True)
    return metrics,predicted,confusion


def transitions(base,adapted,truth):
    a=np.asarray(base)==np.asarray(truth);b=np.asarray(adapted)==np.asarray(truth)
    cc,cw,wc,ww=(int(np.sum(mask)) for mask in (a&b,a&~b,~a&b,~a&~b))
    return {'CC':cc,'CW':cw,'WC':wc,'WW':ww,'N':len(a),
            'ECR':wc/(wc+ww) if wc+ww else None,'preservation':cc/(cc+cw) if cc+cw else None,
            'net_accuracy_gain':(wc-cw)/len(a),'changed_predictions':cw+wc}
