"""Common-threshold metrics with separate, explicitly fitted secondary results."""
from __future__ import annotations
import copy
import math
import numpy as np
from diverge_v2.metrics import score_records,choose_threshold,transitions
from .panel import identities


def baseline_rows(rows):
    return [{**r,'prob_0':float(r['base_prob_0']),'prob_1':float(r['base_prob_1'])} for r in rows]


def threshold_specs(rows,reference_threshold,model_threshold,base,*,metric_control=False):
    identities(rows)
    for t in [reference_threshold,model_threshold]:
        if not isinstance(t,(int,float)) or not math.isfinite(t) or not 0<=t<=1:raise ValueError('Invalid bound decision threshold')
    fitted,_=choose_threshold(rows,base['training']['threshold'],base)
    result=[{'mode':'source_D8','threshold':float(reference_threshold),'fitted_on_current_panel':False,'common_operating_point':True},
            {'mode':'fixed_05','threshold':.5,'fitted_on_current_panel':False,'common_operating_point':True},
            {'mode':'policy_refit','threshold':float(fitted),'fitted_on_current_panel':True,'common_operating_point':False}]
    if metric_control:result.append({'mode':'source_model','threshold':float(model_threshold),'fitted_on_current_panel':False,'common_operating_point':False})
    return result


def measure(rows,settings,labels,*,reference_base=None):
    """All own-base comparisons use the same threshold as the adapted readout.

    Common D8-reference transitions exist only for common operating points.
    Independently fitted policies cannot masquerade as same-threshold evidence.
    """
    identities(rows);outputs=[]
    if reference_base is not None:
        if identities(rows)!=identities(reference_base):raise ValueError('D8 reference and policy inputs differ')
        reference={(r['id'],r['view']):r for r in reference_base}
    for spec in settings:
        t=float(spec['threshold'])
        for view in sorted({r['view'] for r in rows}):
            selected=[r for r in rows if r['view']==view];baseline=baseline_rows(selected)
            metric,pred,_=score_records(selected,labels,t);bm,bpred,_=score_records(baseline,labels,t)
            truth=np.asarray([int(r['target']) for r in selected])
            entry={'threshold_mode':spec['mode'],'threshold':t,'view':view,
                'fitted_on_current_panel':spec['fitted_on_current_panel'],'common_operating_point':spec['common_operating_point'],
                **metric,**{'own_'+k:v for k,v in transitions(bpred,pred,truth).items()},
                'base_macro_f1':bm['macro_f1'],'macro_f1_gain':metric['macro_f1']-bm['macro_f1'],
                'base_nll':bm['nll'],'nll_gain':bm['nll']-metric['nll'],
                'base_binary_brier':bm['binary_brier'],'brier_gain':bm['binary_brier']-metric['binary_brier'],
                'base_roc_auc':bm['roc_auc'],'roc_auc_gain':metric['roc_auc']-bm['roc_auc'],
                'official_test_used':False,'role':'development'}
            if reference_base is not None and spec['common_operating_point']:
                rr=[reference[r['id'],r['view']] for r in selected]
                _,rp,_=score_records(rr,labels,t)
                entry.update({'ref_'+k:v for k,v in transitions(rp,pred,truth).items()})
                entry['reference_error_set']='D8 base at the same fixed threshold'
            else:entry['reference_error_set']='not shared across policies; secondary comparison only'
            outputs.append(entry)
    return outputs
