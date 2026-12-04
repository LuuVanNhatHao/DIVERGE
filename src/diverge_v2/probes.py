"""Frozen correctness baselines, fitted on R and calibrated on A, never on test."""
from __future__ import annotations

import numpy as np
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from .auxiliary import cache_role
from .calibration import platt_fit


def fit(model,roles,cfg,base,seed,device):
    if model.legacy:return {'status':'not_applicable_v1_reference','models':[]}
    caches={name:cache_role(model,roles[name],cfg,base,seed,0,device,views=cfg['roles']['auxiliary_views'])
            for name in ('reliability_fit','calibration_A')}
    result=[]
    for m in range(2):
        def arrays(role):
            rows=caches[role]
            features=torch.cat([r['features'][:,m] for r in rows]).numpy()
            logits=torch.cat([r['base_logits'][:,m] for r in rows]).numpy()
            target=(logits.argmax(-1)==torch.cat([r['labels'] for r in rows]).numpy()).astype(int)
            probability=torch.as_tensor(logits).softmax(-1).numpy().max(-1)
            confidence=np.log(np.clip(probability,1e-8,1-1e-8)/(1-np.clip(probability,1e-8,1-1e-8)))
            return features,target,confidence
        x,y,_=arrays('reliability_fit');xa,ya,ca=arrays('calibration_A')
        if len(np.unique(y))<2 or len(y)<cfg['calibration']['minimum_samples']:
            result.append({'modality':m,'status':'unqualified_fit_support','qualified':False,'samples':len(y)});continue
        mean=x.mean(0);std=np.maximum(x.std(0),1e-6)
        probe=LogisticRegression(C=cfg['calibration']['probe_regularization'],
            max_iter=cfg['calibration']['probe_max_iterations'],solver='lbfgs',random_state=seed)
        probe.fit((x-mean)/std,y)
        qualified=bool(np.max(probe.n_iter_)<cfg['calibration']['probe_max_iterations'])
        pa=probe.decision_function((xa-mean)/std)
        calibration=platt_fit(pa,ya,cfg['calibration']);confidence_calibration=platt_fit(ca,ya,cfg['calibration'])
        result.append({'modality':m,'qualified':qualified and calibration['qualified'],
            'status':'fitted' if qualified else 'unqualified_optimizer_limit','fit_role':'reliability_fit',
            'calibration_role':'calibration_A','samples':len(y),'target':'base_modality_argmax_correct',
            'mean':mean.tolist(),'std':std.tolist(),'coefficient':probe.coef_[0].tolist(),
            'intercept':float(probe.intercept_[0]),'calibration':calibration,'confidence_calibration':confidence_calibration})
    return {'status':'fit_on_train_roles_only','models':result,'test_fitting':False}


def evaluate(output,model):
    if not model.get('qualified'):return None
    m=model['modality'];features=output['local'][m]['features'].detach().cpu().numpy()
    score=((features-np.asarray(model['mean']))/np.asarray(model['std']))@np.asarray(model['coefficient'])+model['intercept']
    cal=model['calibration'];probability=expit(cal['slope']*score+cal['intercept'])
    native=output['base_modality_logits'][:,m].softmax(-1).amax(-1).detach().cpu().numpy()
    confidence_score=np.log(np.clip(native,1e-8,1-1e-8)/(1-np.clip(native,1e-8,1-1e-8)))
    c=model['confidence_calibration']
    return {'linear_probe':probability,'raw_confidence':native,
        'calibrated_confidence':expit(c['slope']*confidence_score+c['intercept']) if c['qualified'] else None}
