"""Train-only auxiliary estimators on the frozen, selected classifier.

Actual CAR is exported unchanged and is the deployed preservation weight. The
linear probe is fit on one image-group subdivision of the held-out train role;
its sigmoid calibrator and the scalar-confidence estimator use another. Neither
test nor official validation labels fit these estimators. Single-class fitting
roles produce an explicit unavailable estimator, never an invented predictor.
"""
from __future__ import annotations
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..models.evidence import feature_schema,modality_feature_mask
from ..data.schema import fingerprint
from ..utils.config import output_dir,path_of
from ..utils.io import dump_yaml,write_csv
from ..utils.runtime import progress,move_batch
from .metrics import correctness_calibration_metrics


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def _fit(x,y,settings,*,standardize=True):
    if len(np.unique(y))<2:return {'status':'unavailable_single_fit_class'}
    scaler=StandardScaler().fit(x) if standardize else None
    transformed=scaler.transform(x) if scaler is not None else x
    model=LogisticRegression(C=settings['regularization_c'],max_iter=settings['max_iterations'],
        tol=settings['tolerance'],random_state=settings['partition_seed']).fit(transformed,y)
    if int(model.n_iter_.max())>=settings['max_iterations']:
        return {'status':'failed_optimizer_iteration_limit','iterations':model.n_iter_.tolist()}
    return {'status':'complete','classes':model.classes_.tolist(),
        'coefficient':model.coef_.tolist(),'intercept':model.intercept_.tolist(),
        'mean':scaler.mean_.tolist() if scaler is not None else None,
        'scale':scaler.scale_.tolist() if scaler is not None else None}


def predict(estimator,features,*,probability=True):
    if estimator['status']!='complete':raise ValueError('Cannot use an unavailable estimator')
    x=np.asarray(features,dtype=np.float64)
    if estimator['mean'] is not None:x=(x-np.asarray(estimator['mean']))/np.asarray(estimator['scale'])
    scores=x@np.asarray(estimator['coefficient']).T+np.asarray(estimator['intercept'])
    if not probability:return scores
    if len(estimator['classes'])==2 and scores.shape[1]==1:
        from scipy.special import expit
        p=expit(scores[:,0]);return np.column_stack((1-p,p))
    from scipy.special import softmax
    return softmax(scores,axis=1)


def group_calibration_partition(groups,fraction,seed):
    groups=np.asarray(groups)
    distinct=sorted(set(groups.tolist()))
    if len(distinct)<2:raise ValueError('Probability calibration requires two independent image groups')
    n=max(1,min(len(distinct)-1,round(len(distinct)*fraction)))
    chosen=set(np.random.default_rng(seed).permutation(distinct)[:n])
    calibration=np.array([group in chosen for group in groups])
    return np.flatnonzero(~calibration),np.flatnonzero(calibration)


def prepare_estimators(model,cfg,identity,device,tokenizer,processor,*,loader_cfg=None):
    """Fit once per selected checkpoint; persist interpretable estimator state."""
    from ..data.loader import make_loader,loader_from_dataset
    from ..data.partition import training_roles
    from .checkpoint import capture_rng,restore_rng
    options=cfg['diverge']['correctness']
    root=output_dir(cfg)/options['output_subdir'];marker=root/'estimators.yaml'
    schema=feature_schema(model.geometry.dim,model.geometry.classes,model.geometry.anchors)
    binding={'checkpoint_sha256':identity['checkpoint_sha256'],'config_sha256':digest(cfg),
             'feature_schema_sha256':digest(schema),'settings':options}
    if marker.is_file():
        saved=yaml.safe_load(marker.read_text(encoding='utf8'))
        if saved['binding']!=binding:raise ValueError('Auxiliary estimator checkpoint/configuration differs')
        for name,checksum in saved['files'].items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=checksum:raise ValueError('Estimator fitting evidence changed')
        return saved
    root.mkdir(parents=True,exist_ok=True)
    seed_cfg=json.loads(json.dumps(cfg));seed_cfg['training'].update(num_workers=0,persistent_workers=False,
        batch_size=cfg['training']['cpu_batch_size'],eval_batch_size=cfg['training']['cpu_batch_size'])
    rng=capture_rng()
    try:
        train=make_loader(seed_cfg,'train',tokenizer,processor,False)
        roles,role_hash=training_roles(train.dataset,cfg)
        observations={}
        image_cache={}
        with torch.inference_mode():
            for role,dataset in roles.items():
                features=[];correct=[];confidence=[];ids=[];groups=[];labels=[]
                loader=loader_from_dataset(loader_cfg or cfg,dataset,False)
                source={row['id']:row for row in dataset.rows}
                for original in progress(loader,cfg,desc=f'Frozen auxiliary features: {role}',unit='batch'):
                    batch=move_batch(original,cfg,device)
                    out=model(**{k:batch[k] for k in ('input_ids','attention_mask','pixel_values')},return_research_state=True)
                    features.extend(out['observable_features'].cpu().numpy());labels.extend(batch['labels'].cpu().tolist())
                    pred=torch.stack([out[f'base_{m}_logits'].argmax(-1) for m in ('text','vision')],-1)
                    correct.extend((pred==batch['labels'][:,None]).cpu().numpy())
                    confidence.extend(torch.stack([out[f'base_{m}_logits'].softmax(-1).amax(-1) for m in ('text','vision')],-1).cpu().numpy())
                    for sample in batch['id']:
                        path=path_of(source[sample]['image_path'])
                        if path not in image_cache:image_cache[path]=hashlib.sha256(path.read_bytes()).hexdigest()
                        ids.append(sample);groups.append(image_cache[path])
                observations[role]={'features':np.asarray(features),'correct':np.asarray(correct,dtype=int),
                    'confidence':np.asarray(confidence),'ids':ids,'groups':groups,'labels':np.asarray(labels)}
        fit=observations['calibration']
        train_indices,calibration_indices=group_calibration_partition(fit['groups'],options['calibration_fraction'],options['partition_seed'])
        fit_ids=[fit['ids'][i] for i in train_indices];cal_ids=[fit['ids'][i] for i in calibration_indices]
        if set(fit_ids)&set(cal_ids):raise RuntimeError('Estimator fitting/calibration identities overlap')
        fit_hash=digest(fit_ids);cal_hash=digest(cal_ids)
        estimators={};auxiliary={}
        for i,modality in enumerate(('text','vision')):
            target=fit['correct'][:,i]
            probe=_fit(fit['features'][train_indices],target[train_indices],options)
            if probe['status']=='complete':
                calibration_score=predict(probe,fit['features'][calibration_indices],probability=False)
                calibrator=_fit(calibration_score,target[calibration_indices],options,standardize=False)
            else:calibrator={'status':'unavailable_probe'}
            scalar=_fit(fit['confidence'][calibration_indices,i,None],target[calibration_indices],options,standardize=False)
            estimators[modality]={'probe':probe,'probe_calibrator':calibrator,'confidence':scalar}
            logging.info('Correctness estimators %s | probe=%s | probe calibration=%s | scalar confidence=%s; official-train only',
                modality,probe['status'],calibrator['status'],scalar['status'])
            mask=modality_feature_mask(model.geometry.dim,model.geometry.classes,model.geometry.anchors,modality).numpy()
            evidence_fit=observations['fit']
            auxiliary[modality]={'mask':mask.tolist(),
                'estimator':_fit(evidence_fit['features']*mask,evidence_fit['labels'],options)}
        roster=[{'id':sample,'image_group_sha256':group,'role':'estimator_fit' if index in set(train_indices) else 'probability_calibration'}
                for index,(sample,group) in enumerate(zip(fit['ids'],fit['groups']))]
        write_csv(root/'fitting_roster.csv',roster)
        arrays={f'{role}_{key}':value for role,values in observations.items()
                for key,value in values.items() if key in ('features','correct','confidence','labels')}
        np.savez_compressed(root/'development_features.npz',**arrays)
        saved={'status':'complete','binding':binding,'feature_schema':schema,'train_roles_sha256':role_hash,
            'fit_manifest_sha256':fit_hash,'calibration_manifest_sha256':cal_hash,
            'fit_ids':fit_ids,'calibration_ids':cal_ids,'base_fit_ids':observations['fit']['ids'],
            'car_fit_ids':fit['ids'],'estimators':estimators,'auxiliary_evidence':auxiliary,
            'actual_car_policy':'unmodified_deployed_sigmoid; fitted on entire held-out train role; no posthoc CAR calibration',
            'files':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ('fitting_roster.csv','development_features.npz')}}
        saved['estimator_checkpoint_sha256']=digest(saved)
        dump_yaml(marker,saved)
        return saved
    finally:restore_rng(rng)


def auxiliary_evidence(bundle,modality,features):
    entry=bundle['auxiliary_evidence'][modality]
    return predict(entry['estimator'],np.asarray(features)*np.asarray(entry['mask']))


def correctness_records(bundle,features,confidence,actual_car,base_predictions,labels,ids,identity,split):
    """Return keyed probabilities with explicit estimator availability."""
    if set(ids)&set(bundle['car_fit_ids']+bundle['base_fit_ids']):
        raise ValueError('S4 evaluation intersects authorized development fitting identities')
    rows=[];metrics=[];availability=[]
    for column,modality in enumerate(('text','vision')):
        estimators=bundle['estimators'][modality]
        values={'actual_car':actual_car[:,column]}
        if estimators['confidence']['status']=='complete':
            values['calibrated_confidence']=predict(estimators['confidence'],confidence[:,column,None])[:,1]
        if estimators['probe']['status']=='complete' and estimators['probe_calibrator']['status']=='complete':
            raw=predict(estimators['probe'],features,probability=False)
            values['linear_correctness_probe']=predict(estimators['probe_calibrator'],raw)[:,1]
        for estimator in ('actual_car','calibrated_confidence','linear_correctness_probe'):
            if estimator not in values:
                availability.append({'modality':modality,'estimator':estimator,'status':'pending_single_class_or_failed_fitting'})
                continue
            target=(base_predictions[:,column]==labels).astype(int)
            probability=np.asarray(values[estimator])
            quality=correctness_calibration_metrics(target,probability,bins=15)
            quality.pop('bins')
            metrics.append({**identity,'split':split,'modality':modality,'estimator':estimator,**quality})
            for i,sample in enumerate(ids):
                rows.append({**identity,'split':split,'sample_id':sample,'modality':modality,'estimator_id':estimator,
                    'base_pred':int(base_predictions[i,column]),'correctness_label':int(target[i]),
                    'raw_score':float(actual_car[i,column] if estimator=='actual_car' else confidence[i,column] if estimator=='calibrated_confidence' else raw[i,0]),
                    'calibrated_probability':float(probability[i]),'probability_policy':'raw_deployed' if estimator=='actual_car' else 'group_disjoint_sigmoid',
                    'estimator_checkpoint_hash':identity['checkpoint_sha256'] if estimator=='actual_car' else bundle['estimator_checkpoint_sha256'],
                    'feature_schema_hash':bundle['binding']['feature_schema_sha256'],
                    'fit_manifest_hash':digest(bundle['car_fit_ids']) if estimator=='actual_car' else
                        digest(bundle['base_fit_ids']) if estimator=='calibrated_confidence' else bundle['fit_manifest_sha256'],
                    'calibration_manifest_hash':None if estimator=='actual_car' else bundle['calibration_manifest_sha256']})
    return rows,metrics,availability
