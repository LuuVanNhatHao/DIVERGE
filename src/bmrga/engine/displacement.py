"""Validation-only displacement matching for the discriminative gate control."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import yaml

from ..utils.config import path_of
from ..utils.runtime import move_batch,progress
from .checkpoint import environment_identity


def calibrate_discriminative_gate(model,loader,cfg,device,epoch):
    reference=path_of(cfg['training']['curriculum']['displacement_reference_run'])
    subdir=cfg['evaluation']['discriminative']['validation_output_subdir']
    root=reference/subdir
    record=yaml.safe_load((root/'reference.yaml').read_text(encoding='utf8'))
    manifest=yaml.safe_load((root/'manifest.yaml').read_text(encoding='utf8'))
    receipt=yaml.safe_load((reference/'stage_completion.yaml').read_text(encoding='utf8'))
    binding=record['binding']
    expected={'seed':cfg['project']['seed'],'dataset':cfg['data']['dataset'],
              'protocol_sha256':cfg['project']['protocol_sha256'],
              'source_sha256':environment_identity(device)['source_sha256']}
    if any(binding.get(key)!=value for key,value in expected.items()) or binding['checkpoint_sha256']!=receipt['checkpoint_sha256']:
        raise ValueError('Matched gate reference seed/dataset/source/protocol/selection differs')
    path=root/'geometry.csv'
    if manifest.get('status')!='complete' or hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['files']['geometry.csv']:
        raise ValueError('Full validation displacement evidence is incomplete or modified')
    with path.open(encoding='utf8',newline='') as handle:rows=list(csv.DictReader(handle))
    if sorted(row['id'] for row in rows)!=sorted(row['id'] for row in loader.dataset.rows):
        raise ValueError('Matched gate reference validation sample IDs differ')
    direct=model.geometry.mode=='direct_logit'
    columns=('centered_logit_displacement',) if direct else ('text_displacement','vision_displacement')
    target_values=np.asarray([[float(row[column]) for column in columns] for row in rows])
    target=np.mean(target_values,axis=0)
    options=cfg['evaluation']['discriminative']['settings']
    grid=cfg['diverge']['diagnostics']['logit_scales'] if direct else options['match_scales']
    measurements=np.zeros((len(grid),len(columns)));samples=0
    distributions=[[] for _ in grid]
    model.eval()
    with torch.inference_mode():
        for original in progress(loader,cfg,desc='Match gate displacement on validation only',unit='batch'):
            batch=move_batch(original,cfg,device)
            encoded=model.encode_modalities(**{key:batch[key] for key in ('input_ids','attention_mask','pixel_values')})
            for index,scale in enumerate(grid):
                output=model.classify_embeddings(encoded,displacement_scale=scale)
                if direct:
                    delta=output['logits']-output['base_logits'];delta=delta-delta.mean(-1,keepdim=True)
                    observed=delta.norm(dim=-1)[:,None].cpu().numpy()
                else:
                    observed=np.stack([(output[f'weights_{m}']-output[f'base_weights_{m}']).abs().mean(-1).cpu().numpy() for m in ('t','v')],-1)
                measurements[index]+=observed.sum(0);distributions[index].extend(observed.tolist())
            samples+=len(batch['id'])
    measurements/=samples
    relative=np.abs(measurements-target)/np.maximum(target,cfg['geometry']['qp_lipschitz_floor'])
    best=min(range(len(grid)),key=lambda index:(float(relative[index].mean()),abs(grid[index]-1.),grid[index]))
    scale=grid[best]
    model.geometry._displacement_scale.fill_(scale)
    tolerance=cfg['diverge']['diagnostics']['logit_match_tolerance'] if direct else options['match_relative_tolerance']
    result={'kind':'validation_displacement_match','epoch':epoch,'scale':scale,
        'status':'matched' if float(relative[best].max())<=tolerance else 'outside_tolerance',
        'reference_checkpoint_sha256':binding['checkpoint_sha256'],'reference_evidence_sha256':manifest['files']['geometry.csv'],
        'reference_run':str(reference),'target':target.tolist(),'achieved':measurements[best].tolist(),
        'relative_errors':relative[best].tolist(),'sample_ids_sha256':hashlib.sha256(json.dumps(sorted(row['id'] for row in rows)).encode()).hexdigest(),
        'statistic':'centered_logit_l2' if direct else 'mean_absolute_metric_weight',
        'quantile_levels':[0.,.25,.5,.75,1.],
        'target_quantiles':np.quantile(target_values,[0.,.25,.5,.75,1.],axis=0).tolist(),
        'achieved_quantiles':np.quantile(np.asarray(distributions[best]),[0.,.25,.5,.75,1.],axis=0).tolist(),
        'zero_target_handling':'absolute error divided by max(target,configured_lipschitz_floor)',
        'threshold_fitting':'performed_after_this_calibration_on_validation_only'}
    return result
