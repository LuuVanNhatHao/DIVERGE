"""Canonical inference, immutable assembled bundles and strict decision parity.

No labels enter the model or the bundle scale. Labels are used only to check
that two evidence files describe the same observations.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import torch

from . import checkpoint
from .auxiliary import move
from .loss import unchanged_eval
from .provenance import digest, file_hash, read_sealed, sealed, write_json, write_csv
from bmrga.utils.runtime import progress


def tensor_hash(value):
    value=value.detach().cpu().contiguous()
    h=hashlib.sha256(str((str(value.dtype),tuple(value.shape))).encode())
    h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def state_hash(state):
    return digest({name:tensor_hash(value) for name,value in sorted(state.items())})


def input_hashes(batch):
    return [digest({key:tensor_hash(batch[key][i]) for key in ('input_ids','attention_mask','pixel_values')})
            for i in range(len(batch['id']))]


def capture(model,loader,base,device,*,adapt,role,threshold=None,intervention='full'):
    """Selection and replay share this exact encoder/head path and batch layout."""
    records=[]
    with unchanged_eval(model),torch.no_grad():
        for original in progress(loader,base,desc='Canonical V2 '+role,unit='batch'):
            hashes=input_hashes(original)
            batch=move(original,device,base['training']['non_blocking_transfer'])
            output=model(**{k:batch[k] for k in ('input_ids','attention_mask','pixel_values')},
                         adapt=adapt,intervention=intervention)
            logits=output['logits'].float().cpu();base_logits=output['base_logits'].float().cpu()
            probabilities=logits.softmax(-1).numpy();baseline=base_logits.softmax(-1).numpy()
            for i,identity in enumerate(batch['id']):
                row={'id':identity,'view':batch.get('view',['clean']*len(logits))[i],'role':role,
                     'target':int(batch['labels'][i]),'input_sha256':hashes[i]}
                for c in range(logits.shape[-1]):
                    row.update({f'logit_{c}':float(logits[i,c]),f'base_logit_{c}':float(base_logits[i,c]),
                                f'prob_{c}':float(probabilities[i,c]),f'base_prob_{c}':float(baseline[i,c])})
                if threshold is not None:row.update(threshold=float(threshold),prediction=int(probabilities[i,1]>=threshold))
                records.append(row)
    keys=[(r['id'],r['view'],r['role']) for r in records]
    if not records or len(set(keys))!=len(keys):raise ValueError('Canonical evidence requires unique, nonempty ID/view/role keys')
    return records


def parity(expected,actual,settings,*,precision='fp32',require_inputs=True):
    def keyed(rows):
        result={(r['id'],r['view'],r['role']):r for r in rows}
        if len(result)!=len(rows):raise ValueError('Duplicate canonical parity key')
        return result
    left,right=keyed(expected),keyed(actual)
    if not left or left.keys()!=right.keys():raise ValueError('Canonical prediction coverage differs')
    prefix='fp32' if precision in ('fp32','float32') else 'amp'
    atol,rtol=settings[prefix+'_atol'],settings[prefix+'_rtol']
    failures=[];max_error=0.;near=0;label_errors=0;metadata_errors=0
    for key,row in left.items():
        other=right[key];threshold=float(row['threshold'])
        metadata=(int(row['target'])==int(other['target']) and threshold==float(other['threshold']))
        if require_inputs:metadata=metadata and row.get('input_sha256')==other.get('input_sha256') and bool(row.get('input_sha256'))
        names=[k for k in row if k.startswith(('prob_','logit_','base_prob_','base_logit_'))]
        if not names:raise ValueError('Parity requires raw logits or probabilities')
        a=np.asarray([float(row[k]) for k in names]);b=np.asarray([float(other[k]) for k in names])
        finite=np.isfinite(a).all() and np.isfinite(b).all()
        if finite:max_error=max(max_error,float(np.max(abs(a-b))))
        expected_label=int(float(row['prob_1'])>=threshold)
        actual_label=int(float(other['prob_1'])>=threshold)
        decisions=(expected_label==actual_label and int(row['prediction'])==expected_label and
                   int(other['prediction'])==actual_label)
        label_errors+=not decisions;metadata_errors+=not metadata
        near+=abs(float(row['prob_1'])-threshold)<=settings['boundary_distance']
        if not metadata or not decisions or not finite or not np.allclose(a,b,atol=atol,rtol=rtol):
            failures.append({'id':key[0],'view':key[1],'role':key[2],'metadata_equal':metadata,
                             'decision_equal':decisions,'finite':bool(finite)})
    return {'status':'passed' if not failures else 'failed','samples':len(left),'failures':failures,
            'decision_disagreements':label_errors,'metadata_disagreements':metadata_errors,
            'maximum_absolute_error':max_error,'near_boundary_samples':near,'atol':atol,'rtol':rtol,
            'decision_tolerance':0,'precision':precision}


def bundle_path(root):return Path(root)/'evaluation_bundle.pt'


def write_bundle(root,model,payload,selected,cfg,base,*,configuration_base=None):
    """All inference parameters and buffers; explicitly not an optimizer resume."""
    root=Path(root);path=bundle_path(root);metadata_path=root/'evaluation_bundle.json'
    metadata=sealed({'schema_version':1,'kind':'diverge_v2_canonical_inference_bundle',
        'binding':payload['binding'],'execution_source_sha256':payload['execution_source_sha256'],
        'state_sha256':state_hash(model.state_dict()),'main_snapshot_sha256':checkpoint.main_snapshot(model),
        'auxiliary_sha256':digest(payload['auxiliary']),'auxiliary':payload['auxiliary'],
        'threshold':float(selected['threshold']),'selected_epoch':int(selected['epoch']),
        'view_policy':'selected_epoch','views':cfg['selection']['views'],'precision':base['training']['precision'],
        'eval_batch_size':base['training']['eval_batch_size'],
        'preprocessing_sha256':digest({'data':base['data'],'model':base['model']}),
        'development_predictions_sha256':file_hash(root/'development_predictions.csv'),
        'resumable':False,'official_test_used_for_selection':False})
    if metadata_path.is_file():
        existing=read_sealed(metadata_path)
        if any(existing.get(k)!=v for k,v in metadata.items() if k!='sha256'):
            raise ValueError('An immutable evaluation bundle already differs')
        load_bundle(root,model,expected_binding=payload['binding'],cfg=cfg,base=configuration_base or base)
        return existing
    checkpoint.save(path,{'kind':metadata['kind'],'metadata':metadata,'model':model.state_dict()})
    metadata={**metadata,'bundle_file_sha256':file_hash(path)}
    # Seal the inventory including the actual archive digest.
    metadata=sealed({k:v for k,v in metadata.items() if k!='sha256'})
    write_json(metadata_path,metadata)
    return metadata


def load_bundle(root,model,*,expected_binding=None,cfg=None,base=None):
    from .phase_b_retention import available_bundle
    root=Path(root);metadata=read_sealed(root/'evaluation_bundle.json');path=available_bundle(root)
    if file_hash(path)!=metadata['bundle_file_sha256']:raise ValueError('Inference bundle file digest differs')
    saved=torch.load(path,map_location='cpu',weights_only=False)
    embedded=saved['metadata']
    if saved.get('kind')!=metadata['kind'] or any(metadata.get(k)!=v for k,v in embedded.items() if k!='sha256'):
        raise ValueError('Inference bundle embedded identity differs')
    if expected_binding is not None and metadata['binding']!=expected_binding:raise ValueError('Inference bundle source/config/role/run binding differs')
    from .provenance import numerical_environment
    if 'numerical_environment' in metadata['binding'] and metadata['binding']['numerical_environment']!=numerical_environment():
        raise ValueError('Inference numerical package environment differs')
    if cfg is not None and base is not None:
        from .provenance import config_identity,source_manifest
        if config_identity(cfg,base)!=metadata['binding']['config_sha256']:raise ValueError('Inference bundle configuration differs')
        current=source_manifest()
        accepted={current['numerical_sha256'],current.get('training_sha256')}
        if metadata['execution_source_sha256'] not in accepted:raise ValueError('Inference bundle numerical execution source differs')
        if digest({'data':base['data'],'model':base['model']})!=metadata['preprocessing_sha256']:raise ValueError('Inference preprocessing differs')
    if state_hash(saved['model'])!=metadata['state_sha256']:raise ValueError('Assembled inference buffers/parameters differ')
    model.load_state_dict(saved['model'],strict=True);model.configure_stage('joint')
    if state_hash(model.state_dict())!=metadata['state_sha256']:raise ValueError('Strict assembled model reload differs')
    if checkpoint.main_snapshot(model)!=metadata['main_snapshot_sha256']:raise ValueError('Base/local snapshot differs after bundle reload')
    return metadata


def _merge(parts,sizes,path=''):
    first=parts[0]
    if isinstance(first,torch.Tensor):
        if path.endswith('unsupported_anchor_classes'):
            if not all(torch.equal(first,x) for x in parts):raise ValueError('Global support masks differ across chunks')
            return first
        if first.ndim==0 and path.startswith('.diagnostics.'):
            values=torch.stack(parts);name=path.rsplit('.',1)[-1]
            if name.startswith('min_'):return values.min()
            if name.startswith('max_') or name=='constraint_violation':return values.max()
            weights=values.new_tensor(sizes)
            return (values*weights).sum()/weights.sum()
        if all(x.ndim and x.shape[0]==n for x,n in zip(parts,sizes)):return torch.cat(parts,0)
        if not all(torch.equal(first,x) for x in parts):raise ValueError('Nonbatched diagnostic tensors differ: '+path)
        return first
    if isinstance(first,dict):return {k:_merge([x[k] for x in parts],sizes,path+'.'+k) for k in first}
    if isinstance(first,list):return [_merge([x[i] for x in parts],sizes,path+f'.{i}') for i in range(len(first))]
    if any(x!=first for x in parts):raise ValueError('Nonbatched diagnostic metadata differs: '+path)
    return first


def classify(model,encoded,base,**options):
    """Keep the native evaluation batch layout for cached interventions as well."""
    if 'phase_b' not in model.cfg:return model.classify_embeddings(encoded,**options)
    size=int(base['training']['eval_batch_size']);count=len(encoded['text']);parts=[];sizes=[]
    permutation=options.pop('donor_indices',None);context=None
    if permutation is not None:
        native=classify(model,encoded,base,adapt=True)
        context={'features':torch.stack([x['features'] for x in native['local']],1),
                 'p':native['evidence']['p'],'reliability':native['evidence']['reliability'],'present':native['present']}
    for start in range(0,count,size):
        stop=min(start+size,count);kw={}
        for name,value in options.items():
            kw[name]=value[start:stop] if isinstance(value,torch.Tensor) and value.ndim and value.shape[0]==count else value
        if context is not None:
            kw['donor_context']={k:v[permutation[start:stop]] for k,v in context.items()}
        parts.append(model.classify_embeddings({k:v[start:stop] for k,v in encoded.items()},**kw));sizes.append(stop-start)
    if not parts:raise ValueError('Empty canonical embedding cache')
    return _merge(parts,sizes)
