"""Immutable, checkpoint-bound inference interventions and relation references.

This module contains no dataset splitting, training or threshold selection.
Mean relations are validation-only; relation permutations never inspect labels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import re

import numpy as np
import yaml

from ..utils.io import dump_yaml
from ..utils.config import path_of


MODES = ('full', 'disable_adaptation', 'disable_preservation', 'identity_relation',
         'bias_only', 'linear_only', 'text_side_only', 'vision_side_only',
         'mean_relation', 'shuffled_relation', 'equal_budgets',
         'disable_alignment', 'displacement_matched_preservation')


@contextmanager
def fixed_head_state(module):
    """Reject and undo an inference intervention that changes head parameters.

    Snapshot only the small classification head, never the pretrained towers.
    This is an evaluation guard, not an extra synchronization inside PGD.
    """
    import torch
    def plain(value):
        return (value is None or isinstance(value,(str,bool,int,float)) or
            isinstance(value,(list,tuple)) and all(plain(item) for item in value) or
            isinstance(value,dict) and all(isinstance(key,str) and plain(item) for key,item in value.items()))
    structures=[]
    for child in module.modules():
        scalars={key:copy.deepcopy(value) for key,value in vars(child).items() if plain(value)}
        structures.append((child,dict(child._parameters),dict(child._buffers),dict(child._modules),
                           set(child._non_persistent_buffers_set),scalars))
    tensors={name:(value,value.detach().cpu().clone(),value.device,value.requires_grad)
             for name,value in list(module.named_parameters())+list(module.named_buffers())}
    try:
        yield
    finally:
        current=dict(list(module.named_parameters())+list(module.named_buffers()))
        changed=set(current)!=set(tensors) or any(
            current[name] is not original or current[name].dtype!=before.dtype or current[name].shape!=before.shape or
            current[name].device!=device or current[name].requires_grad!=trainable or
            not torch.equal(current[name].detach().cpu(),before)
            for name,(original,before,device,trainable) in tensors.items() if name in current)
        changed=changed or any({key:value for key,value in vars(child).items() if plain(value)}!=scalars
                              for child,_,_,_,_,scalars in structures)
        if changed:
            for child,parameters,buffers,children,nonpersistent,scalars in structures:
                child._parameters=parameters;child._buffers=buffers;child._modules=children
                child._non_persistent_buffers_set=nonpersistent
                for key,value in list(vars(child).items()):
                    if plain(value) and key not in scalars:delattr(child,key)
                for key,value in scalars.items():setattr(child,key,copy.deepcopy(value))
            with torch.no_grad():
                for original,before,device,trainable in tensors.values():
                    original.data=before.to(device=device).clone()
                    original.requires_grad_(trainable)
            raise RuntimeError('Inference intervention mutated fixed head state; original state restored')
_ROUTES = {'full':'full', 'disable_adaptation':'base',
           'disable_preservation':'no_preservation', 'identity_relation':'identity_relation',
           'bias_only':'bias_only', 'linear_only':'linear_only',
           'text_side_only':'image_to_text', 'vision_side_only':'text_to_vision',
           'mean_relation':'override_relation', 'shuffled_relation':'override_relation',
           'equal_budgets':'equal_budgets', 'disable_alignment':'disable_alignment',
           'displacement_matched_preservation':'no_preservation'}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(',', ':')).encode('utf8')).hexdigest()


def _sha(value, field):
    if not isinstance(value,str) or re.fullmatch('[0-9a-f]{64}',value) is None:
        raise ValueError(f'{field} must be a SHA256 hex digest')
    return value


def _ids(values):
    result=list(values)
    if (not result or any(not isinstance(value,str) or not value for value in result)
            or len(set(result))!=len(result)):
        raise ValueError('Relation operations require unique nonempty sample IDs')
    return result


def _array(value):
    if hasattr(value,'detach'):value=value.detach().cpu().numpy()
    result=np.asarray(value)
    if result.dtype.kind not in 'fiu' or not np.isfinite(result).all():
        raise ValueError('Relation reference arrays must be finite real numbers')
    return result.astype(np.float64,copy=False)


@dataclass(frozen=True)
class InterventionConfig:
    mode: str
    solver_steps: int | None = None
    permutation_seed: int | None = None
    reference_relation_path: str | None = None
    displacement_scale: float | None = None

    def __post_init__(self):
        if not isinstance(self.mode,str) or self.mode not in MODES:raise ValueError(f'Unknown intervention: {self.mode!r}')
        if self.solver_steps is not None and (type(self.solver_steps) is not int or self.solver_steps<0):
            raise ValueError('Intervention solver_steps must be null or a nonnegative integer')
        if self.permutation_seed is not None and (type(self.permutation_seed) is not int or not 0<=self.permutation_seed<2**32):
            raise ValueError('Intervention permutation_seed must be uint32')
        if self.mode=='shuffled_relation' and self.permutation_seed is None:
            raise ValueError('Shuffled relations require an explicit permutation seed')
        if self.mode!='shuffled_relation' and self.permutation_seed is not None:
            raise ValueError('Permutation seed belongs only to shuffled_relation')
        if self.reference_relation_path is not None:
            if self.mode!='mean_relation' or not isinstance(self.reference_relation_path,str) or not self.reference_relation_path:
                raise ValueError('Reference relation path belongs only to mean_relation')
        if self.displacement_scale is not None:
            if (self.mode!='displacement_matched_preservation' or type(self.displacement_scale) not in (int,float)
                    or not math.isfinite(self.displacement_scale) or self.displacement_scale<0):
                raise ValueError('A finite nonnegative matched scale belongs only to matched preservation')
        if self.mode=='disable_adaptation' and self.solver_steps not in (None,0):
            raise ValueError('Disable adaptation is exactly zero-step inference')

    @property
    def identity(self):
        return _digest(asdict(self))

    def geometry_kwargs(self, *, relation_override=None, matched_scale=None):
        """Translate the declared intervention, without mutating a model/config.

        No explicit budget means the same adaptive/fixed policy as Full. Base
        and explicit fixed-budget sweeps override adaptive stopping deliberately.
        Reference provenance is checked by ``resolve_intervention`` below.
        """
        result={'intervention':_ROUTES[self.mode]}
        if self.mode=='disable_adaptation':
            result.update(solver_steps=0,adaptive_stopping=False)
        elif self.solver_steps is not None:
            result.update(solver_steps=self.solver_steps,adaptive_stopping=False)
        if self.mode in ('mean_relation','shuffled_relation'):
            if not isinstance(relation_override,(tuple,list)) or len(relation_override)!=2:
                raise ValueError('This intervention requires an explicit R/b substitution')
            result['relation_override']=tuple(relation_override)
        elif relation_override is not None:
            raise ValueError('Relation substitution belongs only to mean/shuffled conditions')
        if self.mode=='displacement_matched_preservation':
            scale=self.displacement_scale if matched_scale is None else matched_scale
            if type(scale) not in (int,float) or not math.isfinite(scale) or scale<0:
                raise ValueError('Matched preservation requires its validation-fitted scale')
            result['displacement_scale']=float(scale)
        elif matched_scale is not None:
            raise ValueError('Matched scale belongs only to matched-preservation intervention')
        return result


def split_derangement(sample_ids, seed, split):
    """A whole-split cycle, invariant to input order/batch boundaries and labels."""
    ids=_ids(sample_ids)
    if len(ids)<2:raise ValueError('At least two samples are needed for a nonself relation permutation')
    if type(seed) is not int or not 0<=seed<2**32:raise ValueError('Permutation seed must be uint32')
    if not isinstance(split,str) or not split:raise ValueError('Permutation requires a split name')
    ordered=sorted(range(len(ids)),key=lambda index:hashlib.sha256(
        json.dumps([seed,split,ids[index]],ensure_ascii=False).encode('utf8')).digest())
    result=[None]*len(ids)
    for source,donor in zip(ordered,ordered[1:]+ordered[:1]):result[source]=donor
    return result


def permutation_identity(sample_ids, donor_indices, seed, split):
    ids=_ids(sample_ids);indices=list(donor_indices)
    if (len(indices)!=len(ids) or any(type(value) is not int for value in indices)
            or set(indices)!=set(range(len(ids))) or any(i==donor for i,donor in enumerate(indices))):
        raise ValueError('Relation donors must form a nonself whole-split permutation')
    expected=split_derangement(ids,seed,split)
    if indices!=expected:raise ValueError('Relation permutation differs from its declared seed/algorithm')
    pairs=sorted((ids[index],ids[donor]) for index,donor in enumerate(indices))
    return {'algorithm':'sha256_sorted_cycle_derangement','split':split,'seed':seed,'samples':len(ids),
            'sample_ids_sha256':_digest(sorted(ids)),'donor_mapping_sha256':_digest(pairs),
            'labels_used':False,'self_pairs':0}


def make_validation_relation_reference(relations, biases, sample_ids, *,
                                       checkpoint_sha256, validation_fingerprint, split='validation'):
    if split!='validation':raise ValueError('Mean relation estimation is validation-only')
    ids=_ids(sample_ids);r,b=_array(relations),_array(biases)
    if (r.ndim!=3 or r.shape[0]!=len(ids) or r.shape[1]!=r.shape[2]
            or r.shape[1]<1 or b.shape!=r.shape[:2]):
        raise ValueError('Expected paired validation relations [N,A,A] and biases [N,A]')
    _sha(checkpoint_sha256,'checkpoint_sha256')
    _validate_fingerprint(validation_fingerprint,len(ids))
    order=np.argsort(np.asarray(ids,dtype=str),kind='stable')
    payload={'format_version':1,'kind':'validation_relation_mean','split':'validation',
        'checkpoint_sha256':checkpoint_sha256,'validation_fingerprint':validation_fingerprint,
        'samples_used':len(ids),'sample_ids_sha256':_digest(sorted(ids)),
        'mean_relation':r[order].mean(0).astype(np.float32).tolist(),
        'mean_bias':b[order].mean(0).astype(np.float32).tolist(),'fit_labels_used':False}
    payload['definition_sha256']=_digest(payload)
    return payload


def _validate_fingerprint(fingerprint, count):
    if not isinstance(fingerprint,dict):raise ValueError('Validation fingerprint must be a mapping')
    _sha(fingerprint.get('sha256'),'validation fingerprint')
    if type(count) is not int or count<1:raise ValueError('Relation reference needs a positive validation count')
    if (fingerprint.get('samples',fingerprint.get('records'))!=count or
            any(fingerprint[key]!=count for key in ('samples','records') if key in fingerprint)):
        raise ValueError('Validation fingerprint count differs from reference samples')


def _validate_reference(payload, expected_checkpoint_sha256=None, expected_validation_fingerprint=None):
    if not isinstance(payload,dict):raise ValueError('Relation reference must be a mapping')
    unsigned=dict(payload);seal=unsigned.pop('definition_sha256',None)
    if (seal!=_digest(unsigned) or payload.get('format_version')!=1 or payload.get('kind')!='validation_relation_mean'
            or payload.get('split')!='validation' or payload.get('fit_labels_used') is not False):
        raise ValueError('Relation reference seal or validation provenance is invalid')
    _sha(payload.get('checkpoint_sha256'),'checkpoint_sha256')
    _validate_fingerprint(payload.get('validation_fingerprint'),payload.get('samples_used'))
    if expected_checkpoint_sha256 is not None and payload['checkpoint_sha256']!=expected_checkpoint_sha256:
        raise ValueError('Relation reference belongs to a different checkpoint')
    if expected_validation_fingerprint is not None and payload['validation_fingerprint']!=expected_validation_fingerprint:
        raise ValueError('Relation reference belongs to different validation inputs')
    r,b=_array(payload.get('mean_relation')),_array(payload.get('mean_bias'))
    if r.ndim!=2 or r.shape[0]!=r.shape[1] or not r.shape[0] or b.shape!=(r.shape[0],):
        raise ValueError('Stored mean relation/bias dimensions disagree')
    return r.astype(np.float32),b.astype(np.float32)


def save_validation_relation_reference(path, payload):
    _validate_reference(payload)
    path=path_of(str(path))
    if path.exists() or path.is_symlink():raise FileExistsError('Relation references are immutable; choose a fresh path')
    dump_yaml(path,payload)


def load_validation_relation_reference(path, *, checkpoint_sha256=None, validation_fingerprint=None):
    path=path_of(str(path))
    if path.is_symlink() or not path.is_file():raise ValueError('Relation reference must be a regular file')
    payload=yaml.safe_load(path.read_text(encoding='utf8'))
    r,b=_validate_reference(payload,checkpoint_sha256,validation_fingerprint)
    return (r,b),payload


def resolve_intervention(config, *, checkpoint_sha256, validation_fingerprint=None,
                         relation_override=None, matched_scale=None):
    if not isinstance(config,InterventionConfig):raise TypeError('Expected immutable InterventionConfig')
    _sha(checkpoint_sha256,'checkpoint_sha256')
    reference=None
    if config.mode=='mean_relation' and config.reference_relation_path is not None:
        if relation_override is not None:raise ValueError('Specify the sealed reference path or an in-memory substitution, not both')
        relation_override,reference=load_validation_relation_reference(config.reference_relation_path,
            checkpoint_sha256=checkpoint_sha256,validation_fingerprint=validation_fingerprint)
    return config.geometry_kwargs(relation_override=relation_override,matched_scale=matched_scale),{
        'intervention':asdict(config),'intervention_sha256':config.identity,'checkpoint_sha256':checkpoint_sha256,
        'relation_reference_sha256':reference['definition_sha256'] if reference else None}


def intervention_changes(original, changed, threshold):
    """Measure actual per-sample L2/Frobenius changes and locked-rule flips.

    No minimum change is imposed: an intervention can legitimately leave logits
    or predictions unchanged. Inputs must come from the same frozen checkpoint;
    its SHA256 association is enforced by the caller's evaluation manifest.
    """
    if type(threshold) not in (int,float) or not math.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError('Intervention threshold must be finite and within [0,1]')
    if not isinstance(original,dict) or not isinstance(changed,dict):raise ValueError('Intervention measurements require output dictionaries')
    left,right=_array(original.get('logits')),_array(changed.get('logits'))
    if left.ndim!=2 or left.shape!=right.shape or not len(left) or left.shape[1] not in (2,3,4):
        raise ValueError('Intervention logits must share nonempty [B,2..4] shape')
    count=len(left)
    result={}
    for source,key,dimensions in (('relation','delta_R',3),('bias','delta_b',2),
                                  ('weights_t','delta_weights_t',2),('weights_v','delta_weights_v',2)):
        a=original.get('research_state',{}).get(source) if source in ('relation','bias') else original.get(source)
        b=changed.get('research_state',{}).get(source) if source in ('relation','bias') else changed.get(source)
        a,b=_array(a),_array(b)
        if a.ndim!=dimensions or a.shape!=b.shape or a.shape[0]!=count or not a.size:
            raise ValueError(f'Intervention {source} shapes differ')
        result[key]=np.linalg.norm((a-b).reshape(count,-1),axis=1)
    result['delta_logits']=np.linalg.norm(right-left,axis=1)
    def predictions(scores):
        if scores.shape[1]!=2:return scores.argmax(1)
        shifted=scores-scores.max(1,keepdims=True);probabilities=np.exp(shifted)
        probabilities=probabilities/probabilities.sum(1,keepdims=True)
        return (probabilities[:,1]>=threshold).astype(np.int64)
    result['changed_predictions']=predictions(left)!=predictions(right)
    return result
