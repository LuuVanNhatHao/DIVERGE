"""Label-free, validation-only displacement matching for scientific controls.

The callback evaluates a genuine model at each scale. This module never derives
predictions from desired scores and never selects a model or threshold. Gating
fits require subsequent validation prediction/threshold/checkpoint selection.
"""
from __future__ import annotations

import hashlib
import json
import math
from numbers import Real
import re

import yaml
from tqdm.auto import tqdm

from ..utils.io import dump_yaml
from ..utils.config import path_of,validate_matching_settings


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
        allow_nan=False,separators=(',',':')).encode('utf8')).hexdigest()


def _sha(value,field):
    if not isinstance(value,str) or re.fullmatch('[0-9a-f]{64}',value) is None:
        raise ValueError(f'{field} must be a SHA256 hex digest')


def _number(value,field,*,positive=False):
    if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or value<0 or (positive and value<=0):
        raise ValueError(f'{field} must be finite and '+('positive' if positive else 'nonnegative'))
    return float(value)


def _bindings(bindings):
    required={'dataset','data_protocol','seed','reference_checkpoint_sha256','validation_fingerprint','purpose'}
    if not isinstance(bindings,dict) or not required.issubset(bindings):
        raise ValueError('Matching needs dataset/protocol/seed/checkpoint/validation/purpose bindings')
    for field in ('dataset','data_protocol'):
        if not isinstance(bindings[field],str) or not bindings[field]:raise ValueError(f'Missing matching {field}')
    if type(bindings['seed']) is not int or not 0<=bindings['seed']<2**32:raise ValueError('Matching seed must be uint32')
    if bindings['purpose'] not in ('gating','preservation'):raise ValueError('Matching purpose must be gating or preservation')
    _sha(bindings['reference_checkpoint_sha256'],'reference_checkpoint_sha256')
    identities=[key for key in ('candidate_checkpoint_sha256','candidate_state_sha256') if bindings.get(key) is not None]
    if not identities:raise ValueError('Matching needs an actual candidate checkpoint or preselection model-state SHA256')
    for key in identities:_sha(bindings[key],key)
    if (bindings['purpose']=='preservation' and
            bindings.get('candidate_checkpoint_sha256')!=bindings['reference_checkpoint_sha256']):
        raise ValueError('Matched-preservation interventions must use the same fixed checkpoint')
    fingerprint=bindings['validation_fingerprint']
    if not isinstance(fingerprint,dict):raise ValueError('Validation fingerprint must be a mapping')
    _sha(fingerprint.get('sha256'),'validation fingerprint')
    count=fingerprint.get('samples',fingerprint.get('records'))
    if (type(count) is not int or count<1 or
            any(fingerprint[key]!=count for key in ('samples','records') if key in fingerprint)):
        raise ValueError('Validation fingerprint needs a consistent positive sample count')
    if 'epoch' in bindings and (type(bindings['epoch']) is not int or bindings['epoch']<1):
        raise ValueError('A fitting epoch must be positive')
    # Also rejects unserializable/nonfinite supplementary provenance.
    _digest(bindings)
    return count


def _rows(rows):
    indexed={}
    for row in rows:
        if not isinstance(row,dict) or row.get('split')!='validation':
            raise ValueError('Displacement matching consumes validation observations only')
        sample=row.get('sample_id',row.get('id'))
        if not isinstance(sample,str) or not sample or sample in indexed:
            raise ValueError('Matching needs distinct nonempty validation sample IDs')
        if 'sample_id' in row and 'id' in row and row['sample_id']!=row['id']:
            raise ValueError('Matching sample identity fields disagree')
        fingerprint=row.get('group_pair_sha256');_sha(fingerprint,'input pair fingerprint')
        text=_number(row.get('text_displacement'),'text_displacement')
        vision=_number(row.get('vision_displacement'),'vision_displacement')
        indexed[sample]={'sample_id':sample,'group_pair_sha256':fingerprint,
                         'text_displacement':text,'vision_displacement':vision}
    if not indexed:raise ValueError('Displacement matching requires nonempty validation observations')
    return indexed


def _means(indexed):
    # Fixed sorted reduction order makes reordered callback batches equivalent.
    rows=[indexed[key] for key in sorted(indexed)]
    text=math.fsum(row['text_displacement'] for row in rows)/len(rows)
    vision=math.fsum(row['vision_displacement'] for row in rows)/len(rows)
    return text,vision,.5*(text+vision)


def _select(records,settings):
    optimum=min(row['objective_value'] for row in records)
    ties=[row for row in records if row['objective_value']<=optimum+settings['tie_tolerance']]
    key=(lambda row:(row['scale'],)) if settings['tie_break']=='smallest_scale' else (lambda row:(abs(row['scale']-1.),row['scale']))
    return min(ties,key=key)


def _objective(candidate,target,settings):
    absolute=abs(candidate-target);relative=absolute/max(target,settings['epsilon'])
    value=(absolute if settings['objective']=='absolute' else relative if settings['objective']=='relative'
           else abs(math.log((candidate+settings['epsilon'])/(target+settings['epsilon']))))
    return absolute,relative,value


def fit_displacement_match(reference_rows,evaluate_candidate,settings,bindings,*,split='validation'):
    """Select only update magnitude; labels, predictions and test scores unused.

    The callback must evaluate frozen model weights in eval/inference mode at
    each scale and return actual per-sample displacements. It must not infer a
    candidate curve from a clean score or assume displacement is linear in scale.
    A preselection candidate_state_sha256 avoids circular checkpoint hashing;
    the resulting checkpoint later embeds this sealed fit and its fitted buffer.
    """
    if split!='validation':raise ValueError('Displacement matching is validation-only')
    validate_matching_settings(settings);expected_count=_bindings(bindings)
    if not callable(evaluate_candidate):raise TypeError('Matching requires a real candidate evaluator callback')
    reference=_rows(reference_rows)
    if len(reference)!=expected_count:raise ValueError('Reference membership differs from validation fingerprint')
    target_t,target_v,target=_means(reference);records=[]
    for scale in tqdm(settings['grid'],desc='Fit validation displacement scale',unit='candidate'):
        scale=float(scale);candidate=_rows(evaluate_candidate(scale))
        if set(candidate)!=set(reference) or any(candidate[key]['group_pair_sha256']!=reference[key]['group_pair_sha256'] for key in reference):
            raise ValueError('Candidate matching changed validation IDs or original input pairs')
        text,vision,mean=_means(candidate)
        absolute,relative,objective=_objective(mean,target,settings)
        records.append({'scale':scale,'text_mean_displacement':text,'vision_mean_displacement':vision,
            'mean_displacement':mean,'absolute_mismatch':absolute,'relative_mismatch':relative,
            'objective_value':objective})
    selected=_select(records,settings)
    tolerance=settings['max_relative_mismatch']
    within=tolerance is None or selected['relative_mismatch']<=tolerance
    payload={'format_version':1,'kind':'validation_displacement_match','status':'matched' if within else 'outside_tolerance',
        'fit_split':'validation','fit_labels_used':False,'settings':settings,'bindings':bindings,
        'samples':len(reference),'sample_ids_sha256':_digest(sorted(reference)),
        'input_pairs_sha256':_digest([(key,reference[key]['group_pair_sha256']) for key in sorted(reference)]),
        'target_text_displacement':target_t,'target_vision_displacement':target_v,'target_mean_displacement':target,
        'selected_scale':selected['scale'],'candidate_mean_displacement':selected['mean_displacement'],
        'absolute_mismatch':selected['absolute_mismatch'],'relative_mismatch':selected['relative_mismatch'],
        'objective_value':selected['objective_value'],'candidates':records,
        'requires_validation_reselection':bindings['purpose']=='gating',
        'notes':['Matching uses actual validation-only metric-weight displacement observations.',
                 'A matched scalar mean does not match per-sample direction, expressive capacity or compute.',
                 'Gating fits must precede validation prediction/threshold/checkpoint selection.',
                 'Out-of-tolerance fits are scientific failures, not matched controls.']}
    payload['definition_sha256']=_digest(payload)
    return payload


def _verify(payload,bindings=None,require_matched=True):
    if not isinstance(payload,dict):raise ValueError('Displacement fit must be a mapping')
    unsigned=dict(payload);seal=unsigned.pop('definition_sha256',None)
    if (seal!=_digest(unsigned) or payload.get('format_version')!=1 or payload.get('kind')!='validation_displacement_match'
            or payload.get('fit_split')!='validation' or payload.get('fit_labels_used') is not False
            or payload.get('status') not in ('matched','outside_tolerance')):
        raise ValueError('Displacement fit seal/provenance is invalid')
    validate_matching_settings(payload['settings']);count=_bindings(payload['bindings'])
    if payload.get('samples')!=count:raise ValueError('Stored matching sample counts disagree')
    if bindings is not None and payload['bindings']!=bindings:raise ValueError('Displacement fit belongs to different model/data bindings')
    if require_matched and payload['status']!='matched':raise ValueError('Validation displacement mismatch exceeds the declared tolerance')
    candidates=payload.get('candidates')
    if not isinstance(candidates,list) or len(candidates)!=len(payload['settings']['grid']):
        raise ValueError('Displacement fit lacks its measured scale grid')
    if [row.get('scale') for row in candidates]!=[float(value) for value in payload['settings']['grid']]:
        raise ValueError('Displacement fit candidate grid differs from its declaration')
    if not any(row.get('scale')==payload.get('selected_scale') for row in candidates):
        raise ValueError('Selected scale was not measured')
    _sha(payload.get('sample_ids_sha256'),'matching sample IDs')
    _sha(payload.get('input_pairs_sha256'),'matching input pairs')
    target=_number(payload.get('target_mean_displacement'),'target_mean_displacement')
    target_t=_number(payload.get('target_text_displacement'),'target_text_displacement')
    target_v=_number(payload.get('target_vision_displacement'),'target_vision_displacement')
    def equal(actual,expected,field):
        actual=_number(actual,field)
        if not math.isclose(actual,expected,rel_tol=1e-10,abs_tol=1e-12):raise ValueError(f'Stored matching {field} disagrees with measured quantities')
    equal(target,.5*(target_t+target_v),'target_mean_displacement')
    for row in candidates:
        text=_number(row.get('text_mean_displacement'),'text_mean_displacement')
        vision=_number(row.get('vision_mean_displacement'),'vision_mean_displacement')
        mean=.5*(text+vision);equal(row.get('mean_displacement'),mean,'mean_displacement')
        absolute,relative,objective=_objective(mean,target,payload['settings'])
        for field,value in (('absolute_mismatch',absolute),('relative_mismatch',relative),('objective_value',objective)):
            equal(row.get(field),value,field)
    selected=_select(candidates,payload['settings'])
    if payload['selected_scale']!=selected['scale']:raise ValueError('Matching selection does not follow its locked objective/tie rule')
    for field,expected in (('candidate_mean_displacement',selected['mean_displacement']),
            ('absolute_mismatch',selected['absolute_mismatch']),('relative_mismatch',selected['relative_mismatch']),
            ('objective_value',selected['objective_value'])):equal(payload.get(field),expected,field)
    tolerance=payload['settings']['max_relative_mismatch']
    expected_status='matched' if tolerance is None or selected['relative_mismatch']<=tolerance else 'outside_tolerance'
    if payload['status']!=expected_status or payload.get('requires_validation_reselection')!=(payload['bindings']['purpose']=='gating'):
        raise ValueError('Stored matching status/selection protocol differs from its measurements')
    return payload


def save_displacement_match(path,payload):
    _verify(payload,require_matched=False)
    path=path_of(str(path))
    if path.exists() or path.is_symlink():raise FileExistsError('Displacement fits are immutable; choose a fresh path')
    dump_yaml(path,payload)


def load_displacement_match(path,*,bindings=None,require_matched=True):
    path=path_of(str(path))
    if path.is_symlink() or not path.is_file():raise ValueError('Displacement fit must be a regular file')
    return _verify(yaml.safe_load(path.read_text(encoding='utf8')),bindings,require_matched)
