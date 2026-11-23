"""Validate attributed measurements and cross-table equalities at full precision.

Equalities are conditional on identical checkpoints, seeds, aggregation and
protocol identities. Different scientific scopes are reported as skipped,
never coerced to share numerical values. Published reference protocols remain
separate from measured normalized experiments.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict,is_dataclass
import json
import math
import re
from typing import Mapping

import numpy as np

from .statistics import aggregate_metric,confusion_metrics,probability_metrics
from ..engine.adaptation_metrics import adaptation_utility
from ..experiments.seed_statistics import OOD_SPLITS


TABLE_NAMES=tuple(f'T{index}' for index in range(1,9))+tuple(f'S{index}' for index in range(1,5))
_FULL_NAMES={'full','bmrga-net (ours)','bmrga-net (full)','bmrga-net (default)'}
_SCORE_FIELDS={'accuracy','macro_f1','weighted_f1','positive_f1','negative_f1','roc_auc','pr_auc',
    'positive_precision','positive_recall',
    'average_precision','macro_precision','macro_recall','adapted_accuracy','base_accuracy',
    'adapted_macro_f1','base_macro_f1','class_0_f1','class_1_f1','class_0_f1_score','class_1_f1_score',
    'DALL_E_MF1','SDXL_MF1','DALL_E_fake_recall','SDXL_fake_recall','worst_generator_mf1'}


def _field(value,name,default=None):
    return value.get(name,default) if isinstance(value,Mapping) else getattr(value,name,default)


def _plain(value):
    if is_dataclass(value):return asdict(value)
    return dict(value) if isinstance(value,Mapping) else value


def _missing(value):return value is None or isinstance(value,str) and value==''


def _number(value,name):
    if isinstance(value,bool):raise ValueError(f'{name} must be numeric, not boolean')
    try:result=float(value)
    except (ValueError,TypeError,OverflowError) as exc:raise ValueError(f'{name} must be numeric') from exc
    if not math.isfinite(result):raise ValueError(f'{name} must be finite')
    return result


def _integer(value,name):
    result=_number(value,name)
    if result!=int(result):raise ValueError(f'{name} must be an integer')
    return int(result)


def _json(value,name):
    if isinstance(value,str):
        try:return json.loads(value)
        except json.JSONDecodeError as exc:raise ValueError(f'{name} must contain valid JSON') from exc
    return value


def _sequence(value,name):
    value=_json(value,name)
    if not isinstance(value,(list,tuple)):raise ValueError(f'{name} must be a sequence')
    return list(value)


def _canonical_method(row):
    method=str(row.get('method',row.get('variant','')))
    return 'full' if method.lower() in _FULL_NAMES else method


def _context(row):
    return {name:row.get(name) for name in ('dataset','method','encoder_regime','mechanism_version','scope','intervention')}


def _signature(row,*,allow_budget_override=False):
    required={'dataset':row.get('dataset'),'method':_canonical_method(row),
        'regime':row.get('encoder_regime',row.get('regime')),'mechanism_version':row.get('mechanism_version'),
        'protocol_sha256':row.get('protocol_sha256'),'scope':row.get('scope',row.get('split')),
        'aggregation':row.get('aggregation')}
    if any(_missing(value) for value in required.values()):return None
    if _missing(row.get('seed_ids')) or _missing(row.get('checkpoint_identities')):return None
    seeds=tuple(sorted(_integer(seed,'seed identity') for seed in _sequence(row['seed_ids'],'seed_ids')))
    if len(set(seeds))!=len(seeds) or not seeds:return None
    checkpoints=_json(row['checkpoint_identities'],'checkpoint_identities')
    if isinstance(checkpoints,Mapping):
        if set(map(str,seeds))!=set(checkpoints):raise ValueError('Checkpoint identities do not cover reported seeds')
        checkpoint_ids=tuple((str(seed),str(checkpoints[str(seed)])) for seed in seeds)
    elif isinstance(checkpoints,(tuple,list)):
        if len(checkpoints)!=len(seeds):raise ValueError('Checkpoint identities do not cover reported seeds')
        checkpoint_ids=tuple(zip(map(str,seeds),map(str,checkpoints)))
    else:raise ValueError('Checkpoint identities must be a seed mapping or ordered sequence')
    if any(re.fullmatch('[0-9a-f]{64}',value) is None for _,value in checkpoint_ids):
        raise ValueError('Invalid checkpoint SHA256 in table provenance')
    splits=row.get('scope_splits')
    if splits is not None:splits=tuple(sorted(_sequence(splits,'scope_splits')))
    elif required['scope']=='ood_mean' and required['dataset']=='mirage_news':splits=tuple(OOD_SPLITS)
    else:splits=(required['scope'],)
    return (*required.values(),seeds,checkpoint_ids,splits,
        None if allow_budget_override else row.get('solver_budget'))


def _claimed(row):
    status=str(row.get('status','measured')).lower()
    return row.get('evidence_type')!='published' and not any(word in status for word in ('unexecuted','blocked','failed','not_applicable','missing'))


def _new_report():return {'format_version':1,'status':'passed','checks':[],'errors':[],'skipped':[]}


def _error(report,check,message,context=None):
    report['errors'].append({'check':check,'message':str(message),'context':context or {}})


def _close(report,check,left,right,*,rtol,atol,context=None):
    if _missing(left) or _missing(right):
        report['skipped'].append({'check':check,'reason':'required metric unavailable','context':context or {}});return
    left,right=_number(left,check),_number(right,check)
    passed=math.isclose(left,right,rel_tol=rtol,abs_tol=atol)
    report['checks'].append({'check':check,'passed':passed,'left':left,'right':right,'context':context or {}})
    if not passed:_error(report,check,f'{left!r} != {right!r}',context)


def _finish(report,*,incomplete=False,raise_on_error=False):
    report['status']='failed' if report['errors'] else 'incomplete' if incomplete or not report['checks'] else 'passed'
    report['checked']=len(report['checks']);report['skipped_count']=len(report['skipped'])
    if raise_on_error and report['errors']:
        raise ValueError('Research consistency validation failed: '+json.dumps(report['errors'],sort_keys=True))
    return report


def _sample_vector(row,*,base=False):
    names=('base_probability',) if base else ('adapted_probability','probabilities','probability')
    for name in names:
        if not _missing(row.get(name)):
            value=_json(row[name],name)
            if not isinstance(value,(list,tuple,np.ndarray)):raise ValueError('Class probabilities need an explicit class vector')
            return list(value)
    prefix='base_prob_' if base else 'prob_'
    columns=[key for key in row if re.fullmatch(prefix+'[0-9]+',key) and not _missing(row[key])]
    if not columns:return None
    indices=sorted(int(name[len(prefix):]) for name in columns)
    if indices!=list(range(len(indices))):raise ValueError('Class probability columns must cover consecutive class indices')
    return [_number(row[prefix+str(index)],prefix) for index in indices]


def validate_bundle(bundle,*,rtol=1e-9,atol=1e-10,raise_on_error=False):
    """Check unique normalized attribution and recompute available sample metrics."""
    report=_new_report();seen=set();checkpoint_context={};records=list(_field(bundle,'records',[]))
    for record in records:
        key=_plain(_field(record,'key'));metrics=_field(record,'metrics',{});provenance=_field(record,'provenance',{})
        context=key if isinstance(key,dict) else {}
        try:
            if not isinstance(key,dict):raise ValueError('Evidence record lacks an experiment key')
            required=('dataset','method','encoder_regime','mechanism_version','seed','split','checkpoint_sha256')
            if any(_missing(key.get(name)) for name in required):raise ValueError('Incomplete experiment identity')
            if key['encoder_regime'] not in ('fine_tuned','frozen','alternative'):
                raise ValueError('Unknown encoder regime')
            if not 0<=_integer(key['seed'],'seed')<2**32:raise ValueError('Seed outside uint32')
            if re.fullmatch('[0-9a-f]{64}',str(key['checkpoint_sha256'])) is None:
                raise ValueError('Measured record requires an actual checkpoint SHA256')
            if not _missing(key.get('solver_budget')) and _integer(key['solver_budget'],'solver_budget')<0:
                raise ValueError('Solver budget cannot be negative')
            identity=json.dumps(key,sort_keys=True,allow_nan=False)
            if identity in seen:raise ValueError('Duplicate normalized experiment identity')
            seen.add(identity)
            actual=tuple(key.get(name) for name in ('dataset','method','encoder_regime','mechanism_version','seed','protocol_sha256'))
            checksum=key['checkpoint_sha256']
            if checksum in checkpoint_context and checkpoint_context[checksum]!=actual:
                raise ValueError('One checkpoint is attributed to incompatible study mechanisms, methods, seeds or protocols')
            checkpoint_context[checksum]=actual
            if any(str(provenance.get(name,'')).lower() in ('scenario','constructed','development_reference','objective')
                   for name in ('evidence_type','measurement_type','provenance_type')):
                raise ValueError('Development references are not empirical measurements')
            for name,value in metrics.items():
                if _missing(value) or name not in _SCORE_FIELDS:continue
                if not 0<=_number(value,name)<=1:raise ValueError(f'{name} outside [0,1]')
            samples=list(_field(record,'samples',()) or ());matrix=metrics.get('confusion_matrix')
            if matrix is None:matrix=(_field(record,'diagnostics',{}) or {}).get('confusion_matrix')
            if matrix is not None:
                calculated=confusion_metrics(_json(matrix,'confusion_matrix'))
                for name in ('samples','accuracy','macro_f1','positive_f1','negative_f1','class_0_f1_score','class_1_f1_score'):
                    if not _missing(metrics.get(name)) and name in calculated:
                        _close(report,'confusion_'+name,metrics[name],calculated[name],rtol=rtol,atol=atol,context=context)
            if samples:
                ids=[str(row.get('sample_id',row.get('id',''))) for row in samples]
                if any(not sample for sample in ids) or len(set(ids))!=len(ids):
                    raise ValueError('Sample identities are empty or repeated within one experiment')
                threshold=provenance.get('decision_threshold',provenance.get('threshold'))
                if threshold is None:raise ValueError('Saved validation decision threshold is required')
                if provenance.get('threshold_source')!='validation':
                    raise ValueError('Measured decisions must retain validation threshold provenance')
                for row in samples:
                    if not _missing(row.get('checkpoint_sha256')) and row['checkpoint_sha256']!=checksum:
                        raise ValueError('Sample checkpoint differs from its experiment key')
                    for field in ('decision_threshold','threshold'):
                        if not _missing(row.get(field)) and _number(row[field],field)!=float(threshold):
                            raise ValueError('Sample decision threshold differs from its selected checkpoint')
                    pair=row.get('group_pair_sha256')
                    if pair is not None and re.fullmatch('[0-9a-f]{64}',str(pair)) is None:
                        raise ValueError('Invalid input-pair fingerprint')
                vectors=[_sample_vector(row) for row in samples]
                if any(vector is None for vector in vectors):raise ValueError('Measured sample lacks class probabilities')
                true=[_integer(row.get('target'),'target') for row in samples]
                calculated=probability_metrics(true,vectors,threshold=float(threshold))
                for index,row in enumerate(samples):
                    saved=row.get('adapted_prediction',row.get('prediction'))
                    if not _missing(saved) and _integer(saved,'prediction')!=calculated['predictions'][index]:
                        raise ValueError('Exported decision differs from the locked threshold rule')
                for name in ('samples',*_SCORE_FIELDS):
                    if name in calculated and not _missing(metrics.get(name)):
                        if calculated[name] is None:raise ValueError(f'{name} is undefined for the observed target classes')
                        _close(report,'probability_'+name,metrics[name],calculated[name],rtol=rtol,atol=atol,context=context)
                if matrix is not None and calculated['confusion_matrix']!=_json(matrix,'confusion_matrix'):
                    raise ValueError('Confusion matrix differs from actual exported sample decisions')
                report['checks'].append({'check':'sample_attribution','passed':True,'samples':len(samples),'context':context})
            elif any(not _missing(metrics.get(name)) for name in ('roc_auc','pr_auc','average_precision')):
                raise ValueError('Ranking metric cannot be verified without exported probability samples')
            else:report['skipped'].append({'check':'sample_metrics','reason':'sample evidence unavailable','context':context})
        except (ValueError,TypeError,KeyError) as exc:_error(report,'record_integrity',exc,context)
    incomplete=not records or bool(_field(bundle,'statuses',[])) and any(
        str(row.get('status','')).startswith(('blocked','unexecuted','failed','incomplete')) for row in _field(bundle,'statuses',[]))
    return _finish(report,incomplete=incomplete,raise_on_error=raise_on_error)


def _compare_tables(report,tables,left_table,right_table,left_field,right_field,name,*,left_condition=None,right_condition=None,rtol,atol):
    def select(table,condition):
        result={}
        for row in tables.get(table,[]):
            if not _claimed(row) or _canonical_method(row)!='full':continue
            actual=row.get('intervention',row.get('condition','full'))
            if condition is not None and actual!=condition:continue
            signature=_signature(row,allow_budget_override=condition is not None)
            if signature is None:
                report['skipped'].append({'check':name,'reason':'incomplete scope provenance','context':_context(row)});continue
            if signature in result:raise ValueError(f'{table} repeats an indistinguishable experiment scope')
            result[signature]=row
        return result
    left,right=select(left_table,left_condition),select(right_table,right_condition)
    shared=left.keys()&right.keys()
    if not shared:report['skipped'].append({'check':name,'reason':'no identical dataset/seed/checkpoint/protocol/aggregation scope'})
    for scope in shared:
        _close(report,name,left[scope].get(left_field),right[scope].get(right_field),rtol=rtol,atol=atol,context=_context(left[scope]))


def _scope_records(bundle,row):
    signature=_signature(row,allow_budget_override=True)
    if signature is None:return []
    ordered_seeds=[_integer(seed,'seed') for seed in _sequence(row['seed_ids'],'seed_ids')]
    seeds=set(ordered_seeds);checksums=_json(row['checkpoint_identities'],'checkpoint_identities')
    if not isinstance(checksums,dict):checksums=dict(zip(map(str,ordered_seeds),checksums))
    selected=[]
    for record in _field(bundle,'records',[]):
        key=_field(record,'key')
        if (_field(key,'dataset')==row['dataset'] and _field(key,'method')=='full' and
                _field(key,'encoder_regime')==row.get('encoder_regime',row.get('regime')) and
                _field(key,'mechanism_version')==row['mechanism_version'] and
                _field(key,'protocol_sha256')==row['protocol_sha256'] and
                _field(key,'seed') in seeds and _field(key,'checkpoint_sha256')==checksums.get(str(_field(key,'seed'))) and
                _field(key,'intervention','full')=='full' and _field(key,'solver_budget')==row.get('solver_budget')):
            selected.append(record)
    return selected


def validate_tables(tables,bundle=None,*,rtol=1e-9,atol=1e-10,raise_on_error=False):
    """Return a machine-readable cross-table and per-row consistency report."""
    if not isinstance(tables,Mapping):raise ValueError('Tables must be a table-name mapping')
    report=_new_report();incomplete=False
    if bundle is not None:
        source=validate_bundle(bundle,rtol=rtol,atol=atol)
        for name in ('checks','errors','skipped'):report[name].extend(source[name])
        incomplete=source['status']=='incomplete'
    for table in TABLE_NAMES:
        rows=tables.get(table,[])
        if not rows:incomplete=True;report['skipped'].append({'check':table,'reason':'table measurements unavailable'})
        for row in rows:
            try:
                if not _claimed(row):
                    if row.get('evidence_type')!='published' and row.get('status')!='not_applicable':incomplete=True
                    continue
                for name,value in row.items():
                    base=re.sub(r'_(mean|sd)$','',name)
                    if not _missing(value) and base in _SCORE_FIELDS:
                        number=_number(value,name)
                        if not 0<=number<=1:raise ValueError(f'{table}.{name} outside [0,1]')
                if row.get('seed_ids') is not None:
                    seeds=_sequence(row['seed_ids'],'seed_ids')
                    if len(set(seeds))!=len(seeds):raise ValueError('Reported training seeds are repeated')
                    count=row.get('completed_seeds',row.get('seed_count'))
                    if count is not None and _integer(count,'completed_seeds')!=len(seeds):
                        raise ValueError('Reported seed count differs from actual seed identities')
                    if count is not None and _integer(count,'completed_seeds')<2 and any(
                            not _missing(value) for key,value in row.items() if key.endswith('_sd')):
                        raise ValueError('Training-seed sample SD requires at least two completed seeds')
                if table=='T1':
                    original=row.get('original_samples',row.get('original_count'))
                    retained=row.get('retained_samples',row.get('retained_count',row.get('samples')))
                    if not _missing(original) and not _missing(retained) and _integer(retained,'retained samples')>_integer(original,'original samples'):
                        raise ValueError('Retained dataset count exceeds original membership')
                    supports=[row.get('class_'+str(index)+'_support') for index in (0,1)]
                    if not _missing(retained) and all(not _missing(value) for value in supports):
                        if sum(_integer(value,'class support') for value in supports)!=_integer(retained,'retained samples'):
                            raise ValueError('Retained class supports do not sum to retained membership')
                if table=='T6':
                    _close(report,'T6.W_to_C-C_to_W==Net_Gain',
                        None if _missing(row.get('beneficial_rate_mean')) or _missing(row.get('harmful_rate_mean')) else
                            _number(row['beneficial_rate_mean'],'beneficial_rate')-_number(row['harmful_rate_mean'],'harmful_rate'),
                        row.get('net_gain_mean'),rtol=rtol,atol=atol,context=_context(row))
                if table=='S1':
                    n=_integer(row.get('paired_seeds',0),'paired_seeds');expected=row.get('expected_seeds',n)
                    inference=any(not _missing(row.get(name)) for name in ('p_paired_t','p_holm','effect_size_dz','ci_lower','ci_upper'))
                    if inference and (n<2 or n!=_integer(expected,'expected_seeds')):
                        raise ValueError('Incomplete matched seeds cannot support inferential statistics')
                    if row.get('comparison_direction','reference_minus_control') not in ('reference_minus_control','full_minus_control'):
                        raise ValueError('Statistical comparison direction must be reference minus control')
                    if not _missing(row.get('reference_mean')) and not _missing(row.get('control_mean')):
                        _close(report,'S1.reference-control',_number(row['reference_mean'],'reference_mean')-_number(row['control_mean'],'control_mean'),
                            row.get('delta_reference_minus_control'),rtol=rtol,atol=atol,context=_context(row))
                    for field in ('p_paired_t','p_holm'):
                        if not _missing(row.get(field)) and not 0<=_number(row[field],field)<=1:raise ValueError('p-value outside [0,1]')
                    if row.get('reference_wins') is not None and not 0<=_integer(row['reference_wins'],'wins')<=n:
                        raise ValueError('Reference wins exceed paired seed support')
            except (ValueError,TypeError,KeyError) as exc:_error(report,'table_row_integrity',exc,{'table':table,**_context(row)})
    comparisons=[('T2','T4','accuracy_mean','accuracy_mean','T2.OOD_ACC==T4.Full_OOD_ACC',None,None),
        ('T4','T5','macro_f1_mean','macro_f1_mean','T4.Full_MF1==T5.Full_MF1',None,None),
        ('T5','T6','macro_f1_mean','adapted_macro_f1_mean','T5.Full_MF1==T6.Adapted_MF1',None,None),
        ('T6','T7','base_macro_f1_mean','adapted_macro_f1_mean','T6.Base_MF1==T7.Disable_Adaptation_MF1','full','disable_adaptation'),
        ('T6','T7','adapted_macro_f1_mean','adapted_macro_f1_mean','T6.Adapted_MF1==T7.Full_MF1','full','full'),
        ('T3','T5','macro_f1_mean','macro_f1_mean','T3.Full_MF1==T5.Health_Full_MF1',None,None)]
    for left,right,a,b,name,lc,rc in comparisons:
        try:_compare_tables(report,tables,left,right,a,b,name,left_condition=lc,right_condition=rc,rtol=rtol,atol=atol)
        except (ValueError,TypeError,KeyError) as exc:_error(report,name,exc)
    if bundle is not None:
        for row in tables.get('T6',[]):
            if not _claimed(row) or _canonical_method(row)!='full':continue
            try:
                records=_scope_records(bundle,row);effects=[]
                for record in records:
                    samples=list(_field(record,'samples',()) or ())
                    if not samples:continue
                    utility=adaptation_utility(samples,2)
                    if utility.get('status')=='measured':effects.append({'key':_field(record,'key'),'metrics':utility})
                if not effects:continue
                splits=OOD_SPLITS if row.get('scope')=='ood_mean' else [row.get('scope',row.get('split'))]
                seeds=[_integer(seed,'seed') for seed in _sequence(row['seed_ids'],'seed_ids')]
                for metric in ('delta_macro_f1_pp','net_gain'):
                    measured=aggregate_metric(effects,metric,splits=splits,expected_seeds=seeds)
                    _close(report,'T6.paired_difference_sd.'+metric,row.get(metric+'_sd'),measured['sample_sd'],rtol=rtol,atol=atol,context=_context(row))
            except (ValueError,TypeError,KeyError) as exc:_error(report,'paired_difference_sd',exc,_context(row))
        for row in tables.get('T8',[])+tables.get('S3',[]):
            if not _claimed(row) or _canonical_method(row)!='full':continue
            try:
                seeds=_sequence(row.get('seed_ids',[]),'seed_ids')
                if seeds!=[42]:continue
                records=_scope_records(bundle,row)
                if not records:
                    report['skipped'].append({'check':'seed42_reference','reason':'same checkpoint/protocol samples unavailable','context':_context(row)});continue
                if row in tables.get('T8',[]):
                    for generator,splits in (('DALL_E',OOD_SPLITS[:2]),('SDXL',OOD_SPLITS[2:])):
                        for field,metric in ((generator+'_MF1','macro_f1'),(generator+'_fake_recall','positive_recall')):
                            measured=aggregate_metric(records,metric,splits=splits,expected_seeds=[42])
                            _close(report,'T8.Full_seed42.'+field,row.get(field),measured['mean'],rtol=rtol,atol=atol,context=_context(row))
                elif row.get('is_default_configuration') in (True,'True','true',1):
                    splits=OOD_SPLITS if row.get('scope')=='ood_mean' else [row.get('scope',row.get('split'))]
                    for field in ('accuracy','macro_f1'):
                        measured=aggregate_metric(records,field,splits=splits,expected_seeds=[42])
                        _close(report,'S3.Default_seed42.'+field,row.get(field,row.get(field+'_mean')),measured['mean'],rtol=rtol,atol=atol,context=_context(row))
            except (ValueError,TypeError,KeyError) as exc:_error(report,'seed42_reference',exc,_context(row))
    return _finish(report,incomplete=incomplete,raise_on_error=raise_on_error)
