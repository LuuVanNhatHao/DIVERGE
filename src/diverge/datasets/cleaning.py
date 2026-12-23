"""Explicit, audited MM cross-split exclusions; never rewrite official raw data."""
from __future__ import annotations

import logging
from collections import Counter
import re
import yaml

from diverge.config import CLEAN_MM_PROTOCOL, dataset_path, is_clean_mm_protocol, validate_split_protocol
from diverge.execution import progress
from diverge.datasets.schema import fingerprint, mm_article_identity


def clean_mm_splits(manifests:dict[str,list[dict]],cfg:dict)->tuple[dict,dict]:
    """Keep every article in each pair group's highest-priority original split.

    Selection depends only on exact input content and the predeclared split
    priority. Labels are inspected solely to reject contradictions and report
    class counts. Source identities are checked on ALL inputs before exclusion.
    Same-split sampling multiplicity and all test memberships are preserved.
    """
    validate_split_protocol(cfg)
    data=cfg['data']
    if not is_clean_mm_protocol(data.get('split_protocol')):
        raise ValueError('clean_mm_splits requires the explicit MM clean protocol')
    splits=data['required_splits']
    if set(manifests)!=set(splits):
        raise ValueError('Clean protocol requires all original train/validation/test inputs')
    priority=data['clean_split_priority']
    rank={split:index for index,split in enumerate(priority)}
    groups={};identities={};inventory=[]
    logging.info('Auditing ALL MM inputs before clean exclusions | priority=%s',priority)
    for split in splits:
        for row in progress(manifests[split],cfg,desc=f'Clean input inventory {split}',unit='article'):
            label=row.get('label')
            if (row.get('split')!=split or type(label) is not int
                    or not 0<=label<len(data['labels'])):
                raise ValueError(f'Clean input has invalid split/label: {row.get("id")!r}')
            source=row.get('source_group')
            identity=mm_article_identity(source,row.get('original_id'))
            if row.get('id')!=identity or row.get('source_id')!=identity:
                raise ValueError(f'Clean input identity does not match article provenance: {row.get("id")!r}')
            if identity in identities:
                raise ValueError(f'Source article {identity!r} occurs more than once across input '
                                 f'{identities[identity]} and {split}; cleaning cannot hide ID reuse')
            identities[identity]=split
            if not isinstance(row.get('text'),str) or not row['text'].strip():
                raise ValueError(f'Clean input has empty text: {identity}')
            dataset_path(cfg,row['image_path'],f'clean input {identity}')
            key=fingerprint(row)
            groups.setdefault(key,[]).append((split,row))
            inventory.append({'id':identity,'split':split,'label':label,
                'source_group':source,'original_id':row['original_id'],'fingerprint':key})

    # Check every group before selecting any member, including rows to be excluded.
    for key,members in progress(groups.items(),cfg,desc='Check clean group labels',unit='group'):
        if len({row['label'] for _,row in members})!=1:
            details=[{'split':split,'id':row['id'],'label':row['label']} for split,row in members]
            raise ValueError(f'Conflicting labels in exact text+image group {key}: {details}; '
                             'cleaning does not infer or repair labels')

    excluded_ids=set();exclusions=[];overlaps=[]
    for key,members in progress(groups.items(),cfg,desc='Apply declared clean priority',unit='group'):
        represented={split for split,_ in members}
        if len(represented)==1:
            continue
        kept_split=min(represented,key=rank.__getitem__)
        kept_ids=[row['id'] for split,row in members if split==kept_split]
        dropped=[]
        for split,row in members:
            if split==kept_split:
                continue
            excluded_ids.add(row['id']);dropped.append(row['id'])
            exclusions.append({'id':row['id'],'source_id':row['source_id'],
                'source_group':row['source_group'],'original_id':row['original_id'],
                'official_split':split,'label':row['label'],'source_label':row.get('source_label'),
                'fingerprint':key,'kept_split':kept_split,'kept_ids':kept_ids,
                'reason':'exact_pair_in_higher_priority_split',
                'processed_image_path':row['image_path'],
                'source_image_reference':row.get('source_image_reference'),
                'source_metadata_path':row.get('source_metadata_path')})
            logging.warning('CLEAN exclusion: %s from %s; exact pair retained in %s at %s',
                            row['id'],split,kept_split,kept_ids)
        overlaps.append({'fingerprint':key,'kept_split':kept_split,'kept_ids':kept_ids,
                         'excluded_ids':dropped,
                         'source_groups':sorted({row['source_group'] for _,row in members})})

    pair_hashes={entry['id']:entry['fingerprint'] for entry in inventory}
    cleaned={split:[{**row,'official_split':split,'data_protocol':CLEAN_MM_PROTOCOL,
                     'pair_sha256':pair_hashes[row['id']]}
                    for row in manifests[split] if row['id'] not in excluded_ids]
             for split in splits}
    if any(not cleaned[split] for split in splits):
        raise ValueError('Clean exclusions leave an empty split; no manifests may be published')
    if [row['id'] for row in cleaned['test']]!=[row['id'] for row in manifests['test']]:
        raise RuntimeError('Clean protocol must preserve every original test ID and its order')

    def class_counts(values):
        counts=Counter(row['label'] for row in values)
        return {index:counts[index] for index in range(len(data['labels']))}

    dropped_by_split={split:[row for row in manifests[split] if row['id'] in excluded_ids] for split in splits}
    audit={'format_version':1,'data_protocol':CLEAN_MM_PROTOCOL,'status':'complete',
        'priority':list(priority),'sample_limit':data['max_samples_per_split'],
        'fingerprint_definition':'sha256(length-delimited exact UTF-8 text + prepared image bytes)',
        'within_split_policy':'preserve distinct article IDs in the retained original split',
        'input_counts':{split:len(manifests[split]) for split in splits},
        'retained_counts':{split:len(cleaned[split]) for split in splits},
        'excluded_counts':{split:len(dropped_by_split[split]) for split in splits},
        'input_class_counts':{split:class_counts(manifests[split]) for split in splits},
        'retained_class_counts':{split:class_counts(cleaned[split]) for split in splits},
        'excluded_class_counts':{split:class_counts(dropped_by_split[split]) for split in splits},
        'input_inventory':inventory,'cross_split_groups':overlaps,
        'exclusions':exclusions,'excluded_total':len(exclusions)}
    logging.info('CLEAN protocol complete | input=%s | retained=%s | excluded=%s; test unchanged',
                 audit['input_counts'],audit['retained_counts'],audit['excluded_counts'])
    return cleaned,audit


def _validate_clean_inventory(audit,cfg):
    """Reconstruct reported counts and exclusions from the original inventory.

    A report can be complete yet contain contradictory counts. Validate its
    arithmetic and exact-pair priority selection before either training reuse
    or paper reporting treats it as evidence of the cleaned data protocol.
    """
    logging.info('Checking clean audit inventory, exclusion priority and class-count conservation')
    splits=cfg['data']['required_splits'];classes=len(cfg['data']['labels'])
    if audit.get('format_version')!=1 or audit.get('sample_limit')!=cfg['data']['max_samples_per_split']:
        raise ValueError('Clean audit version/sample limit differs from its declared input protocol')
    inventory=audit.get('input_inventory');exclusions=audit.get('exclusions');overlaps=audit.get('cross_split_groups')
    if not isinstance(inventory,list) or not inventory or not isinstance(exclusions,list) or not isinstance(overlaps,list):
        raise ValueError('Clean audit is missing its original inventory, exclusions or overlap groups')
    indexed={};groups={}
    for entry in inventory:
        if (not isinstance(entry,dict) or entry.get('split') not in splits or type(entry.get('label')) is not int
                or not 0<=entry['label']<classes or not isinstance(entry.get('fingerprint'),str)
                or re.fullmatch('[0-9a-f]{64}',entry['fingerprint']) is None):
            raise ValueError('Clean audit original inventory has an invalid split, label or pair fingerprint')
        identity=mm_article_identity(entry.get('source_group'),entry.get('original_id'))
        if entry.get('id')!=identity or identity in indexed:
            raise ValueError('Clean audit repeats an article identity or changes source provenance')
        indexed[identity]=entry;groups.setdefault(entry['fingerprint'],[]).append(entry)
    priority={name:index for index,name in enumerate(cfg['data']['clean_split_priority'])}
    expected={};expected_groups={}
    for pair,members in groups.items():
        if len({entry['label'] for entry in members})!=1:
            raise ValueError('Clean audit original inventory contains conflicting exact-pair labels')
        represented={entry['split'] for entry in members}
        if len(represented)==1:continue
        kept_split=min(represented,key=priority.__getitem__)
        kept_ids=[entry['id'] for entry in members if entry['split']==kept_split]
        dropped=[entry['id'] for entry in members if entry['split']!=kept_split]
        expected_groups[pair]={'kept_split':kept_split,'kept_ids':kept_ids,'excluded_ids':dropped,
            'source_groups':sorted({entry['source_group'] for entry in members})}
        expected.update({sample:(kept_split,kept_ids) for sample in dropped})
    actual=set()
    for exclusion in exclusions:
        sample=exclusion.get('id') if isinstance(exclusion,dict) else None
        if sample not in expected or sample in actual:
            raise ValueError('Clean audit exclusions differ from the declared exact-pair priority rule')
        original=indexed[sample];kept_split,kept_ids=expected[sample]
        values={'source_id':sample,'source_group':original['source_group'],'original_id':original['original_id'],
            'official_split':original['split'],'label':original['label'],'fingerprint':original['fingerprint'],
            'kept_split':kept_split,'kept_ids':kept_ids,'reason':'exact_pair_in_higher_priority_split'}
        if any(exclusion.get(key)!=value for key,value in values.items()):
            raise ValueError('Clean audit exclusion provenance or selected higher-priority membership changed')
        actual.add(sample)
    if actual!=set(expected):raise ValueError('Clean audit omits required cross-split exact-pair exclusions')
    actual_groups={}
    for group in overlaps:
        pair=group.get('fingerprint') if isinstance(group,dict) else None
        if pair not in expected_groups or pair in actual_groups:
            raise ValueError('Clean audit cross-split group inventory differs from original inputs')
        if any(group.get(key)!=value for key,value in expected_groups[pair].items()):
            raise ValueError('Clean audit cross-split group membership differs from exclusion rule')
        actual_groups[pair]=group
    if set(actual_groups)!=set(expected_groups):raise ValueError('Clean audit is missing original cross-split overlap groups')
    for split in splits:
        original=[entry for entry in inventory if entry['split']==split]
        excluded=[entry for entry in original if entry['id'] in actual]
        retained=[entry for entry in original if entry['id'] not in actual]
        if not retained:raise ValueError(f'Clean audit leaves an empty retained split: {split}')
        for prefix,selected in (('input',original),('retained',retained),('excluded',excluded)):
            counts=audit.get(prefix+'_counts');distribution=audit.get(prefix+'_class_counts')
            if not isinstance(counts,dict) or set(counts)!=set(splits) or type(counts.get(split)) is not int or counts[split]!=len(selected):
                raise ValueError(f'Clean audit {prefix} counts differ from original/retained/excluded inventory at {split}')
            if not isinstance(distribution,dict) or set(distribution)!=set(splits) or not isinstance(distribution.get(split),dict):
                raise ValueError(f'Clean audit {prefix} class counts are incomplete at {split}')
            observed=distribution[split]
            if len(observed)!=classes or set(map(str,observed))!={str(index) for index in range(classes)}:
                raise ValueError(f'Clean audit {prefix} class indices differ at {split}')
            numeric={int(key):value for key,value in observed.items()};true=Counter(entry['label'] for entry in selected)
            if any(type(value) is not int or value!=true[index] for index,value in numeric.items()):
                raise ValueError(f'Clean audit {prefix} class counts differ from sample labels at {split}')
    if type(audit.get('excluded_total')) is not int or audit['excluded_total']!=len(actual):
        raise ValueError('Clean audit excluded_total differs from its explicit exclusion inventory')


def validate_clean_preparation(cfg:dict,*,rows:list[dict]|None=None,split:str|None=None)->dict:
    """Require the completed clean audit and matching published memberships."""
    validate_split_protocol(cfg)
    if not is_clean_mm_protocol(cfg['data'].get('split_protocol')):
        raise ValueError('Clean preparation validation requires the explicit clean protocol')
    prepared=dataset_path(cfg,cfg['data']['prepared_dir'])
    snapshot=prepared/'preparation_config.yaml'
    report=prepared/'cleaning_report.yaml'
    if not snapshot.is_file() or not report.is_file():
        raise ValueError('Clean preparation requires its completed exclusion audit and configuration snapshot')
    saved=yaml.safe_load(snapshot.read_text(encoding='utf8'))
    audit=yaml.safe_load(report.read_text(encoding='utf8'))
    saved_data = saved.get('data') if isinstance(saved, dict) else None
    if (not isinstance(saved_data, dict) or not is_clean_mm_protocol(saved_data.get('split_protocol'))
            or {**saved_data, 'split_protocol': CLEAN_MM_PROTOCOL} != {**cfg['data'], 'split_protocol': CLEAN_MM_PROTOCOL}):
        raise ValueError('Clean preparation configuration differs from this run')
    if (not isinstance(audit,dict) or audit.get('status')!='complete'
            or not is_clean_mm_protocol(audit.get('data_protocol'))
            or audit.get('priority')!=cfg['data']['clean_split_priority']):
        raise ValueError('Clean preparation has no completed matching exclusion audit')
    _validate_clean_inventory(audit,cfg)
    if rows is not None:
        if split not in cfg['data']['required_splits']:
            raise ValueError('Clean manifest validation requires a known split')
        inventory=audit.get('input_inventory')
        exclusions=audit.get('exclusions')
        if not isinstance(inventory,list) or not isinstance(exclusions,list):
            raise ValueError('Clean audit is missing its input/exclusion inventories')
        excluded={entry['id'] for entry in exclusions}
        expected=[entry for entry in inventory if entry['split']==split and entry['id'] not in excluded]
        if (len(rows)!=audit.get('retained_counts',{}).get(split)
                or [row['id'] for row in rows]!=[entry['id'] for entry in expected]):
            raise ValueError(f'{split}: clean manifest membership differs from exclusion audit')
        for row,entry in zip(rows,expected):
            if row['label']!=entry['label'] or row.get('pair_sha256')!=entry['fingerprint']:
                raise ValueError(f'{split}: clean manifest label/pair fingerprint differs from input audit')
    return audit
