"""Explicit, audited MM cross-split exclusions; never rewrite official raw data."""
from __future__ import annotations

import logging
from collections import Counter
import yaml

from ..utils.config import CLEAN_MM_PROTOCOL,dataset_path,validate_split_protocol
from ..utils.runtime import progress
from .schema import fingerprint,mm_article_identity


def clean_mm_splits(manifests:dict[str,list[dict]],cfg:dict)->tuple[dict,dict]:
    """Keep every article in each pair group's highest-priority original split.

    Selection depends only on exact input content and the predeclared split
    priority. Labels are inspected solely to reject contradictions and report
    class counts. Source identities are checked on ALL inputs before exclusion.
    Same-split sampling multiplicity and all test memberships are preserved.
    """
    validate_split_protocol(cfg)
    data=cfg['data']
    if data.get('split_protocol','official')!=CLEAN_MM_PROTOCOL:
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


def validate_clean_preparation(cfg:dict,*,rows:list[dict]|None=None,split:str|None=None)->dict:
    """Require the completed clean audit and matching published memberships."""
    validate_split_protocol(cfg)
    if cfg['data'].get('split_protocol','official')!=CLEAN_MM_PROTOCOL:
        raise ValueError('Clean preparation validation requires the explicit clean protocol')
    prepared=dataset_path(cfg,cfg['data']['prepared_dir'])
    snapshot=prepared/'preparation_config.yaml'
    report=prepared/'cleaning_report.yaml'
    if not snapshot.is_file() or not report.is_file():
        raise ValueError('Clean preparation requires its completed exclusion audit and configuration snapshot')
    saved=yaml.safe_load(snapshot.read_text(encoding='utf8'))
    audit=yaml.safe_load(report.read_text(encoding='utf8'))
    if not isinstance(saved,dict) or saved.get('data')!=cfg['data']:
        raise ValueError('Clean preparation configuration differs from this run')
    if (not isinstance(audit,dict) or audit.get('status')!='complete'
            or audit.get('data_protocol')!=CLEAN_MM_PROTOCOL
            or audit.get('priority')!=cfg['data']['clean_split_priority']):
        raise ValueError('Clean preparation has no completed matching exclusion audit')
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
