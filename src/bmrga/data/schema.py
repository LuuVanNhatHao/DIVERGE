"""One strict, auditable image-text-single-label manifest contract."""
from __future__ import annotations
import hashlib
import json
import logging
from collections import Counter
from PIL import Image
from ..utils.config import path_of,dataset_path
from ..utils.runtime import progress


def mm_article_identity(source_group,original_id)->str:
    """Canonical source-local article key, retaining raw ID separately."""
    if not isinstance(source_group,str) or not source_group.strip():
        raise ValueError('MM-Health source group must be a nonempty string')
    if isinstance(original_id,bool) or not isinstance(original_id,(str,int)) or not str(original_id).strip():
        raise ValueError('MM-Health source article id must be a nonempty string or integer')
    return json.dumps([source_group,str(original_id)],ensure_ascii=False,separators=(',',':'))


def label_index(value,labels:list[str])->int:
    if isinstance(value,bool): raise ValueError('Boolean labels are ambiguous: use explicit class strings or 0/1')
    if isinstance(value,int) and 0 <= value < len(labels): return value
    if isinstance(value,str):
        cleaned=value.strip().lower()
        mapping={name.lower():i for i,name in enumerate(labels)}
        if cleaned in mapping:return mapping[cleaned]
        if cleaned.isdigit() and 0<=int(cleaned)<len(labels):return int(cleaned)
    raise ValueError(f'Unknown or missing class label: {value!r}; expected {labels}')


def validate_records(records:list[dict],cfg:dict,split:str)->None:
    if not records:raise ValueError(f'Empty split: {split}')
    logging.info('Validating %s: %d records, labels, identities and full image decode',split,len(records))
    seen=set();seen_pairs={};seen_sources=set()
    for row in progress(records,cfg,desc=f'Validate {split}',unit='row'):
        if not isinstance(row,dict):raise ValueError(f'{split}: record must be a mapping')
        for key in ('id','text','image_path','label','split'):
            if key not in row:raise ValueError(f'{split}: missing {key} in {str(row)[:160]}')
        if not isinstance(row['id'],str) or not row['id'].strip():
            raise ValueError(f'{split}: id must be a nonempty string')
        if row['id'] in seen:raise ValueError(f'{split}: duplicate record ID {row["id"]}')
        seen.add(row['id'])
        if row['split']!=split:raise ValueError(f'{split}: mismatched split at {row["id"]}: {row["split"]!r}')
        if not isinstance(row['text'],str) or not row['text'].strip():
            raise ValueError(f'{split}: empty text at {row["id"]}')
        if type(row['label']) is not int or not 0<=row['label']<len(cfg['data']['labels']):
            raise ValueError(f'{split}: normalized label must be an integer class index at {row["id"]}')
        if cfg['data']['reject_cross_split_source_ids']:
            if not isinstance(row.get('source_id'),str) or not row['source_id'].strip():
                raise ValueError(f'{split}: nonempty source_id required at {row["id"]}')
            if row['source_id'] in seen_sources:raise ValueError(f'{split}: duplicate source article ID {row["source_id"]!r}')
            seen_sources.add(row['source_id'])
        if cfg['data']['dataset']=='mm_health' and ('source_group' in row or 'original_id' in row):
            if 'source_group' not in row or 'original_id' not in row:
                raise ValueError(f'{split}: MM identity provenance requires source_group and original_id')
            expected=mm_article_identity(row['source_group'],row['original_id'])
            if row['id']!=expected or row.get('source_id')!=expected:
                raise ValueError(f'{split}: normalized MM identity does not match source provenance at {row["id"]}')
        if not isinstance(row['image_path'],str) or not row['image_path'].strip():
            raise ValueError(f'{split}: image_path must be a nonempty string at {row["id"]}')
        image_path=dataset_path(cfg,row['image_path'],f'{split} image {row["id"]}')
        if not image_path.is_file():
            raise FileNotFoundError(f'{split}: missing image {row["image_path"]} (ID {row["id"]})')
        try:
            with Image.open(image_path) as image:
                image.load()
        except (OSError,ValueError) as exc:
            raise ValueError(f'{split}: image cannot fully decode at {row["id"]}: {row["image_path"]}') from exc
        key=fingerprint(row)
        if key in seen_pairs:
            raise ValueError(f'{split}: duplicate text+image sample at {seen_pairs[key]!r} and {row["id"]!r}')
        seen_pairs[key]=row['id']


def fingerprint(row:dict)->str:
    # Text+image digest; use during preflight to guard exact duplicate leakage.
    p=path_of(row['image_path'])
    text=row['text'].encode('utf8')
    h=hashlib.sha256(len(text).to_bytes(8,'big')+text)
    with p.open('rb') as f:
        while True:
            chunk=f.read(1024*1024)
            if not chunk:break
            h.update(chunk)
    return h.hexdigest()


def cross_split_check(manifests:dict[str,list[dict]],cfg:dict)->None:
    hashes={}
    source_ids={}
    accepted=Counter()
    allowed={frozenset(pair) for pair in cfg['data'].get('allowed_test_pair_overlaps',[])}
    tests=set(cfg['data']['test_splits'])
    logging.info('Auditing cross-split paired-content hashes and source article IDs')
    for split,rows in manifests.items():
        for row in progress(rows,cfg,desc=f'Leakage audit {split}',unit='row'):
            dataset_path(cfg,row['image_path'],f'{split} integrity image')
            source_id=row.get('source_id')
            if cfg['data']['reject_cross_split_source_ids'] and not source_id:
                raise ValueError(f'{split}: source_id missing at {row["id"]}')
            if cfg['data']['reject_cross_split_source_ids'] and source_id in source_ids and source_ids[source_id]!=split:
                raise ValueError(f'Source article {source_id!r} occurs across {source_ids[source_id]} and {split}')
            if source_id:source_ids.setdefault(source_id,split)
            key=fingerprint(row)
            for previous,previous_id,previous_label in hashes.get(key,[]):
                if previous==split:
                    raise ValueError(f'{split}: duplicate text+image sample at {previous_id!r} and {row["id"]!r}')
                pair=frozenset((previous,split))
                documented=(cfg['data']['dataset']=='mirage_news' and cfg['data']['labels']==['real','fake'] and pair in allowed
                    and pair.issubset(tests) and not pair.intersection(('train','validation'))
                    and type(previous_label) is int and type(row['label']) is int
                    and previous_label==row['label']==0)
                if documented:
                    names=tuple(sorted(pair))
                    accepted[names]+=1
                    if accepted[names]==1:
                        logging.warning('Preserving documented MiRAGeNews real-pair overlap %s / %s; example IDs %s / %s',
                                        previous,split,previous_id,row['id'])
                    continue
                msg=f'Exact text+image duplicate across {previous} and {split}: {row["id"]}'
                if cfg['data']['reject_cross_split_duplicates']:raise ValueError(msg)
                logging.warning(msg)
            hashes.setdefault(key,[]).append((split,row['id'],row['label']))
    for (left,right),count in sorted(accepted.items()):
        logging.warning('Documented test overlap %s / %s: %d shared real paired samples retained; no rows removed',
                        left,right,count)
