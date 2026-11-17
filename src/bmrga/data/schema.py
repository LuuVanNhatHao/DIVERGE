"""One strict, auditable image-text-single-label manifest contract."""
from __future__ import annotations
import hashlib
import logging
from PIL import Image
from ..utils.config import path_of,dataset_path
from ..utils.runtime import progress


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
            if key in hashes and hashes[key][0]==split:
                raise ValueError(f'{split}: duplicate text+image sample at {hashes[key][1]!r} and {row["id"]!r}')
            if key in hashes and hashes[key][0]!=split:
                msg=f'Exact text+image duplicate across {hashes[key][0]} and {split}: {row["id"]}'
                if cfg['data']['reject_cross_split_duplicates']:raise ValueError(msg)
                logging.warning(msg)
            hashes.setdefault(key,(split,row['id']))
