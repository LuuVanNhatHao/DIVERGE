"""One strict, auditable image-text-single-label manifest contract."""
from __future__ import annotations
import hashlib
import json
import logging
from collections import Counter
from PIL import Image
from ..utils.config import path_of,dataset_path,CLEAN_MM_PROTOCOL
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


def allow_article_duplicate(previous:dict,row:dict,cfg:dict,split:str)->bool:
    """Retain distinct official MM articles, never ambiguous IDs or labels.

    Official mode preserves same-source article multiplicity. Explicit clean
    mode can also retain distinct source collections in the winning split.
    Neither policy permits cross-split leakage or infers labels.
    """
    data=cfg['data']
    if (data['dataset']!='mm_health'
            or data.get('within_split_duplicates','error')!='retain_same_label_articles'):
        return False
    if (previous.get('split')!=split or row.get('split')!=split
            or type(previous.get('label')) is not int or type(row.get('label')) is not int
            or previous['label']!=row['label']):
        return False
    clean=data.get('split_protocol','official')==CLEAN_MM_PROTOCOL
    if not clean and previous.get('source_group')!=row.get('source_group'):
        return False
    for item in (previous,row):
        source=item.get('source_group')
        if not isinstance(source,str) or not source.strip():
            return False
        original=item.get('original_id')
        if isinstance(original,bool) or not isinstance(original,(str,int)) or not str(original).strip():
            return False
        expected=mm_article_identity(source,original)
        if item.get('id')!=expected or item.get('source_id')!=expected:
            return False
    return previous['id']!=row['id']


def validate_records(records:list[dict],cfg:dict,split:str,*,require_protocol:bool=True)->None:
    if not records:raise ValueError(f'Empty split: {split}')
    logging.info('Validating %s: %d records, labels, identities and full image decode',split,len(records))
    seen=set();seen_pairs={};seen_sources=set();retained=0
    for row in progress(records,cfg,desc=f'Validate {split}',unit='row'):
        if not isinstance(row,dict):raise ValueError(f'{split}: record must be a mapping')
        for key in ('id','text','image_path','label','split'):
            if key not in row:raise ValueError(f'{split}: missing {key} in {str(row)[:160]}')
        if not isinstance(row['id'],str) or not row['id'].strip():
            raise ValueError(f'{split}: id must be a nonempty string')
        if row['id'] in seen:raise ValueError(f'{split}: duplicate record ID {row["id"]}')
        seen.add(row['id'])
        if row['split']!=split:raise ValueError(f'{split}: mismatched split at {row["id"]}: {row["split"]!r}')
        if require_protocol and cfg['data'].get('split_protocol','official')==CLEAN_MM_PROTOCOL:
            if row.get('data_protocol')!=CLEAN_MM_PROTOCOL or row.get('official_split')!=split:
                raise ValueError(f'{split}: clean manifest provenance missing or changed at {row["id"]}')
            if 'source_group' not in row or 'original_id' not in row:
                raise ValueError(f'{split}: clean manifest requires original source/article identity at {row["id"]}')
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
        if require_protocol and cfg['data'].get('split_protocol','official')==CLEAN_MM_PROTOCOL:
            if row.get('pair_sha256')!=key:
                raise ValueError(f'{split}: clean manifest pair fingerprint changed at {row["id"]}')
        if key in seen_pairs:
            previous=seen_pairs[key]
            if not allow_article_duplicate(previous,row,cfg,split):
                raise ValueError(f'{split}: duplicate text+image sample at {previous["id"]!r} and {row["id"]!r}; labels={previous["label"]}/{row["label"]}')
            retained+=1
            logging.warning('Preserving same-label MM article duplicate within %s: %s / %s; original IDs and split retained',
                            split,previous['id'],row['id'])
        else:
            seen_pairs[key]=row
    if retained:
        logging.warning('%s: retained %d same-label duplicate article records under explicit YAML policy; no rows removed',split,retained)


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


def cross_split_check(manifests:dict[str,list[dict]],cfg:dict)->dict:
    hashes={}
    source_ids={}
    accepted=Counter()
    retained={}
    strict_mm=(cfg['data']['dataset']=='mm_health' and
        (cfg['data'].get('within_split_duplicates','error')=='retain_same_label_articles'
         or cfg['data'].get('split_protocol','official')==CLEAN_MM_PROTOCOL))
    reject_sources=cfg['data']['reject_cross_split_source_ids'] or strict_mm
    allowed={frozenset(pair) for pair in cfg['data'].get('allowed_test_pair_overlaps',[])}
    tests=set(cfg['data']['test_splits'])
    logging.info('Auditing cross-split paired-content hashes and source article IDs')
    for split,rows in manifests.items():
        for row in progress(rows,cfg,desc=f'Leakage audit {split}',unit='row'):
            dataset_path(cfg,row['image_path'],f'{split} integrity image')
            source_id=row.get('source_id')
            if reject_sources and not source_id:
                raise ValueError(f'{split}: source_id missing at {row["id"]}')
            if reject_sources and source_id in source_ids and source_ids[source_id]!=split:
                raise ValueError(f'Source article {source_id!r} occurs across {source_ids[source_id]} and {split}')
            if source_id:source_ids.setdefault(source_id,split)
            key=fingerprint(row)
            for previous,previous_row in hashes.get(key,[]):
                previous_id,previous_label=previous_row['id'],previous_row['label']
                if previous==split:
                    if not allow_article_duplicate(previous_row,row,cfg,split):
                        raise ValueError(f'{split}: duplicate text+image sample at {previous_id!r} and {row["id"]!r}; labels={previous_label}/{row["label"]}')
                    group=retained.setdefault((split,key),{'split':split,'fingerprint':key,
                        'label':row['label'],'source_group':row['source_group'],
                        'source_groups':[],'canonical_id':previous_id,'duplicate_ids':[]})
                    group['source_groups']=sorted(set(group['source_groups'])|
                        {previous_row['source_group'],row['source_group']})
                    group['source_group']=(group['source_groups'][0] if len(group['source_groups'])==1 else None)
                    if row['id'] not in group['duplicate_ids']:
                        group['duplicate_ids'].append(row['id'])
                        logging.warning('Audited retained MM article duplicate within %s: %s / %s',split,group['canonical_id'],row['id'])
                    continue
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
                if cfg['data']['reject_cross_split_duplicates'] or strict_mm:raise ValueError(msg)
                logging.warning(msg)
            hashes.setdefault(key,[]).append((split,row))
    for (left,right),count in sorted(accepted.items()):
        logging.warning('Documented test overlap %s / %s: %d shared real paired samples retained; no rows removed',
                        left,right,count)
    duplicate_groups=list(retained.values())
    retained_count=sum(len(group['duplicate_ids']) for group in duplicate_groups)
    logging.info('Paired-content audit complete: %d retained same-split MM groups, %d additional article records',
                 len(duplicate_groups),retained_count)
    return {'dataset':cfg['data']['dataset'],
            'data_protocol':cfg['data'].get('split_protocol','official'),
            'within_split_duplicates_policy':cfg['data'].get('within_split_duplicates','error'),
            'split_samples':{split:len(rows) for split,rows in manifests.items()},
            'within_split_duplicates':duplicate_groups,'retained_duplicate_records':retained_count,
            'documented_test_pair_overlaps':[{'splits':[left,right],'shared_pairs':count}
                for (left,right),count in sorted(accepted.items())]}
