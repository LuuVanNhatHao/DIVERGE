"""Remote membership audit; labels are never used to find or resolve overlap."""
from __future__ import annotations
from collections import defaultdict
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path

from .provenance import (root_of, read_sealed, sealed, write_json, write_csv,
                         file_hash, source_manifest, config_identity)


def inspect_membership(records, roles, settings):
    keys=[(r['split'],r['id']) for r in records]
    if not records or len(set(keys))!=len(keys):raise ValueError('Membership requires unique nonempty split/ID keys')
    train={r['id']:r for r in records if r['split']=='train'}
    samples={r['id']:r for r in roles['samples']}
    assigned=[identity for values in roles['roles'].values() for identity in values]
    if len(assigned)!=len(set(assigned)) or set(assigned)!=set(train) or set(samples)!=set(train):
        raise ValueError('Roles must cover the authentic train membership exactly once')
    group_roles=defaultdict(set)
    for name,identities in roles['roles'].items():
        for identity in identities:
            row=train[identity];sample=samples[identity]
            if any(row[k]!=sample[k] for k in ('text_sha256','image_sha256')):
                raise ValueError('Membership inputs differ from the frozen role manifest')
            group_roles[sample['group_id']].add(name)
    role_leaks=[g for g,values in group_roles.items() if len(values)>1]
    findings=[];seen=defaultdict(list);buckets=defaultdict(list);previous=[];truncated=0
    fields=['text_sha256','image_sha256']
    if settings['source_ids_authoritative']:fields+=['source:'+s for s in settings['source_id_fields']]
    for row in records:
        for field in fields:
            value=row.get(field)
            if not value:continue
            for other in seen[field,value]:
                if row['split']!=other['split'] and 'train' in (row['split'],other['split']):
                    findings.append({'kind':field,'left_split':other['split'],'left_id':other['id'],
                        'right_split':row['split'],'right_id':row['id'],'labels_used':False})
            seen[field,value].append(row)
        candidates=set();phash=row.get('phash')
        if phash is not None:
            for band in range(4):candidates.update(buckets[band,(phash>>(16*band))&65535])
            limit=settings['near_duplicate_bucket_limit']
            if len(candidates)>limit:truncated+=1;candidates=set(sorted(candidates)[:limit])
            for index in sorted(candidates):
                other=previous[index]
                if (row['split']!=other['split'] and 'train' in (row['split'],other['split']) and
                    (phash^other['phash']).bit_count()<=settings['near_duplicate_image_hamming'] and
                    SequenceMatcher(None,row['normalized_text'],other['normalized_text'],autojunk=False).ratio()>=settings['near_duplicate_text_similarity']):
                    findings.append({'kind':'bounded_near_duplicate','left_split':other['split'],'left_id':other['id'],
                        'right_split':row['split'],'right_id':row['id'],'labels_used':False})
            for band in range(4):buckets[band,(phash>>(16*band))&65535].append(len(previous))
        previous.append(row)
    return {'status':'failed_material_overlap' if findings or role_leaks else 'passed_with_coverage_limitations',
        'material_overlap_count':len(findings),'cross_role_group_count':len(role_leaks),
        'findings':findings,'source_grouping_status':roles['source_grouping_status'],
        'near_duplicate_candidate_rows_truncated':truncated,'near_duplicate_coverage':'bounded_candidates',
        'zero_global_leakage_claimed':False,'labels_used':False}


def audit_membership(cfg,base):
    from bmrga.utils.config import path_of
    from bmrga.utils.runtime import progress
    from .data import _image_signature
    roles=read_sealed(root_of(cfg)/'data_roles.json');records=[];inputs={};image_cache={}
    for split in ['train',*base['data']['test_splits']]:
        path=path_of(base['data']['prepared_dir'])/(split+'.jsonl')
        inputs[str(path.resolve())]=file_hash(path)
        with path.open(encoding='utf8') as stream:
            for line in progress(stream,base,desc='Label-blind membership '+split,unit='sample'):
                if not line.strip():continue
                raw=json.loads(line);image_path=path_of(raw['image_path'])
                if image_path not in image_cache:image_cache[image_path]=_image_signature(image_path)
                image,phash=image_cache[image_path];text=' '.join(raw['text'].casefold().split())
                row={'id':str(raw['id']),'split':split,'image_sha256':image,
                    'text_sha256':hashlib.sha256(text.encode()).hexdigest(),'normalized_text':text,'phash':phash}
                for field in cfg['roles']['source_id_fields']:row['source:'+field]=raw.get(field)
                records.append(row)
    result=inspect_membership(records,roles,cfg['roles'])
    body=sealed({'kind':'phase_b_remote_membership_audit',**{k:v for k,v in result.items() if k!='findings'},
        'source_sha256':source_manifest()['evaluation_sha256'],'config_sha256':config_identity(cfg,base),
        'roles_sha256':roles['sha256'],'input_files':inputs,
        'split_counts':{s:sum(r['split']==s for r in records) for s in ['train',*base['data']['test_splits']]},
        'official_membership_metadata_read':True,'official_test_inference_executed':False,
        'no_automatic_removal_or_protocol_change':True})
    root=root_of(cfg)/'membership_audit'/body['sha256']
    write_csv(root/'overlap.csv',result['findings'] or [{'status':'no_overlap_in_declared_checks','global_absence_claimed':False}])
    write_json(root/'audit.json',body)
    write_json(root_of(cfg)/'membership_audit/latest.json',{'path':str((root/'audit.json').relative_to(root_of(cfg)).as_posix())})
    return {'directory':str(root),'summary':body}
