"""Immutable official-train roles, group audits and paired clean/student views."""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

from diverge.datasets.loader import ImageTextDataset, loader_from_dataset
from diverge.datasets.partition import TrainingRole
from diverge.datasets.schema import fingerprint
from diverge.config import path_of
from diverge.execution import progress
from diverge.records import digest, read_sealed, sealed, write_immutable


def sample_seed(seed, epoch, role, identity, view):
    return int(hashlib.sha256(f'{seed}:{epoch}:{role}:{identity}:{view}'.encode()).hexdigest()[:16],16)


def _image_signature(path):
    with Image.open(path) as original:
        image=ImageOps.exif_transpose(original).convert('RGB')
        exact=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
        gray=np.asarray(image.convert('L').resize((8,8),Image.Resampling.BILINEAR))
        bits=gray>gray.mean();perceptual=sum(int(bit)<<i for i,bit in enumerate(bits.ravel()))
    return exact,perceptual


def build_roles(dataset, cfg, base_cfg, path):
    if dataset.split!='train':raise ValueError('DIVERGE roles must partition official train only')
    rows=dataset.rows;settings=cfg['roles'];count=len(rows)
    parent=list(range(count))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:parent[max(a,b)]=min(a,b)
    images={};seen={};identities=[];buckets=defaultdict(list);near=[];truncated=0;source_missing=0
    for i,row in enumerate(progress(rows,base_cfg,desc='DIVERGE train groups and near-duplicate audit',unit='sample')):
        image_path=path_of(row['image_path'])
        if image_path not in images:images[image_path]=_image_signature(image_path)
        image,phash=images[image_path];text=' '.join(row['text'].casefold().split())
        text_hash=hashlib.sha256(text.encode()).hexdigest()
        keys=[('text',text_hash),('image',image)]
        available=False
        if settings['source_ids_authoritative']:
            for field in settings['source_id_fields']:
                value=row.get(field)
                if value is not None and str(value).strip():keys.append((field,str(value)));available=True
            if not available:source_missing+=1
        else:source_missing+=1
        for key in keys:
            if key in seen:union(i,seen[key])
            else:seen[key]=i
        candidates=set()
        for band in range(4):candidates.update(buckets[band,(phash>>(16*band))&65535])
        if len(candidates)>settings['near_duplicate_bucket_limit']:
            truncated+=1;candidates=set(sorted(candidates)[:settings['near_duplicate_bucket_limit']])
        for j in sorted(candidates):
            previous=identities[j]
            if ((phash^previous['phash']).bit_count()<=settings['near_duplicate_image_hamming'] and
                SequenceMatcher(None,text,previous['normalized_text'],autojunk=False).ratio()>=settings['near_duplicate_text_similarity']):
                union(i,j);near.append([row['id'],rows[j]['id']])
        for band in range(4):buckets[band,(phash>>(16*band))&65535].append(i)
        identities.append({'id':row['id'],'label':row['label'],'pair_sha256':fingerprint(row),
            'image_sha256':image,'text_sha256':text_hash,'normalized_text':text,'phash':phash})
    groups=defaultdict(list)
    for i in range(count):groups[find(i)].append(i)
    strata=defaultdict(list)
    for indices in groups.values():
        counts=Counter(rows[i]['label'] for i in indices)
        label=min(counts,key=lambda c:(-counts[c],c));strata[label].append(indices)
    roles={name:[] for name in settings['fractions']}
    rng=np.random.default_rng(settings['seed'])
    for label,values in sorted(strata.items()):
        ordered=[values[i] for i in rng.permutation(len(values))]
        if len(ordered)<len(roles)*settings['minimum_class_groups_per_role']:
            raise ValueError(f'Class {label}: insufficient independent groups for the declared DIVERGE roles')
        # Largest-remainder allocation, with explicit minimum independent groups.
        names=list(roles);raw=np.array([settings['fractions'][name]*len(ordered) for name in names])
        sizes=np.floor(raw).astype(int)
        for j in np.argsort(-(raw-sizes),kind='stable')[:len(ordered)-sizes.sum()]:sizes[j]+=1
        for j in range(len(sizes)):
            while sizes[j]<settings['minimum_class_groups_per_role']:
                donor=int(np.argmax(sizes))
                if sizes[donor]<=settings['minimum_class_groups_per_role']:raise ValueError('Role allocation is infeasible')
                sizes[donor]-=1;sizes[j]+=1
        start=0
        for name,size in zip(names,sizes):
            roles[name].extend(i for group in ordered[start:start+size] for i in group);start+=size
    calibration=roles.pop('calibration');calibration_groups=defaultdict(list)
    for i in calibration:calibration_groups[find(i)].append(i)
    sub=defaultdict(list)
    for indices in calibration_groups.values():
        counts=Counter(rows[i]['label'] for i in indices);label=min(counts,key=lambda c:(-counts[c],c));sub[label].append(indices)
    roles['calibration_A']=[];roles['calibration_B']=[]
    for label,values in sorted(sub.items()):
        if len(values)<2:raise ValueError(f'Calibration class {label}: need two groups for disjoint A/B')
        ordered=[values[i] for i in rng.permutation(len(values))]
        size=max(1,min(len(values)-1,round(len(values)*settings['calibration_A_fraction'])))
        roles['calibration_A'].extend(i for group in ordered[:size] for i in group)
        roles['calibration_B'].extend(i for group in ordered[size:] for i in group)
    expected=set(range(cfg['geometry']['classes']));claimed=set()
    for name,indices in roles.items():
        roles[name]=sorted(indices)
        if {rows[i]['label'] for i in indices}!=expected:raise ValueError(name+' lacks a configured class')
        current={find(i) for i in indices}
        if current&claimed:raise ValueError('A training group crosses DIVERGE roles')
        claimed.update(current)
    if sorted(i for indices in roles.values() for i in indices)!=list(range(count)):
        raise ValueError('DIVERGE roles must cover official train exactly once')
    group_ids={i:digest(sorted(rows[j]['id'] for j in groups[find(i)])) for i in range(count)}
    for i,item in enumerate(identities):item['group_id']=group_ids[i]
    record=sealed({'schema_version':2,'mechanism':'diverge','dataset':base_cfg['data']['dataset'],
        'official_split':'train','settings':settings,'samples':[{k:v for k,v in x.items() if k not in ('normalized_text','phash')} for x in identities],
        'roles':{name:[rows[i]['id'] for i in indices] for name,indices in roles.items()},
        'counts':{name:{'samples':len(indices),'groups':len({find(i) for i in indices}),
            'labels':{str(label):value for label,value in Counter(rows[i]['label'] for i in indices).items()}} for name,indices in roles.items()},
        'source_grouping_status':'authoritative' if not source_missing else 'incomplete_source_ids',
        'near_duplicate_audit':{'candidate_policy':'four 16-bit image-hash bands plus normalized text similarity',
            'linked_pairs':near,'truncated_candidate_rows':truncated,'coverage':'bounded_candidates' if truncated else 'declared_threshold_candidates_complete'},
        'official_validation_test_unchanged':True})
    write_immutable(Path(path),record)
    result={name:TrainingRole(dataset,indices,name) for name,indices in roles.items()}
    for role in result.values():role.group_by_id={rows[i]['id']:group_ids[i] for i in role.indices}
    return result,record


def cached_roles(dataset, cfg, base, path):
    """Validate and restore the official-train groups without regrouping."""
    record = read_sealed(path)
    if (record['schema_version'] != 2 or record['mechanism'] != 'diverge'
            or record['dataset'] != base['data']['dataset'] or record['official_split'] != 'train'
            or dataset.split != 'train' or record['settings'] != cfg['roles']):
        raise ValueError('Cached train role settings differ from the registered split')
    indices = {r['id']: i for i, r in enumerate(dataset.rows)}
    identities = [r['id'] for r in record['samples']]
    if list(indices) != identities or len(indices) != len(dataset.rows):
        raise ValueError('Cached train membership or order changed')
    for row, saved in progress(zip(dataset.rows, record['samples']), base, total=len(dataset.rows),
                               desc='Verify train role cache', unit='sample'):
        if row['label'] != saved['label'] or fingerprint(row) != saved['pair_sha256']:
            raise ValueError('Cached train input or label changed')
    samples = {r['id']: r for r in record['samples']}
    members = defaultdict(list)
    for row in samples.values():
        members[row['group_id']].append(row['id'])
    if any(digest(sorted(ids)) != group for group, ids in members.items()):
        raise ValueError('Cached group identities differ')
    roster = (set(cfg['roles']['fractions'])-{'calibration'}) | {'calibration_A', 'calibration_B'}
    all_ids = [identity for ids in record['roles'].values() for identity in ids]
    if set(record['roles']) != roster or len(all_ids) != len(indices) or set(all_ids) != set(indices):
        raise ValueError('Cached roles must partition the complete reviewed train split')
    result = {}
    claimed = set()
    for name, ids in record['roles'].items():
        group_by_id = {i: samples[i]['group_id'] for i in ids}
        groups = set(group_by_id.values())
        counts = Counter(samples[i]['label'] for i in ids)
        if groups & claimed or set(counts) != set(range(cfg['geometry']['classes'])):
            raise ValueError('Cached roles need separated groups and every configured class')
        expected = {'samples': len(ids), 'groups': len(groups),
                    'labels': {str(k): v for k, v in counts.items()}}
        if record['counts'][name] != expected:
            raise ValueError('Cached role counts changed')
        claimed.update(groups)
        role = TrainingRole(dataset, [indices[i] for i in ids], name)
        role.group_by_id = group_by_id
        result[name] = role
    return result, record


class PairedViews(Dataset):
    """No fabricated observations: both views decode the same original pair."""
    def __init__(self,dataset,cfg,seed,epoch,views,*,teacher=False):
        self.dataset,self.cfg,self.seed,self.epoch=dataset,cfg,seed,epoch
        self.views=list(views);self.teacher=teacher;self.rows=dataset.rows;self.split=getattr(dataset,'split','train')
        self.role=getattr(dataset,'role',self.split)
        if not self.views or set(self.views)-{'clean','stress','student'}:raise ValueError('Unknown declared image view')

    def __len__(self):return len(self.dataset)*len(self.views)

    def __getitem__(self,index):
        sample=index//len(self.views);view=self.views[index%len(self.views)]
        clean=self.dataset.get_item(sample);identity=clean['id'];settings=self.cfg['degradation']
        if view=='clean':item=dict(clean)
        else:
            rng=np.random.default_rng(sample_seed(self.seed,self.epoch,self.role,identity,view))
            brightness=settings['stress_brightness'] if view=='stress' else settings['brightness']
            radius=settings['stress_blur_radius'] if view=='stress' else settings['blur_radius']
            factor=1+float(rng.uniform(-brightness,brightness))
            def transform(image):return ImageEnhance.Brightness(image).enhance(factor).filter(ImageFilter.GaussianBlur(radius))
            item=self.dataset.get_item(sample,image_transform=transform)
        item['view']=view
        item['group_id']=getattr(self.dataset,'group_by_id',{}).get(identity,identity)
        if self.teacher:
            for key in ('input_ids','attention_mask','pixel_values'):item['clean_'+key]=clean[key]
        return item


def role_loader(role,cfg,base_cfg,seed,epoch,*,training=False,views=None,teacher=False):
    selected=views if views is not None else (['student'] if training and cfg['degradation']['train_enabled'] else ['clean'])
    dataset=PairedViews(role,cfg,seed,epoch,selected,teacher=teacher)
    loader=loader_from_dataset(base_cfg,dataset,training)
    import torch
    generator=torch.Generator();generator.manual_seed(sample_seed(seed,epoch,getattr(role,'role',role.split),'loader','all')%(2**63-1))
    loader.generator=generator
    if hasattr(loader.sampler,'generator'):loader.sampler.generator=generator
    return loader


def official_dataset(base_cfg,split,tokenizer,processor):
    return ImageTextDataset(base_cfg,split,tokenizer,processor)
