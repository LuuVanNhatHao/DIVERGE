"""Original meme inputs only; labels/descriptions never become model features."""
from __future__ import annotations
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

from tools.diverge_core.common import (ROOT, regular_path, read_sealed, sealed,
    file_hash, write_json, write_immutable, digest)
from . import protocol as p

HM_ANNOTATIONS = {'train': '438c47413f8f325a5641d4a7f91600c1c15b7013',
    'dev_unseen': 'df1bd53f939816dd9ebe56f11da0dc85e551f979',
    'test_seen': 'a3de6205ec4477a2733fe6736796a4c29ffb0269',
    'test_unseen': '51a8f51403c571ed0c720c2464b154c437a0548b'}
MAMI_ZIP = '56b9444fa564ed0d166657e13bd04d022f0dfa88baf1625b56f52f2d04d585fe'
MAMI_LABELS = 'cb70f54baf7dd0dba970e3cb9c89920f9095d1c4d14f3eccd46365b956baa84a'


def normalized(text):
    return ' '.join(text.casefold().split())


def binary(value):
    if isinstance(value, bool) or str(value) not in ('0', '1'):
        raise ValueError('Binary task-A label must be 0 or 1')
    return int(value)


def hm_rows(raw, split, *, verify_pin=True):
    path = regular_path(raw/(split+'.jsonl'), raw)
    content = path.read_bytes()
    if verify_pin:
        actual = hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
        if actual != HM_ANNOTATIONS[split]:
            raise ValueError('Hateful annotations differ from the pinned original snapshot: '+split)
    rows = []
    for line in content.decode('utf-8-sig').splitlines():
        item = json.loads(line)
        if set(item) != {'id', 'img', 'label', 'text'} or not re.fullmatch(r'img/[0-9]{5}\.png', item['img']):
            raise ValueError('Expected original Hateful Memes schema and canonical numeric image path')
        image = regular_path(raw/item['img'], raw)
        if not isinstance(item['text'], str) or not item['text'].strip():
            raise ValueError('Original meme text is empty')
        rows.append({'id': str(item['id']).zfill(5), 'image_path': str(image),
                     'text': item['text'], 'label': binary(item['label'])})
    return unique(rows)


def unique(rows):
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Empty split or duplicate original IDs')
    return rows


def unpack_mami(raw):
    archive = raw/'MAMI_data.zip'; marker = raw/'mami_archive_extraction.json'
    if marker.exists():
        receipt = read_sealed(marker)
        if receipt['archive_sha256'] != MAMI_ZIP:
            raise ValueError('Extracted MAMI archive binding differs')
        for name, info in receipt['files'].items():
            if file_hash(regular_path(raw/name, raw)) != info['sha256']:
                raise ValueError('Previously extracted MAMI data changed: '+name)
        return
    if file_hash(regular_path(archive, raw)) != MAMI_ZIP:
        raise ValueError('MAMI_data.zip differs from its pinned source')
    from .acquisition import copy_member, safe_relative
    from tqdm import tqdm
    entries = []; seen = set(); inventory = {}
    with zipfile.ZipFile(archive) as source:
        for info in source.infolist():
            parts = safe_relative(info.filename).parts
            if info.is_dir(): continue
            try: index = parts.index('MAMI')
            except ValueError: continue
            tail = '/'.join(parts[index+1:])
            if not (re.fullmatch(r'(?:training|test)/[0-9]+\.(?:jpg|jpeg|png)', tail)
                    or tail in ('training/training.csv', 'test/Test.csv')):
                continue
            if tail in seen: raise ValueError('Duplicate MAMI archive destination')
            seen.add(tail); entries.append((info, tail))
        if not {'training/training.csv', 'test/Test.csv'} <= seen:
            raise ValueError('Pinned MAMI archive schema missing')
        required = sum(info.file_size for info, name in entries if not (raw/name).exists())+2*1024**3
        if shutil.disk_usage(raw).free < required:
            raise RuntimeError('Insufficient disk for MAMI images plus 2 GiB extraction reserve')
        for info, name in tqdm(entries, desc='Extract original MAMI inputs', unit='file'):
            inventory[name] = copy_member(source, info, raw/name, raw)
    write_immutable(marker, sealed({'archive_sha256': MAMI_ZIP, 'files': inventory}))


def mami_rows(raw, split):
    path = raw/('training/training.csv' if split == 'train' else 'test/Test.csv')
    rows = []
    with regular_path(path, raw).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        expected = {'file_name', 'Text Transcription'}
        if split == 'train': expected |= {'misogynous', 'shaming', 'stereotype', 'objectification', 'violence'}
        if set(reader.fieldnames or []) != expected:
            raise ValueError('MAMI original TAB-separated column contract differs')
        for item in reader:
            name = item['file_name']
            if not re.fullmatch(r'[0-9]+\.(?:jpg|jpeg|png)', name):
                raise ValueError('Unsafe/noncanonical MAMI image filename')
            image = regular_path(raw/('training' if split == 'train' else 'test')/name, raw)
            text = item['Text Transcription']
            if not isinstance(text, str) or not text.strip(): raise ValueError('Empty original MAMI text')
            rows.append({'id': str(int(Path(name).stem)), 'image_path': str(image), 'text': text,
                         'label': binary(item['misogynous']) if split == 'train' else None})
    return unique(rows)


def mami_gold(raw, rows, *, labels=False, verify_pin=True):
    """ID and original-text reconciliation; labels are read only after test approval."""
    path = regular_path(raw/'annotations/data/test-00000-of-00001.parquet', raw)
    if verify_pin and file_hash(path) != MAMI_LABELS:
        raise ValueError('MAMI annotation mirror differs from its pinned revision')
    import pyarrow.parquet as pq
    values = pq.read_table(path, columns=['id', 'text']+(['label'] if labels else [])).to_pylist()
    mapped = {}
    for row in values:
        identity = str(int(row['id']))
        if identity in mapped: raise ValueError('Duplicate MAMI mirror test ID')
        mapped[identity] = row
    if set(mapped) != {r['id'] for r in rows}:
        raise ValueError('MAMI test image/annotation ID sets differ')
    result = []
    for row in rows:
        value = mapped[row['id']]
        if normalized(value['text']) != normalized(row['text']):
            raise ValueError('MAMI mirror text differs from the original Test.csv for ID '+row['id'])
        result.append({**row, 'label': binary(value['label']) if labels else None})
    return result


class MemeDataset:
    """The same encoder input contract as V2, with an explicit new dataset adapter."""
    def __init__(self, rows, split, base, tokenizer=None, processor=None):
        self.rows, self.split, self.role, self.cfg = rows, split, split, base
        self.tokenizer, self.processor = tokenizer, processor

    def __len__(self): return len(self.rows)

    def __getitem__(self, index): return self.get_item(index)

    def get_item(self, index, *, image_transform=None):
        import torch
        from PIL import Image, ImageOps
        row = self.rows[index]
        if row['label'] is None:
            raise ValueError('Unlabeled official test requires its separate approved label join')
        encoded = self.tokenizer(row['text'], max_length=self.cfg['model']['text_max_length'],
            truncation=True, padding='max_length', return_tensors='pt')
        length = self.cfg['model']['text_max_length']
        for key in ('input_ids', 'attention_mask'):
            if tuple(encoded[key].shape) != (1, length): raise ValueError('Tokenizer input shape differs')
        if encoded['input_ids'].dtype not in (torch.int32, torch.int64):
            raise ValueError('Tokenizer must emit integral token IDs')
        if not ((encoded['attention_mask'] == 0) | (encoded['attention_mask'] == 1)).all():
            raise ValueError('Attention mask must be binary')
        path = regular_path(Path(row['image_path']), Path(self.cfg['data']['root']))
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
            if image_transform is not None: image = image_transform(image)
            pixels = self.processor(images=image, return_tensors='pt')['pixel_values'][0]
        size = self.cfg['model']['image_size']
        if tuple(pixels.shape) != (3, size, size) or not pixels.is_floating_point() or not torch.isfinite(pixels).all():
            raise ValueError('Image processor must emit finite canonical RGB inputs')
        return {'input_ids': encoded['input_ids'][0], 'attention_mask': encoded['attention_mask'][0],
                'pixel_values': pixels, 'labels': torch.tensor(binary(row['label']), dtype=torch.long), 'id': row['id']}


def prepared_rows(base, split):
    return json.loads(regular_path(Path(base['data']['prepared_dir'])/(split+'.json'), Path(base['data']['root'])).read_text(encoding='utf8'))


def roles(spec, cfg, base, *, processors=False):
    from bmrga.data.partition import TrainingRole
    tokenizer = processor = None
    if processors:
        from bmrga.models.encoders import load_processors
        tokenizer, processor = load_processors(base)
    dataset = MemeDataset(prepared_rows(base, 'train'), 'train', base, tokenizer, processor)
    record = read_sealed(p.output(spec)/'data_roles.json')
    indices = {r['id']: i for i, r in enumerate(dataset.rows)}
    groups = {r['id']: r['group_id'] for r in record['samples']}
    result = {}
    for name, ids in record['roles'].items():
        role = TrainingRole(dataset, [indices[x] for x in ids], name)
        role.group_by_id = {x: groups[x] for x in ids}; result[name] = role
    if spec['dataset'] == 'hateful_memes':
        # Original train development stays an unused audit role; official dev_unseen selects checkpoints.
        result['validation_audit'] = result.pop('development')
        result['development'] = MemeDataset(prepared_rows(base, 'dev_unseen'), 'dev_unseen', base, tokenizer, processor)
        result['development'].role = 'development'
    return result, record


def overlap_summary(records):
    by = {key: defaultdict(list) for key in ('image_sha256', 'text_sha256', 'pair_sha256')}
    for row in records:
        for key in by: by[key][row[key]].append(row)
    counts = Counter(); material = []; examples = []
    for kind, groups in by.items():
        for values in groups.values():
            splits = defaultdict(list)
            for row in values: splits[row['split']].append(row['id'])
            names = sorted(splits)
            for i, left in enumerate(names):
                for right in names[i+1:]:
                    n = len(splits[left])*len(splits[right]); counts[kind+'|'+left+'|'+right] += n
                    if len(examples) < 100:
                        examples.append({'kind': kind, 'left': left, 'right': right,
                            'left_id': splits[left][0], 'right_id': splits[right][0], 'pairs': n})
                    # Shared test_seen/test_unseen cases are reported, never used as independent pooled observations.
                    if kind == 'pair_sha256' and not (left.startswith('test') and right.startswith('test')):
                        material.append({'left': left, 'right': right, 'pairs': n})
    return {'cross_split_pair_counts': dict(counts), 'material_exact_pair_overlap': material,
        'examples': examples, 'component_sharing_is_not_an_identical_multimodal_pair': True,
        'test_splits_not_pooled': True, 'cross_split_near_duplicate_coverage': 'not_exhaustive',
        'zero_global_leakage_claimed': False}


def prepare(spec, cfg, base):
    p.remote_only(); raw = Path(base['data']['root']); root = p.output(spec)
    if (root/'data_audit.json').exists():
        audit = read_sealed(root/'data_audit.json'); record = read_sealed(root/'data_roles.json')
        validate_prepared(spec, cfg, base, {'data_audit_sha256': audit['sha256'], 'roles_sha256': record['sha256']}, images=True)
        return audit, record
    datasets = {}; raw_inputs = {}
    if spec['dataset'] == 'hateful_memes':
        for split in spec['expected_counts']:
            datasets[split] = hm_rows(raw, split)
            raw_inputs[str(raw/(split+'.jsonl'))] = file_hash(raw/(split+'.jsonl'))
    else:
        unpack_mami(raw)
        for split in spec['expected_counts']: datasets[split] = mami_rows(raw, split)
        datasets['test'] = mami_gold(raw, datasets['test'], labels=False)
        for name in ('training/training.csv', 'test/Test.csv', 'annotations/data/test-00000-of-00001.parquet'):
            raw_inputs[str(raw/name)] = file_hash(raw/name)
    if {k: len(v) for k, v in datasets.items()} != spec['expected_counts']:
        raise ValueError('Original benchmark split sizes differ; no rows are removed automatically')
    for split, rows in datasets.items():
        target = Path(base['data']['prepared_dir'])/(split+'.json')
        write_immutable(target, rows)
        raw_inputs[str(target)] = file_hash(target)
    from diverge_v2.data import build_roles, _image_signature
    training = MemeDataset(datasets['train'], 'train', base)
    allocation_path = root/'data_roles.json'
    if allocation_path.exists(): record = read_sealed(allocation_path)
    else: _, record = build_roles(training, cfg, base, allocation_path)
    train_signatures = {r['id']: r for r in record['samples']}; records = []; cache = {}
    from bmrga.utils.runtime import progress
    for split, rows in datasets.items():
        for row in progress(rows, base, desc='Label-blind '+spec['dataset']+' '+split, unit='sample'):
            path = Path(row['image_path'])
            if path not in cache:
                pixel = train_signatures[row['id']]['image_sha256'] if split == 'train' else _image_signature(path)[0]
                cache[path] = {'image_sha256': pixel, 'file_sha256': file_hash(path)}
            text = hashlib.sha256(normalized(row['text']).encode()).hexdigest()
            image = cache[path]['image_sha256']
            records.append({'id': row['id'], 'split': split, 'image_path': str(path),
                **cache[path], 'text_sha256': text, 'pair_sha256': digest([image, text])})
    overlap = overlap_summary(records)
    write_immutable(root/'data_inputs.json', sealed({'records': records, 'raw_files': raw_inputs}))
    audit = sealed({'kind': 'small_external_label_blind_audit',
        'status': 'blocked_exact_pair_overlap' if overlap['material_exact_pair_overlap'] else 'passed_with_coverage_limitations',
        'data_inputs_sha256': file_hash(root/'data_inputs.json'), 'roles_sha256': record['sha256'],
        'split_counts': {k: len(v) for k, v in datasets.items()}, **overlap,
        'internal_train_near_audit': record['near_duplicate_audit'],
        'source_grouping_status': record['source_grouping_status'],
        'label_status': spec['label_status'], 'test_labels_used_for_fitting_or_selection': False,
        'original_mami_dev_jsonl_used': False, 'mami_subtask_B_or_description_used': False,
        'official_gold_provenance_verified': False, 'official_test_inference_executed': False})
    write_immutable(root/'data_audit.json', audit)
    if audit['status'] != 'passed_with_coverage_limitations':
        raise ValueError('Exact multimodal pairs cross train/selection/test; review data_audit.json before registering')
    return audit, record


def validate_prepared(spec, cfg, base, reg, *, images=False):
    root = p.output(spec); audit = read_sealed(root/'data_audit.json')
    allocation = read_sealed(root/'data_roles.json')
    if (audit['sha256'] != reg['data_audit_sha256'] or allocation['sha256'] != reg['roles_sha256']
            or audit['roles_sha256'] != allocation['sha256'] or audit['status'] != 'passed_with_coverage_limitations'
            or allocation['settings'] != cfg['roles'] or audit['label_status'] != spec['label_status']
            or file_hash(root/'data_inputs.json') != audit['data_inputs_sha256']):
        raise ValueError('Frozen preparation/audit/role identity differs')
    inputs = read_sealed(root/'data_inputs.json')
    for name, expected in inputs['raw_files'].items():
        if file_hash(regular_path(Path(name), Path(base['data']['root']))) != expected:
            raise ValueError('Prepared/raw annotations changed: '+name)
    if images:
        from tqdm import tqdm
        for row in tqdm(inputs['records'], desc='Verify frozen image bytes', unit='sample'):
            image = regular_path(Path(row['image_path']), Path(base['data']['root']))
            if file_hash(image) != row['file_sha256']: raise ValueError('Frozen image changed: '+str(image))
    return audit
