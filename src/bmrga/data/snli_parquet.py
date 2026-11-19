"""SNLI-VE Parquet image-premise/hypothesis adapter with explicit provenance.

The supplied conversion has embedded JPEG bytes and source filenames, but no
original SNLI pairID. Row identities therefore describe the actual shard and
row; they never pretend to be recovered published pair IDs. Textual premises
are deliberately not selected from Parquet and cannot enter a normalized row.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import logging
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq

from .snli_ve import image_identity, LABELS
from ..utils.config import dataset_path
from ..utils.io import dump_yaml
from ..utils.runtime import progress

SHARD = re.compile(r'^(train|validation|test)-([0-9]{5})-of-([0-9]{5})\.parquet$')
SHA256 = re.compile(r'^[0-9a-f]{64}$')
SOURCE_FIELDS = ('image', 'filename', 'hypothesis', 'label')


def source_row_identity(split: str, shard: str, number: int) -> str:
    """Unambiguous conversion-row ID, stable for an unchanged source inventory."""
    return f'parquet:{split}:{shard}:{number}'


def _filename(value) -> str:
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]+\.jpg', value, flags=re.ASCII):
        raise ValueError('SNLI-VE filename must be a numeric Flickr ID followed by .jpg')
    return value


def validate_parquet_provenance(row: dict, split: str) -> None:
    image_id = image_identity(row.get('image_id'))
    shard, number = row.get('source_shard'), row.get('source_row')
    match = SHARD.fullmatch(shard) if isinstance(shard, str) else None
    if (not match or match[1] != split or type(number) is not int or number < 0
            or row.get('id') != source_row_identity(split, shard, number)
            or row.get('source_id') != row.get('id') or 'original_pair_id' in row):
        raise ValueError(f'{split}: SNLI-VE Parquet source-row identity mismatch')
    if (row.get('source_filename') != image_id + '.jpg'
            or row.get('text_field') != 'hypothesis' or row.get('official_split') != split):
        raise ValueError(f'{split}: SNLI-VE Parquet image/hypothesis provenance mismatch')
    names = row.get('source_label_names')
    source_index = row.get('source_label_index')
    if (not isinstance(names, list) or len(names) != 3
            or any(not isinstance(name, str) for name in names) or set(names) != set(LABELS)
            or type(source_index) is not int or not 0 <= source_index < 3
            or row.get('source_label') != names[source_index]
            or row.get('label') != LABELS.index(names[source_index])):
        raise ValueError(f'{split}: SNLI-VE Parquet source label mapping mismatch')
    if not isinstance(row.get('source_image_sha256'), str) or not SHA256.fullmatch(row['source_image_sha256']):
        raise ValueError(f'{split}: SNLI-VE Parquet source image fingerprint missing or invalid')
    if any(key in row for key in ('sentence1', 'premise', 'textual_premise')):
        raise ValueError(f'{split}: textual premise is prohibited in a SNLI-VE manifest')


def _label_names(schema: pa.Schema, path: Path) -> list[str]:
    raw = (schema.metadata or {}).get(b'huggingface')
    if raw is None:
        raise ValueError(f'SNLI-VE shard lacks explicit Hugging Face ClassLabel metadata: {path}')
    try:
        label = json.loads(raw)['info']['features']['label']
        names = label['names']
    except (UnicodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f'Invalid SNLI-VE label metadata: {path}') from exc
    if (not isinstance(label, dict) or label.get('_type') != 'ClassLabel'
            or not isinstance(names, list) or len(names) != 3
            or any(not isinstance(name, str) for name in names) or set(names) != set(LABELS)):
        raise ValueError(f'SNLI-VE label metadata must declare exactly {LABELS}: {path}')
    return names


def _validate_schema(schema: pa.Schema, path: Path) -> list[str]:
    if len(schema.names) != len(set(schema.names)) or not set(SOURCE_FIELDS).issubset(schema.names):
        raise ValueError(f'SNLI-VE shard missing image/filename/hypothesis/label fields: {path}')
    for name in ('filename', 'hypothesis'):
        if not pa.types.is_string(schema.field(name).type):
            raise ValueError(f'SNLI-VE {name} must be a string column: {path}')
    if not pa.types.is_integer(schema.field('label').type):
        raise ValueError(f'SNLI-VE label must be an integer column: {path}')
    image_type = schema.field('image').type
    if (not pa.types.is_struct(image_type) or set(field.name for field in image_type) != {'bytes', 'path'}
            or not pa.types.is_binary(image_type.field('bytes').type)
            or not pa.types.is_string(image_type.field('path').type)):
        raise ValueError(f'SNLI-VE image must contain binary bytes and string path: {path}')
    return _label_names(schema, path)


def inspect_inventory(cfg: dict) -> dict[str, list[dict]]:
    """Check every shard footer before any image is generated, including smoke runs."""
    folder = dataset_path(cfg, cfg['data']['parquet_dir'], 'data.parquet_dir')
    inventory = {}
    for split in cfg['data']['required_splits']:
        paths = sorted(folder.glob(f'{split}-*.parquet'))
        if not paths:
            raise FileNotFoundError(f'SNLI-VE {split}: Parquet shards missing in {folder}')
        matches = [SHARD.fullmatch(path.name) for path in paths]
        if any(match is None for match in matches):
            raise ValueError(f'SNLI-VE {split}: malformed shard filenames')
        totals = {int(match[3]) for match in matches}
        if (len(totals) != 1 or next(iter(totals)) < 1
                or [int(match[2]) for match in matches] != list(range(next(iter(totals))))):
            raise ValueError(f'SNLI-VE {split}: incomplete or inconsistent Parquet shard inventory')
        entries = []
        for path in paths:
            path = dataset_path(cfg, str(path), 'SNLI-VE Parquet shard')
            parquet = pq.ParquetFile(path)
            names = _validate_schema(parquet.schema_arrow, path)
            stat = path.stat()
            entries.append({'path': path, 'shard': path.name,
                            'rows': parquet.metadata.num_rows, 'bytes': stat.st_size,
                            'mtime_ns': stat.st_mtime_ns, 'label_names': names})
        expected = cfg['data'].get('expected_split_counts', {}).get(split)
        if expected is not None and sum(entry['rows'] for entry in entries) != expected:
            raise ValueError(f'SNLI-VE {split}: footer row count does not match expected_split_counts')
        inventory[split] = entries
    return inventory


def _source_hash(entry: dict) -> str:
    digest = hashlib.sha256()
    with entry['path'].open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    stat = entry['path'].stat()
    if (stat.st_size, stat.st_mtime_ns) != (entry['bytes'], entry['mtime_ns']):
        raise ValueError(f'SNLI-VE source changed during preparation: {entry["path"]}')
    return digest.hexdigest()


def prepare_snli_parquet(cfg: dict) -> dict[str, list[dict]]:
    from .prepare import _write_image
    from .schema import validate_records

    data = cfg['data']
    maximum = data['max_samples_per_split']
    inventory = inspect_inventory(cfg)
    result, audit = {}, {}
    image_splits = {}
    for split, entries in inventory.items():
        records, image_paths, source_images, sources = [], {}, {}, []
        limit = min(maximum, sum(entry['rows'] for entry in entries)) if maximum is not None else sum(entry['rows'] for entry in entries)
        with progress(None, cfg, total=limit, desc=f'SNLI-VE Parquet {split}', unit='pair') as bar:
            for entry in entries:
                if len(records) >= limit:
                    break
                source_sha256 = _source_hash(entry)
                processed = 0
                parquet = pq.ParquetFile(entry['path'])
                batch_size = min(data['parquet_batch_size'], maximum) if maximum is not None else data['parquet_batch_size']
                for batch in parquet.iter_batches(batch_size=batch_size, columns=list(SOURCE_FIELDS)):
                    for row in batch.to_pylist():
                        if len(records) >= limit:
                            break
                        number = processed
                        filename = _filename(row['filename'])
                        image_id = image_identity(filename)
                        text = row['hypothesis']
                        source_index = row['label']
                        if not isinstance(text, str) or not text.strip():
                            raise ValueError(f'SNLI-VE empty hypothesis: {entry["shard"]}:{number}')
                        if type(source_index) is not int or not 0 <= source_index < 3:
                            raise ValueError(f'SNLI-VE source label must be an explicit integer 0..2: {entry["shard"]}:{number}')
                        image = row['image']
                        if (not isinstance(image, dict) or not isinstance(image.get('bytes'), bytes)
                                or not image['bytes'] or image.get('path') not in (None, filename)):
                            raise ValueError(f'SNLI-VE embedded image/path does not match filename: {entry["shard"]}:{number}')
                        image_sha256 = hashlib.sha256(image['bytes']).hexdigest()
                        if image_id in image_splits and image_splits[image_id] != split:
                            raise ValueError(f'SNLI-VE image {image_id!r} occurs across {image_splits[image_id]} and {split}')
                        image_splits[image_id] = split
                        if image_id in source_images and source_images[image_id] != image_sha256:
                            raise ValueError(f'SNLI-VE repeated filename has inconsistent image bytes: {filename}')
                        if image_id not in image_paths:
                            target = dataset_path(cfg, data['image_dir']) / split / filename
                            _write_image(image['bytes'], target, data['image_format'], data['image_quality'], cfg)
                            image_paths[image_id] = target
                            source_images[image_id] = image_sha256
                        name = entry['label_names'][source_index]
                        identity = source_row_identity(split, entry['shard'], number)
                        records.append({'id': identity, 'source_id': identity,
                                        'source_format': 'parquet', 'source_shard': entry['shard'],
                                        'source_row': number, 'source_filename': filename,
                                        'image_id': image_id, 'image_path': str(image_paths[image_id]),
                                        'source_image_sha256': image_sha256,
                                        'text': text, 'text_field': 'hypothesis', 'split': split,
                                        'official_split': split, 'label': LABELS.index(name),
                                        'source_label': name, 'source_label_index': source_index,
                                        'source_label_names': entry['label_names']})
                        processed += 1
                        bar.update(1)
                    if len(records) >= limit:
                        break
                current = entry['path'].stat()
                if (current.st_size, current.st_mtime_ns) != (entry['bytes'], entry['mtime_ns']):
                    raise ValueError(f'SNLI-VE source changed during preparation: {entry["path"]}')
                sources.append({'path': str(entry['path']), 'shard': entry['shard'],
                                'bytes': entry['bytes'], 'footer_rows': entry['rows'],
                                'consumed_rows': processed, 'sha256': source_sha256,
                                'sha256_scope': 'full_shard_file', 'label_names': entry['label_names']})
        validate_records(records, cfg, split)
        result[split] = records
        classes = Counter(row['source_label'] for row in records)
        audit[split] = {'pairs': len(records), 'footer_rows': sum(entry['rows'] for entry in entries),
                        'shards_total': len(entries), 'shards_consumed': len(sources),
                        'unique_images': len(image_paths), 'class_counts': {name: classes[name] for name in LABELS},
                        'sha256_scope': 'all_source_shards' if len(sources) == len(entries) else 'consumed_source_shards',
                        'source_shards': sources}
        logging.info('SNLI-VE Parquet %s: %d pairs / %d unique images / %d source shards read',
                     split, len(records), len(image_paths), len(sources))
    dump_yaml(dataset_path(cfg, data['prepared_dir']) / 'snli_ve_audit.yaml',
              {'dataset': 'snli_ve', 'status': 'parsing_complete', 'source_format': 'parquet',
               'protocol': 'official', 'text_input': 'hypothesis', 'image_input': 'embedded image bytes',
               'label_order': list(LABELS), 'smoke_sample_limit': maximum,
               'annotation_identity': 'conversion source shard and row; original pairID unavailable',
               'split_inventory': audit, 'source_image_ids_disjoint': True,
               'textual_premise_used': False})
    return result
