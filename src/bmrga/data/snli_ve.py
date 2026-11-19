"""SNLI-VE's official image-premise/text-hypothesis JSONL adapter.

The author generator writes ``Flickr30K_ID``; an earlier author parser uses
``Flikr30kID``.  Both spellings are accepted, with strict agreement checks.
No field from the original textual premise enters a prepared example.
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

from ..utils.config import dataset_path
from ..utils.io import dump_yaml
from ..utils.runtime import progress

IMAGE_ID_FIELDS = ('Flickr30K_ID', 'Flikr30kID', 'Flickr30kID')
LABELS = ('entailment', 'neutral', 'contradiction')


def image_identity(value) -> str:
    """Canonical Flickr ID, never a path or a guessed basename."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError('SNLI-VE Flickr image ID must be a numeric string or integer')
    value = str(value)
    if value.endswith('.jpg'):
        value = value[:-4]
    if not value or not value.isascii() or not value.isdigit():
        raise ValueError(f'Unsafe or invalid SNLI-VE Flickr image ID: {value!r}')
    return value


def annotation_identity(row: dict) -> tuple[str, str]:
    """Read the published pair ID and cross-check its Flickr image reference."""
    pair = row.get('pairID')
    if not isinstance(pair, str) or not pair.strip() or '.jpg#' not in pair:
        raise ValueError('SNLI-VE pairID must be the published image.jpg#... identifier')
    embedded = image_identity(pair.split('.jpg#', 1)[0])
    if not pair.split('.jpg#', 1)[1].strip():
        raise ValueError('SNLI-VE pairID has no hypothesis identifier')
    declared = [image_identity(row[key]) for key in IMAGE_ID_FIELDS if key in row]
    if not declared:
        raise ValueError(f'SNLI-VE annotation missing Flickr image ID ({IMAGE_ID_FIELDS})')
    if any(value != embedded for value in declared):
        raise ValueError(f'SNLI-VE Flickr image IDs conflict with pairID {pair!r}')
    return pair, embedded


def validate_provenance(row: dict, split: str) -> None:
    """Keep source pair and image identities auditable after normalization."""
    image_id = image_identity(row.get('image_id'))
    if row.get('source_format') == 'parquet':
        from .snli_parquet import validate_parquet_provenance
        validate_parquet_provenance(row, split)
        return
    pair = row.get('source_id')
    if (pair != row.get('id') or pair != row.get('original_pair_id')
            or not isinstance(pair, str) or not pair.startswith(image_id + '.jpg#')):
        raise ValueError(f'{split}: SNLI-VE pair/image identity mismatch at {row.get("id")!r}')
    if row.get('text_field') != 'sentence2' or row.get('official_split') != ('dev' if split == 'validation' else split):
        raise ValueError(f'{split}: SNLI-VE hypothesis/split provenance is missing or changed')
    if row.get('source_label') not in LABELS or row['label'] != LABELS.index(row['source_label']):
        raise ValueError(f'{split}: SNLI-VE source label does not match normalized class')
    if any(key in row for key in ('sentence1', 'premise', 'textual_premise')):
        raise ValueError(f'{split}: textual premise is prohibited in a SNLI-VE manifest')


def documented_image_content_overlap(previous: dict, current: dict,
                                     processed_sha256: str, cfg: dict) -> dict | None:
    """Match one declared image alias; it never exempts an exact paired sample.

    Image filenames alone do not establish different visual content. A supplied
    conversion can preserve official split membership while explicitly naming a
    verified content alias. Both IDs, both splits, processed bytes and available
    original image SHA256 must match that declaration exactly.
    """
    splits = {previous.get('split'), current.get('split')}
    if len(splits) != 2 or cfg['data']['dataset'] != 'snli_ve':
        return None
    for declaration in cfg['data'].get('allowed_image_content_overlaps', []):
        if not isinstance(declaration, dict):
            continue
        declared = declaration.get('splits')
        ids = declaration.get('image_ids')
        if (not isinstance(declared, list) or len(declared) != 2 or set(declared) != splits
                or not isinstance(ids, dict) or set(ids) != splits
                or declaration.get('processed_image_sha256') != processed_sha256):
            continue
        if any(ids[item['split']] != item.get('image_id') for item in (previous, current)):
            continue
        if any((item.get('source_format') == 'parquet' or 'source_image_sha256' in item)
               and item.get('source_image_sha256') != declaration.get('source_image_sha256')
               for item in (previous, current)):
            continue
        return declaration
    return None


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate SNLI-VE JSON field: {key!r}')
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f'Invalid nonfinite SNLI-VE JSON constant: {value}')


def prepare_snli_ve(cfg: dict) -> dict[str, list[dict]]:
    """Select an explicit source format; never infer one from missing files."""
    source_format = cfg['data'].get('snli_format', 'jsonl')
    if source_format == 'parquet':
        from .snli_parquet import prepare_snli_parquet
        return prepare_snli_parquet(cfg)
    if source_format != 'jsonl':
        raise ValueError('data.snli_format must be jsonl or parquet')
    return prepare_snli_jsonl(cfg)


def prepare_snli_jsonl(cfg: dict) -> dict[str, list[dict]]:
    # Local import avoids a dependency cycle with the shared image writer.
    from .prepare import _write_image
    from .schema import validate_records

    data = cfg['data']
    image_root = dataset_path(cfg, data['flickr_image_dir'], 'data.flickr_image_dir')
    if not image_root.is_dir():
        raise FileNotFoundError(f'Flickr30k image directory missing: {image_root}. Supply the official images explicitly.')
    maximum = data['max_samples_per_split']
    result = {}
    inventory = {}
    image_split = {}
    pair_split = {}
    for split in data['required_splits']:
        source = dataset_path(cfg, data['annotation_files'][split], f'{split} SNLI-VE annotations')
        if not source.is_file():
            raise FileNotFoundError(f'Official SNLI-VE annotation file missing: {source}')
        initial_stat = source.stat()
        records = []
        processed_images = {}
        digest = hashlib.sha256()
        consumed_bytes = 0
        # Limit bytes per record before decoding/parsing; smoke mode reads only
        # requested rows, rather than loading a 500k-row JSONL file into memory.
        with source.open('rb') as handle, progress(None, cfg, desc=f'SNLI-VE {split}', unit='pair') as bar:
            number = 0
            while maximum is None or len(records) < maximum:
                raw_line = handle.readline(data['snli_max_line_bytes'] + 1)
                if not raw_line:
                    break
                number += 1
                if len(raw_line) > data['snli_max_line_bytes']:
                    raise ValueError(f'SNLI-VE line exceeds snli_max_line_bytes at {source}:{number}')
                digest.update(raw_line)
                consumed_bytes += len(raw_line)
                try:
                    row = json.loads(raw_line.decode('utf8'), object_pairs_hook=_unique_object,
                                     parse_constant=_invalid_constant)
                    if not isinstance(row, dict):
                        raise ValueError('annotation must be an object')
                    pair_id, image_id = annotation_identity(row)
                    text = row.get('sentence2')
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError('sentence2 hypothesis must be a nonempty string')
                    label = row.get('gold_label')
                    if label not in LABELS:
                        raise ValueError(f'gold_label must be one of {LABELS}; unlabelled rows are not silently dropped')
                except (UnicodeError, ValueError) as exc:
                    raise ValueError(f'Invalid SNLI-VE annotation at {source}:{number}: {exc}') from exc
                if pair_id in pair_split:
                    raise ValueError(f'Duplicate SNLI-VE pairID {pair_id!r}: {pair_split[pair_id]} / {split}')
                pair_split[pair_id] = split
                if image_id in image_split and image_split[image_id] != split:
                    raise ValueError(f'SNLI-VE image {image_id!r} occurs across {image_split[image_id]} and {split}')
                image_split[image_id] = split
                image_source = dataset_path(cfg, str(image_root / f'{image_id}.jpg'), 'Flickr image premise')
                if not image_source.is_file():
                    raise FileNotFoundError(f'SNLI-VE pair {pair_id!r} has no image premise: {image_source}')
                if image_id not in processed_images:
                    target = dataset_path(cfg, data['image_dir']) / split / f'{image_id}.jpg'
                    _write_image(image_source, target, data['image_format'], data['image_quality'], cfg)
                    processed_images[image_id] = target
                records.append({'id': pair_id, 'source_id': pair_id, 'original_pair_id':pair_id, 'image_id': image_id,
                                'text': text, 'text_field': 'sentence2',
                                'image_path': str(processed_images[image_id]),
                                'source_image_path': str(image_source),
                                'label': LABELS.index(label), 'source_label': label,
                                'split': split, 'official_split': 'dev' if split == 'validation' else split,
                                'source_annotation_path': str(source), 'source_line': number})
                bar.update(1)
        final_stat = source.stat()
        if (initial_stat.st_size, initial_stat.st_mtime_ns) != (final_stat.st_size, final_stat.st_mtime_ns):
            raise ValueError(f'SNLI-VE annotations changed during preparation: {source}')
        validate_records(records, cfg, split)
        result[split] = records
        counts = Counter(row['source_label'] for row in records)
        inventory[split] = {'annotation_path': str(source), 'annotation_bytes': initial_stat.st_size,
                            'consumed_bytes': consumed_bytes, 'consumed_sha256': digest.hexdigest(),
                            'sha256_scope': 'full_file' if consumed_bytes == initial_stat.st_size else 'consumed_prefix',
                            'pairs': len(records), 'unique_images': len(processed_images),
                            'class_counts': {label: counts[label] for label in LABELS}}
        logging.info('SNLI-VE %s: %d pairs, %d unique image premises', split, len(records), len(processed_images))
    dump_yaml(dataset_path(cfg, data['prepared_dir']) / 'snli_ve_audit.yaml',
              {'dataset': 'snli_ve', 'status': 'parsing_complete', 'protocol': 'official',
               'text_input': 'sentence2', 'image_input': 'Flickr30k image premise',
               'label_order': list(LABELS), 'smoke_sample_limit': maximum,
               'split_inventory': inventory,
               'source_pair_ids_disjoint': True, 'source_image_ids_disjoint': True,
               'textual_premise_used': False})
    return result
