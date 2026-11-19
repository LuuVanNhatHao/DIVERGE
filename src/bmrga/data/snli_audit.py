"""Read-only audit of SNLI-VE Parquet metadata and declared image samples.

The full scan deliberately excludes the image column. Footer digests identify
the scanned metadata; they are not a substitute for whole-file content hashes
or full image-decode/content-leakage verification during preparation.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps

LABELS = ('entailment', 'neutral', 'contradiction')
SPLITS = ('train', 'validation', 'test')
METADATA_COLUMNS = ('filename', 'premise', 'hypothesis', 'label')
SHARD_PATTERN = re.compile(r'(train|validation|test)-(\d{5})-of-(\d{5})\.parquet')
FILENAME_PATTERN = re.compile(r'([0-9]+)\.jpg')


def shard_inventory(root: Path) -> dict[str, list[Path]]:
    """Refuse missing/mixed shards rather than silently auditing a partial split."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'SNLI-VE directory missing: {root}')
    collected = {split: [] for split in SPLITS}
    for path in sorted(root.glob('*.parquet')):
        match = SHARD_PATTERN.fullmatch(path.name)
        if match is None:
            raise ValueError(f'Unrecognized SNLI-VE Parquet shard name: {path.name}')
        split, index, total = match.groups()
        collected[split].append((int(index), int(total), path))
    result = {}
    for split, entries in collected.items():
        if not entries:
            raise FileNotFoundError(f'SNLI-VE {split}: no Parquet shards')
        totals = {entry[1] for entry in entries}
        if len(totals) != 1:
            raise ValueError(f'SNLI-VE {split}: mixed declared shard totals')
        total = totals.pop()
        if total < 1 or sorted(entry[0] for entry in entries) != list(range(total)):
            raise ValueError(f'SNLI-VE {split}: missing or duplicate shard indexes')
        result[split] = [entry[2] for entry in sorted(entries)]
    return result


def validate_schema(schema: pa.Schema, path: Path) -> None:
    expected = {'image': pa.struct([('bytes', pa.binary()), ('path', pa.string())]),
                'filename': pa.string(), 'premise': pa.string(),
                'hypothesis': pa.string(), 'label': pa.int64()}
    if set(schema.names) != set(expected) or len(schema.names) != len(expected):
        raise ValueError(f'{path}: expected exactly image/filename/premise/hypothesis/label fields')
    if any(schema.field(name).type != dtype for name, dtype in expected.items()):
        raise ValueError(f'{path}: unexpected SNLI-VE Arrow column types')
    try:
        info = json.loads((schema.metadata or {})[b'huggingface'])
        label = info['info']['features']['label']
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'{path}: missing or invalid Hugging Face label metadata') from exc
    if label.get('_type') != 'ClassLabel' or label.get('names') != list(LABELS):
        raise ValueError(f'{path}: ClassLabel metadata must be {list(LABELS)}')


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _footer_sha256(path: Path) -> str:
    with path.open('rb') as handle:
        handle.seek(-8, 2)
        trailer = handle.read(8)
        if trailer[4:] != b'PAR1':
            raise ValueError(f'{path}: invalid Parquet trailer')
        size = int.from_bytes(trailer[:4], 'little')
        if size < 1 or size + 8 > path.stat().st_size:
            raise ValueError(f'{path}: invalid Parquet footer length')
        handle.seek(-8 - size, 2)
        return hashlib.sha256(handle.read(size + 8)).hexdigest()


def _quantile(histogram: Counter, quantile: float) -> int:
    target = max(1, math.ceil(sum(histogram.values()) * quantile))
    cumulative = 0
    for value, count in sorted(histogram.items()):
        cumulative += count
        if cumulative >= target:
            return int(value)
    raise ValueError('Cannot summarize an empty distribution')


def _distribution(histogram: Counter) -> dict:
    count = sum(histogram.values())
    if count == 0:
        return {'samples': 0, 'min': None, 'max': None, 'mean': None,
                'p50': None, 'p90': None, 'p95': None, 'p99': None}
    return {'samples': count, 'min': min(histogram), 'max': max(histogram),
            'mean': sum(value * frequency for value, frequency in histogram.items()) / count,
            **{f'p{int(q * 100)}': _quantile(histogram, q) for q in (.5, .9, .95, .99)}}


def _digest_text(value: str) -> str:
    # Original strings, including case and whitespace, define exact duplication.
    return hashlib.sha256(value.encode('utf8')).hexdigest()


def _sample_images(inventory, samples_per_split: int) -> dict:
    if samples_per_split == 0:
        return {'scope': 'not_performed', 'samples': []}
    samples = []
    for split, files in inventory.items():
        count = min(samples_per_split, len(files))
        selected = sorted({round(index * (len(files) - 1) / max(1, count - 1))
                           for index in range(count)})
        for index in selected:
            path = files[index]
            batch = next(pq.ParquetFile(path).iter_batches(batch_size=1, columns=['image', 'filename']))
            row = batch.to_pylist()[0]
            image = row['image']
            if not isinstance(image, dict) or not isinstance(image.get('bytes'), bytes) or not image['bytes']:
                raise ValueError(f'{path}: sampled image must contain nonempty embedded bytes')
            if image.get('path') != row['filename']:
                raise ValueError(f'{path}: sampled embedded image path differs from filename')
            with Image.open(io.BytesIO(image['bytes'])) as decoded:
                decoded.load()
                corrected = ImageOps.exif_transpose(decoded)
                samples.append({'split': split, 'shard': path.name, 'source_row': 0,
                                'filename': row['filename'], 'bytes': len(image['bytes']),
                                'sha256': hashlib.sha256(image['bytes']).hexdigest(),
                                'format': decoded.format, 'mode': decoded.mode,
                                'width': corrected.width, 'height': corrected.height})
    return {'scope': 'first_row_of_evenly_spaced_shards_per_split',
            'requested_samples_per_split': samples_per_split, 'samples': samples,
            'all_sampled_images_fully_decoded': True,
            'limitation': 'Deterministic convenience sample; not a full image integrity/content-leakage audit.'}


def _verify_all_images(inventory, *, batch_size: int, jpeg_quality: int, progress=None) -> dict:
    """Hash every occurrence; fully decode each distinct filename/byte identity.

    The bounded batches may expand repeated image bytes transiently but never
    retain a full split or write extracted images. RGB pixel hashes additionally
    detect exact decoded-image reuse under different encoded byte streams.
    """
    identities, decoded, encoded_owners, pixel_owners, processed_owners = {}, set(), {}, {}, {}
    issues = Counter()
    examples = {}
    sizes = {split: Counter() for split in SPLITS}
    dimensions = {split: Counter() for split in SPLITS}
    split_rows, split_hashed, split_unique = Counter(), Counter(), {split: set() for split in SPLITS}
    hashed_bytes = 0
    mismatch_keys, encoded_leaks, pixel_leaks, processed_leaks = set(), set(), set(), set()

    def issue(kind, payload):
        issues[kind] += 1
        examples.setdefault(kind, [])
        if len(examples[kind]) < 10:
            examples[kind].append(payload)

    for split, files in inventory.items():
        for file_index, path in enumerate(files):
            if progress and (file_index % 10 == 0 or file_index == len(files) - 1):
                progress(split, f'{path.name} [full image verification]')
            before = path.stat()
            parquet = pq.ParquetFile(path)
            offset = 0
            for batch in parquet.iter_batches(batch_size=batch_size, columns=['image', 'filename']):
                for row in batch.to_pylist():
                    reference = {'split': split, 'shard': path.name, 'source_row': offset,
                                 'filename': row['filename']}
                    offset += 1
                    split_rows[split] += 1
                    filename, image = row['filename'], row['image']
                    if not isinstance(image, dict) or not isinstance(image.get('bytes'), bytes) or not image['bytes']:
                        issue('missing_embedded_bytes', reference)
                        continue
                    if image.get('path') != filename:
                        issue('path_filename_mismatch', {**reference, 'image_path': image.get('path')})
                    raw = image['bytes']
                    hashed_bytes += len(raw)
                    digest = hashlib.sha256(raw).hexdigest()
                    split_hashed[split] += 1
                    previous = identities.setdefault(filename, (split, digest))
                    if previous != (split, digest):
                        mismatch = (filename, previous, split, digest)
                        if mismatch not in mismatch_keys:
                            mismatch_keys.add(mismatch)
                            issue('filename_content_inconsistency', {**reference,
                                'previous_split': previous[0], 'previous_sha256': previous[1], 'sha256': digest})
                    split_unique[split].add(filename)
                    owner = encoded_owners.setdefault(digest, (split, filename))
                    if owner[0] != split:
                        leak = (digest, owner[0], split)
                        if leak not in encoded_leaks:
                            encoded_leaks.add(leak)
                            issue('cross_split_identical_encoded_image', {**reference,
                                'previous_split': owner[0], 'previous_filename': owner[1], 'sha256': digest})
                    identity = (filename, digest)
                    if identity in decoded:
                        continue
                    decoded.add(identity)
                    try:
                        with Image.open(io.BytesIO(raw)) as opened:
                            opened.load()
                            corrected = ImageOps.exif_transpose(opened).convert('RGB')
                            pixel_digest = hashlib.sha256(
                                corrected.width.to_bytes(8, 'big') + corrected.height.to_bytes(8, 'big')
                                + corrected.tobytes()).hexdigest()
                            processed = io.BytesIO()
                            corrected.save(processed, format='JPEG', quality=jpeg_quality)
                            processed_digest = hashlib.sha256(processed.getvalue()).hexdigest()
                            dimensions[split][(corrected.width, corrected.height)] += 1
                    except (OSError, ValueError) as exc:
                        issue('image_decode_error', {**reference, 'error': str(exc)})
                        continue
                    sizes[split][len(raw)] += 1
                    processed_owner = processed_owners.setdefault(processed_digest, (split, filename))
                    if processed_owner[0] != split:
                        leak = (processed_digest, processed_owner[0], split)
                        if leak not in processed_leaks:
                            processed_leaks.add(leak)
                            issue('cross_split_identical_processed_jpeg', {**reference,
                                'previous_split': processed_owner[0], 'previous_filename': processed_owner[1],
                                'processed_jpeg_sha256': processed_digest})
                    pixel_owner = pixel_owners.setdefault(pixel_digest, (split, filename))
                    if pixel_owner[0] != split:
                        leak = (pixel_digest, pixel_owner[0], split)
                        if leak not in pixel_leaks:
                            pixel_leaks.add(leak)
                            issue('cross_split_identical_decoded_rgb', {**reference,
                                'previous_split': pixel_owner[0], 'previous_filename': pixel_owner[1],
                                'rgb_sha256': pixel_digest})
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f'Source changed during full image verification: {path}')
    split_summaries = {}
    for split in SPLITS:
        widths, heights = Counter(), Counter()
        for (width, height), count in dimensions[split].items():
            widths[width] += count
            heights[height] += count
        split_summaries[split] = {'image_rows_traversed': split_rows[split],
            'image_occurrences_hashed': split_hashed[split],
            'unique_filenames': len(split_unique[split]),
            'unique_encoded_bytes': _distribution(sizes[split]),
            'width_pixels': _distribution(widths), 'height_pixels': _distribution(heights),
            'top_dimensions': [{'width': key[0], 'height': key[1], 'images': count}
                               for key, count in dimensions[split].most_common(10)]}
    return {'scope': 'all_embedded_image_occurrences_hashed_and_each_filename_byte_identity_fully_decoded',
            'passed': not bool(issues), 'image_rows_traversed': sum(split_rows.values()),
            'image_occurrences_hashed': sum(split_hashed.values()),
            'expanded_embedded_bytes_hashed': hashed_bytes,
            'unique_filename_byte_identities_decoded': len(decoded),
            'unique_encoded_image_hashes': len(encoded_owners), 'unique_decoded_rgb_hashes': len(pixel_owners),
            'unique_processed_jpeg_hashes': len(processed_owners),
            'processed_jpeg_policy': {'exif_transpose': True, 'mode': 'RGB', 'format': 'JPEG', 'quality': jpeg_quality},
            'issues': dict(issues), 'issue_examples': examples, 'splits': split_summaries,
            'rgb_hash_policy': 'EXIF-transpose, RGB conversion, width/height (8-byte big-endian each), contiguous RGB bytes',
            'limitations': ['Exact encoded bytes and exact decoded RGB hashes do not detect near duplicates or perceptually similar images.',
                            'No image files were extracted, overwritten or repaired.']}


def audit_parquet(root, *, batch_size=4096, image_samples_per_split=3,
                  hash_files=False, verify_all_images=False, processed_jpeg_quality=92, progress=None) -> dict:
    """Scan every metadata row with bounded Arrow batches; retain aggregate hashes.

    Exact text duplicates are hashed without normalization. The audit counts
    repeated annotations but never deletes or relabels them. Lengths count
    whitespace-separated words and Unicode code points, not model tokens.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if type(image_samples_per_split) is not int or image_samples_per_split < 0:
        raise ValueError('image_samples_per_split must be a nonnegative integer')
    if type(hash_files) is not bool:
        raise ValueError('hash_files must be boolean')
    if type(verify_all_images) is not bool:
        raise ValueError('verify_all_images must be boolean')
    if type(processed_jpeg_quality) is not int or not 1 <= processed_jpeg_quality <= 100:
        raise ValueError('processed_jpeg_quality must be an integer in [1,100]')
    root = Path(root).expanduser().resolve()
    inventory = shard_inventory(root)
    sources, split_reports, images, hypotheses, pairs = [], {}, {}, {}, {}
    total_expanded = total_compressed = 0
    for split, files in inventory.items():
        labels = Counter()
        image_counts = Counter()
        image_labels = {}
        text_counts = Counter()
        pair_counts = {}
        char_counts = {'hypothesis': Counter(), 'premise': Counter()}
        word_counts = {'hypothesis': Counter(), 'premise': Counter()}
        class_words = {label: Counter() for label in LABELS}
        unicode_rows = Counter()
        equals_premise = Counter()
        for path in files:
            if progress:
                progress(split, path.name)
            before = path.stat()
            parquet = pq.ParquetFile(path)
            validate_schema(parquet.schema_arrow, path)
            footer_rows = parquet.metadata.num_rows
            scanned = 0
            for rg in range(parquet.metadata.num_row_groups):
                group = parquet.metadata.row_group(rg)
                total_expanded += sum(group.column(column).total_uncompressed_size for column in range(group.num_columns))
                total_compressed += sum(group.column(column).total_compressed_size for column in range(group.num_columns))
            for batch in parquet.iter_batches(batch_size=batch_size, columns=list(METADATA_COLUMNS)):
                for row in batch.to_pylist():
                    source_row = scanned
                    scanned += 1
                    filename = row['filename']
                    if not isinstance(filename, str) or FILENAME_PATTERN.fullmatch(filename) is None:
                        raise ValueError(f'{path}:{source_row}: invalid numeric Flickr image filename')
                    label = row['label']
                    if type(label) is not int or not 0 <= label < len(LABELS):
                        raise ValueError(f'{path}:{source_row}: invalid integer class index')
                    for field in ('hypothesis', 'premise'):
                        text_value = row[field]
                        if not isinstance(text_value, str) or not text_value.strip():
                            raise ValueError(f'{path}:{source_row}: empty or invalid {field}')
                        words = len(text_value.split())
                        word_counts[field][words] += 1
                        char_counts[field][len(text_value)] += 1
                        unicode_rows[field] += int(not text_value.isascii())
                    class_words[LABELS[label]][len(row['hypothesis'].split())] += 1
                    equals_premise[LABELS[label]] += int(row['hypothesis'] == row['premise'])
                    labels[LABELS[label]] += 1
                    image_counts[filename] += 1
                    image_labels.setdefault(filename, Counter())[LABELS[label]] += 1
                    text_key = _digest_text(row['hypothesis'])
                    text_counts[text_key] += 1
                    pair_key = (filename, text_key)
                    if pair_key not in pair_counts:
                        pair_counts[pair_key] = {'count': 0, 'labels': Counter(),
                                                'first': {'shard': path.name, 'source_row': source_row}}
                    pair_counts[pair_key]['count'] += 1
                    pair_counts[pair_key]['labels'][LABELS[label]] += 1
            if scanned != footer_rows:
                raise ValueError(f'{path}: scanned row count differs from footer')
            source_identity = {'split': split, 'path': str(path), 'bytes': before.st_size,
                               'mtime_ns': before.st_mtime_ns, 'rows': scanned,
                               'row_groups': parquet.metadata.num_row_groups,
                               'footer_sha256': _footer_sha256(path)}
            if hash_files:
                source_identity['file_sha256'] = _sha256_file(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f'Source changed during metadata audit: {path}')
            sources.append(source_identity)
        duplicates = [(key, value) for key, value in pair_counts.items() if value['count'] > 1]
        conflicts = [(key, value) for key, value in duplicates if len(value['labels']) > 1]
        images[split], hypotheses[split], pairs[split] = image_counts, text_counts, pair_counts
        split_reports[split] = {
            'shards': len(files), 'rows': sum(labels.values()), 'class_counts': dict(labels),
            'class_fractions': {name: labels[name] / sum(labels.values()) for name in LABELS},
            'unique_image_filenames': len(image_counts),
            'annotations_per_image': _distribution(Counter(image_counts.values())),
            'most_repeated_images': [{'filename': name, 'rows': count} for name, count in image_counts.most_common(10)],
            'unique_exact_hypotheses': len(text_counts),
            'repeated_hypothesis_groups': sum(count > 1 for count in text_counts.values()),
            'unique_image_hypothesis_pairs': len(pair_counts),
            'duplicate_pair_groups': len(duplicates),
            'extra_duplicate_pair_rows': sum(value['count'] - 1 for _, value in duplicates),
            'conflicting_pair_groups': len(conflicts),
            'conflicting_pair_rows': sum(value['count'] for _, value in conflicts),
            'filename_hypothesis_conflict_minority_rows': sum(
                value['count'] - max(value['labels'].values()) for _, value in conflicts),
            'conditional_image_only_observed_majority_accuracy': sum(
                max(counts.values()) for counts in image_labels.values()) / sum(labels.values()),
            'input_equivalence_assumption': 'These filename-based conflict/image-only diagnostics assume every occurrence of a filename has identical image pixels; full image verification is not part of this metadata audit.',
            'conflicting_pair_examples': [{'filename': key[0], 'hypothesis_sha256': key[1],
                'rows': value['count'], 'labels': dict(value['labels']), 'first_source_row': value['first']}
                for key, value in conflicts[:10]],
            'lengths': {field: {'unicode_code_points': _distribution(char_counts[field]),
                               'whitespace_words': _distribution(word_counts[field]),
                               'non_ascii_rows': unicode_rows[field]} for field in ('hypothesis', 'premise')},
            'hypothesis_words_by_class': {name: _distribution(histogram) for name, histogram in class_words.items()},
            'hypothesis_exactly_equals_textual_premise_by_class': dict(equals_premise),
        }
    overlaps = []
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1:]:
            image_overlap = images[left].keys() & images[right].keys()
            hypothesis_overlap = hypotheses[left].keys() & hypotheses[right].keys()
            pair_overlap = pairs[left].keys() & pairs[right].keys()
            overlaps.append({'splits': [left, right], 'shared_image_filenames': len(image_overlap),
                'shared_image_filename_examples': sorted(image_overlap)[:10],
                'shared_exact_hypotheses': len(hypothesis_overlap),
                'hypothesis_overlap_rows': {left: sum(hypotheses[left][key] for key in hypothesis_overlap),
                                            right: sum(hypotheses[right][key] for key in hypothesis_overlap)},
                'shared_image_hypothesis_pairs': len(pair_overlap)})
    image_samples = _sample_images(inventory, image_samples_per_split)
    full_images = (_verify_all_images(inventory, batch_size=min(batch_size, 32), jpeg_quality=processed_jpeg_quality, progress=progress)
                   if verify_all_images else {'scope': 'not_performed'})
    return {'format_version': 1, 'dataset': 'snli_ve', 'source_format': 'huggingface_parquet',
            'root': str(root), 'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'status': 'complete', 'scan_scope': 'all_rows_metadata_columns_only',
            'metadata_columns': list(METADATA_COLUMNS), 'label_order': list(LABELS),
            'total_shards': len(sources), 'total_rows': sum(row['rows'] for row in sources),
            'source_bytes': sum(row['bytes'] for row in sources),
            'parquet_uncompressed_column_bytes': total_expanded,
            'parquet_compressed_column_bytes': total_compressed,
            'file_identity_scope': 'whole_file_sha256' if hash_files else 'footer_sha256_and_file_stat',
            'splits': split_reports, 'cross_split_overlaps': overlaps,
            'image_filename_disjoint': all(row['shared_image_filenames'] == 0 for row in overlaps),
            'image_hypothesis_pairs_disjoint': all(row['shared_image_hypothesis_pairs'] == 0 for row in overlaps),
            'image_samples': image_samples, 'full_image_verification': full_images, 'sources': sources,
            'limitations': ['The metadata pass excludes image bytes; optional full image verification is recorded separately under full_image_verification. Near-duplicate leakage remains unmeasured.',
                'Image filename equality is an image-ID check, not a content equivalence check.',
                'Hypothesis overlap alone is a text-only overlap diagnostic, not image-hypothesis pair leakage.',
                'Lengths use Unicode code points and whitespace words, not DeBERTa subword tokens.',
                'Parquet release lacks original pairID; row provenance is shard plus zero-based row index.',
                'The premise column is audited only; it must never become an input to the visual entailment model.']}


def write_audit(report: dict, destination: Path) -> Path:
    """Publish a complete report exclusively; source data are never modified."""
    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / 'audit.json'
    with path.open('x', encoding='utf8', newline='\n') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    return path
