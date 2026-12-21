"""MAMI Task A source layout, exact-pair audit, and test-answer reconciliation."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import zipfile

from diverge.config import dataset_path
from diverge.records import ROOT, file_hash, project_path, read_yaml, regular_path


SOURCE_TABLES = {'train': 'training/training.csv', 'test': 'test/Test.csv'}
COUNTS = {'train': 10_000, 'test': 1_000}
IMAGE_NAME = re.compile(r'[0-9]+\.(?:jpg|jpeg|png)', re.I)
ANSWER_KEY = 'test/test_labels.txt'
MIRROR = 'annotations/data/test-00000-of-00001.parquet'
MIRROR_SHA256 = 'cb70f54baf7dd0dba970e3cb9c89920f9095d1c4d14f3eccd46365b956baa84a'
MIRROR_URL = ('https://huggingface.co/datasets/sergiomadrid/mami/resolve/'
              'ba2c23188702db6e3a1fbaa6d79accf8410c285f/data/test-00000-of-00001.parquet')


def raw_root(base):
    value = base['data']['raw_dir']
    dataset_path(base, value, 'MAMI source root')
    return regular_path(project_path(value)/'.mami', ROOT, exists=False).parent


def normalize(text):
    return ' '.join(text.casefold().split())


def binary(value):
    if str(value) not in ('0', '1'):
        raise ValueError('MAMI Task A requires an explicit binary label')
    return int(value)


def image_id(name):
    if IMAGE_NAME.fullmatch(name):
        return str(int(PurePosixPath(name).stem))
    if re.fullmatch(r'[0-9]+', name):
        return str(int(name))
    raise ValueError(f'Invalid MAMI image ID: {name!r}')


def source_rows(root, split, *, expected=None):
    expected = COUNTS[split] if expected is None else expected
    path = regular_path(root/SOURCE_TABLES[split], root)
    rows = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        required = {'file_name', 'Text Transcription'}
        if split == 'train':
            required.add('misogynous')
        if not required <= set(reader.fieldnames or []) or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f'Invalid MAMI tab-separated annotation columns: {path}')
        for entry in reader:
            name, text = entry['file_name'], entry['Text Transcription']
            if not isinstance(name, str) or not IMAGE_NAME.fullmatch(name) or not text or not text.strip():
                raise ValueError(f'MAMI {split} requires a numeric image filename and original transcription')
            identity = image_id(name)
            if identity in rows:
                raise ValueError(f'MAMI {split} contains duplicate image ID {identity}')
            image = regular_path(path.parent/name, root)
            rows[identity] = {'id': identity, 'split': split, 'image_path': str(image), 'text': text,
                'label': binary(entry['misogynous']) if split == 'train' else None}
    if len(rows) != expected:
        raise ValueError(f'MAMI {split} contains {len(rows)} rows. Expected {expected}.')
    if split == 'train' and Counter(row['label'] for row in rows.values()) != {0: expected//2, 1: expected//2}:
        raise ValueError('MAMI Task A training labels differ from the published balanced split')
    return list(rows.values())


def gold_artifact(root):
    key = root/ANSWER_KEY
    if key.exists():
        path = regular_path(key, root)
        return {'file': ANSWER_KEY, 'source': 'supplied_task_a_answer_key', 'sha256': file_hash(path)}
    path = regular_path(root/MIRROR, root)
    actual = file_hash(path)
    if actual != MIRROR_SHA256:
        raise ValueError('MAMI test annotation mirror differs from its pinned revision')
    return {'file': MIRROR, 'source': 'pinned_community_mirror', 'sha256': actual}


def test_labels(root, rows, proof):
    """Join the approved key to the complete test split in original CSV order."""
    if gold_artifact(root) != proof:
        raise ValueError('MAMI test answer artifact changed after registration')
    path = regular_path(root/proof['file'], root)
    expected = {r['id']: r for r in rows}
    labels = {}
    if proof['file'] == MIRROR:
        import pyarrow.parquet as pq
        values = pq.read_table(path, columns=['id', 'text', 'label']).to_pylist()
        for entry in values:
            identity = image_id(str(entry['id']))
            if identity not in expected or normalize(entry['text']) != normalize(expected[identity]['text']):
                raise ValueError('MAMI mirror must match original test IDs and transcriptions')
            if identity in labels:
                raise ValueError('Duplicate MAMI mirror answer')
            labels[identity] = binary(entry['label'])
    else:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream, delimiter='\t')
            first = next(reader, [])
            if first and first[0] == 'file_name':
                if 'misogynous' not in first:
                    raise ValueError('MAMI answer key is missing its Task A label column')
                label_col = first.index('misogynous')
            else:
                from itertools import chain
                reader = chain([first], reader)
                label_col = 1
            for entry in reader:
                if len(entry) <= label_col:
                    raise ValueError('Incomplete MAMI tab-separated answer row')
                identity = image_id(entry[0].strip())
                if identity in labels:
                    raise ValueError('Duplicate MAMI Task A answer')
                labels[identity] = binary(entry[label_col].strip())
    if labels.keys() != expected.keys() or Counter(labels.values()) != {0: len(rows)//2, 1: len(rows)//2}:
        raise ValueError('MAMI answer key must match the complete balanced official test split')
    return [{**row, 'label': labels[row['id']]} for row in rows]


def exact_overlap(records):
    """Audit split-local image IDs and identify exact content pairs for review."""
    test_ids = {}
    test = {kind: defaultdict(list) for kind in ('image', 'text', 'pair')}
    train = []
    for row in records:
        image, text = row['image_sha256'], row['text_sha256']
        keys = {'id': row['id'], 'image': image, 'text': text, 'pair': (image, text)}
        if row['split'] == 'test':
            test_ids[row['id']] = keys
            for kind, index in test.items():
                index[keys[kind]].append(row['id'])
        else:
            train.append(keys)
    reused_ids = [
        {'id': row['id'], 'same_image': row['image'] == test_ids[row['id']]['image'],
         'same_transcription': row['text'] == test_ids[row['id']]['text']}
        for row in train if row['id'] in test_ids
    ]
    counts = {kind: sum(len(test[kind].get(row[kind], ())) for row in train) for kind in test}
    counts['id'] = len(reused_ids)
    exclusions = [{'train_id': row['id'], 'test_ids': test['pair'][row['pair']]}
                  for row in train if row['pair'] in test['pair']]
    return {'cross_split_matches': counts, 'reused_split_local_image_ids': reused_ids,
            'training_exclusions': exclusions,
            'test_membership_preserved': True, 'label_blind': True,
            'cross_split_near_duplicate_coverage': 'exact_only'}


def _member_parts(member):
    name = member.filename.replace('\\', '/')
    parts = PurePosixPath(name).parts
    mode = member.external_attr >> 16
    if (name.startswith('/') or PureWindowsPath(name).drive or '..' in parts
            or stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
        raise ValueError(f'Unsafe MAMI archive member: {member.filename}')
    return parts


def _destination(parts, scope):
    lower = tuple(part.casefold() for part in parts)
    name = lower[-1]
    if not scope and not {'mami', 'mami_data'}.intersection(lower[:-1]):
        return None
    if name == 'training.csv':
        return SOURCE_TABLES['train']
    if name == 'test.csv':
        return SOURCE_TABLES['test']
    if name == 'test_labels.txt':
        return ANSWER_KEY
    if name == PurePosixPath(MIRROR).name:
        return MIRROR
    if not IMAGE_NAME.fullmatch(parts[-1]):
        return None
    if 'training' in lower[:-1] or scope == 'training':
        return 'training/'+parts[-1]
    if {'test', 'testing'}.intersection(lower[:-1]) or scope == 'test':
        return 'test/'+parts[-1]
    return None


def _publish_stream(stream, target, *, expected_sha256=None):
    if target.exists():
        with target.open('rb') as existing:
            for block in iter(lambda: stream.read(1024**2), b''):
                if existing.read(len(block)) != block:
                    raise FileExistsError(f'Existing MAMI file differs: {target}')
            if existing.read(1):
                raise FileExistsError(f'Existing MAMI file differs: {target}')
        if expected_sha256 is not None and file_hash(target) != expected_sha256:
            raise ValueError('MAMI annotations failed their pinned checksum')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=target.parent, suffix='.extracting', delete=False) as handle:
            temporary = Path(handle.name)
            shutil.copyfileobj(stream, handle, length=1024**2)
        if expected_sha256 is not None and file_hash(temporary) != expected_sha256:
            raise ValueError('Downloaded MAMI annotations failed their pinned checksum')
        target.hardlink_to(temporary)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def extract_source(archive, root, *, scope=None, depth=0):
    """Extract only MAMI originals from a mixed or nested bundle."""
    from tqdm.auto import tqdm
    root.mkdir(parents=True, exist_ok=True)
    written = 0
    scopes = {'mami.zip': 'mami', 'mami_data.zip': 'mami', 'training.zip': 'training',
              'test.zip': 'test', 'testing.zip': 'test'}
    with zipfile.ZipFile(archive) as bundle:
        chosen = {}
        nested = []
        for member in bundle.infolist():
            if member.is_dir():
                continue
            parts = _member_parts(member)
            destination = _destination(parts, scope)
            if destination is not None:
                key = destination.casefold()
                if key in chosen:
                    raise ValueError(f'Duplicate MAMI archive destination: {destination}')
                chosen[key] = (member, regular_path(root/destination, root, exists=False))
            name = parts[-1].casefold()
            child = scopes.get(name)
            if child and (child == 'mami' or scope == 'mami' or 'mami' in [p.casefold() for p in parts[:-1]]):
                nested.append((member, child))
        missing_bytes = sum(info.file_size for info, target in chosen.values() if not target.exists())
        if missing_bytes > shutil.disk_usage(root).free:
            raise RuntimeError('Insufficient space to extract the selected MAMI files')
        for info, target in tqdm(chosen.values(), desc='Extract MAMI sources', unit='file', disable=not chosen):
            if target.exists() and target.stat().st_size != info.file_size:
                raise FileExistsError(f'Existing MAMI file differs in size: {target}')
            with bundle.open(info) as stream:
                _publish_stream(stream, target)
            written += 1
        for info, child in nested:
            if depth >= 2 or info.file_size > shutil.disk_usage(root).free:
                raise RuntimeError('MAMI archive nesting or disk space exceeds its extraction budget')
            # Stage just this member. Opening compressed nested ZIPs directly
            # can repeatedly decompress the entire parent member on seeks.
            with NamedTemporaryFile(dir=root, suffix='.zip', delete=False) as temp:
                spare = Path(temp.name)
                try:
                    with bundle.open(info) as source:
                        shutil.copyfileobj(source, temp, length=1024**2)
                    temp.close()
                    written += extract_source(spare, root, scope=child, depth=depth+1)
                finally:
                    temp.close()
                    spare.unlink(missing_ok=True)
    return written


def _sources_present(root):
    return all((root/name).is_file() and sum(IMAGE_NAME.fullmatch(f.name) is not None
        for f in (root/name).parent.iterdir()) >= COUNTS[split] for split, name in SOURCE_TABLES.items())


def acquire(base):
    from diverge.datasets.acquisition import bundle_settings, download_archive
    root = raw_root(base)
    selected = 0
    if not _sources_present(root):
        defaults = read_yaml(project_path('config/download.yaml'))['download']
        source = base['external']['bundle']
        settings = bundle_settings({'download': {**defaults, **source}})
        current = regular_path(project_path(settings['archive_path']), ROOT, exists=False)
        for cached, scope in ((root/'MAMI_data.zip', 'mami'), (root/'MAMI.zip', 'mami'), (current, None)):
            if cached.is_file():
                selected += extract_source(regular_path(cached, ROOT), root, scope=scope)
                if _sources_present(root):
                    break
        if not _sources_present(root):
            if current.is_file():
                settings = {**settings, 'archive_path': 'outputs/downloads/mami_task_a_source.zip'}
            selected += extract_source(download_archive(settings), root)
    if not _sources_present(root):
        raise ValueError('MAMI sources were not found. Inspect the MAMI bundle configured in config/mami.yaml.')
    mirror = regular_path(root/MIRROR, root, exists=False)
    if not (root/ANSWER_KEY).is_file() and not mirror.exists():
        print('Download pinned MAMI test annotations', flush=True)
        with urlopen(MIRROR_URL, timeout=90) as stream:
            _publish_stream(stream, mirror, expected_sha256=MIRROR_SHA256)
    return {'dataset': 'mami', 'source_root': str(root), 'selected_archive_members': selected,
            'test_answers': gold_artifact(root), 'training_dispatched': False}
