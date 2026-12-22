"""Pinned acquisition for MiRAGeNews and the DGM4 binary detection test."""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
from tempfile import NamedTemporaryFile
import zipfile

from diverge.config import dataset_path
from diverge.datasets.mami import _publish_stream
from diverge.records import ROOT, file_hash, read_sealed, read_yaml, regular_path, sealed, write_immutable
from diverge.runtime import remote_only


MIRAGE_REPO = 'anson-huang/mirage-news'
MIRAGE_REVISION = 'b5a7e734850b4ec623ddee018a1d9e097fe248ef'
MIRAGE_SHARDS = {'train': 1, 'validation': 1, 'test1_nyt_mj': 1, 'test2_bbc_dalle': 2,
                 'test3_cnn_dalle': 2, 'test4_bbc_sdxl': 1, 'test5_cnn_sdxl': 1}
DGM4_REPO = 'rshaojimmy/DGM4'
DGM4_REVISION = '9efd3f1ca14cb1dac1692cdce0beea6844b968a6'
DGM4_ANNOTATIONS = 'metadata/test.json'
DGM4_FOLDERS = {
    'origin': ('bbc', 'guardian', 'usa_today', 'washington_post'),
    'manipulation': ('HFGI', 'StyleCLIP', 'infoswap', 'simswap'),
}
DGM4_DRIVE_FILE_ID = 'DIVERGE_DGM4_DRIVE_FILE_ID'


def fetch(repo, revision, filename, cache):
    from huggingface_hub import hf_hub_download

    local = hf_hub_download(repo, filename=filename, repo_type='dataset', revision=revision,
                            local_dir=cache)
    expected = regular_path(cache/filename, cache)
    if not expected.samefile(local):
        raise ValueError('The Hugging Face download resolved outside its declared release path')
    return expected


def acquire_mirage(base):
    remote_only()
    raw = dataset_path(base, base['data']['parquet_dir'])
    receipt = raw/'mirage_release.json'
    names = [f'{split}-{part:05d}-of-{count:05d}.parquet'
             for split, count in MIRAGE_SHARDS.items() for part in range(count)]
    if receipt.is_file():
        proof = read_sealed(receipt)
        if (proof['revision'] != MIRAGE_REVISION or set(proof['files']) != set(names)
                or any(file_hash(regular_path(raw/name, raw)) != value for name, value in proof['files'].items())):
            raise ValueError('MiRAGeNews source shards differ from the recorded release')
        return proof
    files = {}
    for name in names:
        cached = fetch(MIRAGE_REPO, MIRAGE_REVISION, 'data/'+name, raw/'release_cache')
        target = regular_path(raw/name, raw, exists=False)
        expected = file_hash(cached)
        if target.exists() and file_hash(target) != expected:
            raise ValueError(f'MiRAGeNews shard differs from the pinned release: {target}')
        if not target.exists():
            target.hardlink_to(cached)
        files[name] = expected
    proof = sealed({'repo': MIRAGE_REPO, 'revision': MIRAGE_REVISION, 'files': files})
    write_immutable(receipt, proof)
    return proof


def dgm4_root(base):
    return dataset_path(base, base['data']['raw_dir'], 'DGM4 source root')


def dgm4_annotations(base):
    root = dgm4_root(base)
    return regular_path(root/'release_cache'/DGM4_ANNOTATIONS, root)


def dgm4_rows(base, *, labelled=False, require_images=True):
    """Preserve the published test order and expose gold only to approved scoring."""
    root = dgm4_root(base)
    records = json.loads(dgm4_annotations(base).read_text(encoding='utf-8'))
    if not isinstance(records, list) or not records:
        raise ValueError('DGM4 requires the complete official test list')
    rows = []
    for index, entry in enumerate(records):
        name = entry['image']
        if not isinstance(name, str) or '\\' in name or '//' in name:
            raise ValueError('DGM4 image paths must use the published POSIX format')
        parts = PurePosixPath(name).parts
        if (len(parts) < 4 or parts[0] != 'DGM4' or '..' in parts
                or parts[2] not in DGM4_FOLDERS.get(parts[1], ())
                or not re.fullmatch(r'[A-Za-z0-9_-]+\.(?:jpg|jpeg|png)', parts[-1], re.I)):
            raise ValueError(f'Unknown DGM4 image path: {name!r}')
        relative = PurePosixPath(*parts[1:]).as_posix()
        path = regular_path(root/relative, root, exists=require_images)
        text = entry['text']
        if type(entry['id']) is not int or not isinstance(text, str) or not text.strip():
            raise ValueError('DGM4 test rows need the original caption and numeric source ID')
        label = None
        if labelled:
            category = entry['fake_cls']
            if not isinstance(category, str) or not re.fullmatch(r'[a-z_]+(?:&[a-z_]+)*', category):
                raise ValueError('Unrecognized published DGM4 manipulation label')
            label = int(category != 'orig')
        rows.append({'id': f'test-{index:06d}', 'source_id': str(entry['id']), 'text': text,
                     'image_path': str(path), 'label': label, 'split': 'test'})
    if labelled and {row['label'] for row in rows} != {0, 1}:
        raise ValueError('DGM4 detection test requires both gold classes')
    return rows


def _extract_dgm4_members(source, entries, root, base, description):
    from diverge.execution import progress

    for entry, path in progress(entries, base, desc=description, unit='image'):
        with source.open(entry) as stream:
            _publish_stream(stream, regular_path(path, root, exists=False))


def _selected_members(source, needed):
    """Select only registered files, permitting archive wrapper directories."""
    members = {}
    for entry in source.infolist():
        name = entry.filename.replace('\\', '/')
        parts = PurePosixPath(name).parts
        key = next((candidate for offset in range(len(parts))
                    if (candidate := '/'.join(parts[offset:])) in needed), None)
        if key is None or entry.is_dir():
            continue
        mode = stat.S_IFMT(entry.external_attr >> 16)
        if key in members or name.startswith('/') or PureWindowsPath(name).drive or '..' in parts or mode not in (0, stat.S_IFREG):
            raise ValueError(f'Duplicate or invalid DGM4 ZIP entry: {entry.filename}')
        members[key] = entry
    return members


def extract_dgm4_images(archive, root, needed, base):
    with zipfile.ZipFile(archive) as source:
        members = _selected_members(source, needed)
        if members.keys() != needed.keys():
            raise ValueError(f'DGM4 archive lacks {len(needed.keys()-members.keys())} registered test images: {archive}')
        _extract_dgm4_members(source, [(members[name], path) for name, path in needed.items()],
                              root, base, 'Extract DGM4 '+archive.stem)


def extract_dgm4_bundle(archive, root, archives, base):
    # The shard names are unique across the original image categories.
    images = {name: path for needed in archives.values() for name, path in needed.items()}
    shards = {PurePosixPath(name).name: needed for name, needed in archives.items()}
    with zipfile.ZipFile(archive) as source:
        members = _selected_members(source, images)
        nested = _selected_members(source, shards)
        remaining = {name: {member: path for member, path in needed.items() if member not in members}
                     for name, needed in shards.items()}
        missing = sum(len(needed) for name, needed in remaining.items() if name not in nested)
        if missing:
            raise ValueError(f'DGM4 Drive ZIP lacks {missing} official test image paths and their original shards: {archive}')
        _extract_dgm4_members(source, [(entry, images[name]) for name, entry in members.items()],
                              root, base, 'Extract DGM4 test images')
        for name, needed in remaining.items():
            if not needed:
                continue
            temporary = None
            try:
                with source.open(nested[name]) as stream, NamedTemporaryFile(
                        dir=archive.parent, suffix='.zip', delete=False) as handle:
                    temporary = Path(handle.name)
                    shutil.copyfileobj(stream, handle, length=1024**2)
                extract_dgm4_images(temporary, root, needed, base)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)


def _drive_bundle(cache, identifier):
    from diverge.datasets.acquisition import bundle_settings, download_archive

    if not re.fullmatch(r'[A-Za-z0-9_-]+', identifier):
        raise ValueError(f'{DGM4_DRIVE_FILE_ID} must contain the Google Drive file ID')
    settings = bundle_settings(read_yaml(ROOT/'config/download.yaml'))
    target = regular_path(cache/f'dgm4-{identifier}.zip', cache, exists=False)
    return download_archive({**settings, 'google_drive_file_id': identifier,
                             'archive_path': target.relative_to(ROOT).as_posix()})


def acquire_dgm4(base):
    remote_only()
    root = dgm4_root(base)
    receipt = root/'dgm4_release.json'
    if receipt.is_file():
        proof = read_sealed(receipt)
        if proof['revision'] != DGM4_REVISION or proof['annotations_sha256'] != file_hash(dgm4_annotations(base)):
            raise ValueError('DGM4 annotation release differs from its recorded identity')
        dgm4_rows(base)
        return proof
    cache = root/'release_cache'
    annotations = fetch(DGM4_REPO, DGM4_REVISION, DGM4_ANNOTATIONS, cache)
    rows = dgm4_rows(base, require_images=False)
    archives = defaultdict(dict)
    for row in rows:
        path = Path(row['image_path'])
        folder, shard, *name = path.relative_to(root).parts
        member = PurePosixPath(shard, *name).as_posix()
        archives[f'{folder}/{shard}.zip'][member] = path
    identifier = os.environ.get(DGM4_DRIVE_FILE_ID)
    if identifier:
        archive = _drive_bundle(cache, identifier)
        extract_dgm4_bundle(archive, root, archives, base)
        source = {'kind': 'supplied_drive_zip', 'sha256': file_hash(archive)}
    else:
        for filename, needed in sorted(archives.items()):
            archive = fetch(DGM4_REPO, DGM4_REVISION, filename, cache)
            extract_dgm4_images(archive, root, needed, base)
        source = {'kind': 'publisher_zip_shards'}
    proof = sealed({'repo': DGM4_REPO, 'revision': DGM4_REVISION, 'split': 'test',
        'annotations_sha256': file_hash(annotations), 'samples': len(rows),
        'unique_images': sum(map(len, archives.values())), 'images_source': source, 'labels_used': False})
    write_immutable(receipt, proof)
    return proof
