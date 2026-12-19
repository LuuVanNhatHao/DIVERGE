"""Acquire only the two requested datasets, without overwriting existing data."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from tempfile import NamedTemporaryFile
import zipfile


def safe_relative(name):
    if '\\' in name or ':' in name:
        raise ValueError('Unsafe archive member: '+name)
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Unsafe archive member: '+name)
    return path


def selected_member(name):
    """Accept an optional enclosing directory; never extract caches/rejected files."""
    parts = safe_relative(name).parts
    roots = [(i, p.casefold().replace('-', '').replace('_', '')) for i, p in enumerate(parts)
             if p.casefold().replace('-', '').replace('_', '') in ('hatefulmemes', 'mami')]
    if len(roots) != 1:
        return None
    index, kind = roots[0]; tail = '/'.join(parts[index+1:])
    if kind == 'hatefulmemes':
        allowed = tail in {'train.jsonl', 'dev_seen.jsonl', 'dev_unseen.jsonl', 'test_seen.jsonl',
            'test_unseen.jsonl', 'README.md', 'LICENSE.txt', 'download_manifest.json'}
        allowed |= bool(re.fullmatch(r'img/[0-9]{5}\.png', tail))
        return Path('Hateful-Memes')/tail if allowed else None
    allowed = tail in {'MAMI_data.zip', 'download_manifest.json', 'annotations/README.md',
        'annotations/data/test-00000-of-00001.parquet'}
    # Also accept an already extracted canonical MAMI tree in the shared bundle.
    allowed |= bool(re.fullmatch(r'(?:training|test)/[0-9]+\.(?:jpg|jpeg|png)', tail))
    allowed |= tail in {'training/training.csv', 'test/Test.csv'}
    return Path('MAMI')/tail if allowed else None


def copy_member(archive, info, destination, confinement):
    """CRC-checked temporary write, fsync and atomic install; existing data is immutable."""
    from tools.diverge_core.common import regular_path
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode) or stat.S_IFMT(mode) not in (0, stat.S_IFREG):
        raise ValueError('Nonregular archive member: '+info.filename)
    destination = regular_path(destination, confinement, exists=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, prefix='.'+destination.name, suffix='.part', delete=False) as target:
            temporary = Path(target.name); digest = hashlib.sha256(); size = 0
            with archive.open(info) as source:
                for block in iter(lambda: source.read(1024*1024), b''):
                    target.write(block); digest.update(block); size += len(block)
            target.flush(); os.fsync(target.fileno())
        if size != info.file_size:
            raise ValueError('Archive member size differs: '+info.filename)
        expected = digest.hexdigest()
        from tools.diverge_core.common import file_hash
        if file_hash(temporary) != expected:
            raise IOError('Extracted file failed disk readback: '+info.filename)
        if destination.exists():
            if destination.stat().st_size != size or file_hash(destination) != expected:
                raise ValueError('Existing data differs; preserved: '+str(destination))
        else:
            # Hard link installation cannot overwrite a concurrently created file.
            os.link(temporary, destination)
        return {'bytes': size, 'sha256': expected}
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def extract_selected(path, destination):
    from tools.diverge_core.common import regular_path
    inventory = {}; members = []
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            safe_relative(info.filename)
            if info.is_dir(): continue
            target = selected_member(info.filename)
            if target is None: continue
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode) or stat.S_IFMT(mode) not in (0, stat.S_IFREG):
                raise ValueError('Nonregular archive member: '+info.filename)
            key = target.as_posix()
            if key in inventory: raise ValueError('Duplicate selected archive destination: '+key)
            inventory[key] = None; members.append((info, target))
        keys = set(inventory)
        required = {'Hateful-Memes/train.jsonl', 'Hateful-Memes/dev_unseen.jsonl',
            'Hateful-Memes/test_seen.jsonl', 'Hateful-Memes/test_unseen.jsonl',
            'MAMI/annotations/data/test-00000-of-00001.parquet'}
        if not required <= keys or not any(k.startswith('Hateful-Memes/img/') for k in keys):
            raise ValueError('Bundle lacks the expected Hateful-Memes/MAMI annotations or images; no extraction performed')
        if 'MAMI/MAMI_data.zip' not in keys:
            raise ValueError('Bundle lacks the pinned source MAMI_data.zip')
        destination.mkdir(parents=True, exist_ok=True)
        needed = sum(i.file_size for i, p in members if not (destination/p).exists())
        if shutil.disk_usage(destination).free < needed+2*1024**3:
            raise RuntimeError('Insufficient disk for selected members plus 2 GiB extraction reserve')
        from tqdm import tqdm
        for info, relative in tqdm(members, desc='Extract external meme bundle', unit='file'):
            target = regular_path(destination/relative, destination, exists=False)
            inventory[relative.as_posix()] = copy_member(archive, info, target, destination)
    return inventory


def acquire(settings, root):
    from tools.diverge_core.common import (regular_path, sealed, write_json, file_hash, writer_lock)
    required = {'google_drive_file_id', 'archive_path', 'destination', 'delete_download_archive_after_verified_extraction'}
    if set(settings) != required or not re.fullmatch(r'[A-Za-z0-9_-]+', settings['google_drive_file_id']):
        raise ValueError('Complete external_meme_bundle configuration required')
    if type(settings['delete_download_archive_after_verified_extraction']) is not bool:
        raise ValueError('Archive retirement must be explicitly configured')
    path = regular_path(root/settings['archive_path'], root, exists=False)
    destination = root/settings['destination']
    regular_path(destination/'acquisition_receipt.json', root, exists=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with writer_lock(path.parent):
        receipt_path = destination/'meme_bundle_acquisition.json'
        if not path.exists() and receipt_path.exists():
            from tools.diverge_core.common import read_sealed
            receipt = read_sealed(receipt_path)
            if receipt['google_drive_file_id'] != settings['google_drive_file_id']:
                raise ValueError('Existing acquisition belongs to another bundle')
            if all((destination/k).is_file() and file_hash(destination/k) == v['sha256']
                   for k, v in receipt['files'].items()):
                from .data import unpack_mami
                unpack_mami(destination/'MAMI')
                print('Both external datasets already extracted and verified: '+str(destination), flush=True)
                return receipt
        if not path.exists():
            import gdown
            gdown.download(id=settings['google_drive_file_id'], output=str(path), quiet=False, resume=True)
        if not path.is_file() or not zipfile.is_zipfile(path):
            raise ValueError('Drive download is not a complete ZIP; data was not overwritten')
        inventory = extract_selected(path, destination)
        from .data import unpack_mami
        unpack_mami(destination/'MAMI')
        receipt = sealed({'kind': 'external_meme_bundle_acquisition',
            'google_drive_file_id': settings['google_drive_file_id'], 'archive_sha256': file_hash(path),
            'files': inventory, 'scientific_data_audit_complete': False,
            'MAMI_inner_archive_extracted_and_verified': True,
            'training_or_test_inference_executed': False})
        write_json(receipt_path, receipt)
        if settings['delete_download_archive_after_verified_extraction']:
            path.unlink()
        print('External raw data: '+str(destination/'Hateful-Memes')+' and '+str(destination/'MAMI'), flush=True)
        return receipt
