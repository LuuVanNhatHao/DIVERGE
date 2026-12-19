"""Acquire only the two requested datasets, without overwriting existing data."""
from __future__ import annotations

import hashlib
import io
import os
from contextlib import contextmanager, ExitStack
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import struct
from tempfile import NamedTemporaryFile
import zipfile


def safe_relative(name):
    if '\\' in name or ':' in name:
        raise ValueError('Unsafe archive member: '+name)
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Unsafe archive member: '+name)
    return path


def dataset_name(name):
    normalized = name.casefold().replace('-', '').replace('_', '')
    return normalized if normalized in ('hatefulmemes', 'mami') else None


def ignored_member(parts):
    return any(part.startswith('.') or part == '__MACOSX' for part in parts)


def selected_member(name, dataset_hint=None):
    """Accept an optional enclosing directory; never extract caches/rejected files."""
    parts = safe_relative(name).parts
    if ignored_member(parts): return None
    roots = [(i, dataset_name(part)) for i, part in enumerate(parts) if dataset_name(part)]
    if len({kind for _, kind in roots}) > 1:
        return None
    if roots:
        index, kind = roots[-1]; tail = '/'.join(parts[index+1:])
        if dataset_hint is not None and dataset_hint != kind:
            raise ValueError('Nested ZIP dataset name conflicts with its contents: '+name)
    elif dataset_hint is not None:
        kind, tail = dataset_hint, '/'.join(parts)
    else:
        return None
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


class StoredMemberView(io.RawIOBase):
    """Bounded random access to a stored ZIP member, without copying its bytes.

    ZipExtFile.seek in older Python versions can replay the entire member.
    Each read here seeks directly within the enclosing regular file instead.
    The caller keeps the parent archive open; closing this view never closes it.
    """
    def __init__(self, source, offset, size):
        super().__init__()
        if offset < 0 or size < 0: raise ValueError('Invalid nested ZIP extent')
        saved = source.tell(); source.seek(0, os.SEEK_END); limit = source.tell(); source.seek(saved)
        if offset+size > limit: raise ValueError('Nested ZIP extent exceeds its parent')
        self.source, self.offset, self.size, self.position = source, offset, size, 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self):
        self._checkClosed()
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        self._checkClosed()
        if whence not in (os.SEEK_SET, os.SEEK_CUR, os.SEEK_END): raise ValueError('Invalid seek mode')
        position = offset+(self.position if whence == os.SEEK_CUR else self.size if whence == os.SEEK_END else 0)
        if not 0 <= position <= self.size: raise ValueError('Seek escapes nested ZIP member')
        self.position = position
        return position

    def read(self, size=-1):
        self._checkClosed()
        amount = self.size-self.position if size is None or size < 0 else min(size, self.size-self.position)
        self.source.seek(self.offset+self.position)
        result = self.source.read(amount); self.position += len(result)
        return result


def stored_member_view(archive, info):
    if info.compress_type != zipfile.ZIP_STORED or info.compress_size != info.file_size:
        raise ValueError('Direct nested access requires an uncompressed ZIP member')
    source = archive.fp; source.seek(info.header_offset); header = source.read(30)
    if len(header) != 30: raise ValueError('Truncated nested ZIP local header')
    signature, version, flags, method, stamp, date, crc, compressed, size, names, extra = struct.unpack('<4s5H3I2H', header)
    if signature != b'PK\x03\x04' or method != zipfile.ZIP_STORED or flags & 1:
        raise ValueError('Invalid or encrypted nested ZIP header')
    actual = source.read(names).decode('utf8' if flags & 0x800 else 'cp437')
    if actual != info.filename: raise ValueError('Nested ZIP local/central filenames differ')
    return StoredMemberView(source, info.header_offset+30+names+extra, info.file_size)


@contextmanager
def open_nested(archive, info, scratch):
    """Stored wrappers need no temporary copy; compressed wrappers use one owned file."""
    mode = info.external_attr >> 16
    if info.flag_bits & 1 or stat.S_ISLNK(mode) or stat.S_IFMT(mode) not in (0, stat.S_IFREG):
        raise ValueError('Nested ZIP must be an unencrypted regular member: '+info.filename)
    if info.compress_type == zipfile.ZIP_STORED:
        print('Open nested ZIP without temporary copy: '+info.filename, flush=True)
        with stored_member_view(archive, info) as view, zipfile.ZipFile(view) as child:
            yield child
        return
    scratch.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(scratch).free < info.file_size+2*1024**3:
        raise RuntimeError('Insufficient temporary disk for compressed nested ZIP: '+info.filename)
    temporary = None
    try:
        print('Stage compressed nested ZIP temporarily: '+info.filename, flush=True)
        with NamedTemporaryFile(dir=scratch, prefix='.nested-', suffix='.zip', delete=False) as target:
            temporary = Path(target.name); expected = hashlib.sha256(); count = 0
            with archive.open(info) as source:
                for block in iter(lambda: source.read(1024*1024), b''):
                    target.write(block); expected.update(block); count += len(block)
            target.flush(); os.fsync(target.fileno())
        from tools.diverge_core.common import file_hash
        if count != info.file_size or file_hash(temporary) != expected.hexdigest():
            raise IOError('Nested ZIP failed size/disk readback verification')
        with zipfile.ZipFile(temporary) as child: yield child
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)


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
    path, destination = Path(path), Path(destination)
    with ExitStack() as stack:
        archive = stack.enter_context(zipfile.ZipFile(path))
        def collect(current, hint=None, depth=0):
            for info in current.infolist():
                parts = safe_relative(info.filename).parts
                if info.is_dir() or ignored_member(parts): continue
                filename = PurePosixPath(info.filename)
                packaged = dataset_name(filename.stem) if filename.suffix.casefold() == '.zip' else None
                if packaged:
                    if depth >= 2 or hint is not None and hint != packaged:
                        raise ValueError('Ambiguous or excessive dataset ZIP nesting: '+info.filename)
                    child = stack.enter_context(open_nested(current, info, path.parent))
                    collect(child, packaged, depth+1)
                    continue
                target = selected_member(info.filename, hint)
                if target is None: continue
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode) or stat.S_IFMT(mode) not in (0, stat.S_IFREG):
                    raise ValueError('Nonregular archive member: '+info.filename)
                key = target.as_posix()
                if key in inventory: raise ValueError('Duplicate selected archive destination: '+key)
                inventory[key] = None; members.append((current, info, target))
        collect(archive)
        keys = set(inventory)
        required = {'Hateful-Memes/train.jsonl', 'Hateful-Memes/dev_unseen.jsonl',
            'Hateful-Memes/test_seen.jsonl', 'Hateful-Memes/test_unseen.jsonl',
            'MAMI/annotations/data/test-00000-of-00001.parquet'}
        if not required <= keys or not any(k.startswith('Hateful-Memes/img/') for k in keys):
            missing = sorted(required-keys)
            if not any(k.startswith('Hateful-Memes/img/') for k in keys): missing.append('Hateful-Memes/img/<id>.png')
            raise ValueError('Bundle inputs missing: '+', '.join(missing)+
                '; supported layouts: dataset directories or Hateful-Memes.zip + MAMI.zip; no extraction performed')
        if 'MAMI/MAMI_data.zip' not in keys:
            raise ValueError('Bundle lacks the pinned source MAMI_data.zip')
        destination.mkdir(parents=True, exist_ok=True)
        needed = sum(i.file_size for current, i, p in members if not (destination/p).exists())
        if shutil.disk_usage(destination).free < needed+2*1024**3:
            raise RuntimeError('Insufficient disk for selected members plus 2 GiB extraction reserve')
        from tqdm import tqdm
        for current, info, relative in tqdm(members, desc='Extract external meme bundle', unit='file'):
            target = regular_path(destination/relative, destination, exists=False)
            inventory[relative.as_posix()] = copy_member(current, info, target, destination)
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
