"""Finite atomic records, confined paths and exclusive cohort writers."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
from tempfile import NamedTemporaryFile
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode('utf8')).hexdigest()


def protocol_digest(value: Any) -> str:
    """The original lock_fingerprints contract uses JSON's ASCII encoding."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while chunk := handle.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.absolute() if path.is_absolute() else (ROOT / path).absolute()


def regular_path(path: Path, root: Path, *, exists: bool = True) -> Path:
    """Reject escaped paths and link/junction components, including on Windows."""
    path, root = Path(path).absolute(), Path(root).absolute()
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes its declared root: {path}')
    for part in (path, *path.parents):
        if part.is_symlink() or (part.exists() and
                getattr(part.lstat(), 'st_file_attributes', 0) &
                getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)):
            raise ValueError(f'Symlink/junction artifact is not allowed: {part}')
        if part == root:
            break
    if exists and not path.is_file():
        raise FileNotFoundError(f'Required regular artifact is missing: {path}')
    return path


class UniqueLoader(yaml.SafeLoader):
    """YAML mappings must not silently discard duplicate configuration fields."""


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f'Duplicate YAML key: {key}')
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path: Path) -> dict:
    value = yaml.load(Path(path).read_text(encoding='utf-8-sig'), Loader=UniqueLoader)
    if not isinstance(value, dict):
        raise ValueError(f'Expected a YAML mapping: {path}')
    return value


def write_json(path: Path, value: Any) -> None:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    regular_path(path, path.parent, exists=False)
    temporary = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf8', dir=path.parent,
                                prefix='.' + path.name, suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sealed(value: dict) -> dict:
    return {**value, 'sha256': digest(value)}


def read_sealed(path: Path) -> dict:
    def unique(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON field: {key}')
            result[key] = item
        return result
    value = json.loads(regular_path(path, path.parent).read_text(encoding='utf8'), object_pairs_hook=unique)
    unsigned = {key: item for key, item in value.items() if key != 'sha256'}
    if value.get('sha256') != digest(unsigned):
        raise ValueError(f'Invalid sealed record: {path}')
    return value


def write_immutable(path: Path, value: dict) -> None:
    if path.exists():
        if json.loads(regular_path(path, path.parent).read_text(encoding='utf8')) != value:
            raise ValueError(f'Immutable cohort record differs: {path}')
    else:
        write_json(path, value)


def orchestration_identity() -> dict:
    paths = [ROOT / 'tools/core_validation.py', *sorted((ROOT / 'tools/diverge_core').glob('*.py'))]
    files = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths}
    return {'files': files, 'sha256': digest(files)}


@contextmanager
def writer_lock(root: Path):
    """OS lock releases on crash; lock file is deliberately retained, not stale."""
    root.mkdir(parents=True, exist_ok=True)
    path = regular_path(root / '.writer.lock', root, exists=False)
    with path.open('a+b') as handle:
        if path.stat().st_size == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f'Another writer owns cohort {root}') from error
        try:
            yield {'pid': os.getpid(), 'host': socket.gethostname()}
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
