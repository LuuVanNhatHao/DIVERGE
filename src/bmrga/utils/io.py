"""Atomic, finite serialization for experiment data, tables and checkpoints."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from numbers import Complex, Integral
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import yaml


def lock_fingerprints(path, fingerprints, purpose):
    """Bind real data bytes once; subsequent runs must use the same inventory."""
    path=Path(path)
    if path.is_symlink():raise ValueError('Dataset lock cannot be a symlink')
    if not isinstance(fingerprints,dict) or not fingerprints:raise ValueError('Dataset lock requires actual fingerprints')
    value={'format_version':1,'purpose':purpose,'fingerprints':fingerprints}
    value['sha256']=hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
    path.parent.mkdir(parents=True,exist_ok=True)
    lock=path.with_suffix(path.suffix+'.lock')
    with lock.open('x',encoding='utf8') as handle:handle.write(str(os.getpid()))
    try:
        if path.exists():
            if yaml.safe_load(path.read_text(encoding='utf8'))!=value:
                raise ValueError('Locked dataset membership/content differs; do not mix scientific runs')
        else:
            print(f'Locking dataset fingerprints: {path}',flush=True);dump_yaml(path,value)
    finally:lock.unlink()
    return value


def _assert_finite(value, where='payload'):
    if isinstance(value, torch.Tensor):
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            raise ValueError(f'Nonfinite tensor in {where}')
    elif isinstance(value, np.ndarray):
        if value.dtype.kind in 'fc' and not np.isfinite(value).all():
            raise ValueError(f'Nonfinite array in {where}')
        if value.dtype.kind == 'O':
            for index, item in enumerate(value.flat):
                _assert_finite(item, f'{where}[{index}]')
    elif isinstance(value, Complex) and not isinstance(value, Integral):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError(f'Nonfinite number in {where}')
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite(key, f'{where} key')
            _assert_finite(item, f'{where}.{key}')
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite(item, f'{where}[{index}]')


def _plain(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, torch.Tensor):
        return _plain(value.detach().cpu().tolist())
    if isinstance(value, Mapping):
        return {_plain(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


@contextmanager
def _atomic_file(path: Path, *, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    options = {'mode': 'w+b'} if binary else {'mode': 'w', 'encoding': 'utf8', 'newline': ''}
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp',
                                delete=False, **options) as handle:
            temporary = Path(handle.name)
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    with _atomic_file(path) as handle:
        count = 0
        for index, record in enumerate(records, 1):
            if not isinstance(record, Mapping):
                raise ValueError(f'JSONL record {index} must be a mapping')
            _assert_finite(record, f'JSONL row {index}')
            handle.write(json.dumps(_plain(record), ensure_ascii=False, allow_nan=False) + '\n')
            count += 1
        if count == 0:
            raise ValueError('Cannot write an empty JSONL manifest')


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON field: {key!r}')
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f'Nonfinite JSON constant: {value}')


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Run preprocessing first: {path}')
    rows = []
    with path.open(encoding='utf8') as handle:
        for number, line in enumerate(handle, 1):
            try:
                row = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
                if not isinstance(row, dict):
                    raise ValueError('JSONL records must be mappings')
                _assert_finite(row, 'JSONL row')
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f'Invalid JSONL at {path}:{number}: {exc}') from exc
            rows.append(row)
    if not rows:
        raise ValueError(f'Empty JSONL manifest: {path}')
    return rows


def dump_yaml(path: Path, obj: dict) -> None:
    if not isinstance(obj, Mapping) or not obj:
        raise ValueError('YAML configuration snapshot must be a nonempty mapping')
    _assert_finite(obj, 'YAML configuration')
    with _atomic_file(path) as handle:
        yaml.safe_dump(_plain(obj), handle, sort_keys=False, allow_unicode=True)


def save_torch(path: Path, payload: dict) -> None:
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError('Checkpoint payload must be a nonempty mapping')
    _assert_finite(payload, 'checkpoint')
    with _atomic_file(path, binary=True) as handle:
        torch.save(payload, handle)


def write_csv(path: Path, records: Iterable[dict], fieldnames: list[str] | None = None) -> None:
    records = list(records)
    if not records:
        raise ValueError('Cannot write an empty result table')
    if any(not isinstance(row, Mapping) for row in records):
        raise ValueError('CSV rows must be mappings')
    fields = fieldnames if fieldnames is not None else list(dict.fromkeys(key for row in records for key in row))
    if not fields or any(not isinstance(key, str) or not key for key in fields) or len(set(fields)) != len(fields):
        raise ValueError('CSV columns must be distinct nonempty strings')
    clean = []
    for index, row in enumerate(records, 1):
        _assert_finite(row, f'CSV row {index}')
        values = {key: _plain(value) for key, value in row.items()}
        if any(not isinstance(value, (str, int, float, bool, type(None))) for value in values.values()):
            raise ValueError('CSV cells must be plain scalar values; use explicit columns or JSON for structured data')
        clean.append(values)
    with _atomic_file(path) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='raise')
        writer.writeheader()
        writer.writerows(clean)
