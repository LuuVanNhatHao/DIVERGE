"""Per-seed receipts and atomic results archives."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import zipfile

import yaml

from tools.diverge_core.common import ROOT, file_hash, read_sealed, regular_path, sealed, write_immutable


def seed_directory(root, dataset, seed):
    return root/dataset/'seeds'/str(seed)


def checked_file(folder, name, expected):
    path = regular_path(folder/name, folder)
    if file_hash(path) != expected:
        raise ValueError(f'Registered artifact changed: {path}')
    return path


def save_receipt(folder, reg, **metadata):
    files = {}
    for path in sorted(folder.rglob('*')):
        relative = path.relative_to(folder)
        if (path.is_file() and path.name != 'receipt.json' and 'runtime' not in relative.parts
                and path.suffix not in ('.pt', '.tmp')):
            files[relative.as_posix()] = file_hash(regular_path(path, folder))
    proof = sealed({'registration_sha256': reg['sha256'], **metadata, 'files': files})
    write_immutable(folder/'receipt.json', proof)
    return proof


def receipt(folder, reg):
    proof = read_sealed(folder/'receipt.json')
    if proof['registration_sha256'] != reg['sha256']:
        raise ValueError('Receipt belongs to another study registration')
    for name, expected in proof['files'].items():
        checked_file(folder, name, expected)
    return proof


def write_approval_yaml(path, *, action, specification, rationale, **identity):
    target = regular_path(path, path.parent, exists=False)
    if not target.exists():
        job = {'action': action, 'specification': str(specification), 'accept': False,
               **identity, 'researcher': 'luuvannhathao', 'rationale': rationale}
        target.write_text(yaml.safe_dump(job, sort_keys=False), encoding='utf-8')
    return str(target)


def approval_details(job, key, expected):
    fields = ('researcher', 'rationale')
    if (job.get('accept') is not True or job.get(key) != expected
            or any(not isinstance(job.get(field), str) or not job[field].strip() for field in fields)):
        raise ValueError('Review the current approval YAML, provide the reviewer and rationale, and set accept: true')
    return {field: job[field].strip() for field in fields}


def implementation_ready(study, source_sha256):
    evidence = ROOT/'docs/verification/study_local.json'
    if not evidence.is_file():
        return False
    record = read_sealed(evidence)
    return (record.get('status') == 'passed'
            and record.get('sources', {}).get(study) == source_sha256)


def write_results_zip(target, files, root):
    """Publish the archive after validating the complete member list and CRCs."""
    target.parent.mkdir(parents=True, exist_ok=True)
    regular_path(target, root, exists=False)
    members = list(files.values())
    if len(members) != len(set(members)):
        raise ValueError('Results archive member names must be unique')
    temporary = None
    try:
        with NamedTemporaryFile(dir=target.parent, suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for path, name in files.items():
                archive.write(regular_path(path, root), name)
        with zipfile.ZipFile(temporary) as archive:
            if archive.namelist() != members or archive.testzip() is not None:
                raise ValueError(f'Results archive failed read-back verification: {target}')
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
