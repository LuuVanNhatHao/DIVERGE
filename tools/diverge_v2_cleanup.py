"""Plan/apply the two explicitly disposable Mirage-only inputs; no experiment reset.

Usage: python tools/diverge_v2_cleanup.py config/diverge_v2_cleanup_mirage_news.yaml
Full retained-file/manifest checks run only when the researcher applies on Vast.
This standalone utility is outside the training/evaluation source closures.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import stat
import sys
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from tools.diverge_core.common import (digest, file_hash, read_sealed, read_yaml,
    regular_path, sealed, write_immutable, write_json, writer_lock)

ALLOWED = ('data.zip', 'data/MM-Health')
MODEL_SUFFIXES = {'.pt', '.pth', '.ckpt', '.safetensors', '.onnx'}
EVIDENCE_NAMES = {'completion.json', 'data_roles.json', 'selection_lock.json'}
FIELDS = {'schema_version', 'mechanism', 'model_config', 'action', 'targets',
          'accept', 'remote_verification'}


def validate_job(job):
    if (set(job) != FIELDS or job['schema_version'] != 1 or
            job['mechanism'] != 'diverge_v2_storage_cleanup' or
            job['action'] not in ('plan', 'apply')):
        raise ValueError('Use the exact Mirage-only cleanup YAML schema')
    if job['targets'] != list(ALLOWED):
        raise ValueError('Cleanup is restricted to data.zip and data/MM-Health; outputs are never targets')
    if any(type(job[k]) is not bool for k in ('accept', 'remote_verification')):
        raise ValueError('Cleanup acceptance and remote verification must be booleans')
    if job['action'] == 'apply' and not (job['accept'] and job['remote_verification']):
        raise ValueError('Apply requires explicit accept: true and remote_verification: true')
    return job


def confined(root, name):
    path = regular_path(root / name, root, exists=False)
    if path.resolve() == root.resolve():
        raise ValueError('Repository root cannot be a cleanup input')
    return path


def context(root, job):
    """Read config metadata only; never import Torch or initialize encoders."""
    settings = {}; inventories = {}; seen = set(); name = job['model_config']
    while name is not None:
        path = confined(root, name)
        if path in seen: raise ValueError('Cyclic model configuration')
        seen.add(path); value = read_yaml(path)
        inventories[path.relative_to(root).as_posix()] = file_hash(path)
        for field in ('reference_config', 'protocol_id', 'output_root'):
            if field in value: settings.setdefault(field, value[field])
        name = value.get('extends')
    reference = confined(root, settings['reference_config'])
    base = read_yaml(reference); data = base['data']
    if (data['dataset'] != 'mirage_news' or data['root'] != 'data/Mirage-news' or
            data['prepared_dir'] != 'data/Mirage-news/prepared'):
        raise ValueError('Cleanup is valid only for the existing Mirage-news data paths')
    inventories[reference.relative_to(root).as_posix()] = file_hash(reference)
    prepared = confined(root, data['prepared_dir'])
    manifests = {}
    for split in data['required_splits']:
        if not isinstance(split, str) or not split or Path(split).name != split or '\\' in split:
            raise ValueError('Invalid required split')
        path = regular_path(prepared / (split + '.jsonl'), root)
        info = path.stat()
        if info.st_size == 0: raise ValueError('Prepared Mirage manifest is empty: ' + split)
        manifests[path.relative_to(root).as_posix()] = [info.st_size, info.st_mtime_ns]
    if not manifests: raise ValueError('Prepared Mirage splits must already exist')
    protocol = confined(root, str(Path(settings['output_root']) / settings['protocol_id']))
    return {'config_files': inventories, 'prepared_manifests': manifests,
            'active_dataset': 'mirage_news', 'protocol_root': protocol.relative_to(root).as_posix()}


def snapshot(root, name):
    if name not in ALLOWED: raise ValueError('Unapproved cleanup target')
    path = confined(root, name); h = hashlib.sha256(); count = size = 0
    if not path.exists(): return {'path': name, 'exists': False, 'files': 0, 'logical_bytes': 0}
    def visit(item):
        nonlocal count, size
        item = confined(root, item.relative_to(root)); info = item.lstat()
        if (info.st_dev != root.stat().st_dev or os.path.ismount(item) or
                not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode))):
            raise ValueError('Cleanup refuses mounted/special inputs: ' + str(item))
        if item.suffix.lower() in MODEL_SUFFIXES or item.name in EVIDENCE_NAMES:
            raise ValueError('Checkpoint/experimental evidence found inside cleanup target: ' + str(item))
        h.update(json.dumps([item.relative_to(root).as_posix(), info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ino, info.st_dev, info.st_nlink], ensure_ascii=False).encode('utf8'))
        if item.is_file(): count += 1; size += info.st_size
        else:
            for child in sorted(item.iterdir()): visit(child)
    if name == 'data.zip' and not path.is_file(): raise ValueError('data.zip must be a regular file')
    if name == 'data/MM-Health' and not path.is_dir(): raise ValueError('MM-Health must be a directory')
    visit(path)
    return {'path': name, 'exists': True, 'files': count, 'logical_bytes': size,
            'metadata_tree_sha256': h.hexdigest()}


def make_plan(root, job):
    validate_job(job); root = Path(root).resolve()
    record = sealed({'kind': 'mirage_disposable_input_cleanup_plan', 'repo_root': str(root),
        'utility_sha256': file_hash(Path(__file__)),
        'context': context(root, job), 'targets': [snapshot(root, name) for name in ALLOWED],
        'preserves_all_experiment_outputs': True, 'preserves_pretrained_cache': True,
        'preserves_mirage_data': True, 'mm_health_future_use_requires_restoration': True,
        'changes_scientific_protocol': False, 'starts_training': False})
    return record


def save_plan(root, job):
    plan = make_plan(root, job); folder = root / 'outputs/storage_cleanup'
    confined(root, 'outputs/storage_cleanup')
    write_immutable(folder / (plan['sha256'] + '.json'), plan)
    write_json(folder / 'latest.json', sealed({'kind': 'mirage_cleanup_plan_pointer', 'plan_sha256': plan['sha256']}))
    return {'action': 'plan', 'plan_file': str(folder / (plan['sha256'] + '.json')),
        'targets': plan['targets'],
        'target_logical_GiB': sum(v['logical_bytes'] for v in plan['targets']) / 2**30,
        'actual_freed_bytes': 0, 'deletes_files': False, 'full_retained_data_checks': 'pending_apply_on_Vast_ai'}


def verify_retained_data(root, plan):
    """Vast-only I/O: input availability and ZIP CRC; no model, labels or metrics."""
    manifest_counts = {}
    for name in plan['context']['prepared_manifests']:
        path = regular_path(root / name, root); count = 0
        with path.open(encoding='utf8') as stream:
            for line in stream:
                if not line.strip(): continue
                row = json.loads(line); value = row['image_path']
                if not isinstance(value, str) or not value: raise ValueError('Prepared image path is missing')
                image = regular_path(root / value, root)
                if not image.resolve().is_relative_to((root / 'data/Mirage-news').resolve()):
                    raise ValueError('Prepared Mirage image refers outside retained Mirage data')
                if image.stat().st_size == 0: raise ValueError('Prepared Mirage image is empty')
                count += 1
        if not count: raise ValueError('No prepared Mirage rows: ' + name)
        manifest_counts[name] = count
    archive = root / 'data.zip'; checked = 0
    if archive.exists():
        print('Vast cleanup: verifying retained extracted files against ZIP sizes/CRC; no extraction or download', flush=True)
        with zipfile.ZipFile(archive) as bundle:
            seen = set()
            for member in bundle.infolist():
                value = member.filename.replace('\\', '/'); parts = PurePosixPath(value)
                mode = member.external_attr >> 16
                if (value.startswith('/') or PureWindowsPath(value).drive or '..' in parts.parts or
                        not parts.parts or parts.parts[0] != 'data' or stat.S_ISLNK(mode) or
                        stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
                    raise ValueError('Unsafe or unsupported archive member: ' + value)
                normalized = parts.as_posix()
                if normalized in seen: raise ValueError('Duplicate archive member: ' + value)
                seen.add(normalized)
                if member.is_dir() or normalized == 'data/MM-Health' or normalized.startswith('data/MM-Health/'):
                    continue
                target = regular_path(root / normalized, root)
                if target.stat().st_size != member.file_size:
                    raise ValueError('Retained extracted file size differs: ' + normalized)
                crc = 0
                with target.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''): crc = zlib.crc32(block, crc)
                if crc != member.CRC: raise ValueError('Retained extracted file CRC differs: ' + normalized)
                checked += 1
        if checked == 0: raise ValueError('ZIP contains no verifiable retained data')
    return {'retained_archive_files_verified': checked, 'manifest_image_counts': manifest_counts,
            'labels_used': False, 'official_test_inference_executed': False, 'optimizer_steps': 0}


def apply_cleanup(root, job):
    validate_job(job)
    if job['action'] != 'apply': raise ValueError('Apply action required')
    root = Path(root).resolve(); folder = confined(root, 'outputs/storage_cleanup')
    pointer = read_sealed(folder / 'latest.json'); key = pointer['plan_sha256']
    if pointer.get('kind') != 'mirage_cleanup_plan_pointer' or not isinstance(key, str) or len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
        raise ValueError('Malformed cleanup plan pointer')
    plan = read_sealed(folder / (key + '.json'))
    with ExitStack() as stack:
        stack.enter_context(writer_lock(folder))
        protocol = confined(root, plan['context']['protocol_root'])
        if protocol.is_dir(): stack.enter_context(writer_lock(protocol))
        mm_outputs = confined(root, 'outputs/experiments/mm_health')
        if mm_outputs.is_dir():
            for marker in sorted(mm_outputs.rglob('.writer.lock')):
                regular_path(marker, root); stack.enter_context(writer_lock(marker.parent))
        if make_plan(root, job) != plan: raise ValueError('Targets, config or prepared inputs changed; generate and review a new plan')
        result_path = folder / (key + '_result.json')
        if result_path.is_file() and not any(entry['exists'] for entry in plan['targets']):
            previous = read_sealed(result_path)
            if previous['plan_sha256'] != key or previous['status'] != 'completed':
                raise ValueError('Existing no-op receipt is not a completed matching cleanup')
            return previous
        checks = verify_retained_data(root, plan)
        if make_plan(root, job) != plan: raise ValueError('Inputs changed during verification; no deletion performed')
        started = sealed({'kind': 'mirage_cleanup_intent', 'plan_sha256': key, 'checks': checks})
        write_immutable(folder / (key + '_intent.json'), started)
        free_before = shutil.disk_usage(root).free; removed = []; failure = None
        try:
            for entry in plan['targets']:
                if snapshot(root, entry['path']) != entry: raise ValueError('Cleanup target changed before removal')
                if not entry['exists']: continue
                target = confined(root, entry['path'])
                if target.is_dir(): shutil.rmtree(target)
                else: target.unlink()
                removed.append(entry['path'])
        except Exception as error:
            failure = type(error).__name__ + ': ' + str(error)
        result = sealed({'kind': 'mirage_disposable_input_cleanup_result', 'plan_sha256': key,
            'status': 'failed_partial_cleanup' if failure else 'completed', 'removed_paths': removed,
            'error': failure, 'checks': checks, 'free_bytes_before': free_before,
            'free_bytes_after': shutil.disk_usage(root).free, 'experiment_outputs_deleted': False,
            'pretrained_cache_deleted': False, 'mirage_data_deleted': False,
            'REMOTE_EXPERIMENT_VERIFIED': False})
        write_immutable(folder / (key + '_result.json'), result)
        if failure: raise RuntimeError('Partial cleanup recorded; inspect ' + str(folder / (key + '_result.json')) + ': ' + failure)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    args = parser.parse_args(argv); job = validate_job(read_yaml(Path(args.yaml_file)))
    if job['action'] == 'apply' and sys.platform != 'linux':
        raise ValueError('Run full cleanup verification and deletion on Vast.ai/Linux, not the local development machine')
    result = save_plan(ROOT, job) if job['action'] == 'plan' else apply_cleanup(ROOT, job)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__': raise SystemExit(main())
