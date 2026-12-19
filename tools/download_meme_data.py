"""Download the pinned meme data with Python's standard library; no pip or venv.

The job files use a deliberately small, flat YAML subset (scalar key: value).
Acquisition and file integrity checks do not authorize training/test evaluation.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, asdict
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

ANNOTATIONS = ('neuralcatcher/hateful_memes', 'd201c488dc7024623d1ecbcc987b3f132c4c2e12')
IMAGES = ('limjiayi/hateful_memes_expanded', '9fe4913f7ee6c9a1ddd8f26e5eacbfb3d263782b')
MAMI = ('anewstunlp/MAMI_data', 'ebcb19a12ff8519cab5fd02a985fbb9c9396e8c0')
MAMI_LABELS = ('sergiomadrid/mami', 'ba2c23188702db6e3a1fbaa6d79accf8410c285f')
SPLITS = {'train.jsonl': 8500, 'dev_seen.jsonl': 500, 'dev_unseen.jsonl': 540,
          'test_seen.jsonl': 1000, 'test_unseen.jsonl': 2000}
HEADERS = {'User-Agent': 'DIVERGE-data-acquisition/1.0', 'Accept-Encoding': 'identity'}


@dataclass(frozen=True)
class File:
    path: str
    url: str
    size: int
    algorithm: str = ''
    digest: str = ''


class IntegrityError(OSError):
    """A transfer cannot be resumed safely from the stored bytes."""


def read_job(path):
    values = {}
    for raw in Path(path).read_text(encoding='utf-8-sig').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        key, separator, value = line.partition(':')
        if not separator or not re.fullmatch('[a-z_]+', key) or key in values:
            raise ValueError('Expected unique flat scalar YAML keys')
        value = value.strip()
        values[key] = ast.literal_eval(value) if value.startswith(('"', "'")) else value
    if set(values) != {'dataset', 'destination', 'workers', 'timeout_seconds', 'retries'}:
        raise ValueError('Expected dataset, destination, workers, timeout_seconds, retries')
    if values['dataset'] not in ('hateful_memes', 'mami'):
        raise ValueError('Unknown dataset')
    for key, low, high in [('workers', 1, 16), ('timeout_seconds', 5, 300), ('retries', 0, 10)]:
        values[key] = int(values[key])
        if not low <= values[key] <= high:
            raise ValueError('Out-of-range '+key)
    return values


def hf_url(source, filename):
    repo, revision = source
    return f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(filename, safe="/")}'


def get_bytes(url, timeout, retries, limit=20_000_000):
    for attempt in range(retries+1):
        try:
            with urlopen(Request(url, headers=HEADERS), timeout=timeout) as response:
                data = response.read(limit+1)
                if len(data) > limit:
                    raise ValueError('Metadata exceeds the inspection size limit')
                return data
        except (OSError, URLError) as error:
            if attempt == retries or (isinstance(error, HTTPError) and error.code in (401, 403, 404)):
                raise
            time.sleep(min(2**attempt, 20))


def inventory(source, job):
    repo, revision = source
    url = f'https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true'
    result = json.loads(get_bytes(url, job['timeout_seconds'], job['retries']))
    if result['sha'] != revision:
        raise ValueError('Repository revision mismatch')
    return {entry['rfilename']: entry for entry in result['siblings']}


def file_record(source, name, entries, local=None):
    entry = entries[name]
    if 'lfs' in entry:
        algorithm, digest = 'sha256', entry['lfs']['sha256']
    else:
        algorithm, digest = 'git-blob-sha1', entry['blobId']
    path = local or name
    parts = PurePosixPath(path)
    if parts.is_absolute() or '..' in parts.parts or '\\' in path:
        raise ValueError('Unsafe local file path')
    return File(path, hf_url(source, name), int(entry['size']), algorithm, digest)


def image_references(blobs, counts):
    paths = set()
    for name, expected in counts.items():
        # Only extract image filename references; no label/score processing.
        refs = re.findall(rb'"img"\s*:\s*"([^"]+)"', blobs[name])
        if len(refs) != expected:
            raise ValueError('Original split count mismatch: '+name)
        for value in refs:
            path = value.decode('utf-8')
            if not re.fullmatch(r'img/[0-9]{5}\.png', path):
                raise ValueError('Unexpected original image reference: '+path)
            paths.add(path)
    return paths


def plan(job):
    print('Checking pinned file manifests (no images downloaded)...', flush=True)
    if job['dataset'] == 'hateful_memes':
        annotations, images = inventory(ANNOTATIONS, job), inventory(IMAGES, job)
        blobs = {name: get_bytes(hf_url(ANNOTATIONS, name), job['timeout_seconds'], job['retries'], 2_000_000)
                 for name in SPLITS}
        refs = image_references(blobs, SPLITS)
        if len(refs) != 12140 or not refs.issubset(images):
            raise ValueError('Incomplete original-image coverage')
        files = [file_record(ANNOTATIONS, name, annotations) for name in [*SPLITS, 'README.md', 'LICENSE.txt']]
        files += [file_record(IMAGES, name, images) for name in sorted(refs)]
        sources = {'annotations': ANNOTATIONS, 'images': IMAGES}
    else:
        archive, labels = inventory(MAMI, job), inventory(MAMI_LABELS, job)
        files = [file_record(MAMI, 'MAMI_data.zip', archive),
                 file_record(MAMI_LABELS, 'data/test-00000-of-00001.parquet', labels,
                             'annotations/data/test-00000-of-00001.parquet'),
                 file_record(MAMI_LABELS, 'README.md', labels, 'annotations/README.md')]
        sources = {'archive': MAMI, 'test_annotation_mirror': MAMI_LABELS}
    return files, sources


def new_hash(item):
    if item.algorithm == 'sha256':
        return hashlib.sha256()
    if item.algorithm == 'git-blob-sha1':
        result = hashlib.sha1(usedforsecurity=False)
        result.update(b'blob '+str(item.size).encode('ascii')+b'\0')
        return result
    return None


def existing_hash(item, path):
    result = new_hash(item)
    if result is not None:
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                result.update(chunk)
    return result


def verified(item, path):
    if path.stat().st_size != item.size:
        return False
    result = existing_hash(item, path)
    return result is None or result.hexdigest() == item.digest


def preserve_rejected(item, root, path, reason):
    """Keep an invalid acquisition file before fetching the pinned bytes again."""
    root = root.resolve()
    resolved = path.resolve()
    if path.is_symlink() or resolved == root or not resolved.is_relative_to(root):
        raise ValueError('Refusing to move a file outside the download destination')
    rejected = root/'.download_rejected'/path.relative_to(root)
    rejected = rejected.with_name(rejected.name+f'.{time.time_ns()}-{os.getpid()}.rejected')
    if not rejected.resolve().is_relative_to(root) or rejected.exists():
        raise ValueError('Unsafe rejected-file destination')
    rejected.parent.mkdir(parents=True, exist_ok=True)
    checksum = existing_hash(item, path)
    receipt = {'original_path': path.relative_to(root).as_posix(),
               'preserved_path': rejected.relative_to(root).as_posix(),
               'reason': reason, 'expected_bytes': item.size, 'actual_bytes': path.stat().st_size,
               'algorithm': item.algorithm, 'expected_digest': item.digest,
               'actual_digest': checksum.hexdigest() if checksum is not None else None,
               'source_url': item.url}
    path.rename(rejected)
    rejected.with_name(rejected.name+'.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print('\nPreserved invalid download: '+str(rejected), file=sys.stderr, flush=True)
    return rejected


@contextmanager
def destination_lock(root):
    # An advisory OS lock releases automatically after interruption/crash.
    # Keeping one lock per destination prevents two downloaders sharing .part files.
    if os.name != 'posix':
        raise RuntimeError('Run bulk acquisition under Linux/WSL; --plan is portable')
    import fcntl
    with (root/'.download.lock').open('a+b') as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another downloader already owns this destination') from None
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def download_file(item, root, timeout=60, retries=6, stop=None, progress=None):
    root = root.resolve()
    target = root/item.path
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if verified(item, target):
            if progress is not None:
                progress(item.path, item.size)
            return 'already_present'
        preserve_rejected(item, root, target, 'Existing file differs from the pinned source')
    partial = target.with_name(target.name+'.part')
    for attempt in range(retries+1):
        if stop is not None and stop.is_set():
            raise InterruptedError('Download interrupted; partial files retained')
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > item.size:
                preserve_rejected(item, root, partial, 'Partial file larger than the pinned file')
                offset = 0
            if partial.exists() and offset == item.size:
                if verified(item, partial):
                    os.replace(partial, target)
                    if progress is not None:
                        progress(item.path, item.size)
                    return 'resumed'
                preserve_rejected(item, root, partial, 'Full-length partial checksum mismatch')
                offset = 0
            headers = {**HEADERS, **({'Range': f'bytes={offset}-'} if offset else {})}
            with urlopen(Request(item.url, headers=headers), timeout=timeout) as response:
                if offset and response.status == 206:
                    if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise IntegrityError('Incorrect HTTP resume offset')
                    checksum = existing_hash(item, partial)
                    mode = 'ab'
                elif response.status == 200:
                    checksum, mode = new_hash(item), 'wb'
                else:
                    raise IntegrityError('Unexpected HTTP status '+str(response.status))
                position = offset if mode == 'ab' else 0
                if progress is not None:
                    progress(item.path, position)
                with partial.open(mode) as stream:
                    for chunk in iter(lambda: response.read(1024*1024), b''):
                        if stop is not None and stop.is_set():
                            raise InterruptedError('Partial download retained')
                        stream.write(chunk)
                        position += len(chunk)
                        if position > item.size:
                            raise IntegrityError('Response exceeds the pinned file size')
                        if checksum is not None:
                            checksum.update(chunk)
                        if progress is not None:
                            progress(item.path, position)
                    stream.flush()
                    os.fsync(stream.fileno())
            if partial.stat().st_size != item.size:
                raise OSError('Incomplete file: '+item.path)
            if checksum is not None and checksum.hexdigest() != item.digest:
                raise IntegrityError('Transfer checksum mismatch')
            # Verify the stored file, rather than only hashing received network bytes.
            if not verified(item, partial):
                raise IntegrityError('Stored file checksum mismatch after flush/fsync')
            os.replace(partial, target)
            return 'downloaded'
        except (OSError, URLError) as error:
            if isinstance(error, InterruptedError):
                raise
            if isinstance(error, IntegrityError) and partial.exists():
                preserve_rejected(item, root, partial, str(error))
                if progress is not None:
                    progress(item.path, 0)
            if attempt == retries or (isinstance(error, HTTPError) and error.code in (401, 403, 404)):
                raise
            delay = min(2**attempt, 30)
            if stop is not None:
                if stop.wait(delay):
                    raise InterruptedError('Partial download retained')
            else:
                time.sleep(delay)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file')
    parser.add_argument('--plan', action='store_true', help='Inspect file manifests only; do not write/download data')
    args = parser.parse_args(argv)
    job = read_job(args.yaml_file)
    files, sources = plan(job)
    total = sum(item.size for item in files)
    summary = {'dataset': job['dataset'], 'destination': job['destination'],
               'files': len(files), 'bytes': total, 'sources': sources,
               'third_party_python_packages_required': False}
    print(json.dumps(summary, indent=2), flush=True)
    if args.plan:
        return 0
    root = Path(job['destination']).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with destination_lock(root):
        return transfer_all(job, files, sources, summary, root, total)


def transfer_all(job, files, sources, summary, root, total):
    stop, lock = threading.Event(), threading.Lock()
    completed, amount, last_print, progress_by_file = 0, 0, 0., {}
    def advance(path, value, force=False):
        nonlocal amount, last_print
        with lock:
            amount += value-progress_by_file.get(path, 0)
            progress_by_file[path] = value
            now = time.monotonic()
            if now-last_print >= .2 or force:
                filled = 30*amount//total if total else 30
                print('\r['+'#'*filled+'-'*(30-filled)+f'] {completed}/{len(files)} files | '
                      f'{amount/1e9:.2f}/{total/1e9:.2f} GB received', end='', file=sys.stderr, flush=True)
                last_print = now
    pool = ThreadPoolExecutor(max_workers=job['workers'])
    tasks = {}
    try:
        for item in files:
            future = pool.submit(download_file, item, root, job['timeout_seconds'], job['retries'], stop, advance)
            tasks[future] = item
        for future in as_completed(tasks):
            future.result()
            completed += 1
            advance(tasks[future].path, tasks[future].size, force=completed == len(files))
    except BaseException:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        print('\nStopped. Run the same command to resume.', file=sys.stderr, flush=True)
        raise
    else:
        pool.shutdown(wait=True)
    print(file=sys.stderr)
    record = {**summary, 'status': 'download_files_verified', 'file_count': len(files),
              'files': [asdict(item) for item in files],
              'file_sizes_and_content_hashes_verified': True, 'dataset_scientifically_qualified': False,
              'stored_file_readback_verified': True,
              'mismatched_files_preserved_under': '.download_rejected',
              'training_or_test_evaluation_executed': False,
              'mami_test_label_source_is_community_mirror': job['dataset'] == 'mami'}
    manifest = root/'download_manifest.json'
    temporary = root/'download_manifest.json.part'
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    os.replace(temporary, manifest)
    print('DONE: '+str(root), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as error:
        print(f'ERROR: {error}', file=sys.stderr, flush=True)
        raise SystemExit(1)
