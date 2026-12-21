"""Equivalent CPU overlap decisions, visible progress, and validated role reuse.

Candidate order/caps, text direction, autojunk=False and all thresholds stay
unchanged. Length/multiset bounds only reject pairs whose literal ratio cannot
reach the original threshold. No labels are used by comparison workers.
"""

from collections import defaultdict

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

from difflib import SequenceMatcher

from functools import lru_cache


import multiprocessing

import os

from pathlib import Path

import signal

import time

from diverge.records import digest, file_hash, read_sealed, sealed, write_json

@lru_cache(maxsize=512)
def similar(left, right, threshold):
    if left == right: return True
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    if matcher.real_quick_ratio() < threshold or matcher.quick_ratio() < threshold: return False
    return matcher.ratio() >= threshold

def workers_for(base):
    from diverge.config import available_cpus
    count = available_cpus()
    try:
        quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if quota != 'max': count = min(count, max(1, int(quota)//int(period)))
    except (OSError, ValueError): pass
    return max(1, min(16, base['training']['max_workers'] or 1, count))

_TEXTS = (); _THRESHOLD = .98

_TEXTS = (); _THRESHOLD = .98

COMPARE_CHUNK = 16

def _initialize(texts, threshold):
    global _TEXTS, _THRESHOLD
    _TEXTS, _THRESHOLD = texts, threshold
    similar.cache_clear()
    if multiprocessing.parent_process() is not None: signal.signal(signal.SIGINT, signal.SIG_IGN)

def _compare(task):
    scope, index, candidates = task
    return [j for j in candidates if similar(_TEXTS[index], _TEXTS[j], _THRESHOLD)]

def _plan(records, settings, extra):
    seen = defaultdict(list); buckets = defaultdict(list); previous = []; exact = defaultdict(list)
    tasks = []; truncated = 0
    fields = ['text_sha256', 'image_sha256']
    if extra or settings['source_ids_authoritative']: fields += ['source:'+s for s in settings['source_id_fields']]
    def cross(a, b):
        return {a, b} == {'validation', 'test'} if extra else a != b and 'train' in (a, b)
    for index, row in enumerate(records):
        for field in fields:
            value = row.get(field)
            if not value: continue
            for other in seen[field, value]:
                if cross(row['split'], other['split']):
                    exact[index].append({'kind': field, 'left_split': other['split'], 'left_id': other['id'],
                        'right_split': row['split'], 'right_id': row['id'], 'labels_used': False})
            seen[field, value].append(row)
        if extra and row['split'] == 'train': continue
        phash = row.get('phash'); candidates = set()
        if phash is not None:
            for band in range(4): candidates.update(buckets[band, (phash>>(16*band))&65535])
            # Cap BEFORE split/Hamming filtering, exactly as the original audit.
            if len(candidates) > settings['near_duplicate_bucket_limit']:
                truncated += 1; candidates = set(sorted(candidates)[:settings['near_duplicate_bucket_limit']])
            eligible = [previous[j] for j in sorted(candidates)
                if cross(row['split'], records[previous[j]]['split'])
                and (phash^records[previous[j]]['phash']).bit_count() <= settings['near_duplicate_image_hamming']]
            for start in range(0, len(eligible), COMPARE_CHUNK):
                tasks.append((int(extra), index, tuple(eligible[start:start+COMPARE_CHUNK])))
            for band in range(4): buckets[band, (phash>>(16*band))&65535].append(len(previous))
        previous.append(index)
    return exact, tasks, truncated

def _results(tasks, records, settings, workers, base, cache_file):
    from diverge.execution import progress
    context = digest({'records': records, 'settings': settings, 'tasks': tasks,
        'implementation': file_hash(Path(__file__))})
    done = {}
    if cache_file is not None and cache_file.exists():
        cached = read_sealed(cache_file)
        if cached['context_sha256'] == context: done = cached['results']
    for key, hits in done.items():
        index = int(key)
        if not 0 <= index < len(tasks) or hits != sorted(set(hits)) or not set(hits) <= set(tasks[index][2]):
            raise ValueError('Interrupted audit checkpoint contains invalid completed comparisons')
    pending = [i for i in range(len(tasks)) if str(i) not in done]
    def save():
        if cache_file is not None:
            write_json(cache_file, sealed({'context_sha256': context, 'results': done,
                'only_completed_comparisons_cached': True, 'contains_dataset_text': False}))
    total = sum(len(t[2]) for t in tasks); initial = sum(len(tasks[int(k)][2]) for k in done)
    print(f'MM-Health cross-split comparisons | workers={workers} | pairs={total} | verified cached pairs={initial}', flush=True)
    texts = [r['normalized_text'] for r in records]; pool = None; last_saved = time.monotonic()
    with progress(None, base, total=total, initial=initial, desc='MM-Health cross-split text comparisons', unit='pair') as bar:
        try:
            if workers == 1:
                _initialize(texts, settings['near_duplicate_text_similarity'])
                for i in pending:
                    done[str(i)] = _compare(tasks[i]); bar.update(len(tasks[i][2]))
                    if time.monotonic()-last_saved >= 5: save(); last_saved = time.monotonic()
            elif pending:
                pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                    initializer=_initialize, initargs=(texts, settings['near_duplicate_text_similarity']))
                futures = {pool.submit(_compare, tasks[i]): i for i in pending}
                while futures:
                    ready, _ = wait(futures, timeout=2, return_when=FIRST_COMPLETED)
                    for future in ready:
                        i = futures.pop(future); done[str(i)] = future.result(); bar.update(len(tasks[i][2]))
                    bar.set_postfix(workers=workers, pending_chunks=len(futures), refresh=True)
                    if time.monotonic()-last_saved >= 5: save(); last_saved = time.monotonic()
            save()
        except BaseException:
            save()
            if pool is not None:
                # Only this executor's own CPU audit workers are terminated.
                for process in list(getattr(pool, '_processes', {}).values()):
                    if process.is_alive() and getattr(process, '_parent_pid', None) == os.getpid(): process.terminate()
            raise
        finally:
            if pool is not None: pool.shutdown(wait=True, cancel_futures=True)
    hits = defaultdict(list)
    for i, task in enumerate(tasks): hits[task[:2]].extend(done[str(i)])
    return {key: sorted(values) for key, values in hits.items()}

def inspect(records, roles, settings, *, workers=1, base=None, cache_dir=None):
    from diverge.execution import progress
    if base is None: base = {'logging': {'tqdm': False, 'tqdm_mininterval': .2}}
    keys = [(r['split'], r['id']) for r in records]
    if not records or len(set(keys)) != len(keys): raise ValueError('Membership requires unique nonempty split/ID keys')
    train = {r['id']: r for r in records if r['split'] == 'train'}
    samples = {r['id']: r for r in roles['samples']}; assigned = [i for values in roles['roles'].values() for i in values]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(train) or set(samples) != set(train):
        raise ValueError('Roles must cover the authentic train membership exactly once')
    grouped = defaultdict(set)
    for name, identities in roles['roles'].items():
        for identity in identities:
            row, sample = train[identity], samples[identity]
            if any(row[k] != sample[k] for k in ('text_sha256', 'image_sha256')):
                raise ValueError('Membership inputs differ from the frozen role manifest')
            grouped[sample['group_id']].add(name)
    leaks = [g for g, names in grouped.items() if len(names) > 1]
    print('MM-Health overlap audit: indexing unchanged candidate sets...', flush=True)
    plans = [_plan(records, settings, False), _plan(records, settings, True)]
    tasks = plans[0][1]+plans[1][1]
    cache = Path(cache_dir)/'cross_split_comparisons.json' if cache_dir is not None else None
    hits = _results(tasks, records, settings, max(1, int(workers)), base, cache)
    findings = []
    for scope, (exact, _, _) in enumerate(plans):
        for i, row in enumerate(records):
            findings.extend(exact[i])
            for j in hits.get((scope, i), []):
                other = records[j]
                findings.append({'kind': 'bounded_near_duplicate', 'left_split': other['split'], 'left_id': other['id'],
                    'right_split': row['split'], 'right_id': row['id'], 'labels_used': False})
    missing = sum(not r.get('source:source_id') for r in records)
    return {'status': 'failed_material_overlap' if findings or leaks or missing else 'passed_with_coverage_limitations',
        'material_overlap_count': len(findings), 'cross_role_group_count': len(leaks), 'findings': findings,
        'source_grouping_status': roles['source_grouping_status'],
        'near_duplicate_candidate_rows_truncated': plans[0][2], 'near_duplicate_coverage': 'bounded_candidates',
        'zero_global_leakage_claimed': False, 'labels_used': False, 'source_ids_missing': missing,
        'validation_test_additional_near_candidate_rows_truncated': plans[1][2]}
