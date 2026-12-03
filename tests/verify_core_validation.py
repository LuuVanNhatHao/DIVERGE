"""Run the inspected bounded core verification groups and save actual receipts.

This is a test harness, not a production experiment entry point. It cannot
invoke a benchmark execute action. Each integration subprocess has its own
small fixture budget; CPU execution is enforced in child environments.
"""
from __future__ import annotations

import hashlib
import argparse
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [
    'test_diverge_core_cohort.py', 'test_diverge_core_controller.py',
    'test_diverge_core_source.py', 'test_diverge_core_smoke.py', 'test_diverge_core_tables.py',
    'test_source_execution.py', 'test_diverge_integration.py',
    'test_discriminative_core.py', 'test_discriminative_matching.py',
    'test_checkpoint_integrity.py', 'test_diverge_retention.py',
    'test_diverge_reporting.py',
]


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-group', choices=GROUPS)
    parser.add_argument('--only-group', choices=GROUPS, nargs='+')
    arguments = parser.parse_args()
    if arguments.from_group and arguments.only_group:
        parser.error('Select either --from-group or --only-group')
    os.chdir(ROOT)
    receipt_path = ROOT / 'docs/DIVERGE_CORE_VALIDATION_TEST_RECEIPT.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf8'))
    attempts = receipt.setdefault('verification_attempts', [])
    selected = arguments.only_group or (GROUPS[GROUPS.index(arguments.from_group):] if arguments.from_group else GROUPS)
    run = {'actual_command': 'python -B tests/verify_core_validation.py' +
           (' --from-group ' + arguments.from_group if arguments.from_group else '') +
           (' --only-group ' + ' '.join(arguments.only_group) if arguments.only_group else ''), 'results': [],
           'environment': {'python': sys.version, 'platform': platform.platform(),
               'packages': {name: importlib.metadata.version(name) for name in
                   ('torch', 'transformers', 'numpy', 'scipy', 'scikit-learn', 'PyYAML', 'Pillow', 'tqdm')},
               'device_policy': 'CPU enforced with CUDA_VISIBLE_DEVICES empty in test subprocesses'},
           'budget': {'official_samples_processed': 0, 'pretrained_downloads': 0,
                      'core_smoke_train_samples': 4, 'evaluation_samples_per_split': 2,
                      'max_batch_size': 2, 'max_epochs_per_tiny_stage': 1,
                      'max_optimizer_updates_per_core_smoke_invocation': 10,
                      'other_integration_invocation': 'existing one-joint-epoch fixture, two optimizer updates',
                      'cohort_dispatch_tests': 'test doubles at boundaries; no actual cohort training'}}
    attempts.append(run)
    def save():
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf8')
    save()
    environment = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': ''}
    started = time.monotonic()
    for pattern in selected:
        command = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests', '-p', pattern, '-v']
        name = pattern.removesuffix('.py')
        log = ROOT / 'docs/verification' / f'diverge_core_final_{name}_{len(attempts)}.txt'
        print('START ' + pattern, flush=True)
        begin = time.monotonic()
        with log.open('w', encoding='utf8') as stream:
            try:
                process = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream,
                                         stderr=subprocess.STDOUT, check=False, timeout=300)
                returncode = process.returncode
            except subprocess.TimeoutExpired:
                returncode = -1
                stream.write('\nVERIFICATION HARNESS: 300-second per-group timeout; no pass claimed.\n')
        text = log.read_text(encoding='utf8', errors='replace')
        count = re.search(r'Ran (\d+) tests? in ', text)
        failed = re.search(r'FAILED \(([^)]+)\)', text)
        result = {'command': command, 'pattern': pattern, 'returncode': returncode,
                  'tests': int(count.group(1)) if count else None,
                  'seconds': time.monotonic() - begin, 'log': log.relative_to(ROOT).as_posix(),
                  'log_sha256': _hash(log), 'status': 'PASS' if returncode == 0 and count else 'FAIL',
                  'failure_summary': failed.group(1) if failed else None}
        run['results'].append(result);save()
        print(json.dumps(result), flush=True)
        if result['status'] != 'PASS':
            run.update(status='FAIL', seconds=time.monotonic() - started);save()
            return 1
    protected = json.loads((ROOT / 'docs/verification/diverge_core_preservation.json').read_text(encoding='utf8'))['protected_files']
    mismatch = [name for name, expected in protected.items() if not (ROOT / name).is_file() or _hash(ROOT / name) != expected]
    paths = [*ROOT.glob('src/bmrga/**/*.py'), *ROOT.glob('scripts/*.py'), *ROOT.glob('tools/**/*.py'),
             *ROOT.glob('tests/test_diverge_core*.py'), ROOT / 'tests/verify_core_validation.py']
    for path in paths:
        compile(path.read_text(encoding='utf-8-sig'), str(path), 'exec')
    revision = '636fe17363eaf6c33d98e5d037ef47314ed153f1'
    archive = subprocess.run(['git', '-c', 'safe.directory=' + ROOT.as_posix(), 'archive', '--format=tar',
                              revision, 'src/bmrga', 'scripts', 'requirements.txt'],
                             check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        files = {m.name: bundle.extractfile(m).read() for m in bundle.getmembers() if m.isfile()}
    inventory = sorted(name for name in files if name.startswith('src/bmrga/') and name.endswith('.py'))
    inventory += sorted(name for name in files if name.startswith('scripts/') and name.endswith('.py')) + ['requirements.txt']
    actual = hashlib.sha256()
    for name in inventory:
        for value in (name.encode(), files[name]):
            actual.update(len(value).to_bytes(8, 'big'));actual.update(value)
    run.update(status='PASS' if not mismatch else 'FAIL', seconds=time.monotonic() - started,
               total_tests=sum(value['tests'] for value in run['results']),
               preservation={'verified_files': len(protected), 'mismatches': mismatch},
               syntax_files=len(paths), numerical_source={'git_revision': revision,
                    'actual_sha256': actual.hexdigest(), 'files': len(inventory)},
               deferred=['actual pretrained models', 'production CUDA/driver/BF16/Blackwell',
                         'real official-data preflight', 'historical Vast raw-store reuse', 'all 35 empirical runs'])
    latest = {}
    for attempt in attempts:
        for entry in attempt['results']:
            latest[entry['pattern']] = entry
    receipt['consolidated_verification'] = {
        'status': 'PASS' if not mismatch and all(latest.get(group, {}).get('status') == 'PASS' for group in GROUPS) else 'INCOMPLETE_OR_FAILED',
        'groups': [latest.get(group, {'pattern': group, 'status': 'NOT_EXECUTED'}) for group in GROUPS],
        'tests_in_latest_group_runs': sum(latest[group].get('tests') or 0 for group in GROUPS if group in latest),
        'prior_failed_attempts_preserved': True, 'protected_file_mismatches': mismatch}
    save();print(json.dumps({key: value for key, value in run.items() if key not in ('results', 'environment')}), flush=True)
    return 0 if run['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
