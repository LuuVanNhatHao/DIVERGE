"""Scoped jobs in the actual immutable numerical import tree, never run_suite."""
from __future__ import annotations

import json
import subprocess
import sys
from uuid import uuid4

from bmrga.experiments.source_execution import (materialize_source,
    verify_numerical_compatibility, verify_registration)
from bmrga.utils.io import dump_yaml

from .common import (ROOT, orchestration_identity, project_path,
                     sealed, write_json)
from .registry import catalog

BOOTSTRAP = r'''
import json, pathlib, sys
payload=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf8'))
source=pathlib.Path(payload['source_root']);project=pathlib.Path(payload['project_root'])
sys.dont_write_bytecode=True
sys.path[:0]=[str(source/'src'),str(project/'tools')]
import bmrga.utils.config as config
config.ROOT=project
import bmrga.engine.checkpoint as checkpoint
checkpoint.ROOT=source
if checkpoint.source_identity()!=payload['numerical_source_sha256']:
    raise ValueError('Actual imported numerical source hash differs')
from diverge_core.common import orchestration_identity,write_json
if orchestration_identity()!=payload['orchestration_identity']:
    raise ValueError('Scoped orchestration bytes changed before numerical dispatch')
from diverge_core.worker import work
def verify_imports():
    for name,module in list(sys.modules.items()):
        path=getattr(module,'__file__',None)
        if name.startswith('bmrga') and path and not pathlib.Path(path).resolve().is_relative_to(source/'src'):
            raise ValueError('Pinned numerical job imported another bmrga checkout')
verify_imports()
result=work(payload)
verify_imports()
write_json(pathlib.Path(payload['result_path']),result)
'''


def run_logged(command, log_path, header):
    """Tee raw stdout/stderr without altering numerical code or RNG state."""
    with log_path.open('wb') as log:
        log.write((header + '\n').encode('utf8'));log.flush()
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as process:
            try:
                for block in iter(lambda: process.stdout.read1(65536), b''):
                    log.write(block);log.flush()
                    binary = getattr(sys.stdout, 'buffer', None)
                    if binary is not None:
                        binary.write(block);binary.flush()
                    else:
                        sys.stdout.write(block.decode('utf8', errors='replace'));sys.stdout.flush()
                return process.wait()
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill();process.wait()
                raise


def prepare_source(settings, reference):
    execution = {key: value for key, value in settings['source'].items() if key != 'expected_sha256'}
    snapshot, revision, numerical = materialize_source(execution, reference)
    if numerical != settings['source']['expected_sha256']:
        raise ValueError('Git source digest differs from the required numerical source')
    verify_numerical_compatibility(snapshot)
    verify_registration(catalog(settings, reference), numerical)
    return {'snapshot': str(snapshot), 'revision': revision, 'sha256': numerical}


def invoke(settings, reference, operation, *, source=None, **arguments):
    if operation not in ('describe', 'preflight', 'train', 'retire'):
        raise ValueError('Unknown scoped numerical operation')
    source = prepare_source(settings, reference) if source is None else source
    # Recheck the cache and current numerical compatibility on every launch.
    checked = prepare_source(settings, reference)
    if checked != source:
        raise ValueError('Verified numerical source changed between preflight and job')
    root = project_path(settings['output_dir'])
    audit = root / settings['source']['audit_subdir'] / uuid4().hex
    audit.mkdir(parents=True)
    training = catalog(settings, reference)
    training['experiments']['diverge'].pop('execution', None)
    dump_yaml(audit / 'catalog.yaml', training)
    payload = {'operation': operation, 'source_root': source['snapshot'], 'project_root': str(ROOT),
               'numerical_source_sha256': source['sha256'], 'source_git_revision': source['revision'],
               'orchestration_identity': orchestration_identity(), 'cohort_root': str(root),
               'catalog_path': str(audit / 'catalog.yaml'), 'result_path': str(audit / 'result.json'),
               'settings': settings, **arguments}
    write_json(audit / 'request.json', payload)
    receipt = {'status': 'running', 'operation': operation, 'source': source,
               'orchestration_identity': payload['orchestration_identity'],
               'python_executable': sys.executable, 'request': str(audit / 'request.json'),
               'console_log': str(audit / 'console.log')}
    write_json(audit / 'execution.json', sealed(receipt))
    print(f'Pinned core {operation}: {source["revision"]}; numerical SHA256={source["sha256"]}', flush=True)
    try:
        returncode = run_logged([sys.executable, '-B', '-c', BOOTSTRAP, str(audit / 'request.json')],
                               audit / 'console.log', f'Scoped numerical job: {operation}; source={source["sha256"]}')
    except BaseException:
        write_json(audit / 'execution.json', sealed({**receipt, 'status': 'interrupted'}))
        raise
    write_json(audit / 'execution.json', sealed({**receipt,
        'status': 'complete' if returncode == 0 else 'failed', 'returncode': returncode}))
    if returncode:
        raise RuntimeError(f'Pinned core {operation} failed; inspect {audit}')
    result = json.loads((audit / 'result.json').read_text(encoding='utf8'))
    return {**result, 'execution_receipt': str(audit / 'execution.json')}
