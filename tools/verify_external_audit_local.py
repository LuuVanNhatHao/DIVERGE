"""Six-record CPU audit equivalence tests, no training or historical dataset replay."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'tests')]
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[key] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    from tools.diverge_core.common import read_yaml, project_path, read_sealed
    from diverge_closure.protocol import source_identity, load
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    expected = {'synthetic_records': 6, 'maximum_cpu_workers': 2, 'optimizer_steps': 0,
        'real_dataset_samples': 0, 'pretrained_weights_loaded': False}
    if read_yaml(project_path(parser.parse_args(argv).yaml_file)) != expected: raise ValueError('Use bounded metadata-only audit fixture')
    spec = load('config/diverge_closure.yaml')[0]; before = source_identity(spec)
    folder = ROOT/'docs/verification'; log = folder/'diverge_external_audit_local.txt'; start = time.perf_counter()
    with log.open('w', encoding='utf-8') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        result = unittest.TextTestRunner(stream=stream, verbosity=2, failfast=True).run(
            unittest.defaultTestLoader.loadTestsFromName('test_diverge_external_audit_runtime'))
    log.write_bytes(log.read_bytes().replace(b'\r\n', b'\n'))
    unchanged = source_identity(spec) == before
    record = {**expected, 'LOCAL_AUDIT_RUNTIME_PATCH_READY': result.wasSuccessful() and unchanged,
        'REMOTE_EXPERIMENT_VERIFIED': False, 'tests_run': result.testsRun, 'errors': len(result.errors), 'failures': len(result.failures),
        'historical_training_and_evaluation_sources_unchanged': unchanged,
        'full_corpus_equivalence_not_executed_locally': True, 'elapsed_seconds': time.perf_counter()-start,
        'patch_sha256': read_sealed(folder/'diverge_external_audit_patch.json')['sha256']}
    (folder/'diverge_external_audit_local.json').write_bytes((json.dumps(record, indent=2)+'\n').encode('utf-8'))
    print(json.dumps(record, indent=2))
    if not record['LOCAL_AUDIT_RUNTIME_PATCH_READY']: print(log.read_text(encoding='utf-8')[-6000:])
    return 0 if record['LOCAL_AUDIT_RUNTIME_PATCH_READY'] else 1


if __name__ == '__main__': raise SystemExit(main())
