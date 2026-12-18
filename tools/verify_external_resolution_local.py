"""Bounded membership-view integration checks, no real dataset or optimizer steps."""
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
    from tools.diverge_core.common import read_yaml, project_path
    from diverge_external import protocol as p
    from diverge_closure.protocol import source_identity, load
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    expected = {'synthetic_records': 6, 'maximum_batch_size': 2, 'optimizer_steps': 0,
        'real_dataset_samples': 0, 'pretrained_weights_loaded': False}
    if read_yaml(project_path(parser.parse_args(argv).yaml_file)) != expected: raise ValueError('Use bounded metadata/synthetic integration checks')
    original = load('config/diverge_closure.yaml')[0]; before = source_identity(original); source = p.source()
    started = time.perf_counter(); folder = ROOT/'docs/verification'; log = folder/'diverge_external_resolution_local.txt'
    names = ['test_diverge_external_resolution'] + ['test_diverge_external.ExternalTests.'+name for name in (
        'test_01_external_schema_preserves_the_locked_numerics',
        'test_05_membership_audit_detects_train_and_validation_test_overlap',
        'test_06_unauthorized_test_stops_before_dataset_or_model_construction',
        'test_08_run_training_never_dispatches_test',
        'test_09_mocked_complete_report_retains_failed_matches_and_exports_no_weights')]
    names += ['test_diverge_external_audit_runtime.AuditRuntimeTests.test_08_results_export_includes_original_and_runtime_patch_provenance']
    with log.open('w', encoding='utf-8') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
    log.write_bytes(log.read_bytes().replace(b'\r\n', b'\n'))
    import test_diverge_external as tests
    unchanged = source_identity(original) == before and p.source() == source
    record = {**expected, 'LOCAL_IMPLEMENTATION_READY': result.wasSuccessful() and unchanged and tests.ACTUAL_OPTIMIZER_STEPS == 0,
        'REMOTE_EXPERIMENT_VERIFIED': False, 'REMOTE_MEMBERSHIP_RESOLUTION_VERIFIED': False,
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'actual_optimizer_steps': tests.ACTUAL_OPTIMIZER_STEPS, 'historical_training_sources_unchanged': unchanged,
        'parent_training_sha256': source['parent_training_sha256'], 'elapsed_seconds': time.perf_counter()-started,
        'real_exclusions_not_computed_locally': True, 'old_optimizer_smoke_not_repeated': True,
        'command': 'python tools/verify_external_resolution_local.py config/diverge_external_resolution_local.yaml',
        'remote_pending': ['exact exclusion plan and membership consent', 'fresh filtered role allocation and overlap audit',
            'separate new-cohort training consent', 'CUDA preflight and 50 fresh trainings',
            'unchanged matching/numerical gates', 'separate official-test consent and full results verification']}
    (folder/'diverge_external_resolution_local.json').write_bytes((json.dumps(record, indent=2)+'\n').encode('utf-8'))
    print(json.dumps(record, indent=2), flush=True)
    if not record['LOCAL_IMPLEMENTATION_READY']: print(log.read_text(encoding='utf-8')[-9000:])
    return 0 if record['LOCAL_IMPLEMENTATION_READY'] else 1


if __name__ == '__main__': raise SystemExit(main())
