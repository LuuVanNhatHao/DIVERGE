"""Tiny matching/runtime-continuation checks; no real dataset or model updates."""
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
    from diverge_external import protocol as p
    from diverge_closure.protocol import load, source_identity
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    expected = {'synthetic_pairs': 2, 'synthetic_metadata_records': 6, 'maximum_batch_size': 2, 'maximum_optimizer_steps': 0,
        'real_dataset_samples': 0, 'pretrained_weights_loaded': False}
    if read_yaml(project_path(parser.parse_args(argv).yaml_file)) != expected: raise ValueError('Use the bounded matching repair verifier')
    base = load('config/diverge_closure.yaml')[0]; original = source_identity(base); source = p.source()
    descriptor = read_sealed(ROOT/'docs/verification/diverge_external_matching_patch.json')
    if source != descriptor['execution_source']: raise ValueError('Local execution must match the exact reviewed patch source')
    names = ['test_diverge_external_matching_repair',
        'test_diverge_external_resolution.ResolutionTests.test_03_plan_depends_on_membership_witnesses_only_and_rejects_empty_splits',
        'test_diverge_external_resolution.ResolutionTests.test_04_bound_view_is_used_by_every_split_and_test_order_is_guarded',
        'test_diverge_external.ExternalTests.test_06_unauthorized_test_stops_before_dataset_or_model_construction',
        'test_diverge_external.ExternalTests.test_08_run_training_never_dispatches_test',
        'test_diverge_external_audit_runtime.AuditRuntimeTests.test_08_results_export_includes_original_and_runtime_patch_provenance']
    folder = ROOT/'docs/verification'; log = folder/'diverge_external_matching_local.txt'; started = time.perf_counter()
    with log.open('w', encoding='utf-8') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
    log.write_bytes(log.read_bytes().replace(b'\r\n', b'\n'))
    import test_diverge_external as tests
    unchanged = source_identity(base) == original and p.source() == source
    record = {**expected, 'actual_optimizer_steps': tests.ACTUAL_OPTIMIZER_STEPS,
        'LOCAL_MATCHING_REPAIR_READY': result.wasSuccessful() and unchanged and tests.ACTUAL_OPTIMIZER_STEPS == 0,
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'REMOTE_EXPERIMENT_VERIFIED': False, 'REMOTE_MATCHING_REPAIR_VERIFIED': False,
        'historical_training_and_protocol_sources_unchanged': unchanged,
        'parent_training_sha256': source['parent_training_sha256'], 'patch_sha256': descriptor['sha256'],
        'elapsed_seconds': time.perf_counter()-started, 'real_fifty_model_replay_not_executed_locally': True,
        'mocked_fifty_bundle_metadata_is_experimental_evidence': False,
        'command': 'python tools/verify_external_matching_local.py config/diverge_external_matching_local.yaml'}
    (folder/'diverge_external_matching_local.json').write_bytes((json.dumps(record, indent=2)+'\n').encode('utf-8'))
    print(json.dumps(record, indent=2), flush=True)
    if not record['LOCAL_MATCHING_REPAIR_READY']: print(log.read_text(encoding='utf-8')[-9000:])
    return 0 if record['LOCAL_MATCHING_REPAIR_READY'] else 1


if __name__ == '__main__': raise SystemExit(main())
