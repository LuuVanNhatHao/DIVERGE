"""Minimal synthetic execution only; never reads real MM-Health or model weights."""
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
    from tools.diverge_core.common import read_yaml, project_path, file_hash
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    expected = {'synthetic_pairs': 2, 'maximum_batch_size': 2, 'maximum_optimizer_steps': 3,
                'real_dataset_samples': 0, 'pretrained_weights_loaded': False}
    if read_yaml(project_path(parser.parse_args(argv).yaml_file)) != expected: raise ValueError('Use the exact bounded external local verifier policy')
    from diverge_closure.protocol import load, source_identity
    from diverge_confirmatory.protocol import own_source, load as proposal_load
    spec = load('config/diverge_closure.yaml')[0]
    before = source_identity(spec); protocol_before = own_source(proposal_load('config/diverge_confirmatory.yaml'))
    folder = ROOT/'docs/verification'; folder.mkdir(parents=True, exist_ok=True)
    log = folder/'diverge_external_local.txt'; started = time.perf_counter()
    with log.open('w', encoding='utf-8') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        result = unittest.TextTestRunner(stream=stream, verbosity=2, failfast=True).run(
            unittest.defaultTestLoader.loadTestsFromName('test_diverge_external'))
    log.write_bytes(log.read_bytes().replace(b'\r\n', b'\n'))
    import test_diverge_external as tests
    unchanged = source_identity(spec) == before and own_source(proposal_load('config/diverge_confirmatory.yaml')) == protocol_before
    record = {**expected, 'actual_optimizer_steps': tests.ACTUAL_OPTIMIZER_STEPS,
        'LOCAL_EXTERNAL_IMPLEMENTATION_READY': result.wasSuccessful() and unchanged and tests.ACTUAL_OPTIMIZER_STEPS == 3,
        'REMOTE_EXPERIMENT_VERIFIED': False, 'real_MM_HEALTH_execution_performed': False,
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'historical_and_protocol_sources_unchanged': unchanged, 'elapsed_seconds': time.perf_counter()-started,
        'mocked_50_model_metadata_is_experimental_evidence': False,
        'remote_pending': ['actual data/source/group membership audit', 'concrete training budget approval',
            'CUDA/cache/storage preflight', '50 fresh target-benchmark trainings',
            'selection matching and current FP64 qualification', 'separate official test approval',
            'complete test inference/raw verification/reporting']}
    (folder/'diverge_external_local.json').write_bytes((json.dumps(record, indent=2)+'\n').encode('utf-8'))
    print(json.dumps(record, indent=2), flush=True)
    if not record['LOCAL_EXTERNAL_IMPLEMENTATION_READY']: print(log.read_text(encoding='utf-8')[-6000:])
    return 0 if record['LOCAL_EXTERNAL_IMPLEMENTATION_READY'] else 1


if __name__ == '__main__': raise SystemExit(main())
