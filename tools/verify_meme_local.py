"""Bounded local integration checks; never opens a real benchmark or model cache."""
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
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[name] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    args = parser.parse_args(argv)
    from tools.diverge_core.common import read_yaml, project_path, write_json
    expected = {'synthetic_pairs': 2, 'maximum_fixture_records': 8, 'maximum_batch_size': 2,
        'maximum_optimizer_steps': 1, 'real_dataset_samples': 0, 'pretrained_weights_loaded': False}
    if read_yaml(project_path(args.yaml_file)) != expected: raise ValueError('Use the exact bounded local verification YAML')
    from diverge_meme.protocol import source
    before = source(); started = time.perf_counter()
    log = ROOT/'docs/verification/diverge_meme_local.txt'; log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w', encoding='utf8') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        suite = unittest.defaultTestLoader.loadTestsFromNames([
            'test_diverge_meme', 'test_data_acquisition', 'test_meme_acquisition_nested'])
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    log.write_bytes(log.read_bytes().replace(b'\r\n', b'\n'))
    import test_diverge_meme as tests
    after = source(); ready = result.wasSuccessful() and before == after and tests.ACTUAL_OPTIMIZER_STEPS == 1
    record = {'LOCAL_IMPLEMENTATION_READY': ready, 'REMOTE_EXPERIMENT_VERIFIED': False,
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        **expected, 'actual_optimizer_steps': tests.ACTUAL_OPTIMIZER_STEPS,
        'source_unchanged_during_tests': before == after, 'source': after,
        'elapsed_seconds': time.perf_counter()-started, 'mocked_pipeline_is_remote_evidence': False,
        'remote_pending': ['Drive archive acquisition/extraction', 'full original split and group audits',
            'real CUDA memory calibration and 30 fresh external models', 'real bundle parity and FP64 references',
            'explicit test consents, real test predictions and results exports', 'official MAMI gold provenance review']}
    receipt = ROOT/'docs/verification/diverge_meme_local.json'
    write_json(receipt, record)
    receipt.write_bytes(receipt.read_bytes().replace(b'\r\n', b'\n'))
    print(json.dumps({k: v for k, v in record.items() if k != 'source'}, ensure_ascii=False, indent=2))
    if not ready: print(log.read_text(encoding='utf8')[-24000:])
    return 0 if ready else 1


if __name__ == '__main__': raise SystemExit(main())
