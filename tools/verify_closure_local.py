"""Bounded synthetic checks for A/B; no historical prediction replay or real encoders."""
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
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[name] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'


def main(argv=None):
    import yaml
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    path = Path(parser.parse_args(argv).yaml_file); path = path if path.is_absolute() else ROOT/path
    expected = {'synthetic_pairs': 2, 'maximum_batch_size': 2, 'maximum_optimizer_steps': 3,
                'real_dataset_samples': 0, 'pretrained_weights_loaded': False}
    if yaml.safe_load(path.read_text()) != expected: raise ValueError('Use the exact bounded A/B fixture configuration')
    from diverge_closure.protocol import load, source_identity
    from diverge_v2.provenance import digest
    spec, _, _, _ = load('config/diverge_closure.yaml'); before = source_identity(spec)
    start = time.perf_counter(); folder = ROOT/'docs/verification'; folder.mkdir(parents=True, exist_ok=True)
    log = folder/'diverge_closure_local.txt'
    with log.open('w', encoding='utf-8') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromName('test_diverge_closure'))
    log.write_bytes(log.read_bytes().replace(b'\r\n', b'\n'))
    import test_diverge_closure as tests
    after = source_identity(spec); steps = tests.ACTUAL_OPTIMIZER_STEPS
    ready = result.wasSuccessful() and before == after and steps == 3
    record = {'LOCAL_IMPLEMENTATION_READY': ready, 'REMOTE_AUDIT_A_COMPLETE': False,
        'REMOTE_CONTROLLED_B_COMPLETE': False, 'REMOTE_EXPERIMENT_VERIFIED': False,
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        **expected, 'actual_optimizer_steps': steps, 'source_unchanged': before == after,
        'source': after, 'source_sha256': digest(after), 'elapsed_seconds': time.perf_counter()-start,
        'mocked_lifecycle_is_remote_evidence': False,
        'remote_pending': ['A six real bundle replays and geometric parameter audit',
            'authentic PR source reuse qualification', '23 fresh researcher-executed controlled trainings',
            'selection-only magnitude matching; native/matched canonical parity',
            'fresh FP64 references and complete raw-output verification', 'explicit final recipe approval'],
        'phase_c_authorized': False}
    (folder/'diverge_closure_local.json').write_bytes((json.dumps(record, indent=2)+'\n').encode())
    print(json.dumps({k: v for k, v in record.items() if k != 'source'}, indent=2))
    if not ready: print(log.read_text(encoding='utf-8')[-18000:])
    return 0 if ready else 1


if __name__ == '__main__': raise SystemExit(main())
