"""Bounded PTS-1 fixtures: no real dataset, pretrained weights or remote runs."""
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
for name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'


def main(argv=None):
    import yaml
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    args = parser.parse_args(argv); path = Path(args.yaml_file)
    path = path if path.is_absolute() else ROOT/path
    expected = {'synthetic_pairs': 2, 'maximum_batch_size': 2, 'maximum_optimizer_steps': 3,
                'real_dataset_samples': 0, 'pretrained_weights_loaded': False}
    if yaml.safe_load(path.read_text(encoding='utf-8')) != expected:
        raise ValueError('Use the exact bounded PTS-1 local verification configuration')
    from diverge_pts1.protocol import source_identity, load
    from diverge_v2.provenance import digest
    spec, _, _, _ = load('config/diverge_pts1.yaml')
    before = source_identity(spec); started = time.perf_counter()
    folder = ROOT/'docs/verification'; folder.mkdir(parents=True, exist_ok=True)
    log = folder/'diverge_pts1_local.txt'
    with log.open('w', encoding='utf-8') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        suite = unittest.defaultTestLoader.loadTestsFromName('test_diverge_pts1')
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    log.write_bytes(log.read_bytes().replace(b'\r\n', b'\n'))
    import test_diverge_pts1 as tests
    steps = tests.ACTUAL_OPTIMIZER_STEPS
    after = source_identity(spec)
    ready = result.wasSuccessful() and before == after and steps == 3
    record = {'LOCAL_IMPLEMENTATION_READY': ready, 'REMOTE_PTS1_EXECUTION_COMPLETE': False,
        'REMOTE_EXPERIMENT_VERIFIED': False, 'tests_run': result.testsRun,
        'failures': len(result.failures), 'errors': len(result.errors), **expected,
        'actual_optimizer_steps': steps, 'synthetic_metadata_rows': 8,
        'source_unchanged_during_tests': before == after, 'source': after,
        'source_sha256': digest(after), 'elapsed_seconds': time.perf_counter()-started,
        'mocked_pipeline_is_remote_evidence': False,
        'remote_pending': ['real CUDA/cache/storage preflight', 'new group-disjoint role allocation',
            'two real shared warmups and four paired joint continuations',
            'canonical parity on real encoders', 'actual selection/audit outputs and FP64 references',
            'real checkpoint retirement and complete results export'],
        'phase_c_authorized': False}
    (folder/'diverge_pts1_local.json').write_bytes((json.dumps(record, indent=2)+'\n').encode('utf-8'))
    print(json.dumps({k: v for k, v in record.items() if k != 'source'}, indent=2))
    if not ready:
        print(log.read_text(encoding='utf-8')[-18000:])
    return 0 if ready else 1


if __name__ == '__main__':
    raise SystemExit(main())
