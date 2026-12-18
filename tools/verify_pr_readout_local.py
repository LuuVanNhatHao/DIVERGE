"""Minimal tensor/metadata checks for the same-checkpoint readout diagnostic."""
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
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    expected = {'synthetic_pairs': 2, 'maximum_batch_size': 2, 'optimizer_steps': 0,
        'real_dataset_samples': 0, 'pretrained_weights_loaded': False}
    if read_yaml(project_path(parser.parse_args(argv).yaml_file)) != expected: raise ValueError('Use the bounded readout verifier')
    before = p.source(); patch = read_sealed(ROOT/'docs/verification/diverge_external_matching_patch.json')
    if before != patch['execution_source']: raise ValueError('The frozen cohort source must remain byte-identical')
    folder = ROOT/'docs/verification'; log = folder/'diverge_pr_readout_local.txt'; started = time.perf_counter()
    with log.open('w', encoding='utf-8') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_diverge_pr_readout'))
    log.write_bytes(log.read_bytes().replace(b'\r\n', b'\n'))
    import test_diverge_external as external
    unchanged = p.source() == before
    record = {**expected, 'LOCAL_READOUT_DIAGNOSTIC_READY': result.wasSuccessful() and unchanged and external.ACTUAL_OPTIMIZER_STEPS == 0,
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'actual_optimizer_steps': external.ACTUAL_OPTIMIZER_STEPS, 'frozen_cohort_execution_source_unchanged': unchanged,
        'REMOTE_READOUT_DIAGNOSTIC_COMPLETE': False, 'REMOTE_EXPERIMENT_VERIFIED': False,
        'mocked_five_checkpoint_metadata_is_experimental_evidence': False, 'elapsed_seconds': time.perf_counter()-started,
        'command': 'python tools/verify_pr_readout_local.py config/diverge_pr_readout_local.yaml'}
    (folder/'diverge_pr_readout_local.json').write_bytes((json.dumps(record, indent=2)+'\n').encode('utf-8'))
    print(json.dumps(record, indent=2), flush=True)
    if not record['LOCAL_READOUT_DIAGNOSTIC_READY']: print(log.read_text(encoding='utf-8')[-8000:])
    return 0 if record['LOCAL_READOUT_DIAGNOSTIC_READY'] else 1


if __name__ == '__main__': raise SystemExit(main())
