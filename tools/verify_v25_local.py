"""Bounded local verification: two synthetic tensor pairs, two optimizer steps."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'tests')]
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    args = parser.parse_args(argv)
    from tools.diverge_core.common import project_path, read_yaml, sealed, write_json
    from diverge_v25 import protocol
    from diverge_v2.provenance import source_manifest
    from diverge_meme.protocol import source as meme_source
    expected = {'synthetic_pairs': 2, 'maximum_fixture_records': 8, 'maximum_batch_size': 2,
        'maximum_optimizer_steps': 2, 'tiny_fp64_cases': 2, 'real_dataset_samples': 0,
        'pretrained_weights_loaded': False}
    if read_yaml(project_path(args.yaml_file)) != expected:
        raise ValueError('Use the exact bounded V2.5 local test YAML')
    before, meme_before = source_manifest()['training_sha256'], meme_source()
    folder = ROOT/'docs/verification'; folder.mkdir(parents=True, exist_ok=True)
    log = folder/'v25_local.txt'
    import torch
    updates = {'total': 0}
    original_step = torch.optim.AdamW.step
    def bounded_step(optimizer, *arguments, **options):
        if updates['total'] >= expected['maximum_optimizer_steps']:
            raise RuntimeError('Hard local V2.5 optimizer-step budget exhausted before update')
        result = original_step(optimizer, *arguments, **options)
        updates['total'] += 1
        return result
    with log.open('w', encoding='utf-8') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream), \
            patch('huggingface_hub.snapshot_download', side_effect=AssertionError('No downloads in local tests')), \
            patch('huggingface_hub.hf_hub_download', side_effect=AssertionError('No downloads in local tests')), \
            patch('torch.optim.AdamW.step', new=bounded_step):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_diverge_v25'))
    import test_diverge_v25 as tests
    ready = (result.wasSuccessful() and before == source_manifest()['training_sha256']
        and meme_before == meme_source() and updates['total'] == 2 and tests.TINY_FP64_CASES == 2)
    log.write_bytes(log.read_bytes().replace(b'\r\n', b'\n'))
    record = sealed({'status': 'passed' if ready else 'failed', 'LOCAL_IMPLEMENTATION_READY': ready,
        'REMOTE_EXPERIMENT_VERIFIED': False, 'source_sha256': protocol.source_identity()['sha256'],
        'local_budget': expected, 'actual_optimizer_steps': updates['total'],
        'optimizer_step_budget_enforced_before_update': True,
        'actual_tiny_fp64_cases': tests.TINY_FP64_CASES, 'tests_run': result.testsRun,
        'failures': len(result.failures), 'errors': len(result.errors),
        'parent_training_source_unchanged': before == source_manifest()['training_sha256'],
        'meme_cohort_source_unchanged': meme_before == meme_source(),
        'mocked_or_synthetic_tests_are_not_remote_experimental_evidence': True,
        'remote_pending': ['raw acquisition/preparation and membership review', 'pinned cache/CUDA preflight',
            '20 shared warmups and 120 final models', 'real reference/parity/auxiliary qualification',
            'locked-policy retrospective inference', 'full-cohort matching/statistics/report/export'],
        'log_file': str(log.relative_to(ROOT))})
    write_json(folder/'v25_local.json', record)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if not ready:
        print(log.read_text(encoding='utf-8')[-18000:])
    return 0 if ready else 1


if __name__ == '__main__':
    raise SystemExit(main())
