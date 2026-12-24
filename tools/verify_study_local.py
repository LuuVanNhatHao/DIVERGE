"""Verify the study workflows with small synthetic fixtures."""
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
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    from diverge.records import file_hash, sealed, write_json
    from diverge import correction_protocol, protocol
    expected = {'synthetic_pairs': 2, 'maximum_fixture_records': 8, 'maximum_batch_size': 2,
        'maximum_optimizer_steps': 2, 'tiny_fp64_cases': 2, 'real_dataset_samples': 0,
        'pretrained_weights_loaded': False}
    sources = {'mechanistic': protocol.source_identity()['sha256'],
               'final_validation': protocol.source_identity()['sha256'], 'e3': protocol.source_identity()['sha256'],
               'e3_development': file_hash(ROOT/'tools/e3_development.py'),
               'correction': correction_protocol.source_identity()['sha256']}
    folder = ROOT/'outputs/verification'
    folder.mkdir(parents=True, exist_ok=True)
    log = folder/'study_local.txt'
    import torch
    import test_diverge_study

    suite = unittest.defaultTestLoader.loadTestsFromNames([
        'test_diverge_study',
        'test_diverge_correction',
        'test_final_validation',
        'test_rank_validation',
        'test_e3_development',
        'test_study_panels',
        'test_cache_pretrained',
        'test_mami_external',
        'test_study_runtime.DependencyImportTests',
        'test_study_stages.StageRepairTests.test_registration_requires_the_exact_execution_source',
    ])
    updates = {'total': 0}
    original_step = torch.optim.AdamW.step

    def bounded_step(optimizer, *arguments, **options):
        if updates['total'] >= expected['maximum_optimizer_steps']:
            raise RuntimeError('Local optimizer-step budget exhausted before update')
        result = original_step(optimizer, *arguments, **options)
        updates['total'] += 1
        return result
    with log.open('w', encoding='utf-8') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream), \
            patch('huggingface_hub.snapshot_download', side_effect=AssertionError('No downloads in local tests')), \
            patch('huggingface_hub.hf_hub_download', side_effect=AssertionError('No downloads in local tests')), \
            patch('torch.optim.AdamW.step', new=bounded_step):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    ready = (result.wasSuccessful() and not result.skipped and updates['total'] == 2
             and test_diverge_study.TINY_FP64_CASES == 2 and sources == {
                 'mechanistic': protocol.source_identity()['sha256'],
                 'final_validation': protocol.source_identity()['sha256'],
                 'e3': protocol.source_identity()['sha256'],
                 'e3_development': file_hash(ROOT/'tools/e3_development.py'),
                 'correction': correction_protocol.source_identity()['sha256'],
             })
    record = sealed({'status': 'passed' if ready else 'failed', 'LOCAL_IMPLEMENTATION_READY': ready,
        'REMOTE_EXPERIMENT_VERIFIED': False, 'sources': sources,
        'local_budget': expected, 'actual_optimizer_steps': updates['total'],
        'optimizer_step_budget_enforced_before_update': True,
        'actual_tiny_fp64_cases': test_diverge_study.TINY_FP64_CASES, 'tests_run': result.testsRun,
        'failures': len(result.failures), 'errors': len(result.errors),
        'scope': 'synthetic fixtures, checkpoint and policy reuse, configuration and artifact validation'})
    evidence = ROOT/'docs/verification/study_local.json' if ready else folder/'study_local.json'
    write_json(evidence, record)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if not ready:
        print(log.read_text(encoding='utf-8')[-18000:])
    return 0 if ready else 1


if __name__ == '__main__':
    raise SystemExit(main())
