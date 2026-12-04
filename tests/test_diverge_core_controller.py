"""Controller boundary simulations: 35 dispatch keys, ZERO training executions.

Temporary authorization/state fixtures exercise recovery only. Source jobs and
raw-evidence verification are test-injected; no model/result receipt is made.
"""
from __future__ import annotations

import contextlib
import copy
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tools')]

from diverge_core import controller
from diverge_core.common import write_json, read_sealed, sealed
from diverge_core.registry import load_settings, register


class CoreControllerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.core-controller-', dir=ROOT / 'outputs')
        self.addCleanup(self.temporary.cleanup);self.root = Path(self.temporary.name)
        self.settings, self.reference = load_settings('config/diverge_core_validation.yaml')
        self.settings.update(output_dir=str(self.root / 'cohort'), report_dir=str(self.root / 'reports'),
                             historical_root=str(self.root / 'old'))
        self.settings['source']['cache_dir'] = str(self.root / 'code')
        self.reference['logging']['tqdm'] = False

    def test_P22_storage_estimate_uses_measured_bytes_without_inventing_profiles(self):
        result = controller.retention_estimate(100, 10, [], 35)
        self.assertEqual(result['status'], 'unknown_no_verified_checkpoint_size')
        self.assertIsNone(result['estimated_additional_bytes'])
        result = controller.retention_estimate(100, 10, [2, 3], 35)
        self.assertEqual(result['estimated_additional_bytes'], 115)
        self.assertFalse(result['passed'])
        self.assertTrue(controller.retention_estimate(120, 10, [2, 3], 35)['passed'])
        # At the reported failure, Full seed 7 is complete. Retaining every
        # remaining best blocks, while four future Full references fit.
        self.assertFalse(controller.retention_estimate(80, 24, [3], 34)['passed'])
        remaining = [row for row in controller.register(self.settings, self.reference)['runs']
                     if row['run_id'] != 'full__seed_7']
        kept = sum(row['training_variant'] in self.settings['storage']['keep_best_variants'] for row in remaining)
        self.assertEqual(kept, 4)
        result = controller.retention_estimate(80, 24, [3], kept)
        self.assertTrue(result['passed'])
        self.assertEqual(result['estimated_additional_bytes'], 36)

    def test_P22_blocked_preflight_has_exact_disjoint_counts_and_no_dispatch(self):
        def boundary(settings, reference, operation, **kwargs):
            if operation == 'describe':
                return {'configurations': [{}] * 35, 'training_dispatched': 0}
            self.assertEqual(operation, 'preflight')
            return {'status': 'BLOCKED', 'environment': {'problems': ['test-only unavailable CUDA']}}
        with patch.object(controller, 'prepare_source', return_value={'sha256': 'synthetic_boundary'}), \
             patch.object(controller, 'invoke', side_effect=boundary), \
             patch.object(controller, 'disk_status', return_value={'passed': True}), \
             contextlib.redirect_stdout(io.StringIO()):
            result = controller._preflight(self.settings, self.reference)
        self.assertEqual(result['status'], 'BLOCKED')
        self.assertEqual(result['blocked'], 35)
        self.assertEqual(result['pending_new'] + result['verified_reuse'], 0)
        self.assertEqual(result['training_dispatched'], 0)
        self.assertFalse((self.root / 'cohort/runs').exists())

    def test_P01_P02_P10_P11_only_35_keys_report_recovery_and_dependency_failure(self):
        with contextlib.redirect_stdout(io.StringIO()):
            plan = register(self.settings, self.reference)
        root = Path(self.settings['output_dir'])
        origins = {row['run_id']: {'kind': 'new', 'suite_root': str(root), 'run_id': row['run_id'],
                                  'reuse_status': 'test_boundary_only'} for row in plan['runs']}
        # This is an isolated control-flow fixture, NOT an issued preflight.
        write_json(root / 'preflight.json', sealed({'status': 'PRODUCTION_PREFLIGHT_PASSED',
                   'evidence_status': 'synthetic_test_boundary_only'}))
        write_json(root / 'evidence_origins.json', sealed({'cohort_sha256': plan['sha256'], 'origins': origins}))
        completed = {};events = [];fail = [True]
        preflight = {'status': 'PRODUCTION_PREFLIGHT_PASSED', 'numerical_source': {'sha256': 'synthetic_test'}, 'data': {}}
        def read_boundary(*args):
            inventory = [{**row, 'origin': 'new', 'status': 'completed_verified' if row['run_id'] in completed else 'pending'} for row in plan['runs']]
            return {('mirage_news', row['training_variant'], row['seed']): completed[row['run_id']]
                    for row in plan['runs'] if row['run_id'] in completed}, inventory, {}
        def invoke_boundary(settings, reference, operation, **kwargs):
            name = Path(kwargs['configuration_path']).stem
            events.append((operation, name))
            if operation == 'train' and fail[0]:
                raise OSError('Test-only interrupted Full, no optimizer was invoked')
            return {'execution_receipt': 'synthetic_test_boundary_only'}
        def verify_boundary(origin, target, *args):
            variant, seed = target['project']['variant'], target['project']['seed']
            sample_rows = {split: [{'split': split, 'id': split, 'target': '0', 'group_pair_sha256': split}]
                           for split in self.reference['data']['test_splits']}
            run = {'root': root / 'runs' / origin['run_id'], 'definition': {'run_id': origin['run_id']},
                   'identity': {'dataset': 'mirage_news', 'data_protocol': 'official', 'label_mapping': 'test_boundary',
                                'source_sha256': 'synthetic_test', 'checkpoint_sha256': 'test_boundary'},
                   'manifest': {'train_validation_fingerprints': {}, 'test_fingerprints': {}},
                   'predictions': sample_rows, 'origin': {'receipt_sha256': 'synthetic_test_boundary_only'}}
            completed[origin['run_id']] = run
            return run
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(controller, '_preflight', return_value=preflight))
            stack.enter_context(patch.object(controller, 'load_evidence', side_effect=read_boundary))
            stack.enter_context(patch.object(controller, 'invoke', side_effect=invoke_boundary))
            stack.enter_context(patch.object(controller, 'verify_physical', side_effect=verify_boundary))
            stack.enter_context(patch.object(controller, '_commit_verification', return_value={'synthetic_test_boundary_only': True}))
            stack.enter_context(patch.object(controller, 'disk_status', return_value={
                'passed': True, 'free_bytes': 10**18, 'minimum_free_bytes': 1}))
            stack.enter_context(patch('bmrga.experiments.diverge.run_suite', side_effect=AssertionError('Stock all-plan dispatch forbidden')))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            with self.assertRaisesRegex(OSError, 'interrupted Full'):
                controller.execute(self.settings, self.reference)
            state = read_sealed(root / 'core_state.json')['runs']
            self.assertEqual(state['full__seed_7']['status'], 'failed')
            self.assertEqual(state['direct_logit__seed_7']['status'], 'blocked_dependency')
            self.assertEqual(state['displacement_matched_gating__seed_7']['status'], 'blocked_dependency')
            self.assertEqual(events, [('train', 'full__seed_7')])
            fail[0] = False;events.clear()
            with patch.object(controller, 'export_report', side_effect=OSError('Test-only report failure')):
                with self.assertRaisesRegex(OSError, 'report failure'):
                    controller.execute(self.settings, self.reference)
            trained = [name for operation, name in events if operation == 'train']
            self.assertEqual(len(trained), 35)
            self.assertEqual(set(trained), set(origins))
            for seed in (7, 13, 42, 44, 46):
                self.assertLess(trained.index(f'full__seed_{seed}'), trained.index(f'direct_logit__seed_{seed}'))
                self.assertLess(trained.index(f'full__seed_{seed}'), trained.index(f'displacement_matched_gating__seed_{seed}'))
            events.clear()
            with patch.object(controller, 'export_report', return_value={'status': 'synthetic_test_boundary_only'}):
                controller.execute(self.settings, self.reference)
            self.assertFalse(any(operation == 'train' for operation, name in events))
            self.assertTrue(all(row['status'] == 'completed_verified' for row in read_sealed(root / 'core_state.json')['runs'].values()))
        self.assertFalse((root / 'runs').exists())


if __name__ == '__main__':
    unittest.main()
