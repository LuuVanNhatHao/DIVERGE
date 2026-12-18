"""Tiny bounded problems and two-sample tensors; no real experiment or optimizer updates."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.diverge_core.common import ROOT, read_sealed, sealed, write_json
from diverge_external import matching as m, matching_runtime as runtime, protocol as p

OPTIONS = {'matching_relative_tolerance': .1, 'matching_absolute_floor': 1e-8,
    'matching_maximum_scale': 4., 'matching_iterations': 2}


def scalar(value): return {'logit_l2': {'mean': [float(value)]}}


class MatchingRepairTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'outputs/tmp_external_matching_repair'; parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=parent); self.folder = Path(self.tmp.name).resolve()
        if not self.folder.is_relative_to(parent.resolve()): raise ValueError('Fixture must remain on D:')

    def tearDown(self): self.tmp.cleanup()

    def test_01_original_failure_reproduced_and_guard_blocks_invalid_live_and_returned_scales(self):
        from diverge_v2 import matching as original
        measured = []
        def evaluate(x):
            if not np.isfinite(x).all() or (x < 0).any(): raise ValueError('Finite nonnegative scales required')
            self.assertLessEqual(float(np.max(x)), 4.); measured.append(x.copy()); return scalar(x[0])
        def probes(objective, start, **kwargs):
            objective(np.array([-1e-15]))
            self.assertTrue(np.isinf(objective(np.array([-1e-3]))))
            self.assertTrue(np.isinf(objective(np.array([np.nan]))))
            return SimpleNamespace(x=np.array([np.nan]), message='synthetic invalid proposal')
        with patch.object(original, 'minimize', side_effect=probes):
            with self.assertRaisesRegex(ValueError, 'Finite nonnegative'): original.fit_scales(evaluate, scalar(1), OPTIONS, role='development', dimensions=1)
        measured.clear()
        with patch.object(m, 'minimize', side_effect=probes): result = m.fit_scales(evaluate, scalar(1), OPTIONS, role='development', dimensions=1)
        self.assertTrue(result['qualified']); self.assertEqual(result['scales'], [1.])
        guard = result['optimizer_probe_guard']
        self.assertGreater(guard['roundoff_probes_projected'], 0)
        self.assertGreater(guard['nonfinite_probes_rejected'], 0)
        self.assertGreater(guard['out_of_bounds_probes_rejected'], 0)
        self.assertEqual(guard['invalid_solver_results_discarded'], 2)
        self.assertTrue(all(np.isfinite(x).all() and (x >= 0).all() and (x <= 4).all() for x in measured))

    def test_02_all_valid_interior_matching_results_equal_original(self):
        from diverge_v2 import matching as original
        def evaluate(x): return {'weight_mae': {'mean': list(x)}, 'anchor_l2': {'mean': list(2*x)}, 'logit_l2': {'mean': [float(sum(x))]}}
        target = evaluate(np.array([.25, .75]))
        def solved(objective, start, **kwargs):
            objective(start); objective(np.array([.25, .75]))
            return SimpleNamespace(x=np.array([.25, .75]), message='synthetic valid result')
        with patch.object(original, 'minimize', side_effect=solved): expected = original.fit_scales(evaluate, target, OPTIONS, role='development', dimensions=2)
        with patch.object(m, 'minimize', side_effect=solved): actual = m.fit_scales(evaluate, target, OPTIONS, role='development', dimensions=2)
        self.assertEqual({key: actual[key] for key in expected}, expected)

    def test_03_real_small_scipy_solve_and_infeasible_matching_keep_original_criteria(self):
        result = m.fit_scales(lambda x: scalar(x[0]), scalar(.6), OPTIONS, role='development', dimensions=1)
        self.assertTrue(result['qualified']); self.assertLessEqual(max(result['normalized_errors']), 1.)
        infeasible = m.fit_scales(lambda x: scalar(1.), scalar(3.), OPTIONS, role='development', dimensions=1)
        self.assertFalse(infeasible['qualified']); self.assertEqual(infeasible['status'], 'outside_tolerance')
        self.assertGreater(max(infeasible['normalized_errors']), 1.)
        with self.assertRaisesRegex(ValueError, 'development-only'): m.fit_scales(lambda x: scalar(1), scalar(1), OPTIONS, role='test', dimensions=1)
        with self.assertRaisesRegex(ValueError, 'measured displacement'):
            m.fit_scales(lambda x: scalar(float('nan')), scalar(1), OPTIONS, role='development', dimensions=1)

    def write_registry(self):
        descriptor = read_sealed(ROOT/'docs/verification/diverge_external_matching_patch.json')
        previous = descriptor['original_source']; root = self.folder
        request = sealed({'kind': 'mm_health_membership_resolution_request', 'execution_source': previous})
        consent = sealed({'kind': 'mm_health_membership_resolution_consent', 'request_sha256': request['sha256'],
            'approved': True, 'official_test_authorized': False})
        view = sealed({'kind': 'mm_health_approved_membership_view', 'request_sha256': request['sha256'], 'approval_sha256': consent['sha256']})
        for name, record in [('request', request), ('approval', consent), ('view', view)]: write_json(root/'data_resolution'/(name+'.json'), record)
        reg = sealed({'source': previous, 'specification': {'membership_resolution': 'fixture'}, 'roles_sha256': 'roles',
            'config_sha256': 'config', 'data_audit_sha256': 'audit', 'config': {'diagnostics': OPTIONS},
            'membership_resolution': {'request_sha256': request['sha256'], 'approval_sha256': consent['sha256'], 'view_sha256': view['sha256']}})
        write_json(root/'registration.json', reg)
        write_json(root/'training_approval.json', sealed({'request_sha256': reg['sha256'], 'approved': True,
            'kind': 'mm_health_external_training_consent', 'official_test_authorized': False}))
        write_json(root/'development/already_completed/receipt.json', sealed({'preserved': True}))
        return reg, descriptor

    def test_04_exact_source_continuation_preserves_native_and_dataset_approvals(self):
        reg, descriptor = self.write_registry(); before = {f: f.read_bytes() for f in self.folder.rglob('*') if f.is_file()}
        with self.assertRaises(FileNotFoundError): runtime.require(self.folder, reg['source'], p.source())
        value = runtime.require(self.folder, reg['source'], p.source(), create=True)
        self.assertEqual(value, runtime.require(self.folder, reg['source'], p.source()))
        self.assertTrue(value['matching_acceptance_criteria_unchanged'])
        self.assertEqual(before, {f: f.read_bytes() for f in before})
        changed = copy.deepcopy(p.source()); changed['files']['src/diverge_external/model.py'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'exceeds the exact'): runtime.require(self.folder, reg['source'], changed, create=True)
        self.assertEqual(descriptor['original_source'], reg['source'])

    def test_05_resume_only_posttraining_preserves_existing_outputs_and_never_trains_or_opens_test(self):
        from diverge_external import training, evaluation, numerics, reporting
        reg, _ = self.write_registry(); before = (self.folder/'development/already_completed/receipt.json').read_bytes()
        calls = []
        with patch.object(p, 'remote_only'), patch.object(p, 'load', return_value={}), patch.object(p, 'output', return_value=self.folder), \
             patch.object(p, 'registered'), patch.object(training, 'train') as train, \
             patch.object(training, 'verify_training', return_value={'models': [{}]*50}), \
             patch.object(evaluation, 'phase', side_effect=lambda path, role: calls.append(role)), \
             patch.object(numerics, 'verify', side_effect=lambda path: calls.append('numerics')), \
             patch.object(reporting, 'prepare_evaluation', return_value={'official_test_opened': False}):
            result = runtime.recover('fixture.yaml', reg['sha256']); train.assert_not_called()
        self.assertEqual(calls, ['development', 'numerics', 'validation_audit', 'validation'])
        self.assertFalse(result['training_rerun']); self.assertFalse(result['official_test_opened'])
        self.assertEqual(before, (self.folder/'development/already_completed/receipt.json').read_bytes())

    def test_06_two_sample_real_heads_accept_guarded_probes_with_native_state_and_prediction_parity(self):
        import torch
        from test_diverge_external import tiny, batch
        from diverge_external.cache import PanelCache
        from diverge_v2.canonical import state_hash, parity
        for arm in ('SCALAR', 'GATE'):
            cfg, base, model = tiny(arm); original = state_hash(model.state_dict())
            raw = batch(); loader = [{**raw, 'view': ['clean']*2}, {**raw, 'view': ['stress']*2}]
            cache = PanelCache(self.folder/arm, cfg, torch.device('cpu'))
            rows = cache.capture(model, loader, base, role='development', threshold=.5)
            dimensions = 1 if arm == 'SCALAR' else 2
            invalid = np.ones(dimensions); invalid[0] = -1e-15
            with self.assertRaisesRegex(ValueError, 'Finite nonnegative'): cache.distribution(model, invalid)
            target = cache.distribution(model, np.ones(dimensions))
            def probes(objective, start, **kwargs):
                objective(invalid)
                return SimpleNamespace(x=np.ones(dimensions), message='synthetic model probe')
            with patch.object(m, 'minimize', side_effect=probes):
                result = m.fit_scales(lambda x: cache.distribution(model, x), target, cfg['diagnostics'], role='development', dimensions=dimensions)
            matched = cache.rows(model, rows, .5, result['scales'], condition='matched')
            self.assertEqual(parity(rows, matched, cfg['phase_b']['parity'])['status'], 'passed')
            self.assertTrue(result['qualified']); self.assertEqual(state_hash(model.state_dict()), original)
            cache.clear()
