"""One completed-run fixture, two tensor pairs, zero optimizer steps."""
import copy
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from diverge_v2_helpers import ROOT, configuration, encoders, batch
from diverge_direction.protocol import arms
from diverge_pts1.model import PilotModel
from diverge_v2.provenance import sealed, write_json, file_hash, read_sealed
from tools import meme_run_test as q


def rows():
    return [{'id': str(i), 'view': 'clean', 'role': 'test_unseen', 'target': i,
        'prob_0': 1-v, 'prob_1': v, 'base_prob_0': 1-b, 'base_prob_1': b,
        'threshold': .5, 'prediction': i, 'input_sha256': str(i)}
        for i, (v, b) in enumerate(((.2, .3), (.8, .7)))]


class EarlyRunTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        parent = ROOT/'outputs/tmp_meme_early'; parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent); self.root = Path(self.temp.name).resolve()
        if not self.root.is_relative_to(parent.resolve()): raise ValueError('Unsafe fixture cleanup root')
        self.addCleanup(self.temp.cleanup)
        self.folder = self.root/'early_test_PR_seed7_v1'
        self.job = {'action': 'prepare', 'specification': 'config/diverge_meme_hateful_memes.yaml', 'run_id': q.RUN}
        self.spec = {'dataset': 'hateful_memes', 'test_splits': ['test_unseen', 'test_seen'],
            'numerical_samples_per_geometry_model': 16, 'labels': ['not_hateful', 'hateful']}
        self.item = {'run_id': q.RUN, 'arm': 'PR', 'seed': 7, 'variant': {}}
        self.reg = {'sha256': 'fixture-registry', 'runs': [self.item]}
        self.values = (self.spec, {}, {}, {}, self.reg)
        self.complete = {'sha256': 'completion', 'qualified_transfer': True,
            'binding': 'binding', 'state_sha256': 'state', 'files': {'development_predictions.csv': 'predictions'}}
        self.meta = {'sha256': 'bundle', 'threshold': .5, 'binding': 'binding', 'state_sha256': 'state',
            'development_predictions_sha256': 'predictions',
            'auxiliary': {'qualified_transfer': True, 'local_class': [{'qualified': True}, {'qualified': True}]}}
        self.numerical = sealed({'cases': 16, 'required_cases': 16, 'bundle_metadata_sha256': 'bundle',
            'derivative_failures': 0, 'negative_objective_gaps': 0, 'unqualified_references_preserved': 1})

    def context(self): return self.values, self.item, self.complete, self.meta, self.folder

    def test_01_cohort_source_is_byte_identical_and_only_first_run_configured(self):
        recorded = json.loads((ROOT/'docs/verification/diverge_meme_local.json').read_text())
        self.assertEqual(q.p.source(), recorded['source'])
        for name in ('inspect', 'prepare', 'evaluate'):
            job = q.load_job('config/meme_run_test_'+name+'.yaml')
            self.assertEqual(job['run_id'], 'PR__seed_7')
        bad = self.root/'bad.yaml'; bad.write_text('action: evaluate\nspecification: config/diverge_meme_hateful_memes.yaml\nrun_id: AFFINE__seed_7\n')
        with self.assertRaises(ValueError): q.load_job(str(bad))

    def test_02_prepare_has_separate_scope_and_never_opens_test(self):
        with patch.object(q, 'context', return_value=self.context()), \
                patch.object(q.data, 'validate_prepared', return_value={}), \
                patch.object(q, 'numerical_check', return_value=self.numerical), \
                patch.object(q.p, 'request', side_effect=AssertionError('Never replace original cohort approval')), \
                patch.object(q.data, 'prepared_rows', side_effect=AssertionError('No test before approval')):
            result = q.prepare(self.job)
        request = read_sealed(self.folder/'request.json')
        self.assertFalse(result['test_opened']); self.assertEqual(request['scope']['split'], 'test_unseen')
        self.assertEqual(request['scope']['models'], 1); self.assertEqual(request['scope']['threshold'], .5)
        self.assertTrue(request['scope']['full_cohort_gate_unchanged'])
        self.assertFalse(request['scope']['full_cohort_verification_substituted'])
        self.assertFalse(q.read_yaml(self.folder/'approve.yaml')['accept'])
        self.assertFalse((self.root/'approval_evaluation.json').exists())

    def test_03_active_calibration_and_numerical_gates_cannot_be_relaxed(self):
        with self.assertRaisesRegex(ValueError, 'calibration'):
            q.qualified({**self.complete, 'qualified_transfer': False}, self.meta)
        for patch_values in ({'cases': 15}, {'derivative_failures': 1}, {'negative_objective_gaps': 1}, {'bundle_metadata_sha256': 'another'}):
            with self.subTest(patch_values=patch_values), self.assertRaisesRegex(ValueError, 'mandatory'):
                q.numerical_gate({**self.numerical, **patch_values}, self.spec, self.meta)
        q.numerical_gate(self.numerical, self.spec, self.meta)

    def test_04_missing_approval_blocks_test_before_processors_or_model(self):
        request = {'sha256': 'request', 'scope': {}}
        with patch.object(q, 'current_request', return_value=(*self.context(), request)), \
                patch('bmrga.models.encoders.load_processors', side_effect=AssertionError('No test processors')), \
                patch.object(q.t, 'loaded', side_effect=AssertionError('No test model')):
            with self.assertRaises(FileNotFoundError): q.evaluate(self.job)
        self.assertFalse((self.folder/'test_access_started.json').exists())

    def test_05_two_row_test_uses_frozen_threshold_and_resumes_without_inference(self):
        self.folder.mkdir(); write_json(self.folder/'approval.json', sealed({'accepted': True, 'request_sha256': 'request'}))
        cfg, base = configuration(); self.values = (self.spec, cfg, base, {}, self.reg)
        request = {'sha256': 'request', 'scope': {'test_status': 'early_single_run_diagnostic'}}
        class Model:
            def state_dict(self): return {'fixture': torch.tensor([1.])}
        @contextmanager
        def loaded(*args): yield Model(), base, torch.device('cpu'), self.meta
        original = [{'id': str(i), 'label': i, 'text': 'fixture', 'image_path': 'unused'} for i in range(2)]
        with patch.object(q, 'current_request', return_value=(*self.context(), request)), \
                patch.object(q.data, 'validate_prepared', return_value={}), \
                patch('bmrga.models.encoders.load_processors', return_value=(None, None)), \
                patch.object(q.data, 'prepared_rows', return_value=original), \
                patch.object(q.t, 'loaded', side_effect=loaded), \
                patch('diverge_v2.data.role_loader', return_value=[]), \
                patch('diverge_v2.canonical.capture', return_value=rows()) as capture:
            result = q.evaluate(self.job)
            self.assertEqual(capture.call_args.kwargs['threshold'], .5)
            self.assertEqual(capture.call_args.kwargs['role'], 'test_unseen')
        self.assertEqual(result['samples'], 2); self.assertFalse(result['full_cohort_verified'])
        self.assertFalse(result['REMOTE_EXPERIMENT_VERIFIED']); self.assertFalse(result['test_fitting'])
        self.assertEqual(result['readouts']['PR_adapted']['formatted']['AUROC'], '100,00%')
        self.assertTrue((self.folder/'test_access_started.json').exists())
        with patch.object(q, 'current_request', return_value=(*self.context(), request)), \
                patch('bmrga.models.encoders.load_processors', side_effect=AssertionError('Do not rerun test')):
            self.assertEqual(q.evaluate(self.job), result)

    def test_06_completion_is_required_after_all_three_stages(self):
        with patch.object(q.p, 'registered', return_value=self.values), \
                patch.object(q.t, 'run_root', return_value=self.root), patch.object(q.t, 'verify_run', return_value=None):
            with self.assertRaisesRegex(ValueError, 'base, evidence AND joint'): q.context(self.job)

    def test_07_exact_named_approval_is_required(self):
        request = {'sha256': 'request', 'kind': 'single_completed_run_early_test'}
        job = {**self.job, 'action': 'approve', 'accept': False, 'request_sha256': 'request',
               'researcher': 'fixture-only', 'rationale': 'Synthetic early-scope test'}
        with patch.object(q, 'current_request', return_value=(*self.context(), request)):
            with self.assertRaisesRegex(ValueError, 'Explicit'): q.approve(job)
            job['accept'] = True; q.approve(job)
            self.assertTrue(read_sealed(self.folder/'approval.json')['accepted'])
            job['request_sha256'] = 'wrong'
            with self.assertRaisesRegex(ValueError, 'Explicit'): q.approve(job)

    def test_08_two_tiny_reference_problems_use_existing_derivative_criteria(self):
        cfg, base = configuration(); cfg = copy.deepcopy(cfg)
        cfg['phase_b'] = q.p.context('config/diverge_meme_hateful_memes.yaml')[1]['phase_b']
        spec = {**self.spec, 'numerical_samples_per_geometry_model': 2}
        values = (spec, cfg, base, {}, self.reg); raw = batch()
        class Panel:
            split = 'train'; role = 'development'; rows = [{'id': raw['id'][i], 'label': i} for i in range(2)]
            def __len__(self): return 2
            def __getitem__(self, index): return self.get_item(index)
            def get_item(self, index, **kwargs): return {k: v[index] for k, v in raw.items()}
        @contextmanager
        def loaded(*args):
            model = PilotModel(cfg, base, arms(cfg)['D8'], encoders=encoders(base)); model.configure_support([1, 1])
            for key in ('car_available', 'utility_available', 'class_available'): getattr(model.calibration, key).fill_(True)
            model.configure_stage('joint'); yield model, base, torch.device('cpu'), self.meta
        with patch.object(q.data, 'roles', return_value=({'development': Panel()}, {})), \
                patch.object(q.t, 'loaded', side_effect=loaded):
            proof = q.numerical_check(values, self.item, self.folder/'numerics')
        self.assertEqual(proof['cases'], 2); self.assertEqual(proof['derivative_failures'], 0)
        self.assertFalse(proof['test_used']); self.assertEqual(proof['derivative_settings'], cfg['phase_b']['verification'])

    def test_09_threshold_or_helper_source_changes_invalidate_early_request(self):
        self.folder.mkdir()
        request = sealed({'kind': 'single_completed_run_early_test',
            'scope': q.scope(self.values, self.complete, self.meta, self.numerical)})
        write_json(self.folder/'request.json', request)
        with patch.object(q, 'context', return_value=self.context()), patch.object(q, 'receipt', return_value=self.numerical):
            q.current_request(self.job)
            self.meta['threshold'] = .6
            with self.assertRaisesRegex(ValueError, 'no longer matches'): q.current_request(self.job)
            self.meta['threshold'] = .5
            with patch.object(q, 'helper_source', return_value={'sha256': 'changed-helper'}):
                with self.assertRaisesRegex(ValueError, 'no longer matches'): q.current_request(self.job)


if __name__ == '__main__': unittest.main()
