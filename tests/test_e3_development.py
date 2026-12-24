"""Small fixtures for the E3 stress lock, reporting and numerical retry."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from diverge.artifacts import seed_directory
from diverge.core import reference, verification
from diverge.datasets.roles import PairedViews
from diverge.records import ROOT, file_hash, read_sealed, sealed, write_immutable
from tools import e3_development as stress
from test_diverge_study import fake_rows


class DevelopmentReadout:
    def __init__(self, role, view):
        self.rows = [{**row, 'view': view, 'rank_group': 'G1', 'input_sha256': view+row['id']}
                     for row in fake_rows(role=role)[:2]]

    def group_indices(self, group):
        return [i for i, row in enumerate(self.rows) if row['rank_group'] == group]

    def render(self, arm, scale=1., indices=None):
        return self.rows if indices is None else [self.rows[i] for i in indices]


class StressTests(unittest.TestCase):
    def test_canonical_stress_changes_pixels_but_keeps_id_label_and_group(self):
        class Role:
            split, role = 'train', 'policy_selection'
            rows = [{'id': 'a'}, {'id': 'b'}]
            group_by_id = {'a': 'g0', 'b': 'g1'}

            def __len__(self):
                return len(self.rows)

            def get_item(self, index, image_transform=None):
                pixels = np.zeros((8, 8, 3), dtype=np.uint8)
                pixels[:, 4:] = 200
                image = Image.fromarray(pixels)
                if image_transform is not None:
                    image = image_transform(image)
                return {'id': self.rows[index]['id'], 'labels': index, 'pixel_values': torch.tensor(np.array(image))}

        cfg = {'degradation': {'stress_brightness': .15, 'stress_blur_radius': 1.}}
        clean = PairedViews(Role(), cfg, 12, 0, ['clean'])
        stressed = PairedViews(Role(), cfg, 12, 0, ['stress'])
        for index in range(2):
            a, b = clean[index], stressed[index]
            self.assertEqual([a[key] for key in ('id', 'labels', 'group_id')],
                             [b[key] for key in ('id', 'labels', 'group_id')])
            self.assertFalse(torch.equal(a['pixel_values'], b['pixel_values']))

    def test_seed_locks_selection_before_audit_and_keeps_undefined_ecr(self):
        unit = {'dataset': 'mirage_news', 'seed': 7, 'checkpoint_sha256': 'checkpoint', 'threshold': .5}
        reg = sealed({'matching_settings': {'primary_preservation': .98, 'relative_tolerance': .1,
            'quantiles': [.1, .25, .5, .75, .9], 'amplitudes': [0., 1.], 'absolute_floor': 1e-8},
            'units': [unit], 'clean_selection_locks': [{'selection_sha256': 'clean-proof'}],
            'tool_sha256': file_hash(Path(stress.__file__))})
        reference_case = {'id': '0', 'arm': 'rank1', 'qualified': True, 'negative_gap': False, 'derivatives_qualified': True}
        model = SimpleNamespace(cfg={})
        state = (model, {'data': {'labels': ['real', 'fake']}}, torch.device('cpu'), {})
        with TemporaryDirectory(dir=ROOT/'outputs') as temp:
            root = Path(temp)
            folder = seed_directory(root, unit['dataset'], unit['seed'])
            write_immutable(root/'registration.json', reg)

            def readouts(parent, registration, role, name, model_state, numerical=0):
                self.assertEqual((folder/'policy_lock.json').is_file(), name == 'validation_audit')
                return DevelopmentReadout(name, 'stress'), []

            with patch.object(stress, 'stress_readouts', side_effect=readouts), patch.object(
                    stress, 'read_clean_panel', side_effect=lambda path, proof, role: DevelopmentReadout(role, 'clean').rows), \
                    patch.object(stress, 'recheck_clean', return_value=[]), patch(
                        'diverge.rank_reporting.check_references', return_value=[reference_case]):
                proof = stress.stress_seed({'execution': {'numerical_samples': 2}}, reg, {}, unit,
                    dict.fromkeys(stress.ROLES), state, folder, Path(temp), {'sha256': 'clean-proof'})
            self.assertFalse(proof['test_inference_dispatched'])
            self.assertEqual(read_sealed(folder/'audit.json')['panel']['changed_inputs'], 2)
            lock = read_sealed(folder/'policy_lock.json')
            self.assertEqual(lock['coverage'][1]['base_wrong'], 0)
            self.assertFalse(lock['points']['G1']['rank1']['qualified'])
            self.assertEqual(lock['points']['G1']['rank1']['reason'], 'no_positive_preserving_common_dose')
            original = {'datasets': {unit['dataset']: {'reference_data_config': {'labels': ['real', 'fake']}}}}
            published = stress.publish_stress(root, reg, original)
            self.assertEqual(stress.verify_stress(root, reg), published)
            self.assertFalse(published['eligible_to_register_test_evaluation'])

    def test_reference_restart_uses_original_fp64_acceptance(self):
        settings = {'max_iterations': 8, 'gradient_tolerance': 1e-10, 'max_line_search': 8, 'residual_eta': 1.,
                    'qualification_tolerance': 1e-7, 'box_tolerance': 1e-8, 'objective_relative_tolerance': 1e-5}
        case = ('case', 'rank1', {'base': np.zeros((2, 1)), 'lower': np.array([[0.], [-1.]]),
                                  'upper': np.array([[0.], [1.]])}, np.zeros((2, 1)))
        initial = {'qualified': False, 'delta': np.array([[0.], [2e-7]]), 'scaled_residual': 2e-7}
        with patch.object(reference, 'solve_reference', return_value=initial), patch.object(
                reference, 'value_gradient', side_effect=lambda problem, x: (float(x@x)/2, x)), patch.object(
                verification, 'independent_derivatives', return_value={'derivatives_qualified': True}), patch(
                'scipy.optimize.minimize', return_value=SimpleNamespace(x=np.array([0., 2e-7]), success=True, message='fixture')) as solve:
            result = stress.refine_reference(case, {'reference': settings, 'checks': {'verification': {}}})
            self.assertTrue(result['library_success'])
            self.assertFalse(result['qualified'])
            self.assertEqual(solve.call_args.kwargs['options']['gtol'], settings['gradient_tolerance'])

    def test_gate_demands_both_roles_all_rank1_pairs_and_resolved_references(self):
        unit = {'dataset': 'fixture', 'seed': 7}
        coverage = [{**unit, 'rank_group': group, 'role': role, 'coverage_qualified': True}
                    for group in stress.GROUPS[1:] for role in stress.ROLES]
        matches = [{**unit, 'rank_group': group, 'control': 'rank1', 'qualified': True} for group in stress.GROUPS[1:]]
        numerical = [{'clean_unresolved': 0, 'stress_unresolved': 0, 'stress_critical': 0}]
        ready = stress.stress_gate([unit], coverage, matches, numerical)
        self.assertTrue(ready['eligible_to_register_test_evaluation'])
        self.assertFalse(ready['test_access_authorized'])
        self.assertFalse(stress.stress_gate([unit], coverage[:-1], matches, numerical)['eligible_to_register_test_evaluation'])
        self.assertFalse(stress.stress_gate([unit], coverage, matches[:-1], numerical)['eligible_to_register_test_evaluation'])
        numerical[0]['clean_unresolved'] = 1
        self.assertFalse(stress.stress_gate([unit], coverage, matches, numerical)['eligible_to_register_test_evaluation'])
