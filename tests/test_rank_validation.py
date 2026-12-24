"""Two-sample geometry and E3 provenance/approval checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from study_fixtures import configuration
from diverge import panels, protocol, rank_recovery, rank_reporting, rank_validation, statistics
from diverge.artifacts import receipt, save_receipt
from diverge.core.geometry import objective_gradient, solve
from diverge.rank_geometry import readouts, restrict_to_axis, spectrum
from diverge.records import ROOT, digest, read_sealed, sealed, write_immutable
from tools.diverge import main
from test_diverge_study import fake_rows, tiny_model, tiny_panel


def problem():
    j = torch.zeros(2, 2, 4, 2, dtype=torch.float64)
    j[:, 1, :, 0] = torch.tensor([-1., 0., 0., 1.])
    j[1, 1, :, 1] = torch.tensor([0., -0.5, 0.5, 0.])
    lower = torch.tensor([[[0., 0.], [-.25, -.75]], [[0., 0.], [-.5, -.4]]], dtype=j.dtype)
    targets = torch.tensor([.03, .22, .15, .60], dtype=j.dtype).expand(2, 2, 4)
    class_j = j.reshape(2, 2, 2, 2, 2).mean(-2)
    return {'base': torch.zeros_like(lower), 'lower': lower, 'upper': -lower, 'a0': torch.zeros_like(targets),
            'j': j, 'class_j': class_j, 'classes': 2, 'targets': targets, 'objective': 'anchor',
            'omega': torch.ones(2, 2, dtype=j.dtype), 'lam': torch.ones(2, 2, dtype=j.dtype),
            'gamma': torch.zeros(2, dtype=j.dtype), 'maps': class_j, 'exact_target_mass': True}


class RankValidationTests(unittest.TestCase):
    def test_full_and_affine_readouts_reproduce_the_shared_pr_pipeline(self):
        native, cfg, runtime = tiny_model()
        panel = tiny_panel()
        device = torch.device('cpu')
        values, _ = readouts(panel, native, runtime, device, steps=2, tolerance=1e-7, box_tolerance=1e-8)
        for name, objective in [('full', 'anchor'), ('affine', 'affine_class')]:
            expected, _ = panels.predict(panel, native, runtime, device, {'readout': 'geometry', 'objective': objective,
                'recipient': 'vision', 'transfer': 'directed', 'steps': 2})
            for left, right in zip(values.render(name), expected, strict=True):
                for key in ('prob_1', 'logit_0', 'logit_1', 'base_prob_1', 'centered_logit_delta_l2'):
                    self.assertAlmostEqual(left[key], right[key], places=6)
        packed = rank_reporting.wide_rows(values, {})
        self.assertEqual(len(packed), 2)
        self.assertTrue(all(r['matched_rank1_full_prob_1'] is None for r in packed))

    def test_initial_spectrum_and_line_solver_preserve_the_objective(self):
        cfg, _ = configuration()
        p = problem()
        axis, ranks = spectrum(p, 1e-7)
        self.assertEqual([r['rank_group'] for r in ranks], ['G1', 'G2'])
        reduced = restrict_to_axis(p, axis)
        value = torch.tensor([[[0.], [.11]], [[0.], [-.09]]], dtype=axis.dtype)
        restricted_loss, restricted_gradient, _ = objective_gradient(reduced, value)
        original_loss, full_gradient, _ = objective_gradient(p, axis * value)
        torch.testing.assert_close(restricted_loss, original_loss)
        torch.testing.assert_close(restricted_gradient.squeeze(-1), (full_gradient*axis).sum(-1))
        updates, _ = solve(reduced, cfg['solver'], steps=2)
        full = updates * axis
        self.assertTrue(bool(((full >= p['lower']) & (full <= p['upper'])).all()))
        self.assertTrue(bool((full[:, 0] == 0).all()))
        self.assertTrue(bool((full[:, 1, 1] == 0).all()))
        self.assertTrue(bool((objective_gradient(p, full)[0] <= objective_gradient(p, torch.zeros_like(full))[0]).all()))

    def test_numerical_rank_zero_remains_separate(self):
        p = problem()
        p['omega'].zero_()
        p['lower'][:, 1, 1] = 0
        p['upper'][:, 1, 1] = 0
        axis, ranks = spectrum(p, 1e-7)
        self.assertEqual([r['rank'] for r in ranks], [0, 0])
        self.assertTrue(bool((axis[:, 1, 1] == 0).all()))
        self.assertTrue(bool((axis[:, 1, 0] == 1).all()))

    def test_interaction_uses_paired_predictions_and_common_base(self):
        rows = []
        for i, (target, base) in enumerate([(0, .7), (1, .7)]):
            rows.append({'id': str(i), 'role': 'test:test', 'view': 'clean', 'group_id': str(i),
                         'input_sha256': str(i), 'target': target, 'base_prob_1': base,
                         'base_logit_0': 0., 'base_logit_1': 1.})
            for arm, prob in [('full', .2 if i == 0 else .7), ('rank1', .7)]:
                for name, value in [('prob_1', prob), ('logit_0', 0.), ('logit_1', prob),
                                    ('centered_logit_delta_l2', .5)]:
                    rows[-1][f'matched_rank1_{arm}_{name}'] = value
        self.assertEqual(statistics.effect(rank_reporting.effect_cells(rows, .5, 'ECR')), 1.)
        self.assertEqual(statistics.effect(rank_reporting.effect_cells(rows, .5, 'ECR', -1.)), -1.)

    def test_export_retains_native_rows_when_search_cannot_fit_amplitudes(self):
        class Readout:
            rows = [{**r, 'rank_group': 'G1'} for r in fake_rows()[:2]]

            def group_indices(self, group):
                return [i for i, row in enumerate(self.rows) if row['rank_group'] == group]

            def render(self, name, scale=1., indices=None):
                values = fake_rows(alpha=scale)[:2]
                return values if indices is None else [values[i] for i in indices]

        settings = protocol.load('config/study.yaml')['dose']
        readout = Readout()
        points = rank_reporting.fit_points(readout, ['real', 'fake'], .5, settings)
        point = points['G1']['rank1']
        self.assertEqual(point['reason'], 'no_positive_preserving_common_dose')
        self.assertEqual(point['left_policy'], {'name': 'full'})
        self.assertEqual(point['right_policy'], {'name': 'rank1'})
        packed = rank_reporting.wide_rows(readout, points)
        self.assertEqual(len(packed), 2)
        self.assertTrue(all(row['native_full_prob_1'] is not None for row in packed))
        self.assertTrue(all(row['matched_rank1_full_prob_1'] is None for row in packed))
        self.assertTrue(all(row['matched_rank1_rank1_prob_1'] is None for row in packed))
        self.assertFalse(rank_reporting.matched_cell(packed, 'rank1', ['real', 'fake'], .5, settings)['qualified'])

        # An attempted pair with real amplitudes remains available for descriptive scoring.
        point.update(left_policy={'name': 'full', 'alpha': .4}, right_policy={'name': 'rank1', 'alpha': .5},
                     reason='output_distribution_matching_failed')
        packed = rank_reporting.wide_rows(readout, points)
        self.assertTrue(all(row['matched_rank1_full_prob_1'] is not None for row in packed))
        self.assertTrue(all(row['matched_rank1_rank1_prob_1'] is not None for row in packed))
        self.assertFalse(point['qualified'])
        point['right_policy'] = {'name': 'rank1'}
        with self.assertRaisesRegex(ValueError, 'Invalid E3 fitted amplitudes'):
            rank_reporting.wide_rows(readout, points)

    def test_export_repair_preserves_existing_receipt_and_rejects_other_sources(self):
        files = {'config/study.yaml': 'config'}
        changes = {p: {'registered': 'before', 'execution': 'after'} for p in rank_validation.EXPORT_REPAIR_FILES}

        def source(side):
            parents = {'src/diverge/model.py': 'model', **{p: v[side] for p, v in changes.items()}}
            return {'files': files, 'parent_files': parents, 'parent_training_sha256': digest(parents),
                    'sha256': digest([files, parents])}

        old, current = source('registered'), source('execution')
        reg = sealed({'source': old})
        repair = {'kind': 'e3_missing_amplitude_export_repair', 'registered_source_sha256': old['sha256'],
                  'execution_source_sha256': current['sha256'], 'changed_files': changes}
        with TemporaryDirectory(dir=ROOT/'outputs') as path:
            root = Path(path)
            manifest = root/'manifest.json'
            write_immutable(manifest, sealed(repair))
            selection = root/'seeds/7/selection'
            selection.mkdir(parents=True)
            seed_proof = save_receipt(selection, reg, checkpoint_sha256='pr7')
            with patch.object(rank_validation, 'EXPORT_REPAIR_MANIFEST', manifest), patch.object(protocol, 'source_identity') as identity:
                identity.return_value = current
                rank_validation.require_execution_source(root, reg)
                rank_validation.require_execution_source(root, reg)
                self.assertEqual(read_sealed(root/'source_repair.json'), sealed({**repair, 'registration_sha256': reg['sha256']}))
                self.assertEqual(receipt(selection, reg), seed_proof)
                identity.return_value = {**current, 'sha256': 'another-source'}
                with self.assertRaisesRegex(ValueError, 'verified export repair'):
                    rank_validation.require_execution_source(root, reg)

    def test_selection_and_access_gates_do_not_open_test(self):
        class AuditOnly:
            rows = [{'role': 'validation_audit'}, {'role': 'validation_audit'}]

        with self.assertRaisesRegex(ValueError, 'only fit policy_selection'):
            rank_reporting.fit_points(AuditOnly(), ['real', 'fake'], .5, {})
        with patch.dict('os.environ', {'DIVERGE_REMOTE_EXECUTION': ''}):
            with self.assertRaisesRegex(RuntimeError, 'remote only'):
                main(['config/study.yaml', 'e3', 'run_evaluation'])
        with TemporaryDirectory(dir=ROOT/'outputs') as path:
            folder = Path(path)
            reg = sealed({'units': [], 'test_splits': {}})
            req = sealed({'registration_sha256': reg['sha256'], 'test_splits': {}, 'seed_locks': [],
                          'test_fitting': False, 'independent_test_authorized': False})
            write_immutable(folder/'evaluation_request.json', req)
            with self.assertRaises(FileNotFoundError):
                rank_validation.access(folder, reg)
            write_immutable(folder/'evaluation_approval.json', sealed({'registration_sha256': reg['sha256'],
                'request_sha256': 'wrong_request', 'approved': True, 'test_fitting': False}))
            with self.assertRaisesRegex(ValueError, 'researcher approval'):
                rank_validation.access(folder, reg)

    def test_plan_reuses_twenty_checkpoints_and_four_readouts(self):
        spec, parent = rank_validation.load('config/study.yaml')
        p = rank_validation.plan(spec, parent)
        self.assertEqual(p['pr_checkpoints_required'], 20)
        self.assertEqual(p['new_training_runs'], 0)
        self.assertEqual(p['readouts'], ['base', 'affine', 'rank1', 'full'])
        self.assertEqual(len(p['datasets']['mirage_news']), 4)
        self.assertEqual(p['datasets']['mm_health'], ['test'])
        recovery = rank_recovery.specification(parent)
        self.assertEqual({row['arm'] for row in protocol.roster(recovery)}, {'PR'})
        self.assertEqual(len(protocol.roster(recovery)), 20)
        self.assertNotEqual(protocol.root(recovery), protocol.root(parent))
