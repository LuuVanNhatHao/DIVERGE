"""Bounded two-pair fixtures; three torch updates total, no real data/weights."""
import copy
import json
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
import torch
from diverge_v2_helpers import configuration, encoders, batch
from diverge_direction.protocol import arms
from diverge_pts1.model import PilotModel
from diverge_pts1 import training as stages
from diverge_v2.canonical import state_hash, capture, parity
from diverge_v2.provenance import (ROOT, sealed, write_json, write_csv, root_of, file_hash, digest, read_sealed)
from bmrga.engine.runner import _scheduler, _grad_scaler
from diverge_closure import protocol as p, audit as a, evaluation as e, reporting as r
from diverge_closure.model import ClosureModel, rescaled
from diverge_closure.metrics import calibration, paired_test, holm

ACTUAL_OPTIMIZER_STEPS = 0


def tiny(arm='PR'):
    cfg, base = configuration(); cfg['phase_b'] = copy.deepcopy(p.load('config/diverge_closure.yaml')[1]['phase_b'])
    cfg['diagnostics']['matching_iterations'] = 1
    variant = p.variants(arms(cfg)['D8'])[arm]
    model = ClosureModel(cfg, base, variant, encoders=encoders(base)); model.configure_support([1, 1])
    for name in ['car_available', 'utility_available', 'class_available']: getattr(model.calibration, name).fill_(True)
    model.configure_stage('joint'); model.eval()
    return cfg, base, model


def rows(role='development'):
    result = []
    for view in ['clean', 'stress']:
        for i, y in enumerate([0, 1]):
            z = torch.tensor([1., -1.]) if y == 0 else torch.tensor([-1., 1.]); prob = z.softmax(-1)
            result.append({'id': f'fixture-{i}', 'view': view, 'role': role, 'target': y,
                'input_sha256': digest([i, view, role]), 'threshold': .5, 'prediction': y,
                **{prefix+'logit_'+str(c): float(z[c]) for prefix in ['', 'base_'] for c in range(2)},
                **{prefix+'prob_'+str(c): float(prob[c]) for prefix in ['', 'base_'] for c in range(2)}})
    return result


class ClosureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1); parent = ROOT/'outputs/tmp_closure'; parent.mkdir(parents=True, exist_ok=True)
        cls.temporary = tempfile.TemporaryDirectory(dir=parent); cls.folder = Path(cls.temporary.name).resolve()
        if not cls.folder.is_relative_to(parent.resolve()): raise ValueError('Fixture cleanup must stay inside project D: temporary root')

    @classmethod
    def tearDownClass(cls):
        for handler in list(logging.getLogger().handlers): handler.close(); logging.getLogger().removeHandler(handler)
        cls.temporary.cleanup()

    def test_01_old_source_and_numerical_recipe_preserved(self):
        spec, cfg, base, native = p.load('config/diverge_closure.yaml')
        old = json.loads((ROOT/'docs/verification/diverge_pts1_local.json').read_text())['source']
        self.assertEqual(p.source_identity(spec)['pts1_source'], old)
        self.assertEqual(p.SEEDS, [7, 13, 42, 44, 46]); self.assertEqual(len(p.CONTRASTS), 4)
        registry = p.variants(native)
        self.assertEqual(len(registry), 5)
        self.assertEqual({v['recipient'] for v in registry.values()}, {'vision'})
        self.assertEqual({v['coupling'] for v in registry.values()}, {'none'})
        oldcfg, oldbase = p.parent.load(spec['source_specification'])[1:3]
        self.assertTrue(p.compatible(cfg, base, oldcfg, oldbase))
        changed = copy.deepcopy(cfg); changed['training']['loss']['base'] += .01
        self.assertFalse(p.compatible(changed, base, oldcfg, oldbase))

    def test_02_native_wrapper_exactly_matches_reviewed_models(self):
        raw = batch(); inputs = {k: raw[k] for k in ['input_ids', 'attention_mask', 'pixel_values']}
        for arm in p.ARMS:
            cfg, base, model = tiny(arm)
            old = PilotModel(cfg, base, model.variant, encoders=encoders(base)); old.load_state_dict(model.state_dict())
            old.configure_stage('joint'); old.eval()
            with torch.no_grad(): left, right = model(**inputs), old(**inputs)
            torch.testing.assert_close(left['logits'], right['logits'], atol=0, rtol=0)
            self.assertTrue(torch.equal(left['delta'][:, 0], torch.zeros_like(left['delta'][:, 0])))
            self.assertEqual(left['solver']['optimization_ran'], arm not in ('SCALAR', 'GATE'))

    def test_03_probability_calibration_is_not_threshold_refitting(self):
        selected = [{'target': 0, 'prob_0': .8, 'prob_1': .2}, {'target': 1, 'prob_0': .8, 'prob_1': .2}]
        measured, reliability = calibration(selected)
        self.assertAlmostEqual(measured['ece_top_label_fixed_bins'], .3)
        self.assertAlmostEqual(measured['brier_binary'], .34)
        self.assertFalse(measured['probability_refit_executed'])
        self.assertEqual(sum(r['observations'] for r in reliability), 2)
        with self.assertRaisesRegex(ValueError, 'valid'):
            calibration([{'target': 0, 'prob_0': 2., 'prob_1': -1.}])

    def test_04_geometry_and_component_audit_do_not_mutate_snapshots(self):
        cfg, base, model = tiny(); previous = copy.deepcopy(model.geometry)
        before = state_hash(model.state_dict()); raw = batch()
        with torch.no_grad():
            encoded = model.encode_modalities(**{k: raw[k] for k in ['input_ids', 'attention_mask', 'pixel_values']})
            output = model.classify_embeddings(encoded, adapt=True)
        for row in a.geometry_stats(model.geometry, previous):
            self.assertEqual(row['metric_operator_drift_frobenius'], 0.)
            self.assertEqual(row['prototype_normalized_parameter_drift_l2'], 0.)
            self.assertGreater(row['metric_min_eigenvalue'], 0.)
        torch.testing.assert_close(a.base_logits(model.geometry, encoded), output['base_logits'])
        metadata = [{**r, 'view': 'clean'} for r in rows()[:2]]
        observed = a.observable_rows(output, metadata, encoded, encoded)
        self.assertEqual(len(observed), 4)
        self.assertTrue(all(abs(r['embedding_cosine_to_J0']-1.) < 1e-6 for r in observed))
        self.assertEqual(state_hash(model.state_dict()), before)

    def test_05_matched_cached_and_canonical_readout_parity(self):
        raw = batch(); raw['view'] = ['clean', 'clean']; base_rows = rows()[:2]
        for arm in ['AFFINE', 'SCALAR', 'GATE']:
            cfg, base, model = tiny(arm); before = state_hash(model.state_dict())
            with torch.no_grad():
                encoded = model.encode_modalities(**{k: raw[k] for k in ['input_ids', 'attention_mask', 'pixel_values']})
                native = model.classify_embeddings(encoded, adapt=True)
                scaled = rescaled(model, native, [.7] if arm == 'SCALAR' else [.7, .7])
            canonical_native = capture(model, [raw], base, torch.device('cpu'), adapt=True, role='development', threshold=.5)
            expected = e.prediction_rows(canonical_native, scaled, .5, 'matched')
            with e.temporary_scale(model, [.7] if arm == 'SCALAR' else [.7, .7]):
                actual = capture(model, [raw], base, torch.device('cpu'), adapt=True, role='development', threshold=.5)
            proof = parity(expected, actual, cfg['phase_b']['parity'], precision='fp32')
            self.assertEqual(proof['status'], 'passed'); self.assertEqual(proof['decision_disagreements'], 0)
            self.assertEqual(state_hash(model.state_dict()), before)
            self.assertTrue(torch.equal(scaled['delta'][:, 0], torch.zeros_like(scaled['delta'][:, 0])))
            self.assertTrue(bool((scaled['weights'] >= 0).all()))

    def test_06_matching_fails_without_relaxing_tolerances_and_rejects_audit(self):
        cfg, base, model = tiny('SCALAR'); metadata = rows()[:2]
        raw = batch()
        with torch.no_grad():
            encoded = model.encode_modalities(**{k: raw[k] for k in ['input_ids', 'attention_mask', 'pixel_values']})
            output = model.classify_embeddings(encoded, adapt=True)
        target = copy.deepcopy(e.budgets(output)); target['logit_l2']['mean'] = [1000.]
        reference = {'input_panel_sha256': e.input_panel(metadata), 'budgets': target}
        info, scaled = e.fit_matching(model, output, reference, metadata, cfg)
        self.assertFalse(info['qualified']); self.assertFalse(info['acceptance_criteria_weakened'])
        self.assertEqual(info['fit_role'], 'development'); self.assertFalse(info['uses_labels'])
        audit = [{**row, 'role': 'validation_audit'} for row in metadata]
        with self.assertRaisesRegex(ValueError, 'never inspect audit'):
            e.fit_matching(model, output, reference, audit, cfg)

    def test_07_three_actual_control_optimizer_updates(self):
        global ACTUAL_OPTIMIZER_STEPS
        budget = stages.UpdateBudget(3); raw = batch(); raw['view'] = ['student', 'student']
        for arm in ['AFFINE', 'SCALAR', 'GATE']:
            cfg, base, model = tiny(arm); before = state_hash(model.state_dict())
            optimizer = stages._optimizer(model, base, 'joint')
            scheduler = _scheduler(optimizer, base, 1)
            result = stages._train_epoch(model, [raw], base, torch.device('cpu'), optimizer, scheduler,
                _grad_scaler('fp32', torch.device('cpu')), None, 'joint', 1, budget)
            self.assertEqual(result['optimizer_updates'], 1)
            self.assertNotEqual(state_hash(model.state_dict()), before)
        ACTUAL_OPTIMIZER_STEPS = budget.total
        self.assertEqual(budget.total, 3)

    def test_08_five_seed_exact_statistics_cannot_manufacture_significance(self):
        statistic = paired_test([.01]*5)
        self.assertEqual(statistic['two_sided_exact_p'], .0625)
        self.assertEqual(statistic['minimum_attainable_two_sided_p'], .0625)
        self.assertTrue(all(v >= .0625 for v in holm([.0625]*4)))

    def test_09_training_requires_specific_explicit_consent(self):
        cfg, base, model = tiny(); reg = {'sha256': 'specific-request'}
        values = ({}, cfg, base, model.variant, {}, cfg, base, {}, {}, reg)
        with patch.object(p, 'registered', return_value=values):
            for job in [{'accept': False}, {'accept': True, 'request_sha256': 'another-request'}]:
                with self.assertRaisesRegex(ValueError, 'accept:true'):
                    p.approve_training('fixture', job)

    def test_10_mocked_B_verify_report_freeze_export_preserves_matching_failures(self):
        cfg, base, model = tiny(); cfg = copy.deepcopy(cfg)
        cfg['output_root'] = str(self.folder/'pipeline'); cfg['protocol_id'] = 'closure_fixture'
        root = root_of(cfg); root.mkdir(parents=True)
        spec = {'views': ['clean', 'stress']}; source_path = 'src/diverge_closure/__init__.py'
        run_items = [{'run_id': f'{arm}__seed_{seed}', 'arm': arm, 'seed': seed,
                      'origin': 'fresh', 'variant': p.variants(model.variant)[arm]}
                     for seed in p.SEEDS for arm in p.ARMS]
        reg = sealed({'runs': run_items, 'minimum_meaningful_delta': .002, 'roles_sha256': 'fixture-roles',
            'source': {'files': {source_path: file_hash(ROOT/source_path)}}})
        values = (spec, cfg, base, model.variant, {}, cfg, base, {}, {}, reg)
        complete = {}
        for item in run_items:
            source = root/'runs'/item['run_id']; source.mkdir(parents=True)
            c = sealed({'qualified_transfer': True, 'stage_records': {'joint': {'completed_epochs': 1,
                'selected_epoch': 1, 'optimizer_updates': {'total': 0}, 'initial': {'trainable_parameters': 100}}}})
            complete[item['run_id']] = c
            for name in ['completion.json', 'evaluation_bundle.json', 'selected_development.json']:
                write_json(source/name, c)
        for name in ['registration.json', 'training_approval.json', 'preflight.json', 'audit_registration.json', 'data_roles.json']:
            write_json(root/name, reg)
        for phase, role in [('selection', 'development'), ('audit', 'validation_audit')]:
            folder = root/'evaluation'/phase; panel = sealed({'role': role, 'fixture': True})
            write_json(folder/'panel_manifest.json', panel); snapshots = {}
            for item in run_items:
                target = folder/item['run_id']; target.mkdir(parents=True)
                if phase == 'selection':
                    failed = item['arm'] == 'GATE' and item['seed'] == 46
                    write_json(target/'matching.json', sealed({'qualified': not failed,
                        'status': 'outside_tolerance' if failed else 'matched', 'scales': [1., 1.],
                        'uses_labels': False, 'criteria': ['logit_l2'], 'normalized_errors': [2. if failed else 0.]}))
                    write_json(target/'thresholds.json', {condition: {'PR_shared': .5, 'fixed_05': .5, 'selection_refit': .5}
                        for condition in ['native', 'matched']})
                    write_json(target/'numerics/summary.json', {'status': 'passed', 'cases': 1,
                        'qualified_references': 1, 'derivative_failures': 0})
                for condition in ['native', 'matched']: write_csv(target/(condition+'_predictions.csv'), rows(role))
                source_receipt = p.receipt(root/'evaluation/selection'/item['run_id'], reg)['sha256'] if phase == 'audit' else None
                done = p.save_receipt(target, reg, source_completion_sha256=complete[item['run_id']]['sha256'],
                    panel_sha256=panel['sha256'], native_and_matched_parity='passed', selection_receipt_sha256=source_receipt)
                snapshots[item['run_id']] = done['sha256']
            p.save_receipt(folder, reg, snapshots=snapshots)
        def locate(unused, item): return root/'runs'/item['run_id'], cfg, base, {}
        with patch.object(p, 'registered', return_value=values), \
             patch.object(r, 'verify_run', side_effect=lambda unused, item: complete[item['run_id']]), \
             patch.object(r, 'location', side_effect=locate):
            verified = r.verify('fixture')
            self.assertEqual(verified['matched_controls_qualified'], 19)
            summary = r.report('fixture')
            self.assertFalse(summary['scientific_superiority_claimed'])
            proposed = r.prepare_recipe('fixture'); self.assertEqual(proposed['recommendation'], 'PR')
            job = {'accept': True, 'request_sha256': proposed['request_sha256'], 'candidate': 'PR',
                   'researcher': 'fixture', 'rationale': 'Mocked recipe consent, not experiment evidence'}
            locked = r.freeze_recipe('fixture', job); self.assertFalse(locked['phase_c_authorized'])
            exported = r.export('fixture')
        self.assertFalse(exported['checkpoints_included']); self.assertFalse(exported['phase_c_authorized'])
        request = read_sealed(root/'recipe_request.json')
        self.assertEqual(request['matched_controls_qualified'], 19)
        self.assertFalse(request['superiority_established'])
        with zipfile.ZipFile(exported['zip']) as archive: names = archive.namelist()
        self.assertTrue(any(x.endswith('recipe_lock.json') for x in names))
        self.assertFalse(any(x.endswith('.pt') or '/runs/' in x for x in names))


if __name__ == '__main__': unittest.main()
