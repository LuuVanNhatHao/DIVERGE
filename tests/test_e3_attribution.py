"""Synthetic checks for the frozen geometry fork and the crossed E3 analysis."""

from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from diverge import protocol
from diverge.artifacts import save_receipt, seed_directory
from diverge.core.canonical import state_hash
from diverge.core.loss import main_numerator, teacher_targets
from diverge.core.optimization import _optimizer
from diverge.records import ROOT, file_hash, read_sealed, sealed, write_immutable
from study_fixtures import batch, configuration, encoders
from test_diverge_study import tiny_model, tiny_panel
from tools import e3_attribution as cli, e3_attribution_results as results, e3_attribution_training as forks


def record(seed=7):
    spec = protocol.load('config/study.yaml')
    statistics = {**spec['statistics'], 'primary_family': list(results.CONTRASTS), 'bootstrap_iterations': 4}
    return sealed({'kind': 'fixture', 'seeds': [seed], 'units': [{'seed': seed, 'dataset': forks.DATASET, 'reuse': {}}],
        'test_splits': ['test2'], 'test_counts': {'test2': 2}, 'test_scope': 'retrospective',
        'solver_steps': 2, 'spectrum_tolerance': 1e-7, 'panel_seed': spec['panel_seed'],
        'dose': spec['dose'], 'statistics': statistics})


class AttributionTests(unittest.TestCase):
    def test_one_joint_step_freezes_geometry_and_updates_other_parameters(self):
        cfg, runtime = configuration()
        torch.manual_seed(43)
        model = forks.FrozenGeometry(cfg, runtime, protocol.variants(cfg)['PR'], encoders=encoders(runtime))
        model.configure_support([2, 2])
        self.assertTrue(all(p.requires_grad for p in model.geometry.parameters()))
        model.configure_stage('joint')
        before = state_hash(model.geometry.state_dict())
        encoder_before = state_hash(model.encoders.state_dict())
        evidence_before = state_hash(model.local_heads.state_dict())
        optimizer = _optimizer(model, runtime, 'joint')
        optimized = {id(p) for group in optimizer.param_groups for p in group['params']}
        self.assertFalse(optimized & {id(p) for p in model.geometry.parameters()})
        values = batch()
        outcome = model(**{name: values[name] for name in ('input_ids', 'attention_mask', 'pixel_values')})
        loss = main_numerator(outcome, values['labels'], teacher_targets(model, values), cfg)/2
        loss.backward()
        optimizer.step()
        proof = forks.freeze_record(model, before, 'FROZEN_PR')
        self.assertTrue(proof['geometry_unchanged'])
        self.assertNotEqual(encoder_before, state_hash(model.encoders.state_dict()))
        self.assertNotEqual(evidence_before, state_hash(model.local_heads.state_dict()))
        with torch.no_grad():
            next(model.geometry.parameters()).add_(1)
        with self.assertRaisesRegex(ValueError, 'preserve geometry'):
            forks.freeze_record(model, before, 'FROZEN_PR')

    def test_shared_ranks_keep_native_diagnostic_and_reject_changed_inputs(self):
        keys = {'id': 'a', 'role': results.AUDIT, 'view': 'clean', 'target': 0, 'group_id': 'a', 'input_sha256': 'same'}
        native = SimpleNamespace(rows=[{**keys, 'rank': 1, 'rank_group': 'G1'}])
        reference = [{**keys, 'reference_rank': 2, 'rank_group': 'G2'}]
        results.impose_reference(native, reference)
        self.assertEqual(native.rows[0]['rank_group'], 'G2')
        self.assertEqual(native.rows[0]['native_rank_group'], 'G1')
        with self.assertRaisesRegex(ValueError, 'ordered inputs'):
            results.impose_reference(native, [{**reference[0], 'input_sha256': 'changed'}])

    def test_crossed_interaction_and_base_adjustment(self):
        correct, wrong = [], []
        for target in (0, 1):
            identity = {'role': results.AUDIT, 'view': 'clean', 'id': str(target), 'group_id': str(target),
                        'target': target, 'base_prob_1': .8}
            correct.append({**identity, 'prob_1': .8 if target else .2})
            wrong.append({**identity, 'prob_1': .8})
        rows = {('PR', 'all', 'full'): correct, ('PR', 'all', 'affine'): wrong, ('PR', 'all', 'base'): wrong,
                ('AFFINE', 'all', 'full'): wrong, ('AFFINE', 'all', 'affine'): correct,
                ('FROZEN_PR', 'all', 'full'): wrong, ('FROZEN_PR', 'all', 'base'): wrong}
        from diverge.statistics import effect
        cells = lambda name: results.contrast_cells(rows, .5, 'all', results.CONTRASTS[name])
        self.assertAlmostEqual(effect(cells('training_by_readout')), 4/3)
        self.assertAlmostEqual(effect(cells('learned_vs_frozen_correction_gain')), 2/3)

    def test_two_approvals_are_distinct_and_bound_to_locked_scope(self):
        reg = record()
        with TemporaryDirectory(dir=ROOT/'outputs') as directory:
            root = Path(directory)
            scope = cli.ood_request(reg)
            write_immutable(root/'ood_request.json', scope)
            review = {'accept': True, 'researcher': 'fixture', 'rationale': 'locked evaluation'}
            job = {**review, 'request_sha256': reg['sha256']}
            consent = cli.approval(root, reg, 'training', job)
            self.assertEqual(cli.approval(root, reg, 'training'), consent)
            with self.assertRaises(FileNotFoundError):
                cli.approval(root, reg, 'ood')
            with self.assertRaises(ValueError):
                cli.approval(root, reg, 'ood', job)
            self.assertEqual(cli.approval(root, reg, 'ood', {**review, 'request_sha256': scope['sha256']}),
                             cli.approval(root, reg, 'ood'))
            self.assertFalse(scope['independent_test_authorized'])

    def test_registration_serializes_the_preregistered_contrasts(self):
        parent = protocol.load('config/study.yaml')
        spec = {**parent, 'protocol_id': cli.ID}
        clean = sealed({'solver_steps': 10, 'spectrum_tolerance': 1e-7, 'test_scope': 'retrospective',
                        'test_splits': {forks.DATASET: ['test2']}, 'test_counts': {forks.DATASET: {'test2': 2}}})
        original = sealed({'numerical_environment': {}, 'datasets': {forks.DATASET: {}}})
        definition = cli.contract(spec, parent, clean, ROOT/'outputs', original)
        units = [{'seed': seed, 'dataset': forks.DATASET, 'reuse': {}} for seed in definition['seeds']]
        reg = sealed({**definition, 'units': units})
        with TemporaryDirectory(dir=ROOT/'outputs') as directory:
            root = Path(directory)
            write_immutable(root/'registration.json', reg)
            self.assertEqual(cli.registered(root, definition), reg)

    def test_only_owned_bundles_retire_after_sealed_seed_receipt(self):
        reg = record()
        unit = {'seed': 7, 'reuse': {forks.WARMUP: {}, 'PR': {}, 'AFFINE': {}}}
        with TemporaryDirectory(dir=ROOT/'outputs') as directory:
            root = Path(directory)
            run = forks.run_path(root, 7, 'FROZEN_PR')
            run.mkdir(parents=True)
            saved = run/'evaluation_bundle.pt'
            saved.write_bytes(b'tiny verified synthetic bytes')
            original = forks.run_path(root, 7, 'PR')/'evaluation_bundle.pt'
            original.parent.mkdir()
            original.write_bytes(b'parent fixture')
            done = sealed({'binding': {'study_registration_sha256': reg['sha256']}, 'files': {
                saved.name: file_hash(saved)}})
            write_immutable(run/'completion.json', done)
            seed = seed_directory(root, forks.DATASET, 7)
            seed.mkdir(parents=True)
            proof = save_receipt(seed, reg, checkpoints={'FROZEN_PR': {'completion_sha256': done['sha256']}})
            cli.retire(root, reg, unit, proof)
            cli.retire(root, reg, unit, proof)
            self.assertTrue(original.is_file())
            self.assertFalse(saved.exists())
            self.assertEqual(read_sealed(run/'attribution_retired.json')['seed_receipt_sha256'], proof['sha256'])

    def test_native_panel_receipts_reuse_the_same_inputs_and_report_primary_effects(self):
        reg = record()
        cfg, runtime = configuration()
        models = {name: tiny_model(forks.recipe(name))[0] for name in (forks.WARMUP, *forks.ARMS)}
        for model in models.values():
            model.cfg['solver']['steps'] = reg['solver_steps']

        @contextmanager
        def load(run, arm, cfg, base, batch, target, proof):
            yield models[arm], runtime, torch.device('cpu')

        def panel(dataset, role, view, *args):
            value = tiny_panel(role)
            for row in value.rows:
                row['view'] = view
                row['input_sha256'] += view
            return value

        with TemporaryDirectory(dir=ROOT/'outputs') as directory:
            root = Path(directory)
            folder = seed_directory(root, forks.DATASET, 7)
            write_immutable(root/'registration.json', reg)
            approvals = {name: sealed({'scope': name}) for name in ('training', 'ood')}
            for name, value in approvals.items():
                write_immutable(root/(name+'_approval.json'), value)
            approvals = {name: value['sha256'] for name, value in approvals.items()}
            references = {arm: {'checkpoint_sha256': arm} for arm in models}
            trained = sealed({'checkpoints': references, 'training': [{'training_arm': arm} for arm in forks.ARMS],
                              'threshold': .5})
            write_immutable(folder/'training.json', trained)
            dev_roles = {(role, view): None for role in (results.FIT, results.AUDIT) for view in results.VIEWS}
            test_roles = {('test:test2', 'clean'): None}
            snap = dict.fromkeys(models)
            args = (reg, {'execution': {'numerical_samples': 2}}, 7, cfg, runtime)
            with patch.object(results, 'loaded', side_effect=load), patch.object(results, 'encode', side_effect=panel), patch(
                    'diverge.rank_reporting.check_references', return_value=[
                        {'negative_gap': False, 'derivatives_qualified': True, 'qualified': True}]):
                with self.assertRaisesRegex(ValueError, 'access receipt'):
                    results.measure(folder/'test', *args, test_roles, snap, references, .5, {}, development=False)
                development = results.measure(folder/'development', *args, dev_roles, snap, references, .5, {}, development=True)
                gate = sealed({'registration_sha256': reg['sha256'], 'seed': 7, 'test_splits': reg['test_splits'],
                               'test_fitting': False, 'training_sha256': trained['sha256'],
                               'development_sha256': development['sha256'], 'ood_approval_sha256': approvals['ood']})
                write_immutable(folder/'test_access.json', gate)
                test = results.measure(folder/'test', *args, test_roles, snap, references, .5, {}, development=False,
                                       test_access=gate)
                self.assertEqual(results.measure(folder/'test', *args, test_roles, snap, references, .5, {},
                                                development=False, test_access=gate), test)
            save_receipt(folder, reg, training_sha256=trained['sha256'], development_sha256=development['sha256'],
                         test_sha256=test['sha256'], approval_sha256=approvals)
            export = results.publish(root, reg, runtime['data']['labels'], approvals)
            self.assertEqual(results.verify(root, reg, approvals), export)
            self.assertTrue(export['primary_retrospective_inference_qualified'])
            self.assertIn('report/attribution_summary.csv', export['files'])
            paired = defaultdict(int)
            with (root/'report/attribution_by_seed.csv').open(encoding='utf8') as stream:
                import csv
                for row in csv.DictReader(stream):
                    paired[row['panel']] += 1
            self.assertEqual(set(paired), {'test2', results.POOL, 'validation_clean', 'validation_stress'})


if __name__ == '__main__':
    unittest.main()
