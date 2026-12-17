"""Two tensor pairs; three total optimizer steps; all other lifecycle fixtures are mocked."""
import copy
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import torch
from torch import nn
from diverge_v2_helpers import configuration, encoders, batch
from diverge_direction.protocol import arms
from diverge_v2.provenance import (ROOT, source_manifest, numerical_environment, sealed, digest,
    write_json, write_csv, read_sealed, file_hash, root_of)
from diverge_v2 import checkpoint
from diverge_v2.canonical import capture, state_hash
from diverge_v2.metrics import choose_threshold
from bmrga.data.partition import TrainingRole
from bmrga.engine.runner import _scheduler, _grad_scaler
from diverge_pts1 import protocol as p, training as t, evaluation as e, reporting as r
from diverge_pts1.data import split_development, input_panel
from diverge_pts1.metrics import measure
from diverge_pts1.model import PilotModel, representation_hash, assert_frozen

ACTUAL_OPTIMIZER_STEPS = 0


def rows_for(role='development'):
    result = []
    for view in ['clean', 'stress']:
        for i, y in enumerate([0, 1]):
            z = torch.tensor([1., -1.]) if y == 0 else torch.tensor([-1., 1.])
            probability = z.softmax(-1)
            result.append({'id': f'fixture-{i}', 'view': view, 'role': role, 'target': y,
                'input_sha256': digest([i, view, role]), 'threshold': .5, 'prediction': y,
                'prob_0': float(probability[0]), 'prob_1': float(probability[1]),
                'base_prob_0': float(probability[0]), 'base_prob_1': float(probability[1]),
                'logit_0': float(z[0]), 'logit_1': float(z[1]),
                'base_logit_0': float(z[0]), 'base_logit_1': float(z[1])})
    return result


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        parent = ROOT/'outputs/tmp_pts1'; parent.mkdir(parents=True, exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(dir=parent)
        cls.folder = Path(cls.temp.name).resolve()
        if not cls.folder.is_relative_to(parent.resolve()):
            raise ValueError('Fixture cleanup must stay inside its D: project temporary directory')

    @classmethod
    def tearDownClass(cls):
        for handler in list(logging.getLogger().handlers):
            handler.close(); logging.getLogger().removeHandler(handler)
        cls.temp.cleanup()

    def test_01_plan_preserves_historical_source(self):
        spec, cfg, base, variant = p.load('config/diverge_pts1.yaml')
        planned = p.plan(spec, cfg, base, variant)
        self.assertEqual(len(planned['runs']), 6)
        self.assertEqual([r['kind'] for r in planned['runs']].count('shared_base_evidence'), 2)
        self.assertEqual(planned['execution_source']['parent_training_sha256'],
                         '8379f0675555613b49b61cd4de493ec343c0a5b326aa6eb1f416e2d1c6695c00')
        self.assertEqual(planned['execution_source']['direction_sha256'],
                         '9d58adbaca3230c865bee8d6f76359b0712ec4266caf337fde0045aecc3ca492')
        pts = json.loads((ROOT/'docs/verification/diverge_pts_local.json').read_text())
        self.assertEqual(planned['execution_source']['pts0_source'], pts['source'])
        mrv = json.loads((ROOT/'docs/verification/diverge_refinement_local.json').read_text())
        self.assertEqual(planned['execution_source']['mrv_source'], mrv['execution_source'])
        self.assertFalse(planned['official_test_inference_authorized'])
        self.assertFalse(planned['phase_c_authorized'])

    def test_02_group_split_is_disjoint_and_honest(self):
        dataset = type('MetadataDataset', (), {'__len__': lambda self: len(self.rows)})()
        dataset.rows = [{'id': f'meta-{i}', 'label': i % 2} for i in range(8)]
        # Two fit rows, two reliability rows, four selection-pool rows; no tensor decoding.
        roles = {name: TrainingRole(dataset, indices, name) for name, indices in
                 [('fit', [0, 1]), ('reliability_fit', [2, 3]), ('development', [4, 5, 6, 7])]}
        for role in roles.values():
            role.rows = [dataset.rows[i] for i in role.indices]
        record = sealed({'samples': [{**row, 'group_id': row['id']} for row in dataset.rows],
            'roles': {}, 'counts': {}, 'source_grouping_status': 'incomplete_source_ids',
            'near_duplicate_audit': {'coverage': 'bounded_candidates'}})
        new, bound = split_development(dataset, roles, record,
            {'audit_split_seed': 20261218, 'audit_fraction_of_development': .5})
        self.assertEqual(len(new['development']), 2); self.assertEqual(len(new['validation_audit']), 2)
        self.assertFalse(set(new['development'].indices) & set(new['validation_audit'].indices))
        self.assertFalse(bound['domain_holdout_claimed'])
        self.assertEqual(bound['source_grouping_status'], 'incomplete_source_ids')
        p.write_immutable(self.folder/'roles_roundtrip.json', bound)
        p.write_immutable(self.folder/'roles_roundtrip.json', bound)

    def test_03_real_paired_updates_and_epoch_resume(self):
        global ACTUAL_OPTIMIZER_STEPS
        cfg, base = configuration(); cfg = copy.deepcopy(cfg); base = copy.deepcopy(base)
        cfg['phase_b'] = copy.deepcopy(p.load('config/diverge_pts1.yaml')[1]['phase_b'])
        for stage in cfg['training']['stages'].values():
            stage['epochs'] = 1
        base['training']['threshold'].update(num_steps=3)
        raw = batch(); raw['view'] = ['student', 'student']
        clean = {**raw, 'view': ['clean', 'clean']}
        stress = {**raw, 'pixel_values': raw['pixel_values']*.95, 'view': ['stress', 'stress']}
        fit_role = type('TensorRole', (), {'__len__': lambda self: len(self.rows)})()
        fit_role.role = 'fit'; fit_role.rows = [{'label': 0}, {'label': 1}]
        roles = {'fit': fit_role, 'development': SimpleNamespace(role='development')}
        variant = arms(cfg)['D8']; warm = PilotModel(cfg, base, variant, encoders=encoders(base))
        warm.configure_support([1, 1])
        warm.calibration.car_available.fill_(True); warm.calibration.utility_available.fill_(True)
        warm.calibration.class_available.fill_(True)
        budget = t.UpdateBudget(3)
        opt = t._optimizer(warm, base, 'base'); scheduler = _scheduler(opt, base, 1)
        t._train_epoch(warm, [raw], base, torch.device('cpu'), opt, scheduler,
            _grad_scaler('fp32', torch.device('cpu')), None, 'base', 1, budget)
        shared = copy.deepcopy(warm.state_dict()); warm_hash = state_hash(shared)
        starts = []; outputs = []; source = source_manifest()
        reg = {'sha256': 'fixture-registry', 'roles_sha256': 'fixture-roles',
            'numerical_environment': numerical_environment(),
            'plan': {'execution_source': {'parent_training_sha256': source['training_sha256']}, 'variant': variant}}
        spec = {'panel_seed': 2026, 'panel_epoch': 0, 'views': ['clean', 'stress']}
        def loader(role, *args, **kwargs):
            return [raw] if kwargs.get('training') else [clean, stress]
        def refit(model, *args, **kwargs):
            return {'main_snapshot_sha256': checkpoint.main_snapshot(model), 'qualified_transfer': True}
        for arm in ['J1', 'J2']:
            model = PilotModel(cfg, base, variant, frozen_representation=arm == 'J2', encoders=encoders(base))
            model.load_state_dict(shared); starts.append(state_hash(model.state_dict()))
            runtime = copy.deepcopy(base); aux = t._aux_optimizers(model, runtime)
            bind = t.binding(reg, cfg, base, arm, 7); folder = self.folder/arm/'stages/joint'
            with patch.object(t, 'role_loader', side_effect=loader), patch.object(t, 'refit', side_effect=refit):
                if arm == 'J1':
                    original_write = t.write_immutable
                    def interrupted(path, value):
                        if Path(path).name == 'stage_completion.json':
                            raise RuntimeError('fixture interruption after saved epoch')
                        return original_write(path, value)
                    with patch.object(t, 'write_immutable', side_effect=interrupted):
                        with self.assertRaisesRegex(RuntimeError, 'fixture interruption'):
                            t.run_stage(model, folder, 'joint', bind, cfg, runtime,
                                roles, spec, torch.device('cpu'), aux, reference_t0=.5, budget=budget)
                selected, record = t.run_stage(model, folder, 'joint', bind, cfg, runtime,
                    roles, spec, torch.device('cpu'), aux, reference_t0=.5, budget=budget)
                before = budget.total
                again, same = t.run_stage(model, folder, 'joint', bind, cfg, runtime,
                    roles, spec, torch.device('cpu'), aux, reference_t0=.5, budget=budget)
                self.assertEqual(before, budget.total); self.assertEqual(record, same)
                t.finalize(folder.parent.parent, folder, model, selected, bind, cfg, base,
                    runtime, roles, spec, torch.device('cpu'))
            outputs.append((representation_hash(model), record))
            self.assertTrue((folder/'panel_epoch_1.csv').exists())
            self.assertEqual(selected['pts1_initial']['main_optimizer_entries'], 0)
            if arm == 'J2':
                model.train(); assert_frozen(model, state_hash(warm.encoders.state_dict()))
        ACTUAL_OPTIMIZER_STEPS = budget.total
        self.assertEqual(budget.total, 3)
        self.assertEqual(starts, [warm_hash, warm_hash])
        self.assertNotEqual(outputs[0][0], outputs[1][0])
        self.assertEqual(outputs[1][0], representation_hash(warm))
        self.assertEqual(outputs[0][1]['initial']['aux_optimizer_sha256'], outputs[1][1]['initial']['aux_optimizer_sha256'])

    def test_04_freezes_projectors_modes_and_buffers(self):
        cfg, base = configuration(); model = PilotModel(cfg, base, arms(cfg)['D8'],
            frozen_representation=True, encoders=encoders(base))
        model.encoders.register_buffer('fixture_running_statistic', torch.tensor([0.]))
        model.configure_stage('joint'); model.train(); expected = representation_hash(model)
        assert_frozen(model, expected)
        self.assertTrue(all(not p.requires_grad for p in model.encoders.parameters()))
        model.encoders.fixture_running_statistic.add_(1)
        with self.assertRaisesRegex(ValueError, 'buffers changed'):
            assert_frozen(model, expected)

    def test_05_threshold_and_probe_role_ownership(self):
        cfg, base = configuration(); audit = rows_for('validation_audit')
        with self.assertRaisesRegex(ValueError, 'development role'):
            choose_threshold(audit, base['training']['threshold'], base)
        encoded = {'text': torch.eye(2), 'vision': torch.eye(2)}
        with self.assertRaisesRegex(ValueError, 'training-fit'):
            e.fit_probe(encoded, audit[:2], {'C': 1., 'max_iterations': 1000, 'random_seed': 2026})
        fitted = e.fit_probe(encoded, rows_for('fit')[:2], {'C': 1., 'max_iterations': 1000, 'random_seed': 2026})
        self.assertTrue(fitted['qualified']); self.assertFalse(fitted['inference_module_added'])

    def test_06_common_error_sets_and_actual_inputs(self):
        reference = rows_for(); current = copy.deepcopy(reference)
        for row in reference:
            row['base_prob_1'] = .8; row['base_prob_0'] = .2
        values = measure(current, reference, {'J0_shared': .5}, seed=7, arm='J2', policy='D8_native',
            role='development', views=['clean', 'stress'])
        self.assertEqual(values[-1]['own_base_WC'], 0)
        self.assertEqual(values[-1]['common_J0_base_WC'], 2)
        current[0]['input_sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'input'):
            measure(current, reference, {'J0_shared': .5}, seed=7, arm='J2', policy='D8_native',
                role='development', views=['clean', 'stress'])

    def test_07_retention_requires_complete_bundle_parity(self):
        root = self.folder/'retention'; root.mkdir()
        bind = {'run_id': 'J1__seed_7'}
        (root/'best.pt').write_bytes(b'fixture-best'); (root/'last.pt').write_bytes(b'fixture-last')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            t.retire_resume_states(root, bind)
        checkpoint.completion(root, bind, [])
        with self.assertRaisesRegex(ValueError, 'bundle'):
            t.retire_resume_states(root, bind)
        (root/'evaluation_bundle.pt').write_bytes(b'tiny-assembled-fixture')
        write_json(root/'evaluation_bundle.json', sealed({'binding': bind,
            'bundle_file_sha256': file_hash(root/'evaluation_bundle.pt')}))
        write_json(root/'prediction_parity.json', sealed({'status': 'passed'}))
        checkpoint.completion(root, bind, [root/name for name in
            ['evaluation_bundle.pt', 'evaluation_bundle.json', 'prediction_parity.json']])
        t.retire_resume_states(root, bind)
        self.assertFalse((root/'best.pt').exists()); self.assertFalse((root/'last.pt').exists())
        self.assertTrue((root/'evaluation_bundle.pt').exists())

    def test_08_audit_dispatch_happens_after_selection_seal(self):
        cfg, base = configuration(); spec = {'views': ['clean', 'stress']}
        record = {'sha256': 'fixture-roles'}; reg = {'roles_sha256': record['sha256']}
        calls = []
        def phase(*args, **kwargs):
            calls.append('audit' if kwargs['audit'] else 'selection')
            return {'sha256': calls[-1]}
        with patch.object(e, 'registered', return_value=(spec, cfg, base, {}, reg)), \
             patch('diverge_pts1.workflow.paired_integrity', return_value=[]), \
             patch('diverge_pts1.data.prepare', return_value=({}, record)), patch.object(e, 'role_phase', side_effect=phase):
            result = e.evaluate('fixture')
        self.assertEqual(calls, ['selection', 'audit'])
        self.assertFalse(result['official_test_opened'])

    def test_09_mocked_results_verification_and_no_weight_export(self):
        cfg, base = configuration(); cfg = copy.deepcopy(cfg)
        cfg['phase_b'] = copy.deepcopy(p.load('config/diverge_pts1.yaml')[1]['phase_b'])
        cfg['output_root'] = str(self.folder/'pipeline'); cfg['protocol_id'] = 'pts1_fixture'
        root = root_of(cfg); root.mkdir(parents=True)
        spec = {'views': ['clean', 'stress']}
        variant = arms(cfg)['D8']; source_path = 'src/diverge_pts1/__init__.py'
        reg = sealed({'plan': {'execution_source': {'files': {source_path: file_hash(ROOT/source_path)}}}})
        for name in ['registration.json', 'training_approval.json', 'preflight.json']:
            write_json(root/name, reg)
        write_json(root/'data_roles.json', sealed({'source_grouping_status': 'incomplete_source_ids',
            'near_duplicate_audit': {'coverage': 'bounded_candidates'}}))
        for item in p.roster():
            run = root/'runs'/item['run_id']; run.mkdir(parents=True)
            write_json(run/'evaluation_bundle.json', sealed({'state_sha256': 'fixture-state', 'bundle_file_sha256': 'fixture-bundle'}))
            for name in ['selected_development.json', 'prediction_parity.json', 'completion.json']:
                write_json(run/name, sealed({'mocked': True}))
            if item['arm'] != 'J0':
                stage = run/'stages/joint'
                write_json(stage/'history.json', [{'epoch': 1, 'exposure': {'ordered_inputs_sha256': 'fixture-fit'}}])
                write_csv(stage/'panel_epoch_1.csv', rows_for())
        policy_names = [x['policy_id'] for x in e.policies()]
        for phase, role in [('selection', 'development'), ('audit', 'validation_audit')]:
            parent = root/'evaluation'/phase; manifest = sealed({'actual_inputs_sha256': input_panel(rows_for(role))})
            write_json(parent/'panel_manifest.json', manifest); snapshots = {}
            for item in p.roster():
                folder = parent/item['run_id']; folder.mkdir(parents=True)
                if phase == 'selection':
                    write_json(folder/'selected_snapshot_parity.json', sealed({'status': 'passed', 'mocked': True}))
                    write_json(folder/'thresholds.json', {name: {'J0_shared': .5, 'fixed_05': .5,
                        'policy_selection_refit': .5} for name in policy_names})
                    write_json(folder/'numerics/summary.json', {'cases': 1, 'qualified_references': 0,
                        'derivative_failures': 0, 'status': 'unqualified_cases_preserved'})
                for name in policy_names:
                    write_csv(folder/('predictions_'+name+'.csv'), rows_for(role))
                selected_sha = p.receipt(root/'evaluation/selection'/item['run_id'], reg)['sha256'] if phase == 'audit' else None
                done = p.save_receipt(folder, reg, canonical_native_parity='passed',
                    parameter_buffer_versions_unchanged=True, state_sha256='fixture-state', bundle_sha256='fixture-bundle',
                    selected_diagnostics_sha256=selected_sha, fit_and_thresholds_locked_before_audit=phase == 'audit',
                    unqualified_readouts=[], panel_sha256=manifest['sha256'])
                snapshots[item['run_id']] = done['sha256']
            p.save_receipt(parent, reg, snapshots=snapshots)
        with patch.object(r, 'registered', return_value=(spec, cfg, base, variant, reg)), \
             patch('diverge_pts1.workflow.paired_integrity', return_value=[]):
            verified = r.verify('fixture')
            self.assertFalse(verified['fresh_numerical_qualified'])
            self.assertEqual(verified['fresh_reference_unqualified'], 6)
            exported = r.export('fixture')
        self.assertFalse(exported['checkpoints_included']); self.assertFalse(exported['REMOTE_EXPERIMENT_VERIFIED'])
        with zipfile.ZipFile(exported['zip']) as archive:
            names = archive.namelist()
            inventory = json.loads(archive.read('pts1_results_only/inventory.json'))
        self.assertEqual(len(inventory['files'])+1, len(names))
        self.assertTrue(any(n.endswith('reports/summary.json') for n in names))
        self.assertFalse(any(n.endswith('.pt') or '/runs/' in n or '/stages/' in n for n in names))

    def test_10_source_bound_registration_and_explicit_consent(self):
        spec, cfg, base, variant = p.load('config/diverge_pts1.yaml')
        self.assertFalse(p.plan(spec, cfg, base, variant)['architecture_freeze_authorized'])
        with patch.object(p, 'registered', return_value=(spec, cfg, base, variant, {'sha256': 'right'})):
            for job in [{'accept': False}, {'accept': True, 'registration_sha256': 'wrong'}]:
                with self.assertRaisesRegex(ValueError, 'accept:true'):
                    p.approve('fixture', job)

    def test_11_canonical_cached_native_parity_on_two_pairs(self):
        cfg, base = configuration(); cfg['solver']['steps'] = 10
        cfg['phase_b'] = copy.deepcopy(p.load('config/diverge_pts1.yaml')[1]['phase_b'])
        model = PilotModel(cfg, base, arms(cfg)['D8'], encoders=encoders(base))
        model.configure_support([1, 1]); model.configure_stage('joint')
        for value in ['car_available', 'class_available', 'utility_available']:
            getattr(model.calibration, value).fill_(True)
        raw = batch(); clean = {**raw, 'view': ['clean', 'clean']}
        stress = {**raw, 'pixel_values': raw['pixel_values']*.95, 'view': ['stress', 'stress']}
        role = SimpleNamespace(role='development', split='train')
        spec = {'panel_seed': 2026, 'panel_epoch': 0, 'views': ['clean', 'stress']}
        before = state_hash(model.state_dict())
        with patch.object(e, 'role_loader', return_value=[clean, stress]):
            values, canonical = e.encode(model, role, cfg, base, spec, torch.device('cpu'), threshold=.5)
        policy = next(x for x in e.policies() if x['policy_id'] == 'D8_native')
        output = e.forward(model, values, base, policy, {})
        replay = e.prediction_rows(canonical, output, .5, policy['policy_id'])
        proof = e.parity(canonical, replay, cfg['phase_b']['parity'], precision='fp32')
        self.assertEqual(proof['status'], 'passed'); self.assertEqual(proof['decision_disagreements'], 0)
        self.assertEqual(before, state_hash(model.state_dict()))

    def test_12_shared_handoff_and_retirement_orchestration_mocked(self):
        # The real orchestration/bundle/parity/retention code runs; stage training
        # and auxiliary fitting are mocked. This dispatches zero optimizer steps.
        cfg, base = configuration(); cfg = copy.deepcopy(cfg); base = copy.deepcopy(base)
        cfg['phase_b'] = copy.deepcopy(p.load('config/diverge_pts1.yaml')[1]['phase_b'])
        cfg['output_root'] = str(self.folder/'orchestration'); cfg['protocol_id'] = 'pts1_fixture'
        cfg['execution']['require_cuda'] = False
        variant = arms(cfg)['D8']; spec = {'panel_seed': 2026, 'panel_epoch': 0, 'views': ['clean', 'stress']}
        raw = batch(); clean = {**raw, 'view': ['clean', 'clean']}
        stress = {**raw, 'pixel_values': raw['pixel_values']*.95, 'view': ['stress', 'stress']}
        role = type('TensorRole', (), {'__len__': lambda self: len(self.rows)})()
        role.role = 'fit'; role.rows = [{'label': 0}, {'label': 1}]
        roles = {'fit': role, 'development': SimpleNamespace(role='development')}
        role_record = {'sha256': 'fixture-role-record'}
        reg = {'sha256': 'mocked-orchestration', 'roles_sha256': role_record['sha256'],
            'numerical_environment': numerical_environment(),
            'plan': {'execution_source': {'parent_training_sha256': source_manifest()['training_sha256']}, 'variant': variant}}
        def factory(config, runtime, recipe, **kwargs):
            model = PilotModel(config, runtime, recipe, encoders=encoders(runtime), **kwargs)
            for name in ['car_available', 'class_available', 'utility_available']:
                getattr(model.calibration, name).fill_(True)
            return model
        def fake_stage(model, folder, stage, bind, config, runtime, used_roles, used_spec, device, aux_opts, **kwargs):
            folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
            model.configure_stage(stage)
            initial = {'state_sha256': state_hash(model.state_dict()),
                'representation_sha256': representation_hash(model),
                'aux_optimizer_sha256': t.structure_hash({k: v.state_dict() for k, v in aux_opts.items()}),
                'main_optimizer_entries': 0,
                'trainable_encoder_projector_parameters': sum(p.numel() for p in model.encoders.parameters() if p.requires_grad)}
            rows, threshold, score = t.selection(model, used_roles, config, runtime, used_spec, device)
            history = [{'epoch': 1, 'exposure': {'samples': 2, 'ordered_inputs_sha256': 'fixture-ordered-inputs'},
                'optimizer_updates': 0}]
            write_json(folder/'history.json', history)
            if stage == 'joint':
                write_csv(folder/'panel_epoch_1.csv', [{**r, 'threshold': kwargs['reference_t0'],
                    'prediction': int(r['prob_1'] >= kwargs['reference_t0'])} for r in rows])
            write_csv(folder/'development_predictions.csv', rows)
            write_json(folder/'selected_development.json', {'epoch': 1, 'threshold': threshold, 'score': score})
            auxiliary = {'qualified_transfer': True, 'main_snapshot_sha256': checkpoint.main_snapshot(model)}
            optimizer = t._optimizer(model, runtime, stage)
            payload = checkpoint.state(model, optimizer, _scheduler(optimizer, runtime, 1),
                _grad_scaler('fp32', device), aux_opts, binding=bind, stage=stage, epoch=1,
                history=history, early={'best': score['mean_macro_f1']}, threshold=threshold,
                auxiliary=auxiliary, updates={'total': 0, 'by_role': {}})
            resolved = kwargs.get('paired_plan') or {'training': copy.deepcopy(runtime['training'])}
            payload['resolved_runtime'] = resolved
            for name in ['best.pt', 'last.pt']:
                checkpoint.save(folder/name, payload)
            record = sealed({'initial': initial, 'resolved_runtime_sha256': digest(resolved)})
            return payload, record
        with patch.object(t, 'registered', return_value=(spec, cfg, base, variant, reg)), \
             patch('diverge_pts1.data.prepare', return_value=(roles, role_record)), \
             patch('diverge_pts1.workflow.require_preflight', return_value={}), \
             patch.object(t, 'PilotModel', side_effect=factory), patch.object(t, 'run_stage', side_effect=fake_stage), \
             patch.object(t, 'role_loader', return_value=[clean, stress]):
            result = t.train('fixture')
            self.assertEqual(len(result['snapshots']), 6)
            again = t.train('fixture')
            self.assertTrue(all(x['status'] == 'verified_existing' for x in again['snapshots']))
        root = root_of(cfg)
        for item in p.roster():
            run = root/'runs'/item['run_id']
            self.assertTrue((run/'evaluation_bundle.pt').exists())
            self.assertFalse(list(run.rglob('best.pt'))); self.assertFalse(list(run.rglob('last.pt')))
            if item['arm'] == 'J0':
                self.assertTrue((run/'fork_auxiliary.pt').exists())

    def test_13_processor_wiring_is_cached_and_metadata_prep_is_lazy(self):
        from diverge_pts1 import data
        cfg, base = configuration(); cfg = copy.deepcopy(cfg)
        cfg['output_root'] = str(self.folder/'processor'); cfg['protocol_id'] = 'pts1_fixture'
        spec = {'validation': {}}
        tokenizer, processor = object(), object()
        with patch('bmrga.models.encoders.load_processors', return_value=(tokenizer, processor)) as load, \
             patch.object(data, 'official_dataset', return_value='fixture-dataset') as dataset, \
             patch.object(data, 'build_roles', return_value=({}, {})), \
             patch.object(data, 'split_development', return_value=({}, {})), patch.object(data, 'write_immutable'):
            data.prepare(cfg, base, spec)
            load.assert_not_called()
            self.assertEqual(dataset.call_args.args[2:], (None, None))
            data.prepare(cfg, base, spec, with_processors=True)
            self.assertEqual(dataset.call_args.args[2:], (tokenizer, processor))
            self.assertTrue(load.call_args.args[0]['model']['local_files_only'])


if __name__ == '__main__':
    unittest.main()
