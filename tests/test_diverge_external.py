"""Two synthetic pairs, metadata-only cohort fixtures, three real optimizer updates."""
import copy
import json
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch
from diverge_v2_helpers import configuration, encoders, batch
from tools.diverge_core.common import ROOT, sealed, write_json, read_sealed, file_hash
from diverge_v2.provenance import root_of, write_csv, source_manifest, config_identity
from diverge_v2.canonical import state_hash, parity
from diverge_v2 import checkpoint
from diverge_pts1.model import PilotModel
from diverge_pts1 import training as stages
from diverge_confirmatory.protocol import variants, load as proposal_load, benchmark
from diverge_closure.protocol import load as closure_load
from diverge_external import protocol as p, data, evaluation as e, reporting as r, numerics
from diverge_external.cache import PanelCache
from diverge_external.model import ExternalModel, rescaled

ACTUAL_OPTIMIZER_STEPS = 0


def tiny(arm='PR'):
    cfg, base = configuration()
    cfg['phase_b'] = copy.deepcopy(closure_load('config/diverge_closure.yaml')[1]['phase_b'])
    cfg['diagnostics'].update(reference_samples=1, max_cached_samples=2, matching_iterations=1)
    cfg['execution']['require_cuda'] = False
    cfg['training']['stages'] = {k: {**v, 'epochs': 1} for k, v in cfg['training']['stages'].items()}
    model = ExternalModel(cfg, base, variants()[arm], encoders=encoders(base))
    model.configure_support([1, 1])
    for key in ('car_available', 'utility_available', 'class_available'): getattr(model.calibration, key).fill_(True)
    model.configure_stage('joint'); model.eval()
    return cfg, base, model


def raw_rows(role):
    result = []
    for view in ('clean', 'stress'):
        for i in range(2):
            logits = [1., -1.] if i == 0 else [-1., 1.]
            prob = torch.tensor(logits).softmax(-1).tolist()
            row = {'id': f'fixture-{i}', 'view': view, 'role': role, 'target': i,
                'input_sha256': f'input-{i}-{view}-{role}', 'group_id': f'group-{i}',
                'threshold': .5, 'prediction': i}
            for c in (0, 1):
                for prefix in ('', 'base_'): row.update({prefix+'logit_'+str(c): logits[c], prefix+'prob_'+str(c): prob[c]})
            result.append(row)
    return result


class ExternalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(2026)
        base = ROOT/'outputs/tmp_external'; base.mkdir(parents=True, exist_ok=True)
        cls.tmp = tempfile.TemporaryDirectory(dir=base); cls.folder = Path(cls.tmp.name).resolve()
        if not cls.folder.is_relative_to(base.resolve()): raise ValueError('Fixture must remain on project D: storage')

    @classmethod
    def tearDownClass(cls):
        for handler in list(logging.getLogger().handlers): handler.close(); logging.getLogger().removeHandler(handler)
        cls.tmp.cleanup()

    def test_01_external_schema_preserves_the_locked_numerics(self):
        spec = p.load('config/diverge_external.yaml'); pspec = proposal_load('config/diverge_confirmatory.yaml')
        _, cfg, base, _ = closure_load('config/diverge_closure.yaml')
        doc = {'sha256': spec['protocol_sha256'], 'parent_recipe_lock_sha256': spec['recipe_lock_sha256'],
            'role_policy': {**cfg['roles'], 'source_ids_authoritative': True},
            'benchmark_data_contract': benchmark(pspec)['data'], 'encoder_contract': base['model'],
            'runtime': base['training'], 'training': cfg['training'],
            'derivative_and_parity_policy': {k: cfg['phase_b'][k] for k in ('parity', 'verification', 'numerical_sampling')}}
        with patch.object(p, 'remote_only'), patch.object(p.parent, 'verify'), patch.object(p, 'read_sealed', return_value=doc):
            _, actual, reference, _ = p.context('config/diverge_external.yaml')
        self.assertEqual(reference['data']['dataset'], 'mm_health')
        self.assertEqual(actual['geometry'], cfg['geometry']); self.assertEqual(actual['solver'], cfg['solver'])
        self.assertEqual(actual['training'], cfg['training']); self.assertTrue(actual['phase_b']['literal_target_mass'])
        self.assertTrue(actual['roles']['source_ids_authoritative'])
        self.assertEqual(actual['phase_b']['verification'], cfg['phase_b']['verification'])
        self.assertNotEqual(root_of(actual), root_of(cfg))

    def test_02_all_ten_native_heads_equal_the_reviewed_models(self):
        inputs = {k: v for k, v in batch().items() if k in ('input_ids', 'attention_mask', 'pixel_values')}
        for arm in variants():
            cfg, base, model = tiny(arm)
            old = PilotModel(cfg, base, model.variant, encoders=encoders(base)); old.load_state_dict(model.state_dict())
            old.configure_stage('joint'); old.eval()
            with torch.no_grad(): a, b = model(**inputs), old(**inputs)
            torch.testing.assert_close(a['logits'], b['logits'], rtol=0, atol=0)
            self.assertTrue(torch.isfinite(a['logits']).all())
            if not model.legacy: self.assertTrue(torch.equal(a['delta'][:, 0], torch.zeros_like(a['delta'][:, 0])))

    def test_03_bounded_cache_score_geometry_and_canonical_matching(self):
        raw = batch(); loader = [{**raw, 'view': ['clean']*2}, {**raw, 'view': ['stress']*2}]
        for arm in ('PR', 'DIRECT_LOGIT', 'SCALAR', 'GATE'):
            cfg, base, model = tiny(arm); before = state_hash(model.state_dict())
            cache = PanelCache(self.folder/arm, cfg, torch.device('cpu'))
            native = cache.capture(model, loader, base, role='development', threshold=.5)
            self.assertEqual(len(cache.files), 2); self.assertEqual(len(native), 4)
            amplitude = [.7] if arm in ('DIRECT_LOGIT', 'SCALAR') else [.7, .7]
            expected = cache.rows(model, native, .5, amplitude, condition='matched')
            from diverge_v2.canonical import capture
            with e.scaled(model, amplitude): actual = capture(model, loader, base, torch.device('cpu'), adapt=True, role='development', threshold=.5)
            self.assertEqual(parity(expected, actual, cfg['phase_b']['parity'])['status'], 'passed')
            self.assertEqual(state_hash(model.state_dict()), before)
            self.assertIn('logit_l2', cache.distribution(model, amplitude))
            diagnostics = cache.solver_diagnostics(model, native, amplitude, 'matched')
            self.assertEqual({v['view'] for v in diagnostics}, {'clean', 'stress'})
            self.assertTrue(all(v['box_violation_max'] <= 1e-6 for v in diagnostics)); cache.clear()

    def test_04_small_native_archives_qualify_both_legacy_and_v2_derivatives(self):
        raw = batch(); loader = [{**raw, 'view': ['clean']*2}]
        for arm in ('PR', 'V1_INDEPENDENT'):
            cfg, base, model = tiny(arm); folder = self.folder/('numeric_'+arm)
            cache = PanelCache(folder, cfg, torch.device('cpu'))
            rows = cache.capture(model, loader, base, role='development', threshold=.5)
            numerics.archive(cache, rows, cfg, folder/'numerics', model)
            results = numerics.check_archive(folder/'numerics', cfg)
            self.assertEqual(len(results), 1); self.assertTrue(results[0]['derivatives_qualified'])
            self.assertTrue(results[0]['qualified']); cache.clear()

    def test_05_membership_audit_detects_train_and_validation_test_overlap(self):
        cfg = tiny()[0]; settings = {**cfg['roles'], 'source_ids_authoritative': True}
        a = {'id': 'a', 'split': 'train', 'text_sha256': 't-a', 'image_sha256': 'i-a', 'phash': 0,
            'normalized_text': 'train-only', 'source:source_id': 'source-a'}
        b = {'id': 'b', 'split': 'test', 'text_sha256': 't-b', 'image_sha256': 'i-b', 'phash': 2**64-1,
            'normalized_text': 'different test', 'source:source_id': 'source-b'}
        roles = {'roles': {'fit': ['a']}, 'samples': [{**a, 'group_id': 'g-a'}], 'source_grouping_status': 'authoritative'}
        self.assertEqual(data.inspect([a, b], roles, settings)['material_overlap_count'], 0)
        self.assertGreater(data.inspect([a, {**b, 'image_sha256': 'i-a'}], roles, settings)['material_overlap_count'], 0)
        c = {**b, 'id': 'c', 'split': 'validation'}
        self.assertGreater(data.inspect([a, b, c], roles, settings)['material_overlap_count'], 0)

    def test_06_unauthorized_test_stops_before_dataset_or_model_construction(self):
        cfg, base, model = tiny(); values = ({}, cfg, base, {}, {})
        with patch.object(p, 'registered', return_value=values), \
             patch.object(r, 'require_test_authorization', side_effect=ValueError('test remains closed')), \
             patch.object(e, 'official_dataset') as dataset, patch.object(e, 'prepare_roles') as roles:
            with self.assertRaisesRegex(ValueError, 'test remains closed'): e.phase('fixture', 'test')
            dataset.assert_not_called(); roles.assert_not_called()
        for job in ({'accept': False}, {'accept': True, 'request_sha256': 'wrong'}):
            with self.assertRaisesRegex(ValueError, 'Explicit acceptance'): p._consent(job, 'right', 'test')

    def test_07_raw_probabilities_and_frozen_thresholds_are_verified(self):
        from diverge_external import metrics
        cfg, _, _ = tiny(); rows = raw_rows('test'); metrics.check(rows, cfg, role='test', threshold=.5)
        altered = copy.deepcopy(rows); altered[0]['prob_1'] = .9
        with self.assertRaisesRegex(ValueError, 'integrity'): metrics.check(altered, cfg, role='test', threshold=.5)
        with self.assertRaisesRegex(ValueError, 'threshold'): metrics.check(rows, cfg, role='test', threshold=.7)

    def test_08_run_training_never_dispatches_test(self):
        from tools.diverge_external import dispatch
        spec = p.load('config/diverge_external.yaml'); spec['output_root'] = str(self.folder); spec['protocol_id'] = 'dispatch'
        calls = []
        def phase(path, role): calls.append(role)
        with patch.object(p, 'load', return_value=spec), patch.object(p, 'remote_only'), \
             patch('diverge_external.training.preflight'), patch('diverge_external.training.train'), \
             patch('diverge_external.training.verify_training'), patch.object(e, 'phase', side_effect=phase), \
             patch.object(numerics, 'verify'), patch.object(r, 'prepare_evaluation', return_value={'test_opened': False}):
            self.assertFalse(dispatch({'action': 'run_training', 'specification': 'fixture'})['test_opened'])
        self.assertEqual(calls, ['development', 'validation_audit', 'validation']); self.assertNotIn('test', calls)

    def mocked_values(self):
        cfg, base, model = tiny(); cfg = copy.deepcopy(cfg); cfg['protocol_id'] = 'report_fixture'
        cfg['output_root'] = str(self.folder); root = root_of(cfg); root.mkdir(parents=True, exist_ok=True)
        spec = p.load('config/diverge_external.yaml')
        items = [{'run_id': f'{arm}__seed_{seed}', 'arm': arm, 'seed': seed, 'variant': value}
                 for seed in p.parent.SEEDS for arm, value in variants().items()]
        doc = {'primary_contrasts': [['PR', a] for a in p.parent.PRIMARY_CONTROLS],
            'secondary_contrasts': [['PR', a] for a in p.parent.RETAINED],
            'statistics': {**cfg['statistics'], 'bootstrap_iterations': 2}, 'source': {}}
        reg = sealed({'runs': items, 'seeds': p.parent.SEEDS, 'source': {'files': {}},
            'recipe_lock_sha256': 'fixture-lock', 'statistics': doc['statistics'],
            'test_exposure': {'status': 'synthetic_fixture'}, 'parent_qualification_limits': {'failed_matches_retained': 10}})
        values = (spec, cfg, base, doc, reg); completions = {}
        for item in items:
            run = root/'runs'/item['run_id']; run.mkdir(parents=True, exist_ok=True)
            run.joinpath('evaluation_bundle.pt').write_bytes(b'tiny fixture; not model weights')
            complete = sealed({'binding': {'fixture': True}, 'status': 'complete', 'state_sha256': 'synthetic-model-state',
                'files': {'evaluation_bundle.pt': file_hash(run/'evaluation_bundle.pt')}})
            completions[item['run_id']] = complete
            for name in ('completion.json', 'evaluation_bundle.json', 'selected_development.json', 'efficiency.json', 'prediction_parity.json'):
                write_json(run/name, complete)
        consent = sealed({'kind': 'mocked_test_consent'}); training = sealed({'models': list(completions)})
        write_json(root/'training_verification.json', training)
        for phase in ('development', 'validation_audit', 'validation', 'test'):
            snapshots = {}; folder = root/phase; panel = sealed({'role': phase, 'synthetic': True})
            write_json(folder/'panel_manifest.json', panel)
            for item in items:
                target = folder/item['run_id']; target.mkdir(parents=True, exist_ok=True)
                if phase == 'development':
                    info = {'qualified': not (item['arm'] == 'GATE' and item['seed'] == 46), 'status': 'matched', 'criteria': ['logit_l2'], 'scales': [1., 1.]}
                    if len(e.conditions(item)) == 1: info.update(qualified=False, status='not_applicable_reference_scope')
                    write_json(target/'matching.json', sealed(info))
                    write_json(target/'thresholds.json', sealed({'base_threshold': .5,
                        'conditions': {c: {'selection_refit': .5, 'PR_shared': .5, 'fixed_05': .5} for c in e.conditions(item)}}))
                for condition in e.conditions(item): write_csv(target/(condition+'_predictions.csv'), raw_rows(phase))
                done = p.save_receipt(target, reg, source_completion_sha256=completions[item['run_id']]['sha256'],
                    panel_sha256=panel['sha256'], native_state_sha256='synthetic-model-state',
                    native_and_matched_parity='passed', test_authorization_sha256=consent['sha256'] if phase == 'test' else None)
                snapshots[item['run_id']] = done['sha256']
            p.save_receipt(folder, reg, snapshots=snapshots)
        p.save_receipt(root/'numerical', reg, cases=25, qualified_references=25, derivative_failures=0)
        for name in ('registration.json', 'training_approval.json', 'preflight.json', 'data_roles.json', 'evaluation_request.json', 'evaluation_approval.json'):
            write_json(root/name, reg)
        return values, completions, consent, training

    def test_09_mocked_complete_report_retains_failed_matches_and_exports_no_weights(self):
        values, complete, consent, training = self.mocked_values(); root = root_of(values[1])
        protocol_root = self.folder/'protocol_export_fixture'; (protocol_root/'parent').mkdir(parents=True, exist_ok=True)
        for name in ('protocol_draft.json', 'protocol.md', 'parent/recipe_lock.json'):
            (protocol_root/name).write_bytes(b'synthetic protocol metadata')
        reviewed_proposal = proposal_load('config/diverge_confirmatory.yaml')
        with patch.object(p, 'registered', return_value=values), \
             patch.object(r, 'verify_training', return_value=training), \
             patch.object(r, 'require_test_authorization', return_value=consent), \
             patch.object(r, 'verify_run', side_effect=lambda unused, item: complete[item['run_id']]), \
             patch.object(p.parent, 'load', return_value=reviewed_proposal), \
             patch.object(p.parent, 'parent_evidence', return_value=({}, {})), patch.object(p.parent, 'output', return_value=protocol_root):
            result = r.verify('fixture'); self.assertEqual(result['matching_qualified'], 29)
            summary = r.report('fixture'); self.assertFalse(summary['REMOTE_EXPERIMENT_VERIFIED'])
            self.assertFalse(summary['scientific_superiority_claimed']); self.assertEqual(summary['models_complete'], 50)
            exported = r.export('fixture')
            with zipfile.ZipFile(exported['zip']) as z:
                self.assertFalse(any(Path(n).suffix in ('.pt', '.safetensors') or '/runs/' in n for n in z.namelist()))
            retired = r.retire_controls('fixture'); self.assertEqual(len(retired['retired']), 45)
            self.assertTrue(all((root/'runs'/f'PR__seed_{s}'/'evaluation_bundle.pt').exists() for s in p.parent.SEEDS))

    def test_10_concrete_approval_rejects_unknown_job_keys(self):
        from tools.diverge_external import arguments
        f = self.folder/'bad.yaml'; f.write_bytes(b'action: evaluate\nspecification: config/diverge_external.yaml\nforce: true\n')
        with self.assertRaisesRegex(ValueError, 'unknown/incomplete'): arguments(f)

    def test_11_qualification_requires_active_calibrators_without_weakening_scalar_control(self):
        from diverge_external.training import qualification
        good = {'auxiliary': {'local_class': [{'qualified': True}, {'qualified': True}]}}
        complete = {'qualified_transfer': False}
        scalar = {'run_id': 'SCALAR__seed_7', 'variant': variants()['SCALAR']}
        scope = qualification(scalar, complete, good)
        self.assertFalse(scope['transfer_required']); self.assertTrue(scope['class_calibration_required'])
        for arm in ('PR', 'AFFINE', 'DIRECT_LOGIT', 'GATE'):
            with self.assertRaisesRegex(ValueError, 'Directed CAR/utility'):
                qualification({'run_id': arm+'__seed_7', 'variant': variants()[arm]}, complete, good)
        with self.assertRaisesRegex(ValueError, 'local-class'):
            qualification(scalar, complete, {'auxiliary': {'local_class': [{'qualified': False}, {'qualified': True}]}})

    def test_12_training_gate_rejects_mixed_snapshot_metadata(self):
        from diverge_external import training as t
        cfg, base, model = tiny(); cfg['protocol_id'] = 'snapshot_gate_fixture'; cfg['output_root'] = str(self.folder)
        items = [{'run_id': f'{arm}__seed_{seed}', 'arm': arm, 'seed': seed, 'variant': value}
                 for seed in p.parent.SEEDS for arm, value in variants().items()]
        reg = sealed({'runs': items}); values = ({}, cfg, base, {}, reg)
        complete = {'binding': {'fixture': True}, 'state_sha256': 'state', 'qualified_transfer': True,
            'files': {'development_predictions.csv': 'prediction-hash'}, 'sha256': 'synthetic-completion'}
        meta = {'binding': complete['binding'], 'state_sha256': 'state', 'development_predictions_sha256': 'prediction-hash',
            'auxiliary': {'qualified_transfer': True, 'local_class': [{'qualified': True}, {'qualified': True}]}, 'sha256': 'synthetic-bundle-metadata'}
        def read(path): return {'status': 'passed'} if Path(path).name == 'prediction_parity.json' else meta
        with patch.object(p, 'registered', return_value=values), patch.object(t, 'verify_run', return_value=complete), \
             patch.object(t, 'read_sealed', side_effect=read):
            result = t.verify_training('fixture'); self.assertTrue(result['all_50_training_bundles_qualified'])
            self.assertEqual(len(result['models']), 50)
            meta['state_sha256'] = 'different-snapshot'
            with self.assertRaisesRegex(ValueError, 'bundle reload'): t.verify_training('fixture')

    def test_99_three_updates_stage_resume_bundle_parity_and_checkpoint_retention(self):
        global ACTUAL_OPTIMIZER_STEPS
        cfg, base, model = tiny('PR'); cfg['protocol_id'] = 'optimizer_fixture'; cfg['output_root'] = str(self.folder)
        root = root_of(cfg); root.mkdir(parents=True, exist_ok=True)
        raw = batch(); raw['view'] = ['student']*2
        class Role:
            rows = [{'id': 'fixture-a', 'label': 0}, {'id': 'fixture-b', 'label': 1}]
            def __len__(self): return 2
        roles = {key: Role() for key in ('fit', 'development')}
        def loader(role, cfg, base, seed, epoch, **kwargs):
            views = kwargs.get('views', ['student'])
            return [{**raw, 'view': [view]*2} for view in views]
        def refit(m, *args, **kwargs):
            return {'main_snapshot_sha256': checkpoint.main_snapshot(m), 'qualified_transfer': True}
        def resolve(runtime, cfg, model, example, device, training):
            return {'batch_size': 2, 'accumulation_steps': 1}
        bind = {'numerical_sha256': source_manifest()['training_sha256'], 'source_scope': 'training',
            'run_id': 'PR__seed_7', 'seed': 7, 'config_sha256': config_identity(cfg, base), 'evidence_status': 'smoke'}
        spec = {'panel_seed': 2026, 'panel_epoch': 0, 'views': ['clean', 'stress']}
        class Budget(stages.UpdateBudget):
            def step(self, *args, **kwargs):
                global ACTUAL_OPTIMIZER_STEPS
                super().step(*args, **kwargs); ACTUAL_OPTIMIZER_STEPS = self.total
        opts = stages._aux_optimizers(model, base); budget = Budget(3); auxiliary = None; t0 = None
        with patch.object(stages, 'role_loader', side_effect=loader), patch.object(stages, 'refit', side_effect=refit), \
             patch.object(stages, 'resolve_batches', side_effect=resolve):
            for stage in ('base', 'evidence', 'joint'):
                selected, record = stages.run_stage(model, root/'stages'/stage, stage, bind, cfg, base, roles, spec,
                    torch.device('cpu'), opts, auxiliary=auxiliary, reference_t0=t0, budget=budget)
                auxiliary = selected['auxiliary']; t0 = selected['threshold']
            again, _ = stages.run_stage(model, root/'stages/joint', 'joint', bind, cfg, base, roles, spec,
                torch.device('cpu'), opts, auxiliary=auxiliary, reference_t0=t0, budget=budget)
            self.assertEqual(again['main_snapshot_sha256'], selected['main_snapshot_sha256'])
            proof = stages.finalize(root, root/'stages/joint', model, selected, bind, cfg, base, base, roles, spec, torch.device('cpu'))
        ACTUAL_OPTIMIZER_STEPS = budget.total; self.assertEqual(budget.total, 3); self.assertEqual(proof['status'], 'passed')
        files = [f for f in root.rglob('*') if f.is_file() and f.name not in ('best.pt', 'last.pt', 'completion.json')]
        checkpoint.completion(root, bind, files)
        stages.retire_resume_states(root, bind)
        self.assertFalse(list(root.rglob('best.pt'))); self.assertFalse(list(root.rglob('last.pt')))
        self.assertTrue((root/'evaluation_bundle.pt').exists())


if __name__ == '__main__': unittest.main()
