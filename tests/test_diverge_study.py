"""Two tensor pairs, at most eight metadata rows, TWO optimizer steps total."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

from study_fixtures import configuration, encoders
from diverge.config import CLEAN_MM_PROTOCOL, validate_config
from diverge.core.canonical import state_hash
from diverge.core import checkpoint
from diverge.core.canonical import capture
from diverge.core.provenance import numerical_environment, source_manifest, write_csv
from diverge.records import write_json
from diverge.core.rng import capture_rng
from study_fixtures import batch
from diverge.core.reference import numpy_problem, solve_reference
from diverge.core.verification import independent_derivatives
from diverge.records import ROOT, digest, file_hash, read_yaml, sealed, write_immutable
from diverge import controls, data, dose, evaluation, metrics, model, panels, protocol, statistics, training
from diverge import mechanistic as workflow
from diverge.artifacts import save_receipt, seed_directory

ACTUAL_OPTIMIZER_STEPS = 0
TINY_FP64_CASES = 0


def tiny_model(arm='PR'):
    cfg, base = configuration()
    cfg['solver']['steps'] = 10
    torch.manual_seed(250)
    native = model.Model(cfg, base, protocol.variants(cfg)[arm], encoders=encoders(base))
    native.configure_support([2, 2]); native.configure_stage('joint'); native.eval()
    # Synthetic qualification buffers only; never exported as trained evidence.
    native.calibration.class_available.fill_(True)
    native.calibration.car_available.fill_(True)
    native.calibration.utility_available.fill_(True)
    return native, cfg, base


def tiny_panel(role='policy_selection'):
    torch.manual_seed(251)
    return panels.Panel({'text': torch.randn(2, 8), 'vision': torch.randn(2, 8)},
        [{'id': str(i), 'view': 'clean', 'role': role, 'group_id': str(i), 'target': i,
          'input_sha256': digest([role, i])} for i in range(2)])


def fake_rows(alpha=1., multiplier=1., role='policy_selection'):
    values = []
    for i, (target, base) in enumerate(((0, .2), (1, .8), (1, .2), (0, .8))):
        probability = base if i < 2 or alpha < .25 else (1-.15 if target else .15)
        margin = math.log(probability/(1-probability))
        baseline = math.log(base/(1-base))
        values.append({'id': str(i), 'role': role, 'view': 'clean', 'group_id': str(i),
            'target': target, 'prob_0': 1-probability, 'prob_1': probability,
            'base_prob_0': 1-base, 'base_prob_1': base, 'logit_0': -margin/2, 'logit_1': margin/2,
            'base_logit_0': -baseline/2, 'base_logit_1': baseline/2,
            'centered_logit_delta_l2': (i+1)*alpha*multiplier})
    return values


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.spec = protocol.load('config/study.yaml')
        parent = ROOT/'outputs'; parent.mkdir(parents=True, exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(dir=parent)
        cls.folder = Path(cls.temp.name).resolve()
        if not cls.folder.is_relative_to(parent.resolve()):
            raise ValueError('Unsafe synthetic fixture directory')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_01_plan_and_paired_training_contract(self):
        with patch('diverge.encoders.load_processors', side_effect=AssertionError('No pretrained access')):
            plan = protocol.plan('config/study.yaml')
            self.assertEqual(plan['fresh_final_models'], 120)
            self.assertEqual(plan['shared_base_evidence_warmups'], 20)
            self.assertFalse(plan['new_training_dispatched'])
        for dataset in self.spec['datasets']:
            cfg, base = protocol.model_context(self.spec, dataset)
            self.assertEqual([s['epochs'] for s in cfg['training']['stages'].values()], [4, 2, 6])
            self.assertTrue(cfg['checks']['literal_target_mass'])
            self.assertEqual(cfg['checks']['verification']['gradient_atol'], 1e-6)
            self.assertTrue(base['model']['local_files_only'])

    def test_02_local_full_execution_guard(self):
        with patch.dict('os.environ', {}, clear=True):
            for call in (workflow.run_all, workflow.prepare, workflow.preflight, data.prepare_raw):
                with self.assertRaisesRegex(RuntimeError, 'remote only'):
                    call('config/study.yaml')

    def test_mm_health_clean_split_accepts_archived_protocol_identifier(self):
        _, current = protocol.model_context(self.spec, 'mm_health')
        self.assertEqual(current['data']['split_protocol'], CLEAN_MM_PROTOCOL)
        archived = copy.deepcopy(current)
        archived['data']['split_protocol'] = 'clean_exact_pairs_v1'
        self.assertEqual(validate_config(archived), current)
        archived['data']['clean_split_priority'] = ['train', 'validation', 'test']
        with self.assertRaisesRegex(ValueError, 'split priority'):
            validate_config(archived)

    def test_03_membership_priority_does_not_alter_test(self):
        records = [{'id': 'a', 'split': 'train'}, {'id': 'b', 'split': 'validation'},
                   {'id': 'c', 'split': 'test'}, {'id': 'd', 'split': 'train'}]
        findings = [{'left_id': 'a', 'left_split': 'train', 'right_id': 'c', 'right_split': 'test', 'kind': 'image_sha256'}]
        original, retained, excluded = data.resolve_membership(records, findings, 'mm_health')
        self.assertEqual(retained['test'], original['test'])
        self.assertEqual(retained['train'], ['d']); self.assertEqual(excluded[0]['id'], 'a')
        with self.assertRaisesRegex(ValueError, 'separately reviewed'):
            data.resolve_membership(records, findings, 'mirage_news')

    def test_04_attention_mask_protects_boundaries_and_cues(self):
        ids = torch.tensor([1, 2, 3, 4, 5, 6, 0, 0]); mask = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0])
        result = data.mask_attention(ids, mask, 25, 1., {3})
        self.assertEqual(result.tolist(), [1, 0, 1, 0, 0, 1, 0, 0])
        self.assertTrue(torch.equal(result, data.mask_attention(ids, mask, 25, 1., {3})))

    def test_05_exact_groups_are_label_blind(self):
        records = [{'id': 'a', 'text_sha256': 'x', 'image_sha256': '1'},
                   {'id': 'b', 'text_sha256': 'y', 'image_sha256': '1'},
                   {'id': 'c', 'text_sha256': 'z', 'image_sha256': '3'}]
        groups = data.exact_groups(records)
        self.assertEqual(groups['a'], groups['b']); self.assertNotEqual(groups['a'], groups['c'])

    def test_06_warmup_transplant_preserves_child_recipe(self):
        parent, _, _ = tiny_model('PR'); child, _, _ = tiny_model('PR_TEXT')
        recipe = child._direction_recipe.clone()
        with self.assertRaisesRegex(ValueError, 'differs from the model'):
            child.load_state_dict(parent.state_dict())
        model.transplant_warmup(child, parent.state_dict())
        self.assertTrue(torch.equal(recipe, child._direction_recipe))
        self.assertEqual(state_hash(model.common_state(child.state_dict())), state_hash(model.common_state(parent.state_dict())))

    def test_07_native_helper_parity_and_feasible_amplitude(self):
        native, _, runtime = tiny_model(); panel = tiny_panel()
        with torch.no_grad():
            direct = native.classify_embeddings(panel.encoded, adapt=True)
            declared = model.evaluate_encoded(native, panel.encoded, model.primary_policies()['pr'])
            torch.testing.assert_close(direct['logits'], declared['logits'], atol=1e-6, rtol=1e-5)
            zero = model.amplitude(native, declared, 0.)
            torch.testing.assert_close(zero['logits'], zero['base_logits'], atol=1e-6, rtol=1e-5)
            with self.assertRaises(ValueError): model.amplitude(native, declared, 1.1)
            rows, _ = panels.predict(panel, native, runtime, torch.device('cpu'), model.primary_policies()['pr'])
            for i, row in enumerate(rows):
                metric_change = direct['delta'][i, 1]
                anchor_change = direct['coefficients'][1]['q'][i] @ metric_change
                self.assertAlmostEqual(row['anchor_l2_vision'], float(anchor_change.norm()), places=6)
                self.assertAlmostEqual(row['weight_mae_vision'], float(metric_change.abs().mean()), places=6)

    def test_08_donor_message_only_and_no_transfer_invariance(self):
        native, _, _ = tiny_model(); panel = tiny_panel()
        with torch.no_grad():
            original = native.classify_embeddings(panel.encoded, adapt=False)
            donor = original['evidence']['p'].flip(0)
            altered = model.donor_message(original, donor, torch.full((2, 2), .25))
            torch.testing.assert_close(altered['base_logits'], original['base_logits'])
            torch.testing.assert_close(altered['evidence']['p'], original['evidence']['p'])
            no_transfer = model.donor_message(original, donor, torch.zeros(2, 2))
            torch.testing.assert_close(no_transfer['evidence']['q'], original['evidence']['p'])
            native_none = model.evaluate_encoded(native, panel.encoded, {**model.primary_policies()['pr'], 'transfer': 'none'})
            uniform_none = model.evaluate_encoded(native, panel.encoded,
                {**model.primary_policies()['pr'], 'transfer': 'none', 'donor_mode': 'uniform_message'})
            torch.testing.assert_close(native_none['logits'], uniform_none['logits'])
        permutation = panels.derangement(panel.rows, 0, 25)
        self.assertEqual(permutation.tolist(), [1, 0])

    def test_09_common_control_fit_two_updates_and_model_unchanged(self):
        global ACTUAL_OPTIMIZER_STEPS
        native, _, runtime = tiny_model(); before = state_hash(native.state_dict())
        spec = copy.deepcopy(self.spec); spec['controls'].update(head_epochs=1, head_batch_size=2, hidden=5)
        folder = self.folder/'heads'
        heads, evidence = controls.fit_heads(tiny_panel('fit'), native, runtime, torch.device('cpu'), spec, folder, {'sha256': 'synthetic'}, 7,
            selection_panel=tiny_panel('development'))
        ACTUAL_OPTIMIZER_STEPS += sum(evidence['optimizer_updates'].values())
        self.assertEqual(sum(evidence['optimizer_updates'].values()), 2)
        self.assertEqual(before, state_hash(native.state_dict()))
        rows, _ = panels.predict(tiny_panel(), native, runtime, torch.device('cpu'),
            {'readout': 'common_scalar'}, head=heads['common_scalar'])
        self.assertIsNone(rows[0]['delta_anchor_l2'])
        self.assertIsNone(rows[0]['delta_w_text_l2'])
        loaded = controls.load_heads(folder, native, torch.device('cpu'), spec, {'sha256': 'synthetic'})
        self.assertEqual(state_hash(loaded['common_scalar'].state_dict()), state_hash(heads['common_scalar'].state_dict()))

    def test_10_evidence_geometry_plugin_has_valid_trained_state_schema(self):
        native, _, _ = tiny_model('EVIDENCE_ONLY'); panel = tiny_panel()
        before = state_hash(native.state_dict())
        with torch.no_grad():
            own = native.classify_embeddings(panel.encoded, adapt=True)
            evidence = model.evaluate_encoded(native, panel.encoded, {'readout': 'evidence'})
            torch.testing.assert_close(own['logits'], evidence['logits'])
            plugin = model.evaluate_encoded(native, panel.encoded, model.primary_policies()['pr'])
            self.assertTrue(plugin['solver']['optimization_ran'])
        self.assertEqual(before, state_hash(native.state_dict()))

    def test_11_operating_points_fit_only_selection(self):
        fitted = dose.choose_operating_pair({'which': 'left'}, {'which': 'right'},
            lambda q: fake_rows(q['alpha'], 1 if q['which'] == 'left' else 2),
            self.spec['dose'], ['zero', 'one'], .5, .98)
        self.assertTrue(fitted['qualified'])
        self.assertAlmostEqual(fitted['right_policy']['alpha'], .5, places=3)
        with self.assertRaisesRegex(ValueError, 'never audit/test'):
            dose.choose_operating_pair({}, {}, lambda q: fake_rows(role='test:test'),
                self.spec['dose'], ['zero', 'one'], .5, .98)

    def test_12_undefined_error_denominator_is_NA(self):
        rows = fake_rows()[:2]
        self.assertIsNone(metrics.transitions(rows, .5)['ECR'])
        with self.assertRaises(ValueError): metrics.choose_policy_threshold(fake_rows(role='validation_audit'), {'enabled': False})

    def test_13_exact_seed_inference_and_missing_contrast_holm(self):
        self.assertEqual(statistics.sign_flip([1., 1., 1., 1.]), .125)
        self.assertEqual(statistics.holm([.01, .04, None]), [.03, .08, 1.])
        part = statistics.cell(fake_rows(role='test:x'), .5, 'macro_f1', 1.)
        self.assertGreater(statistics.effect([part]), .9)
        settings = {**self.spec['statistics'], 'bootstrap_iterations': 16}
        boot = statistics.bootstrap([[part], [part]], settings)
        self.assertTrue(boot['shared_group_resample_across_seeds_and_views'])

    def test_14_two_tiny_fp64_cases_original_tolerances(self):
        global TINY_FP64_CASES
        native, cfg, _ = tiny_model(); panel = tiny_panel()
        with torch.no_grad():
            output = model.evaluate_encoded(native, panel.encoded, model.primary_policies()['pr'])
        for i in range(2):
            problem = numpy_problem(output['problem'], i)
            ref = solve_reference(problem, cfg['reference'])
            checked = independent_derivatives(problem, ref['delta'], cfg['checks']['verification'])
            self.assertTrue(ref['qualified']); self.assertTrue(checked['derivatives_qualified'])
            TINY_FP64_CASES += 1

    def test_15_conditional_access_blocks_incomplete_models(self):
        reg = {'sha256': 'synthetic', 'source': {'sha256': 's'}}
        lock = {'source_sha256': 's'}
        with patch.object(protocol, 'require_approval', return_value={'sha256': 'a'}), \
             patch.object(protocol, 'source_identity', return_value=reg['source']), \
             patch.object(training, 'completed', return_value=None):
            with self.assertRaisesRegex(ValueError, 'All six'):
                evaluation.require_test_gate(self.spec, reg, 'mirage_news', {}, {}, 7, lock, {})

    def test_16_prediction_parquet_is_immutable(self):
        path = self.folder/'predictions.parquet'
        rows = fake_rows(); panels.write_predictions(path, rows, identity={'synthetic': True})
        panels.write_predictions(path, rows, identity={'synthetic': True})
        self.assertEqual(len(panels.read_predictions(path)), 4)
        with self.assertRaisesRegex(ValueError, 'Immutable raw'):
            panels.write_predictions(path, fake_rows(.1), identity={'synthetic': True})

    def test_17_retirement_requires_completed_export(self):
        with self.assertRaisesRegex(ValueError, 'Every dependent'):
            training.retire_seed(self.spec, {'sha256': 's'}, 'mirage_news', {}, {}, 7, {})

    def test_18_power_sensitivity_does_not_fabricate_power(self):
        result = statistics.power_sensitivity(10, self.spec['statistics'])
        self.assertFalse(result['CONFIRMATORY_POWER_VERIFIED'])
        self.assertFalse(result['automatic_extra_seeds_or_optional_stopping'])

    def test_19_warmup_bundle_and_joint_handoff_end_to_end_without_training(self):
        _, cfg, runtime = tiny_model()
        root = self.folder/'handoff'
        reg = {'sha256': 'synthetic', 'source': {'parent_training_sha256': source_manifest()['training_sha256'],
            'sha256': 'synthetic_source'}, 'numerical_environment': numerical_environment(),
            'datasets': {'mirage_news': {'roles_sha256': 'synthetic_roles'}}}
        role = SimpleNamespace(rows=[{'label': 0}, {'label': 1}])
        roles = {'fit': role, 'development': role}
        original = batch()
        def role_loader(*args, **kwargs):
            return [{**original, 'view': [view, view]} for view in ('clean', 'stress')]
        def make_model(cfg, runtime, variant):
            torch.manual_seed(299)
            result = model.Model(cfg, runtime, variant, encoders=encoders(runtime))
            result.configure_support([2, 2])
            return result
        def no_training_stage(native, folder, stage, bind, cfg, runtime, roles, spec, device, opts, **kwargs):
            native.configure_stage(stage); folder.mkdir(parents=True, exist_ok=True)
            predictions = capture(native, role_loader(), runtime, torch.device('cpu'),
                adapt=stage != 'base', role='development', threshold=.5)
            write_csv(folder/'development_predictions.csv', predictions)
            write_json(folder/'selected_development.json', {'epoch': 1, 'threshold': .5, 'score': {}})
            auxiliary = {'qualified_transfer': True, 'main_snapshot_sha256': checkpoint.main_snapshot(native),
                'synthetic_untrained_fixture': True}
            selected = {'binding': bind, 'execution_source_sha256': source_manifest()['training_sha256'],
                'auxiliary': auxiliary, 'aux_optimizers': {k: v.state_dict() for k, v in opts.items()},
                'rng': capture_rng(), 'epoch': 1,
                'resolved_runtime': {'training': copy.deepcopy(runtime['training']), 'train_plan': {}, 'eval_plan': {}}}
            return selected, {'resolved_runtime_sha256': digest(selected['resolved_runtime'])}
        with patch.object(protocol, 'root', return_value=root), \
             patch.object(training, '_runtime', return_value=(runtime, torch.device('cpu'))), \
             patch.object(training, 'Model', side_effect=make_model), \
             patch.object(training.stages, 'run_stage', side_effect=no_training_stage), \
             patch('diverge.datasets.roles.role_loader', side_effect=role_loader), \
             patch('diverge.core.stages.role_loader', side_effect=role_loader), \
             patch('torch.cuda.reset_peak_memory_stats'), patch('torch.cuda.max_memory_allocated', return_value=0), \
             patch('shutil.disk_usage', return_value=SimpleNamespace(free=10**12)):
            parent = training.warmup(self.spec, reg, 'mirage_news', cfg, runtime, roles, 7)
            child = training.train_branch(self.spec, reg, 'mirage_news', cfg, runtime, roles, 7, 'PR')
            self.assertEqual(parent['common_state_sha256'], child['common_state_sha256'])
            self.assertTrue((root/'mirage_news/runs/PR__seed_7/evaluation_bundle.pt').is_file())
            self.assertEqual(child['shared_warmup_completion_sha256'], parent['sha256'])

    def test_20_retirement_resumes_after_crash_without_touching_PR(self):
        root = self.folder/'retirement'; dataset = 'mirage_news'; seed = 7
        spec = {**self.spec, 'arms': ['PR', 'AFFINE']}
        reg = {'sha256': 'synthetic'}; bind = {'synthetic': True}
        folder = seed_directory(root, dataset, seed)
        folder.mkdir(parents=True)
        proof = save_receipt(folder, reg, all_seed_jobs_complete=True, results_only_export_verified=True)
        records = {}
        for arm in ('WARMUP', 'PR', 'AFFINE'):
            run = root/dataset/'runs'/f'{arm}__seed_{seed}'; run.mkdir(parents=True)
            files = {}
            for name in ['evaluation_bundle.pt']+(['fork_auxiliary.pt'] if arm == 'WARMUP' else []):
                (run/name).write_bytes(b'synthetic'); files[name] = file_hash(run/name)
            record = sealed({'binding': bind, 'status': 'complete', 'files': files})
            write_immutable(run/'completion.json', record); records[arm] = record
        warm = root/dataset/'runs'/f'WARMUP__seed_{seed}'
        intent = sealed({'registration_sha256': reg['sha256'], 'completion_sha256': records['WARMUP']['sha256'],
            'seed_receipt_sha256': proof['sha256'], 'deleted_files': records['WARMUP']['files'],
            'reason': 'all registered seed dependencies exported'})
        write_immutable(warm/'retirement_intent.json', intent)
        (warm/'evaluation_bundle.pt').unlink()  # Simulated crash after the first unlink.
        with patch.object(protocol, 'root', return_value=root), \
             patch.object(training, 'binding', return_value=bind):
            training.retire_seed(spec, reg, dataset, {}, {}, seed, proof)
            training.retire_seed(spec, reg, dataset, {}, {}, seed, proof)
            self.assertTrue((root/dataset/'runs/PR__seed_7/evaluation_bundle.pt').exists())
            self.assertFalse((root/dataset/'runs/AFFINE__seed_7/evaluation_bundle.pt').exists())
            self.assertTrue((warm/'bundle_retirement.json').exists())

    def test_21_fast_token_offsets_protect_entities_numbers_and_negation(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing
        from transformers import PreTrainedTokenizerFast
        tokenizer = Tokenizer(WordLevel({'[UNK]': 0, 'Hello': 1, 'not': 2, 'word': 3, '12': 4,
            '[CLS]': 5, '[SEP]': 6, '[PAD]': 7}, unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.post_processor = TemplateProcessing(single='[CLS] $A [SEP]', special_tokens=[('[CLS]', 5), ('[SEP]', 6)])
        fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]', pad_token='[PAD]',
            cls_token='[CLS]', sep_token='[SEP]')
        original = fast('Hello not word 12', max_length=8, padding='max_length', truncation=True, return_tensors='pt')
        positions = data.protected_positions(fast, 'Hello not word 12', original['input_ids'][0], 8)
        masked = data.mask_attention(original['input_ids'][0], original['attention_mask'][0], 25, 1., {2}, positions)
        self.assertEqual(masked.tolist(), [1, 1, 1, 0, 1, 1, 0, 0])

    def test_22_development_roles_are_group_disjoint_and_cover_eight_rows(self):
        from diverge.datasets.partition import TrainingRole
        class MetadataOnly:
            rows = [{'id': str(i), 'label': i % 2} for i in range(8)]
            split = 'train'
            def __len__(self): return len(self.rows)
        dataset = MetadataOnly()
        allocated = {'fit': TrainingRole(dataset, [0, 1], 'fit'),
            'development': TrainingRole(dataset, list(range(2, 8)), 'development')}
        allocation = {'sha256': 'synthetic', 'samples': [{'id': str(i), 'group_id': digest(['synthetic', i])} for i in range(8)],
            'source_grouping_status': 'synthetic_observable_groups'}
        result, record = data.split_roles(dataset, {}, {}, allocation, allocated, self.spec)
        flattened = [r['id'] for role in result.values() for r in role.rows]
        self.assertEqual(len(flattened), 8); self.assertEqual(len(set(flattened)), 8)
        self.assertEqual(record['counts']['policy_selection']['samples'], 2)
        self.assertFalse(record['audit_used_for_fit_or_selection'])

    def test_23_calibration_saturation_does_not_fake_ranking_change(self):
        from scipy.special import expit
        rows = fake_rows()[:2]
        for row, margin in zip(rows, (10., 12.)):
            row.update(logit_0=-margin/2, logit_1=margin/2, prob_1=float(expit(margin)), prob_0=float(expit(-margin)))
        adjusted = metrics.calibrated(rows, {'qualified': True, 'temperature': .05, 'bias': 0.})
        raw = metrics.summarize(rows, ['zero', 'one'], .5)
        after = metrics.summarize(adjusted, ['zero', 'one'], .5)
        self.assertEqual(raw['ranking_auroc_from_margin'], after['ranking_auroc_from_margin'])
        self.assertEqual(after['probability_saturation_fraction'], 1.)
        self.assertTrue(math.isfinite(after['binary_logit_nll']))

    def test_24_schema_rejects_silent_criterion_changes(self):
        import yaml
        wrong = read_yaml(ROOT/'config/study.yaml')
        wrong['mechanistic']['dose']['quantiles'] = [.25, .5, .75]
        path = self.folder/'wrong.yaml'; path.write_text(yaml.safe_dump(wrong, sort_keys=False), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'criteria'):
            protocol.load(path)

    def test_25_significance_does_not_override_unqualified_numerics(self):
        from diverge.reporting import qualify_scientific_support
        rows = [{'contrast': name, 'scientific_superiority_supported': True, 'status': 'evaluated', 'reasons': []}
            for name in ('C1', 'C5')]
        proof = {'seeds': [{'dataset': 'mirage_news', 'unqualified_references': 0},
                           {'dataset': 'mm_health', 'unqualified_references': 1}]}
        result = qualify_scientific_support(rows, proof)
        self.assertTrue(result[0]['scientific_superiority_supported'])
        self.assertTrue(result[1]['statistical_effect_supported'])
        self.assertFalse(result[1]['scientific_superiority_supported'])
        self.assertEqual(result[1]['status'], 'evaluated_with_numerical_limitations')

    def test_cli_plans_share_one_configuration_and_require_remote_execution(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import os

        from tools.diverge import main

        path = 'config/study.yaml'
        with patch.dict(os.environ, {'DIVERGE_REMOTE_EXECUTION': ''}), \
                patch('diverge.records.writer_lock', side_effect=AssertionError('Unexpected writer')), \
                patch('diverge.encoders.load_processors', side_effect=AssertionError('Unexpected encoder')):
            for study, field, expected in (
                ('mechanistic', 'fresh_final_models', 120), ('correction', 'pr_checkpoints', 20),
            ):
                output = StringIO()
                with redirect_stdout(output):
                    self.assertEqual(main([path, study, 'plan']), 0)
                self.assertEqual(json.loads(output.getvalue().split('\n', 1)[1])[field], expected)
                with self.assertRaisesRegex(RuntimeError, 'remote only'):
                    main([path, study, 'run_all'])


if __name__ == '__main__':
    unittest.main()
