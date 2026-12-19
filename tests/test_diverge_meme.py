"""At most eight fixture records, batch two, ONE actual optimizer update; no real data."""
import copy
from contextlib import contextmanager
import csv
import io
import json
import logging
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import torch
from PIL import Image
from diverge_v2_helpers import configuration, encoders, batch
from diverge_direction.protocol import arms
from diverge_pts1.model import PilotModel
from diverge_v2 import checkpoint
from diverge_v2.canonical import write_bundle, load_bundle, parity, state_hash
from diverge_v2.provenance import (ROOT, source_manifest, numerical_environment, config_identity,
    sealed, read_sealed, write_json, write_csv, file_hash, digest)
from diverge_meme import acquisition as a, protocol as p, data as d, training as t, evaluation as e, reporting as r

ACTUAL_OPTIMIZER_STEPS = 0


def prediction_rows(role='development', probabilities=(.2, .8)):
    return [{'id': 'fixture-'+str(i), 'view': view, 'role': role, 'target': i,
        'prob_0': 1-probabilities[i], 'prob_1': probabilities[i],
        'base_prob_0': .6 if i == 0 else .4, 'base_prob_1': .4 if i == 0 else .6,
        'input_sha256': digest([i, view]), 'threshold': .5, 'prediction': int(probabilities[i] >= .5)}
        for view in ('clean', 'stress') for i in range(2)]


class MemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        parent = ROOT/'outputs/tmp_meme_external'; parent.mkdir(parents=True, exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(dir=parent); cls.folder = Path(cls.temp.name).resolve()
        if not cls.folder.is_relative_to(parent.resolve()): raise ValueError('Unsafe fixture cleanup root')

    @classmethod
    def tearDownClass(cls):
        for handler in list(logging.getLogger().handlers):
            handler.close(); logging.getLogger().removeHandler(handler)
        cls.temp.cleanup()

    def test_01_plan_roster_and_frozen_parent_bytes(self):
        for dataset in ('hateful_memes', 'mami'):
            with patch('bmrga.models.encoders.load_processors', side_effect=AssertionError('No pretrained access')):
                plan = p.plan('config/diverge_meme_'+dataset+'.yaml')
            self.assertEqual(plan['models'], 15); self.assertEqual(plan['arms'], ['PR', 'AFFINE', 'EVIDENCE_ONLY'])
            self.assertFalse(plan['training_dispatched']); self.assertFalse(plan['matching_study_included'])
        snapshot = json.loads((ROOT/'docs/verification/diverge_external_matching_patch.json').read_text())
        for name, expected in snapshot['execution_source']['files'].items():
            self.assertEqual(file_hash(ROOT/name), expected, name)

    def test_02_archive_normalization_safety_and_no_overwrite(self):
        self.assertEqual(a.selected_member('parent/data/Hateful-Memes/img/00001.png'), Path('Hateful-Memes/img/00001.png'))
        self.assertIsNone(a.selected_member('Hateful-Memes/.download_rejected/img/00001.png.bad'))
        for name in ('../Hateful-Memes/train.jsonl', '/MAMI/MAMI_data.zip', 'C:/MAMI/MAMI_data.zip'):
            with self.assertRaises(ValueError): a.selected_member(name)
        dest = self.folder/'extract'; dest.mkdir()
        with zipfile.ZipFile(self.folder/'tiny.zip', 'w') as archive: archive.writestr('value.txt', b'original')
        with zipfile.ZipFile(self.folder/'tiny.zip') as archive:
            info = archive.getinfo('value.txt')
            a.copy_member(archive, info, dest/'value.txt', dest)
            a.copy_member(archive, info, dest/'value.txt', dest)
            (dest/'value.txt').write_bytes(b'existing-user-data')
            with self.assertRaisesRegex(ValueError, 'preserved'): a.copy_member(archive, info, dest/'value.txt', dest)
            self.assertEqual((dest/'value.txt').read_bytes(), b'existing-user-data')
            symlink = zipfile.ZipInfo('link'); symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
            with self.assertRaisesRegex(ValueError, 'Nonregular'): a.copy_member(archive, symlink, dest/'link', dest)

    def test_03_hateful_original_schema_ids_and_pinned_guard(self):
        raw = self.folder/'hm'; (raw/'img').mkdir(parents=True)
        rows = [{'id': i, 'img': f'img/{i:05}.png', 'text': 'original text '+str(i), 'label': i % 2} for i in (1, 2)]
        for row in rows: Image.new('RGB', (4, 4), (row['id']*30, 1, 2)).save(raw/row['img'])
        (raw/'train.jsonl').write_text('\n'.join(json.dumps(x) for x in rows)+'\n', encoding='utf8')
        parsed = d.hm_rows(raw, 'train', verify_pin=False)
        self.assertEqual([x['id'] for x in parsed], ['00001', '00002'])
        self.assertEqual(set(parsed[0]), {'id', 'image_path', 'text', 'label'})
        with self.assertRaisesRegex(ValueError, 'pinned'): d.hm_rows(raw, 'train')
        rows[0]['img'] = '../outside.png'
        (raw/'train.jsonl').write_text('\n'.join(json.dumps(x) for x in rows), encoding='utf8')
        with self.assertRaises(ValueError): d.hm_rows(raw, 'train', verify_pin=False)

    def test_04_mami_task_A_join_by_ID_and_text_not_description(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        raw = self.folder/'mami'; (raw/'test').mkdir(parents=True); (raw/'annotations/data').mkdir(parents=True)
        for i in (2, 1): Image.new('RGB', (4, 4), (20*i, 1, 2)).save(raw/'test'/f'{i}.jpg')
        with (raw/'test/Test.csv').open('w', encoding='utf8', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t'); writer.writerow(['file_name', 'Text Transcription'])
            writer.writerows([['2.jpg', 'Original two'], ['1.jpg', 'Original one']])
        gold = raw/'annotations/data/test-00000-of-00001.parquet'
        pq.write_table(pa.table({'id': [1, 2], 'text': ['Original one', 'Original two'],
            'description': ['LABEL-CONTAINING LEAK', 'NEVER AN INPUT'], 'label': [0, 1]}), gold)
        rows = d.mami_rows(raw, 'test')
        unlabelled = d.mami_gold(raw, rows, labels=False, verify_pin=False)
        self.assertEqual([x['label'] for x in unlabelled], [None, None])
        labelled = d.mami_gold(raw, rows, labels=True, verify_pin=False)
        self.assertEqual([x['label'] for x in labelled], [1, 0])
        self.assertEqual([x['text'] for x in labelled], ['Original two', 'Original one'])
        self.assertNotIn('description', labelled[0])
        _, base = configuration(); base['data'].update(root=str(raw))
        tokenizer = lambda text, **kw: {'input_ids': torch.ones(1, 4, dtype=torch.long),
            'attention_mask': torch.ones(1, 4, dtype=torch.long)}
        processor = lambda **kw: {'pixel_values': torch.ones(1, 3, 8, 8)}
        encoded = d.MemeDataset(labelled, 'test', base, tokenizer, processor)[0]
        self.assertEqual(encoded['labels'].item(), 1); self.assertEqual(encoded['id'], '2')
        self.assertEqual(tuple(encoded['pixel_values'].shape), (3, 8, 8))
        (raw/'training').mkdir()
        for i in (1, 2): (raw/'training'/f'{i}.jpg').write_bytes((raw/'test'/f'{i}.jpg').read_bytes())
        with (raw/'training/training.csv').open('w', encoding='utf8', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(['file_name', 'misogynous', 'shaming', 'stereotype', 'objectification', 'violence', 'Text Transcription'])
            writer.writerows([['1.jpg', 0, 1, 0, 1, 0, 'Input one'], ['2.jpg', 1, 0, 1, 0, 1, 'Input two']])
        training = d.mami_rows(raw, 'train')
        self.assertEqual(set(training[0]), {'id', 'image_path', 'text', 'label'})
        self.assertEqual([x['label'] for x in training], [0, 1])
        rows[0]['text'] = 'Different transcription'
        with self.assertRaisesRegex(ValueError, 'text differs'): d.mami_gold(raw, rows, verify_pin=False)

    def test_05_component_sharing_and_exact_pair_gate(self):
        values = [{'id': 'a', 'split': 'train', 'image_sha256': 'image', 'text_sha256': 't1', 'pair_sha256': 'p1'},
            {'id': 'b', 'split': 'test', 'image_sha256': 'image', 'text_sha256': 't2', 'pair_sha256': 'p2'}]
        audit = d.overlap_summary(values)
        self.assertFalse(audit['material_exact_pair_overlap']); self.assertFalse(audit['zero_global_leakage_claimed'])
        values[1]['pair_sha256'] = 'p1'
        self.assertEqual(d.overlap_summary(values)['material_exact_pair_overlap'][0]['pairs'], 1)

    def test_06_task_metric_and_test_role_rejection(self):
        _, base = configuration(); rows = prediction_rows(probabilities=(.3, .6))
        hm = {'dataset': 'hateful_memes', 'selection_metric': 'auroc'}
        score = t.selection_score(rows, .8, hm, base)
        self.assertEqual(score['selection_value'], 1.)
        self.assertLess(score['views']['clean']['macro_f1'], 1.)
        mm = t.selection_score(rows, .8, {'dataset': 'mami', 'selection_metric': 'macro_f1'}, base)
        self.assertLess(mm['selection_value'], score['selection_value'])
        with self.assertRaisesRegex(ValueError, 'development'):
            t.selection_score(prediction_rows('test'), .5, hm, base)

    def test_07_one_real_joint_update_epoch_resume_bundle_and_retention(self):
        global ACTUAL_OPTIMIZER_STEPS
        cfg, base = configuration(); spec, real_cfg, _, _ = p.context('config/diverge_meme_mami.yaml')
        cfg = copy.deepcopy(cfg); base = copy.deepcopy(base); cfg['phase_b'] = real_cfg['phase_b']
        cfg['training']['stages']['joint']['epochs'] = 1; base['training']['threshold']['num_steps'] = 3
        raw = batch(); raw['view'] = ['student']*2
        clean = {**raw, 'view': ['clean']*2}; stress = {**raw, 'view': ['stress']*2, 'pixel_values': raw['pixel_values']*.95}
        fit = type('FitFixture', (), {'__len__': lambda self: 2})()
        fit.rows = [{'label': 0}, {'label': 1}]
        roles = {'fit': fit, 'development': SimpleNamespace(role='development')}
        model = PilotModel(cfg, base, arms(cfg)['D8'], encoders=encoders(base)); model.configure_support([1, 1])
        for name in ('car_available', 'utility_available', 'class_available'): getattr(model.calibration, name).fill_(True)
        original_epoch = t._train_epoch
        def epoch(*args, **kwargs):
            global ACTUAL_OPTIMIZER_STEPS
            budget = args[-1]; before = budget.total
            value = original_epoch(*args, **kwargs); ACTUAL_OPTIMIZER_STEPS += budget.total-before
            self.assertLessEqual(ACTUAL_OPTIMIZER_STEPS, 1)
            return value
        def loader(role, *args, **kwargs): return [raw] if kwargs.get('training') else [clean, stress]
        def auxiliary(model, *args): return {'main_snapshot_sha256': checkpoint.main_snapshot(model), 'qualified_transfer': True}
        bind = {'mechanism': 'diverge_v2', 'source_scope': 'training', 'numerical_sha256': source_manifest()['training_sha256'],
            'numerical_environment': numerical_environment(), 'run_id': 'PR__seed_7', 'seed': 7,
            'config_sha256': config_identity(cfg, base)}
        folder = self.folder/'stage_run'; stage = folder/'stages/joint'; opts = t._aux_optimizers(model, base)
        original_write = t.write_immutable
        def interrupt(path, value):
            if Path(path).name == 'stage_completion.json': raise RuntimeError('fixture interruption')
            return original_write(path, value)
        with patch.object(t, 'role_loader', side_effect=loader), patch.object(t, 'refit', side_effect=auxiliary), \
                patch.object(t, '_train_epoch', side_effect=epoch):
            with patch.object(t, 'write_immutable', side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, 'fixture interruption'):
                    t.run_stage(model, stage, 'joint', bind, cfg, base, roles, spec, torch.device('cpu'), opts)
            saved, record = t.run_stage(model, stage, 'joint', bind, cfg, base, roles, spec, torch.device('cpu'), opts)
            again, same = t.run_stage(model, stage, 'joint', bind, cfg, base, roles, spec, torch.device('cpu'), opts)
            self.assertEqual(record, same); self.assertEqual(ACTUAL_OPTIMIZER_STEPS, 1)
            for name in ('development_predictions.csv', 'selected_development.json'):
                (folder/name).write_bytes((stage/name).read_bytes())
            selected = json.loads((folder/'selected_development.json').read_text())
            write_bundle(folder, model, saved, selected, cfg, base)
            before = state_hash(model.state_dict()); load_bundle(folder, model, expected_binding=bind, cfg=cfg, base=base)
            self.assertEqual(before, state_hash(model.state_dict()))
            actual, _, _ = t.selection(model, roles, cfg, base, spec, torch.device('cpu'))
            self.assertEqual(parity(t.read_csv(folder/'development_predictions.csv'), actual,
                cfg['phase_b']['parity'])['status'], 'passed')
        write_json(folder/'prediction_parity.json', sealed({'status': 'passed'}))
        checkpoint.completion(folder, bind, [folder/name for name in
            ('evaluation_bundle.pt', 'evaluation_bundle.json', 'prediction_parity.json')])
        t.retire_resume_states(folder, bind)
        self.assertFalse((stage/'best.pt').exists()); self.assertFalse((stage/'last.pt').exists())
        self.assertTrue((folder/'evaluation_bundle.pt').exists())

    def test_08_explicit_approval_and_changed_request_rejection(self):
        root = self.folder/'approval'; root.mkdir(); reg = {'sha256': 'registry'}; spec = {'fixture': True}
        req = sealed({'kind': 'training', 'registration_sha256': 'registry', 'scope': {'models': 15}})
        write_json(root/'request_training.json', req)
        job = {'action': 'approve', 'specification': 'fixture', 'kind': 'training', 'request_sha256': req['sha256'],
            'accept': False, 'researcher': 'fixture-researcher', 'rationale': 'Synthetic scope only'}
        with patch.object(p, 'registered', return_value=(spec, {}, {}, {}, reg)), patch.object(p, 'output', return_value=root):
            with self.assertRaisesRegex(ValueError, 'accept'): p.approve(job)
            job['accept'] = True; p.approve(job); p.require_approval(spec, reg, 'training')
            write_json(root/'request_training.json', sealed({**{k: v for k, v in req.items() if k != 'sha256'}, 'scope': {'models': 16}}))
            with self.assertRaises(ValueError): p.require_approval(spec, reg, 'training')

    def test_09_numerical_failures_block_test_before_loader(self):
        root = self.folder/'gate'; root.mkdir(); spec = {'fixture': True}; reg = {'sha256': 'r'}
        trained = sealed({'registration_sha256': 'r'}); write_json(root/'training_verification.json', trained)
        numerical = sealed({'files': {}, 'registration_sha256': 'r', 'cases': 160, 'required_cases': 160,
            'derivative_failures': 1, 'negative_objective_gaps': 0})
        (root/'numerics').mkdir(); write_json(root/'numerics/receipt.json', numerical)
        req = {'scope': {'training_verification_sha256': trained['sha256'], 'numerical_verification_sha256': numerical['sha256']}}
        with patch.object(p, 'output', return_value=root), patch.object(p, 'require_approval', return_value=(req, {'sha256': 'approval'})):
            with self.assertRaisesRegex(ValueError, 'qualification'): e.require_test((spec, {}, {}, {}, reg))

    def test_10_seed_statistics_and_percentage_format(self):
        left = {s: .9 for s in p.SEEDS}; right = {s: .8 for s in p.SEEDS}
        result = r.paired_summary(left, right)
        self.assertAlmostEqual(result['exact_two_sided_sign_permutation_p'], .0625)
        self.assertEqual(result['wins'], 5); self.assertEqual(r.percent(.9566), '95,66%')
        with self.assertRaises(ValueError): r.paired_summary({7: .9}, right)

    def test_11_results_only_export_and_control_retirement(self):
        root = self.folder/'results'; root.mkdir()
        cfg, base = configuration()
        spec = {'dataset': 'mami', 'protocol_id': 'synthetic_fixture_only', 'test_splits': ['test'], 'labels': ['class_zero', 'class_one'],
            'primary_metric': 'macro_f1', 'label_status': 'synthetic_fixture_only'}
        source = {'sha256': 'fixture-source', 'files': {}, 'parent_training_sha256': source_manifest()['training_sha256']}
        reg = {'sha256': 'fixture-registry', 'source': source, 'roles_sha256': 'fixture-roles',
            'config_sha256': config_identity(cfg, base), 'numerical_environment': numerical_environment(),
            'runs': [{'run_id': f'{arm}__seed_{seed}', 'arm': arm, 'seed': seed, 'variant': {}}
                     for seed in p.SEEDS for arm in p.ARMS]}
        values = (spec, cfg, base, {}, reg)
        with patch.object(p, 'registered', return_value=values), patch.object(p, 'output', return_value=root), \
                patch.object(r, 'verify_training', return_value={'sha256': 'fixture-training'}), \
                patch.object(e, 'require_test', return_value={'sha256': 'fixture-approval'}):
            for item in reg['runs']:
                run = t.run_root(spec, item); run.mkdir(parents=True)
                (run/'evaluation_bundle.pt').write_bytes(b'tiny fake bundle; no model')
                checkpoint.completion(run, t.binding(values, item), [run/'evaluation_bundle.pt'],
                    stage_records={'joint': {'completed_epochs': 1}}, state_sha256='fixture-state')
                folder = root/'evaluation/test'/item['run_id']; folder.mkdir(parents=True)
                write_csv(folder/'predictions.csv', prediction_rows('test'))
                write_json(folder/'thresholds.json', sealed({'own_development_threshold': .5, 'shared_PR_threshold': .5}))
                write_json(folder/'receipt.json', sealed({'registration_sha256': reg['sha256'],
                    'approval_sha256': 'fixture-approval', 'files': e.inventory(folder)}))
            folder = root/'evaluation'
            write_json(folder/'receipt.json', sealed({'registration_sha256': reg['sha256'],
                'approval_sha256': 'fixture-approval', 'files': e.inventory(folder)}))
            (root/'numerics').mkdir()
            write_json(root/'numerics/receipt.json', sealed({'registration_sha256': reg['sha256'],
                'files': {}, 'all_references_qualified': False, 'unqualified_references_preserved': 1,
                'derivative_failures': 0, 'fixture_not_actual_remote_numerics': True}))
            summary = r.report('fixture'); self.assertFalse(summary['REMOTE_EXPERIMENT_VERIFIED'])
            exported = r.export_results('fixture')
            with zipfile.ZipFile(exported['zip']) as archive:
                self.assertTrue(all(not n.endswith(('.pt', '.pth', '.safetensors')) and '/runs/' not in n for n in archive.namelist()))
                document = archive.read('mami_results_only/report/report.md').decode('utf8')
                self.assertIn('100,00%', document)
            retired = r.retire_controls('fixture'); self.assertEqual(retired['PR_bundles_preserved'], 5)
            for item in reg['runs']:
                self.assertEqual((t.run_root(spec, item)/'evaluation_bundle.pt').exists(), item['arm'] == 'PR')
                self.assertIsNotNone(t.verify_run(values, item))

    def test_12_zero_argument_new_bundle_and_explicit_legacy_bundle(self):
        import data_unzip
        with patch.object(a, 'acquire', return_value={'fixture': True}) as acquire:
            self.assertEqual(data_unzip.main(), {'fixture': True})
            self.assertEqual(acquire.call_args.args[0]['google_drive_file_id'], '1YGP0LQXVG4TG5RM4W76tEW2bOo7DjbPC')
        with patch('bmrga.data.acquisition.acquire_bundle', return_value={'legacy': True}) as old:
            self.assertEqual(data_unzip.main('config/data_download.yaml'), {'legacy': True})
            self.assertEqual(old.call_args.args[0]['download']['google_drive_file_id'], '1A91f9_Ne2sP7B5f-u7B5uQ5xcUwDdBsy')

    def test_13_yaml_dispatch_stops_before_test_and_exports_before_retirement(self):
        from tools.diverge_meme import dispatch
        events = []
        def called(name):
            def action(path): events.append(name); return {'name': name}
            return action
        with patch.object(t, 'preflight', side_effect=called('preflight')), patch.object(t, 'train', side_effect=called('train')), \
                patch.object(t, 'verify_training', side_effect=called('verify')), patch.object(e, 'numerics', side_effect=called('numerics')), \
                patch.object(e, 'prepare_evaluation', side_effect=called('prepare_evaluation')), \
                patch.object(e, 'evaluate', side_effect=AssertionError('Official test must stay closed')):
            dispatch({'action': 'run_training', 'specification': 'fixture'})
        self.assertEqual(events, ['preflight', 'train', 'verify', 'numerics', 'prepare_evaluation'])
        events.clear()
        with patch.object(e, 'evaluate', side_effect=called('evaluate')), patch.object(r, 'report', side_effect=called('report')), \
                patch.object(r, 'export_results', side_effect=called('export')), patch.object(r, 'retire_controls', side_effect=called('retire')):
            dispatch({'action': 'run_evaluation', 'specification': 'fixture'})
        self.assertEqual(events, ['evaluate', 'report', 'export', 'retire'])

    def test_14_whole_bundle_extracts_only_selected_members(self):
        archive = self.folder/'bundle.zip'; destination = self.folder/'bundle_data'
        names = ['Hateful-Memes/'+s+'.jsonl' for s in ('train', 'dev_unseen', 'test_seen', 'test_unseen')]
        names += ['Hateful-Memes/img/00001.png', 'MAMI/MAMI_data.zip',
                  'MAMI/annotations/data/test-00000-of-00001.parquet']
        with zipfile.ZipFile(archive, 'w') as stream:
            for name in names: stream.writestr('data/'+name, b'synthetic member')
            stream.writestr('data/Hateful-Memes/.download_rejected/rejected.png', b'not a dataset input')
            stream.writestr('unrelated/large-cache.bin', b'not selected')
        result = a.extract_selected(archive, destination)
        self.assertEqual(set(result), set(names)); self.assertFalse((destination/'unrelated').exists())
        self.assertFalse((destination/'Hateful-Memes/.download_rejected').exists())

    def test_15_four_tiny_frozen_references_and_independent_derivatives(self):
        cfg, base = configuration(); cfg = copy.deepcopy(cfg)
        cfg['phase_b'] = p.context('config/diverge_meme_mami.yaml')[1]['phase_b']
        root = self.folder/'tiny_numerics'; root.mkdir(); raw = batch()
        class Panel:
            split = 'train'; role = 'development'; rows = [{'id': raw['id'][i], 'label': i} for i in range(2)]
            def __len__(self): return 2
            def __getitem__(self, index): return self.get_item(index)
            def get_item(self, index, **kw):
                return {k: v[index] for k, v in raw.items()}
        spec = {'dataset': 'mami', 'numerical_samples_per_geometry_model': 2}
        reg = {'sha256': 'fixture-only', 'runs': [{'run_id': a+'__seed_7', 'arm': a} for a in ('PR', 'AFFINE')]}
        @contextmanager
        def loaded(values, item, target):
            variant = arms(cfg)['D8']
            if item['arm'] == 'AFFINE': variant = {**variant, 'objective': 'affine_class'}
            model = PilotModel(cfg, base, variant, encoders=encoders(base)); model.configure_support([1, 1])
            for name in ('car_available', 'utility_available', 'class_available'): getattr(model.calibration, name).fill_(True)
            model.configure_stage('joint')
            yield model, base, torch.device('cpu'), {'sha256': 'tiny-fixture-metadata'}
        with patch.object(p, 'registered', return_value=(spec, cfg, base, {}, reg)), \
                patch.object(p, 'output', return_value=root), patch.object(p, 'SEEDS', [7]), \
                patch.object(e, 'verify_training', return_value={}), patch.object(d, 'roles', return_value=({'development': Panel()}, {})), \
                patch.object(e, 'loaded', side_effect=loaded):
            proof = e.numerics('fixture')
        self.assertEqual(proof['cases'], 4); self.assertEqual(proof['derivative_failures'], 0)
        self.assertEqual(proof['negative_objective_gaps'], 0)


if __name__ == '__main__': unittest.main()
