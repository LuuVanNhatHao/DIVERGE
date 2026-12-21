"""Combined-shift manifest collision and resume on two synthetic input pairs."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from study_fixtures import ROOT, batch, configuration, encoders
from diverge.core.provenance import config_identity, numerical_environment
from diverge import evaluation, panels, protocol as p, training
from diverge.records import file_hash, read_sealed, sealed, write_immutable


class PairedPanelTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'outputs/DIVERGE'
        parent.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=parent, prefix='tmp_panel_test_')
        self.root = Path(folder.name).resolve()
        self.assertTrue(self.root.is_relative_to(parent.resolve()))
        self.addCleanup(folder.cleanup)
        self.spec = p.load('config/study.yaml')

    def test_two_seeds_with_different_pairs_finish_without_overwriting_existing_artifacts(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)
        cfg, base = configuration()
        arm = 'PR_TEXT'
        model = training.Model(cfg, base, p.variants(cfg)[arm], encoders=encoders(base))
        model.configure_stage('joint')
        inputs = batch()
        role = 'validation_audit'
        dataset = 'mirage_news'
        registry = {'sha256': 'synthetic-panel-test'}

        @contextmanager
        def loaded(*args, **kwargs):
            yield model, base, torch.device('cpu'), {'sha256': 'synthetic-checkpoint', 'threshold': .5}

        def toy_loader(role, cfg, spec, runtime, view, shift=None):
            item = {**inputs, 'view': [view, view]}
            if view == 'both_shift':
                item['pixel_values'] = inputs['pixel_values'] + shift['image_index']*.1
            return [item]

        def lock(text_index, image_index):
            return sealed({'shift': {'text_index': text_index, 'image_index': image_index},
                'arms': {'PR': {'native_threshold': .5}, arm: {'readouts': {}}}, 'operating_pairs': {}})

        legacy = self.root/dataset/'panels/validation_audit__both_shift.json'
        first_lock, second_lock = lock(0, 0), lock(1, 2)
        first_seed, second_seed = self.spec['seeds'][:2]
        first_folder = self.root/dataset/'seeds'/str(first_seed)
        second_folder = self.root/dataset/'seeds'/str(second_seed)

        def evaluate_seed(seed, locked, folder):
            return evaluation._evaluate_arm_role(self.spec, registry, dataset, cfg, base, {role: None},
                                                 seed, arm, role, locked, folder)

        with patch.object(p, 'root', return_value=self.root), \
                patch.object(training, 'loaded', side_effect=loaded), \
                patch.object(evaluation, 'loader', side_effect=toy_loader), \
                patch.object(evaluation, '_policies_for_view', return_value={'native': {'readout': 'native'}}), \
                patch.object(evaluation.shutil, 'disk_usage', return_value=SimpleNamespace(free=10**12)):
            first = evaluate_seed(first_seed, first_lock, first_folder)
            first_manifest = legacy.with_name('validation_audit__both_shift__text_0__vision_0.json')
            write_immutable(legacy, read_sealed(first_manifest))
            legacy_hash = file_hash(legacy)

            manifest = evaluation._panel_manifest

            def interrupted(spec, dataset, panel, *, shift=None):
                if panel.rows[0]['view'] == 'both_shift':
                    raise RuntimeError('interrupted before combined view')
                return manifest(spec, dataset, panel, shift=shift)

            with patch.object(evaluation, '_panel_manifest', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'interrupted before combined view'):
                    evaluate_seed(second_seed, second_lock, second_folder)

            partial = second_folder/'evaluation'/role/arm/'clean/native.parquet'
            partial_hash = file_hash(partial)
            second = evaluate_seed(second_seed, second_lock, second_folder)
            self.assertEqual(file_hash(partial), partial_hash)
            self.assertEqual(file_hash(legacy), legacy_hash)
            self.assertNotEqual(first['sha256'], second['sha256'])

            second_manifest = legacy.with_name('validation_audit__both_shift__text_1__vision_2.json')
            second_panel = read_sealed(second_manifest)
            self.assertNotEqual(second_panel['input_panel_sha256'], read_sealed(legacy)['input_panel_sha256'])
            second_partition = next(row for row in second['partitions'] if row['view'] == 'both_shift')
            self.assertEqual(second_partition['panel_sha256'], second_panel['sha256'])

            wrong_inputs = panels.encode(model, toy_loader(None, cfg, self.spec, base, 'both_shift', second_lock['shift']),
                                         base, torch.device('cpu'), role=role)
            with self.assertRaisesRegex(ValueError, 'Immutable cohort record differs'):
                manifest(self.spec, dataset, wrong_inputs, shift=first_lock['shift'])

        with patch.object(p, 'root', return_value=self.root), \
                patch.object(training, 'loaded', side_effect=AssertionError('already completed')):
            self.assertEqual(evaluate_seed(first_seed, first_lock, first_folder), first)
            self.assertEqual(evaluate_seed(second_seed, second_lock, second_folder), second)

    def test_current_approvals_and_registration_remain_read_only_on_resume(self):
        current = p.source_identity()
        path = 'config/study.yaml'
        with patch.object(p, 'root', return_value=self.root):
            contexts = {dataset: {'model_context_sha256': config_identity(*p.model_context(self.spec, dataset))}
                        for dataset in self.spec['datasets']}
            reg = sealed({'specification': self.spec, 'source': current, 'datasets': contexts,
                          'input_files': {}, 'numerical_environment': numerical_environment()})
            write_immutable(self.root/'registration.json', reg)
            request = sealed({'registration_sha256': reg['sha256']})
            write_immutable(self.root/'access_request.json', request)
            for kind, scope in [('training', reg), ('access', request)]:
                write_immutable(self.root/(kind+'_approval.json'), sealed({'kind': 'mechanistic_'+kind+'_consent',
                    'registration_sha256': reg['sha256'], 'request_sha256': scope['sha256'],
                    'approved': True, 'independent_test_authorized': False}))
            existing = {item: file_hash(item) for item in self.root.iterdir()}

            self.assertEqual(p.registered(path, training=True, access=True), (self.spec, reg))
            self.assertEqual({item: file_hash(item) for item in self.root.iterdir()}, existing)
