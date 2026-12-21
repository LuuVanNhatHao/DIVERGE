"""Bounded fixtures for MAMI acquisition, answer joins and test gating."""
from __future__ import annotations

import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from diverge import external
from diverge.datasets import mami
from diverge.records import ROOT, read_sealed, sealed, write_immutable


class MamiExternalTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'outputs/verification'
        parent.mkdir(parents=True, exist_ok=True)
        self.directory = TemporaryDirectory(dir=parent)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_nested_archive_and_original_test_order(self):
        from PIL import Image

        picture = io.BytesIO()
        Image.new('RGB', (2, 2), 'white').save(picture, 'PNG')
        inner = io.BytesIO()
        with zipfile.ZipFile(inner, 'w') as archive:
            archive.writestr('MAMI/training/training.csv',
                'file_name\tText Transcription\tmisogynous\n1.png\tNeutral example\t0\n2.png\tSecond example\t1\n')
            archive.writestr('MAMI/test/Test.csv',
                'file_name\tText Transcription\n4.png\tFourth example\n1.png\tTest example\n')
            for folder, names in [('training', ('1', '2')), ('test', ('1', '4'))]:
                for identity in names:
                    archive.writestr(f'MAMI/{folder}/{identity}.png', picture.getvalue())
        middle = io.BytesIO()
        with zipfile.ZipFile(middle, 'w') as archive:
            archive.writestr('MAMI/MAMI_data.zip', inner.getvalue())
            archive.writestr('MAMI/test_labels.txt', '1.png\t1\n4.png\t0\n')
        outer = self.root/'bundle.zip'
        with zipfile.ZipFile(outer, 'w') as archive:
            archive.writestr('data/MM-Health/dummy.png', picture.getvalue())
            archive.writestr('data/MAMI.zip', middle.getvalue())
        extracted = self.root/'source'
        self.assertEqual(mami.extract_source(outer, extracted), 7)
        self.assertEqual(mami.extract_source(outer, extracted), 7)
        self.assertEqual(sorted(p.relative_to(extracted).as_posix() for p in extracted.rglob('*.png')),
            ['test/1.png', 'test/4.png', 'training/1.png', 'training/2.png'])
        self.assertEqual([row['label'] for row in mami.source_rows(extracted, 'train', expected=2)], [0, 1])
        blind = mami.source_rows(extracted, 'test', expected=2)
        self.assertEqual([row['label'] for row in blind], [None, None])
        proof = mami.gold_artifact(extracted)
        labelled = mami.test_labels(extracted, blind, proof)
        self.assertEqual([(row['id'], row['label']) for row in labelled], [('4', 0), ('1', 1)])
        (extracted/mami.ANSWER_KEY).write_text('1.png\t0\n4.png\t1\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'changed after registration'):
            mami.test_labels(extracted, blind, proof)

    def test_shared_component_and_exact_pair_overlap(self):
        def record(identity, split, image, text):
            return {'id': identity, 'split': split, 'image_sha256': image, 'text_sha256': text}

        signatures = [
            record('1', 'train', 'a', 'x'), record('2', 'train', 'b', 'x'),
            record('3', 'train', 'd', 'w'), record('3', 'test', 'd', 'w'),
            record('2', 'test', 'c', 'z'), record('4', 'test', 'a', 'x'),
        ]
        result = mami.exact_overlap(signatures)
        self.assertEqual(result['cross_split_matches'], {'id': 2, 'image': 2, 'text': 3, 'pair': 2})
        self.assertEqual(result['reused_split_local_image_ids'], [
            {'id': '2', 'same_image': False, 'same_transcription': False},
            {'id': '3', 'same_image': True, 'same_transcription': True},
        ])
        self.assertEqual(result['training_exclusions'], [
            {'train_id': '1', 'test_ids': ['4']},
            {'train_id': '3', 'test_ids': ['3']},
        ])
        self.assertTrue(result['test_membership_preserved'])

        spec, cfg, base = external.load('config/mami.yaml')
        spec['output_root'] = str(self.root)
        role_proof = sealed({'counts': {'fit': 1}})
        with patch.object(external, '_inputs', return_value={'train': 'fixture', 'test': 'fixture'}), \
                patch.object(external, '_source_inventory', return_value=({}, signatures)), \
                patch.object(mami, 'gold_artifact', return_value={'source': 'fixture'}), \
                patch.object(external, '_roles', return_value=({}, role_proof)):
            prepared = external.prepare(spec, cfg, base)
        self.assertEqual(prepared['cross_split_matches'], result['cross_split_matches'])
        self.assertEqual(prepared['excluded_training_pairs'], 2)
        self.assertFalse(prepared['official_test_opened'])
        self.assertTrue(Path(prepared['approval_yaml']).is_file())
        self.assertEqual(read_sealed(self.root/spec['protocol_id']/'membership.json')['training_exclusions'],
                         result['training_exclusions'])

    def test_plan_and_missing_test_approval(self):
        spec, cfg, base = external.load('config/mami.yaml')
        plan = external.plan(spec, cfg, base)
        self.assertEqual(plan['final_models'], 15)
        self.assertEqual(plan['shared_warmups'], 5)
        self.assertFalse(plan['official_test_authorized'])
        spec['output_root'] = str(self.root)
        root = self.root/spec['protocol_id']
        reg = sealed({'test_answers': {'source': 'fixture'}})
        request = sealed({'registration_sha256': reg['sha256'], 'test_fitting': False,
                          'test_answers': reg['test_answers'],
                          'seed_locks': {str(seed): {} for seed in spec['seeds']}})
        write_immutable(root/'access_request.json', request)
        with patch.object(external, '_registered', return_value=reg), \
                patch.object(mami, 'test_labels', side_effect=AssertionError('test labels before approval')):
            write_immutable(root/'training_approval.json', sealed({'kind': 'training',
                'registration_sha256': reg['sha256'], 'request_sha256': reg['sha256'], 'approved': True}))
            with self.assertRaisesRegex(FileNotFoundError, 'access_approval.json'):
                external.run_evaluation(spec, cfg, base)

    def test_results_export_excludes_model_state(self):
        from diverge.artifacts import save_receipt

        spec, cfg, base = external.load('config/mami.yaml')
        spec.update(output_root=str(self.root), seeds=[7, 13])
        root = self.root/spec['protocol_id']
        reg = sealed({'test_answers': {'source': 'fixture'}})
        for name in ('registration', 'access_request', 'training_approval', 'access_approval', 'membership', 'train_roles'):
            write_immutable(root/(name+'.json'), reg)
        rows = []
        for seed in spec['seeds']:
            folder = external._cohort(spec, seed)
            folder.mkdir(parents=True)
            (folder/'fixture_predictions.csv').write_text('id,prediction\n1,1\n2,0\n', encoding='utf-8')
            (folder/'model.pt').write_bytes(b'fixture state')
            save_receipt(folder, reg)
            for arm, readouts in external.READOUTS.items():
                for readout in readouts:
                    rows.append({'seed': seed, 'arm': arm, 'readout': readout,
                                 'macro_f1': .75, 'roc_auc': .75, 'accuracy': .75})
        with patch.object(external, '_verified_results', return_value=(reg, rows, {'test_fitting': False})):
            result = external.report(spec, cfg, base)
        self.assertFalse(result['checkpoints_included'])
        with zipfile.ZipFile(result['results_zip']) as archive:
            self.assertIn('report/paired_macro_f1.csv', archive.namelist())
            self.assertIn('mami/seeds/7/fixture_predictions.csv', archive.namelist())
            self.assertFalse(any(name.endswith('.pt') for name in archive.namelist()))
