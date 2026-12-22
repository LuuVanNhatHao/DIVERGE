"""Verify MAMI answer recovery on two synthetic test rows."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import zipfile

from diverge import external, protocol, runtime, training
from diverge.artifacts import save_receipt
from diverge.core.provenance import config_identity, numerical_environment
from diverge.datasets import mami
from diverge.records import ROOT, digest, read_sealed, read_yaml, sealed, write_immutable
from tools import mami_official_test as recovery


class MamiOfficialTestTests(TestCase):
    def setUp(self):
        folder = ROOT/'outputs/verification'
        folder.mkdir(parents=True, exist_ok=True)
        fixtures = ExitStack()
        self.addCleanup(fixtures.close)
        temporary = fixtures.enter_context(TemporaryDirectory(dir=folder))
        self.spec, self.cfg, self.base = external.load('config/mami.yaml')
        self.spec.update(output_root=temporary, seeds=[7, 13])
        self.values = (self.spec, self.cfg, self.base)
        self.root = protocol.root(self.spec)
        self.raw = Path(temporary)/'data'
        self.answer = self.raw/mami.ANSWER_KEY
        self.answer.parent.mkdir(parents=True)
        tables = {'train': 'synthetic-train', 'test': 'synthetic-test'}
        self.rows = [{'id': '11', 'text': 'First example', 'label': None},
                     {'id': '14', 'text': 'Second example', 'label': None}]
        signatures = [{'id': row['id'], 'split': 'test', 'image_sha256': row['id'],
                       'text_sha256': row['id']} for row in self.rows]
        membership = sealed({'records': signatures})
        roles = sealed({'roles': {}})
        mirror = {'file': mami.MIRROR, 'source': 'pinned_community_mirror', 'sha256': mami.MIRROR_SHA256}
        self.reg = sealed({'source': protocol.source_identity(), 'specification_sha256': digest(self.spec),
            'model_context_sha256': config_identity(self.cfg, self.base), 'numerical_environment': numerical_environment(),
            'annotations': tables, 'membership_sha256': membership['sha256'],
            'datasets': {'mami': {'roles_sha256': roles['sha256']}}, 'test_answers': mirror, 'final_models': 6})
        self.locks = {str(seed): {'seed': seed, 'unqualified_references_preserved': 0,
            'models': {arm: {'threshold': .6} for arm in external.ARMS}} for seed in self.spec['seeds']}
        self.original = sealed({'registration_sha256': self.reg['sha256'], 'test_answers': mirror,
                                'seed_locks': self.locks, 'test_fitting': False})
        initial = {'registration': self.reg, 'membership': membership, 'train_roles': roles,
                   'access_request': self.original}
        for kind, request in [('training', self.reg), ('access', self.original)]:
            initial[kind+'_approval'] = sealed({'kind': kind, 'registration_sha256': self.reg['sha256'],
                                               'request_sha256': request['sha256'], 'approved': True})
        for name, value in initial.items():
            write_immutable(self.root/(name+'.json'), value)
        self.initial = initial
        fixtures.enter_context(patch.object(mami, 'raw_root', return_value=self.raw))
        fixtures.enter_context(patch.object(external, '_inputs', return_value=tables))
        fixtures.enter_context(patch.object(mami, 'COUNTS', {'train': 2, 'test': 2}))
        fixtures.enter_context(patch.object(external, '_source_inventory', return_value=({'test': self.rows}, signatures)))

    def supplied_key(self):
        self.answer.write_text('14.jpg\t1\t0\t1\t0\t0\n11.jpg\t0\t0\t0\t0\t0\n', encoding='utf-8')
        ready = recovery.prepare(*self.values)
        return {**read_yaml(Path(ready['approval_yaml'])), 'accept': True}

    def test_requires_organizer_answers_and_new_approval(self):
        with self.assertRaisesRegex(FileNotFoundError, 'ref/truth.txt'):
            recovery.prepare(*self.values)
        job = self.supplied_key()
        with self.assertRaisesRegex(ValueError, 'current approval YAML'):
            recovery.approve(*self.values, {**job, 'request_sha256': self.original['sha256']})
        with patch.object(mami, 'test_labels', side_effect=AssertionError('test labels before approval')):
            with self.assertRaisesRegex(FileNotFoundError, recovery.APPROVAL):
                recovery.evaluate(*self.values)
        recovery.approve(*self.values, job)
        self.answer.write_text('11.jpg\t1\n14.jpg\t0\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'answer key or evaluation source changed'):
            recovery.evaluate(*self.values)

    def test_existing_test_access_keeps_its_original_approval(self):
        folder = external._cohort(self.spec, 7)
        write_immutable(folder/'test_access.json', sealed({'scope': 'previous test access'}))
        with self.assertRaisesRegex(ValueError, 'requires its original evaluation record'):
            self.supplied_key()
        self.assertFalse((self.root/recovery.REQUEST).exists())

    def test_joins_answers_and_exports_locked_models(self):
        from diverge import encoders

        job = self.supplied_key()
        recovery.approve(*self.values, job)

        def evaluate_seed(spec, reg, cfg, base, seed, role, lock, approval):
            self.assertEqual([(row['id'], row['label']) for row in role.rows], [('11', 0), ('14', 1)])
            self.assertEqual(lock, self.locks[str(seed)])
            self.assertEqual(reg, self.reg)
            folder = external._cohort(spec, seed)
            write_immutable(folder/'test_access.json', sealed({'registration_sha256': reg['sha256'],
                'approval_sha256': approval['sha256'], 'locked_seed': lock, 'test_fitting': False}))
            scores = [{'seed': seed, 'arm': arm, 'readout': readout, 'samples': 2,
                       'macro_f1': .75, 'roc_auc': .75, 'accuracy': .75}
                      for arm, names in external.READOUTS.items() for readout in names]
            return save_receipt(folder, reg, locked_seed=lock, approval_sha256=approval['sha256'],
                scores=scores, test_fitting=False, all_seed_jobs_complete=True, results_only_export_verified=True)

        with patch.object(external, '_seed_lock', side_effect=lambda s, r, c, b, seed, **kw: self.locks[str(seed)]), \
                patch.object(external, '_evaluate_seed', side_effect=evaluate_seed) as inference, \
                patch.object(runtime, 'import_deberta'), patch.object(encoders, 'load_processors', return_value=(None, None)), \
                patch.object(training, 'retire_seed'):
            result = recovery.evaluate(*self.values)
            self.assertEqual(recovery.evaluate(*self.values), result)
            self.assertEqual(inference.call_count, 2)
        self.assertEqual(recovery.verify(*self.values), result)
        self.assertEqual(result['official_test_models'], 6)
        self.assertEqual(result['test_samples_per_model'], 2)
        for name, value in self.initial.items():
            self.assertEqual(read_sealed(self.root/(name+'.json')), value)
        with zipfile.ZipFile(result['results_zip']) as archive:
            self.assertIn(recovery.APPROVAL, archive.namelist())
            self.assertIn('report/paired_macro_f1.csv', archive.namelist())
            self.assertFalse(any(name.endswith(('.pt', '.txt')) for name in archive.namelist()))
