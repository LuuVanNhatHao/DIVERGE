"""At most six synthetic records; no real datasets, models or optimizer updates."""
from collections import Counter
from difflib import SequenceMatcher
import copy
import hashlib
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.diverge_core.common import ROOT, sealed, read_sealed, write_json, digest
from diverge_external import audit_runtime as a


def fixture():
    texts = ['a'*100+'x', 'unrelated source article', 'a'*100+'y', 'tide', 'a'*100+'x', 'diet']
    records = []
    for i, (split, text) in enumerate(zip(['train', 'train', 'validation', 'validation', 'test', 'test'], texts)):
        records.append({'id': str(i), 'split': split, 'normalized_text': text,
            'text_sha256': hashlib.sha256(text.encode()).hexdigest(), 'image_sha256': 'image-'+str(i),
            'phash': 0, 'source:source_id': 'source-'+str(i)})
    records[4]['image_sha256'] = records[2]['image_sha256']
    records[5]['source:source_id'] = records[3]['source:source_id']
    roles = {'roles': {'fit': ['0', '1']}, 'samples': [{**r, 'group_id': 'g-'+r['id']} for r in records[:2]],
        'source_grouping_status': 'authoritative'}
    settings = {'source_id_fields': ['source_id'], 'source_ids_authoritative': True,
        'near_duplicate_bucket_limit': 256, 'near_duplicate_image_hamming': 2, 'near_duplicate_text_similarity': .98}
    return records, roles, settings


class AuditRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = ROOT/'outputs/tmp_external_audit_runtime'; parent.mkdir(parents=True, exist_ok=True)
        cls.tmp = tempfile.TemporaryDirectory(dir=parent); cls.folder = Path(cls.tmp.name).resolve()
        if not cls.folder.is_relative_to(parent.resolve()): raise ValueError('D: confined fixture required')
        payload = subprocess.run(['git', 'show', '0c7ecd2:src/diverge_external/data.py'], check=True, capture_output=True).stdout
        descriptor = read_sealed(ROOT/'docs/verification/diverge_external_audit_patch.json')
        if hashlib.sha256(payload).hexdigest() != descriptor['original_source']['files']['src/diverge_external/data.py']:
            raise ValueError('Literal baseline fixture must be the authentic published source')
        namespace = {'__name__': 'frozen_0c7_external_data'}
        exec(compile(payload, 'frozen_0c7_external_data.py', 'exec'), namespace)
        cls.literal = staticmethod(namespace['inspect'])

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_01_bounds_preserve_literal_direction_and_threshold(self):
        pairs = [('tide', 'diet'), ('diet', 'tide'), ('a'*100+'x', 'a'*100+'y'), ('', '')]
        for x, y in pairs:
            for threshold in (0., .4, .98, 1.):
                self.assertEqual(a.similar(x, y, threshold), SequenceMatcher(None, x, y, autojunk=False).ratio() >= threshold)

    def test_02_exact_findings_order_counts_caps_and_flags_match_frozen_source(self):
        records, roles, original = fixture()
        for limit in (2, 256):
            for authoritative in (False, True):
                for threshold in (.4, .98, 1.):
                    settings = {**original, 'near_duplicate_bucket_limit': limit,
                        'source_ids_authoritative': authoritative, 'near_duplicate_text_similarity': threshold}
                    self.assertEqual(a.inspect(records, roles, settings), self.literal(records, roles, settings))

    def test_03_two_real_cpu_workers_keep_the_same_result(self):
        records, roles, settings = fixture()
        with patch.object(a, 'COMPARE_CHUNK', 1):
            parallel = a.inspect(records, roles, settings, workers=2, cache_dir=self.folder/'parallel')
        self.assertEqual(parallel, self.literal(records, roles, settings))

    def test_04_resume_reuses_only_completed_context_bound_comparisons(self):
        records, roles, settings = fixture(); cache = self.folder/'cached'
        first = a.inspect(records, roles, settings, cache_dir=cache)
        saved = read_sealed(cache/'cross_split_comparisons.json'); saved.pop('sha256')
        key = next(iter(saved['results'])); saved['results'].pop(key)
        write_json(cache/'cross_split_comparisons.json', sealed(saved))
        with patch.object(a, '_compare', wraps=a._compare) as called:
            self.assertEqual(a.inspect(records, roles, settings, cache_dir=cache), first)
            self.assertEqual(called.call_count, 1)
        with patch.object(a, '_compare', side_effect=AssertionError('Completed pairs must not run again')):
            self.assertEqual(a.inspect(records, roles, settings, cache_dir=cache), first)
        saved = read_sealed(cache/'cross_split_comparisons.json')
        self.assertTrue(saved['only_completed_comparisons_cached']); self.assertFalse(saved['contains_dataset_text'])

    def role_fixture(self):
        # A one-class metadata-only cache fixture avoids creating more than six
        # sample records. Production configurations still require two classes.
        rows = []; samples = []
        from bmrga.data.schema import fingerprint
        for i in range(6):
            image = self.folder/f'image_{i}.bin'; image.write_bytes(bytes([i, 1, 2, 3]))
            row = {'id': str(i), 'label': 0, 'text': 'synthetic record '+str(i), 'image_path': str(image)}
            rows.append(row); samples.append({'id': str(i), 'label': 0,
                'pair_sha256': fingerprint(row), 'text_sha256': hashlib.sha256(row['text'].encode()).hexdigest(),
                'group_id': digest([str(i)])})
        roles = {'fit': ['0'], 'reliability_fit': ['1'], 'calibration_A': ['2'], 'calibration_B': ['3'], 'development': ['4', '5']}
        settings = {'fractions': {'fit': .65, 'reliability_fit': .15, 'calibration': .1, 'development': .1}}
        record = sealed({'schema_version': 2, 'mechanism': 'diverge_v2', 'dataset': 'mm_health', 'official_split': 'train',
            'settings': settings, 'samples': samples, 'roles': roles,
            'counts': {name: {'samples': len(ids), 'groups': len(ids), 'labels': {'0': len(ids)}} for name, ids in roles.items()}})
        path = self.folder/'roles.json'; write_json(path, record)
        return SimpleNamespace(rows=rows), {'roles': settings, 'geometry': {'classes': 1}}, \
            {'data': {'dataset': 'mm_health'}, 'logging': {'tqdm': False, 'tqdm_mininterval': .2}}, path

    def test_05_reuse_completed_role_allocation_preserves_ids_and_bytes(self):
        dataset, cfg, base, path = self.role_fixture(); before = path.read_bytes()
        roles, record = a.cached_roles(dataset, cfg, base, path)
        self.assertEqual({k: [r['id'] for r in v.rows] for k, v in roles.items()}, record['roles'])
        self.assertEqual(path.read_bytes(), before)

    def test_06_changed_input_or_role_policy_cannot_reuse_cache(self):
        dataset, cfg, base, path = self.role_fixture(); dataset.rows[0]['text'] += 'changed'
        with self.assertRaisesRegex(ValueError, 'inputs/labels changed'): a.cached_roles(dataset, cfg, base, path)
        cfg['roles']['changed_setting'] = True
        with self.assertRaisesRegex(ValueError, 'partition settings differ'): a.cached_roles(dataset, cfg, base, path)

    def test_07_runtime_continuation_keeps_old_registration_and_rejects_model_changes(self):
        descriptor = read_sealed(ROOT/'docs/verification/diverge_external_audit_patch.json')
        reg = sealed({'source': descriptor['original_source'], 'roles_sha256': 'fixture-roles',
            'config_sha256': 'fixture-config', 'data_audit_sha256': 'fixture-audit'})
        root = self.folder/'continuation'; root.mkdir(exist_ok=True)
        result = a.continuation(root, reg, descriptor['execution_source'], create=True)
        self.assertTrue(result['no_training_or_test_authorization'])
        self.assertEqual(a.continuation(root, reg, descriptor['execution_source']), result)
        bad = copy.deepcopy(descriptor['execution_source']); bad['files']['src/diverge_external/model.py'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'exceeds'): a.continuation(root, reg, bad, create=True)

    def test_08_results_export_includes_original_and_runtime_patch_provenance(self):
        import zipfile
        from diverge_external import protocol as p, reporting as r
        from diverge_v2.provenance import root_of
        descriptor = read_sealed(ROOT/'docs/verification/diverge_external_audit_patch.json')
        cfg = {'output_root': str(self.folder), 'protocol_id': 'export_fixture'}; root = root_of(cfg)
        root.mkdir(exist_ok=True)
        reg = sealed({'source': descriptor['original_source'], 'runs': [],
            'roles_sha256': 'fixture-roles', 'config_sha256': 'fixture-config', 'data_audit_sha256': 'fixture-audit'})
        a.continuation(root, reg, descriptor['execution_source'], create=True)
        for name in ('registration.json', 'training_approval.json', 'training_verification.json', 'preflight.json',
                     'data_roles.json', 'evaluation_request.json', 'evaluation_approval.json'):
            write_json(root/name, reg)
        origin = self.folder/'protocol_export'; (origin/'parent').mkdir(parents=True, exist_ok=True)
        for name in ('protocol_draft.json', 'protocol.md', 'parent/recipe_lock.json'):
            (origin/name).write_bytes(b'unit fixture metadata')
        values = ({'protocol_specification': 'fixture'}, cfg, {}, {'source': {}}, reg)
        with patch.object(p, 'registered', return_value=values), \
             patch.object(r, 'report', return_value={'sha256': 'fixture-report', 'REMOTE_EXPERIMENT_VERIFIED': False}), \
             patch.object(p.parent, 'load', return_value={}), patch.object(p.parent, 'parent_evidence', return_value=({}, {})), \
             patch.object(p.parent, 'output', return_value=origin):
            result = r.export('fixture')
        with zipfile.ZipFile(result['zip']) as z:
            names = z.namelist()
            self.assertTrue(any('source_continuations/cpu_audit_' in name for name in names))
            self.assertIn('mm_health_results_only/source_runtime/audit_patch.json', names)
            self.assertIn('mm_health_results_only/source/src/diverge_external/audit_runtime.py', names)
            self.assertFalse(any(name.endswith('.pt') for name in names))


if __name__ == '__main__': unittest.main()
