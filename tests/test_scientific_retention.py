"""Scientific retention and evidence seals on two-row, test-only CSV fixtures."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bmrga.engine.interventions import MODES
from bmrga.engine.research_artifacts import finish_research, verify_research
from bmrga.engine.research_settings import (ARTIFACTS, artifact_names,
    validate_research_settings)
from bmrga.experiments.retention import (RECEIPT, _required_paths,
    _validate_validation_evidence, archive_checkpoints)


def settings():
    return {'enabled': True, 'schema_version': 2, 'output_subdir': 'research',
        'suite_output_subdir': 'research',
        'mechanism': {'enabled': True, 'modes': ['bmrga'],
            'interventions': list(MODES), 'relation_reference_split': 'validation',
            'reference_sample_limit': 2, 'shuffle_seed': 7},
        'solver': {'enabled': False, 'modes': ['bmrga']},
        'robustness': {'enabled': False}, 'statistics': {'enabled': False}}


def write_csv(path, rows):
    """These probabilities test serialization only; they are not benchmark results."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class ScientificRetentionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.scientific-retention-', dir=ROOT/'outputs')
        self.root = Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to((ROOT/'outputs').resolve()))
        self.addCleanup(self.temporary.cleanup)
        self.run = self.root/'fixture'
        self.run.mkdir()
        self.cfg = {'project': {'output_dir': str(self.root), 'run_name': 'fixture', 'seed': 7},
            'data': {'dataset': 'synthetic_unit_fixture', 'labels': ['zero', 'one'], 'test_splits': ['test']},
            'model': {'geometry_mode': 'bmrga', 'fusion_mode': 'bmrga', 'num_classes': 2},
            'training': {'checkpoint': {'save_best': True, 'save_last': True}},
            'evaluation': {'output_subdir': 'evaluation', 'save_predictions': True,
                'save_confusion_matrix': True, 'hash_chunk_bytes': 1024, 'research': settings()},
            'logging': {'save_history_csv': False, 'tqdm': False, 'tqdm_mininterval': .1}}
        for name in ('best.pt', 'last.pt'):
            (self.run/name).write_bytes(b'explicit synthetic unit checkpoint')

    def test_scientific_policy_prevents_cleanup_before_result_lookup(self):
        self.cfg['training']['checkpoint']['retain_for_science'] = True
        with patch('bmrga.experiments.retention._run_directory') as lookup:
            with self.assertRaisesRegex(ValueError, 'Scientific checkpoint retention'):
                archive_checkpoints(self.run, self.cfg, {})
            lookup.assert_not_called()
        for name in ('best.pt', 'last.pt'):
            self.assertTrue((self.run/name).is_file())
        self.assertFalse((self.run/RECEIPT).exists())

    def test_experiment_policy_also_overrides_legacy_cleanup(self):
        self.cfg['experiments'] = {'cleanup_checkpoints': True, 'retention': {'retain_best': True}}
        with self.assertRaisesRegex(ValueError, 'Scientific checkpoint retention'):
            archive_checkpoints(self.run, self.cfg, {})
        self.assertFalse((self.run/RECEIPT).exists())

    def test_legacy_config_still_enters_verified_retirement_path(self):
        with patch('bmrga.experiments.retention._validate_results', side_effect=RuntimeError('legacy verification reached')):
            with self.assertRaisesRegex(RuntimeError, 'legacy verification reached'):
                archive_checkpoints(self.run, self.cfg, {})
        self.assertTrue((self.run/'best.pt').exists())

    def test_inventory_is_versioned_and_retains_only_promised_history(self):
        historical = copy.deepcopy(self.cfg)
        historical['evaluation']['research'].pop('schema_version')
        self.assertEqual(artifact_names(historical['evaluation']['research']), ARTIFACTS)
        self.assertNotIn(Path('training_history.json'), _required_paths(historical))
        self.cfg['training'].update(history_file='training_history.json',
                                   validation_predictions_file='validation_predictions.csv')
        required = set(_required_paths(self.cfg))
        self.assertTrue({Path('training_history.json'), Path('validation_predictions.csv'),
                         Path('validation_predictions.manifest.yaml')}.issubset(required))
        self.assertIn(Path('evaluation/research/intervention_diagnostics.csv'), required)
        self.assertIn(Path('evaluation/research/adaptation_strata.csv'), required)
        self.cfg['training']['history_file'] = '../escape.json'
        with self.assertRaisesRegex(ValueError, 'confined'):
            _required_paths(self.cfg)

    def test_canonical_interventions_and_validation_only_reference(self):
        protocol = settings()
        validate_research_settings(protocol)
        protocol['mechanism']['interventions'] = ['full', 'base', 'no_preservation', 'text_to_vision']
        validate_research_settings(protocol)
        protocol['mechanism']['relation_reference_split'] = 'train'
        with self.assertRaisesRegex(ValueError, 'validation only'):
            validate_research_settings(protocol)

    def research_fixture(self):
        destination = self.run/'evaluation'
        destination.mkdir()
        root = destination/'research'
        root.mkdir()
        identity = {'run_name': 'fixture', 'threshold': .5, 'checkpoint_sha256': 'a'*64}
        self.reference = {'split': 'validation', 'samples_used': 2, 'fit_labels_used': False,
            'checkpoint_sha256': identity['checkpoint_sha256'],
            'source_manifest': {'samples': 2, 'sha256': 'c'*64},
            'mean_relation': [[1., 0.], [0., 1.]], 'mean_bias': [0., 0.]}
        original = [{**identity, 'split': 'test', 'id': f'test-{index}', 'target': index,
                     'prediction': index, 'prob_0': .8 if index == 0 else .2,
                     'prob_1': .2 if index == 0 else .8, 'group_pair_sha256': str(index)*64}
                    for index in range(2)]
        write_csv(destination/'predictions_test.csv', original)
        names = set(MODES)
        tables = {name: [] for name in artifact_names(self.cfg['evaluation']['research'])}
        for name in sorted(names):
            for index, source in enumerate(original):
                record = {**source, 'condition': name,
                          'relation_donor_id': f'test-{1-index}' if name == 'shuffled_relation' else ''}
                tables['per_sample_predictions.csv'].append(record)
                tables['geometry_diagnostics.csv'].append(record)
            tables['adaptation_effectiveness.csv'].append({**identity, 'split': 'test', 'condition': name})
            tables['intervention_diagnostics.csv'].append({**identity, 'split': 'test', 'condition': name})
        tables['modality_diagnostics.csv'] = [{**source, 'condition': 'full'} for source in original]
        tables['robustness_summary.csv'] = [{**identity, 'split': 'test', 'condition': 'clean'}]
        tables['adaptation_strata.csv'] = [{**identity, 'split': 'test', 'condition': 'full',
            'dimension': 'class', 'stratum': '0', 'status': 'measured', 'samples': 1}]
        for name in ('solver_sweep.csv', 'profiling.csv'):
            tables[name] = [{**identity, 'status': 'not_applicable_to_configured_model_or_stage'}]
        for name, rows in tables.items():
            write_csv(root/name, rows)
        fingerprints = {'test': {'samples': 2, 'sha256': 'b'*64}}
        return destination, root, identity, fingerprints, tables

    def test_scientific_extras_are_sealed_and_canonical_coverage_is_complete(self):
        destination, root, identity, fingerprints, _ = self.research_fixture()
        manifest = finish_research(destination, self.cfg, identity, fingerprints, reference=self.reference)
        self.assertEqual(len(manifest['files']), 9)
        verify_research(destination, self.cfg, identity, fingerprints)
        with (root/'intervention_diagnostics.csv').open('a', encoding='utf8') as handle:
            handle.write('\n')
        with self.assertRaisesRegex(ValueError, 'checksum changed'):
            verify_research(destination, self.cfg, identity, fingerprints)

    def test_missing_condition_and_replaced_diagnostic_id_are_rejected(self):
        destination, root, identity, fingerprints, tables = self.research_fixture()
        complete = list(tables['intervention_diagnostics.csv'])
        write_csv(root/'intervention_diagnostics.csv', complete[:-1])
        with self.assertRaisesRegex(ValueError, 'analysis coverage'):
            finish_research(destination, self.cfg, identity, fingerprints, reference=self.reference)
        write_csv(root/'intervention_diagnostics.csv', complete)
        tables['geometry_diagnostics.csv'][0]['id'] = 'absent-test-id'
        write_csv(root/'geometry_diagnostics.csv', tables['geometry_diagnostics.csv'])
        with self.assertRaisesRegex(ValueError, 'sample identities'):
            finish_research(destination, self.cfg, identity, fingerprints, reference=self.reference)

    def test_mean_relation_requires_selected_checkpoint_and_validation_provenance(self):
        destination, _, identity, fingerprints, _ = self.research_fixture()
        with self.assertRaisesRegex(ValueError, 'missing or belongs'):
            finish_research(destination, self.cfg, identity, fingerprints)
        altered = {**self.reference, 'checkpoint_sha256': 'd'*64}
        with self.assertRaisesRegex(ValueError, 'missing or belongs'):
            finish_research(destination, self.cfg, identity, fingerprints, reference=altered)
        altered = {**self.reference, 'split': 'test'}
        with self.assertRaisesRegex(ValueError, 'validation-only'):
            finish_research(destination, self.cfg, identity, fingerprints, reference=altered)

    def test_selected_validation_evidence_is_bound_to_best_checkpoint(self):
        self.cfg['training'].update(history_file='training_history.json',
                                   validation_predictions_file='validation_predictions.csv')
        history = {'format_version': 1, 'run_id': 'fixture', 'dataset': 'synthetic_unit_fixture',
                   'seed': 7, 'history': [{'epoch': 1, 'macro_f1': 1.}]}
        (self.run/'training_history.json').write_text(json.dumps(history), encoding='utf8')
        checkpoint = hashlib.sha256((self.run/'best.pt').read_bytes()).hexdigest()
        path = self.run/'validation_predictions.csv'
        write_csv(path, [{'id': f'validation-{index}', 'split': 'validation',
                         'checkpoint_sha256': checkpoint} for index in range(2)])
        manifest = {'format_version': 1, 'status': 'complete', 'split': 'validation',
            'threshold_source': 'validation', 'run_id': 'fixture', 'dataset': 'synthetic_unit_fixture',
            'seed': 7, 'checkpoint_epoch': 1, 'selection_metric': 'macro_f1', 'selection_score': 1.,
            'predictions_file': path.name, 'checkpoint_sha256': checkpoint,
            'predictions_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'samples': 2, 'selected_threshold': .5}
        path.with_suffix('.manifest.yaml').write_text(yaml.safe_dump(manifest), encoding='utf8')
        identity = {'checkpoint_best_epoch': 1, 'selection_metric': 'macro_f1', 'selection_score': 1.,
                    'checkpoint_kind': 'best', 'threshold': .5}
        _validate_validation_evidence(self.run, self.cfg, identity)
        path.write_text('tampered validation decisions', encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'checksums differ'):
            _validate_validation_evidence(self.run, self.cfg, identity)


if __name__ == '__main__':
    unittest.main()
