"""Two bounded recovery units; no encoder, training update, download, or GPU."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bmrga.engine import evaluation_recovery as recovery, workflow
from bmrga.engine.checkpoint import checkpoint_payload
from bmrga.experiments import suite
from bmrga.utils.config import read_config


class _SavedState:
    def __init__(self, value): self.value = value
    def state_dict(self): return self.value


class EvaluationOnlyRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='bmrga-evaluation-recovery-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        recovery._VALIDATED_TERMINALS.clear()
        self.addCleanup(recovery._VALIDATED_TERMINALS.clear)

    def config(self):
        cfg = read_config('config/archive/mirage_news_alignment.yaml')
        cfg['project'].update(output_dir=str(self.root/'runs'), run_name='text_only__seed_42')
        cfg['project']['scientific_framework']=True
        cfg['data'].update(storage_root=str(self.root/'data'), root=str(self.root/'data'/'mirage_news'),
                           prepared_dir=str(self.root/'data'/'mirage_news'/'prepared'))
        cfg['training'].update(epochs=1, batch_size=2, eval_batch_size=2, accumulation_steps=1)
        cfg['training']['early_stopping'] = {'enabled': True, 'metric': 'macro_f1',
                                           'mode': 'max', 'patience': 3, 'min_delta': .01}
        cfg['workflow'].update(resume_existing=True, evaluate_after_training=True)
        cfg['logging']['save_history_csv'] = False
        return cfg

    def test_terminal_repair_skips_training_and_preserves_failed_artifacts_and_threshold(self):
        cfg = self.config(); run = self.root/'runs'/cfg['project']['run_name']; run.mkdir(parents=True)
        versions = {'scope': 'tiny serialization fixture', 'source_sha256': 'a'*64}
        model = nn.Linear(2, 2); optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        state = {'best_score': .8, 'best_threshold': .73, 'best_epoch': 1, 'bad_epochs': 0,
                 'threshold': .73, 'optimizer_steps': 1, 'early_stopped': False}
        history = [{'epoch': 1, 'macro_f1': .8, 'threshold': .73, 'optimizer_steps': 1}]
        payload = checkpoint_payload(model, optimizer, _SavedState({'last_epoch': 1}), _SavedState({}),
            1, state, cfg, history, 1, {'train': {'records': 2}, 'validation': {'records': 2}}, versions)
        # Serialization metadata is hand-specified; no optimizer step executes.
        for name in ('best.pt', 'last.pt'): torch.save(payload, run/name)
        (run/'environment_versions.yaml').write_text(yaml.safe_dump(versions), encoding='utf8')
        (run/'history.json').write_text(json.dumps({'history': history}), encoding='utf8')
        before = {name: (run/name).read_bytes() for name in ('best.pt', 'last.pt', 'environment_versions.yaml', 'history.json')}
        destination = run/cfg['evaluation']['output_subdir']; destination.mkdir()
        failed = {'status': 'running', 'identity': {'checkpoint_sha256': hashlib.sha256(before['best.pt']).hexdigest(),
                  'threshold': .73, 'seed': cfg['project']['seed'], 'run_name': cfg['project']['run_name'],
                  'evaluation_id': 'failed-unit-evaluation'}}
        (destination/'evaluation_manifest.yaml').write_text(yaml.safe_dump(failed), encoding='utf8')
        (destination/'evaluation_config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf8')
        (destination/'partial.csv').write_text('preserve this failed evidence\n', encoding='utf8')
        prepared = Path(cfg['data']['prepared_dir']); prepared.mkdir(parents=True)
        for split in cfg['data']['required_splits']:
            (prepared/f'{split}.jsonl').write_text('{}\n{}\n', encoding='utf8')
        (prepared/'preparation_config.yaml').write_text(yaml.safe_dump({'data': cfg['data']}), encoding='utf8')
        proof = {'kind': 'approved_evaluation_patch', 'training_source_sha256': 'a'*64,
                 'evaluation_source_sha256': 'b'*64, 'baseline_revision': recovery.BASELINE_REVISION}
        registry = {'failed_evaluations_dir': 'failed_evaluations', 'receipt_filename': 'evaluation_recovery_receipt.yaml'}
        entry = {'id': cfg['project']['run_name'], 'config': 'unit.yaml', 'run_dir': str(run)}
        plan = {'definition_sha256': 'unit-plan', 'runs': [entry]}
        completed = {'config': cfg}
        with patch.object(recovery, 'compatible_evaluation_source', return_value=proof), \
             patch.object(recovery, '_registry', return_value=registry), \
             patch.object(recovery, '_load_checkpoint', wraps=recovery._load_checkpoint) as load, \
             patch.object(suite, 'load_plan', return_value=(self.root, plan)), \
             patch.object(suite, '_active_entries', return_value=(None, [entry])), \
             patch.object(suite, 'read_config', return_value=copy.deepcopy(cfg)), \
             patch.object(suite, '_evaluation', side_effect=[None, completed]), \
             patch('bmrga.experiments.controller._preserve_changed_source_attempt') as restart, \
             patch.object(workflow, 'init_runtime'), patch.object(workflow, 'preflight'), \
             patch.object(workflow, 'train', side_effect=AssertionError('terminal training must never run')) as train, \
             patch.object(workflow, 'evaluate', return_value={'threshold': .73}) as evaluate:
            ledger = suite.execute_plan(self.root, run_function=workflow.run,
                verify_function=lambda *_: None, restart_incomplete_after_code_update=True)
            train.assert_not_called(); restart.assert_not_called(); evaluate.assert_called_once()
            self.assertEqual(load.call_count, 2)  # suite + workflow share metadata verification
        self.assertEqual(ledger['runs'][entry['id']]['status'], 'complete')
        self.assertTrue(ledger['runs'][entry['id']]['evaluation_only_recovery'])
        preserved = list((run/'failed_evaluations').iterdir())
        self.assertEqual(len(preserved), 1)
        self.assertEqual((preserved[0]/'partial.csv').read_text(), 'preserve this failed evidence\n')
        self.assertFalse(destination.exists())
        self.assertEqual(before, {name: (run/name).read_bytes() for name in before})
        receipt = yaml.safe_load((run/registry['receipt_filename']).read_text(encoding='utf8'))
        self.assertEqual(receipt['selected_threshold'], .73)
        self.assertEqual(receipt['source_compatibility'], proof)
        self.assertEqual(receipt['preserved_evaluations'][0]['failed_evaluation_id'], 'failed-unit-evaluation')

    def test_unknown_or_modified_source_cannot_restart_terminal_training(self):
        source_root = self.root/'source'; source_root.mkdir()
        baseline = {name: b'# baseline\n' for name in recovery.APPROVED_FILES
                    if name != 'src/bmrga/engine/evaluation_recovery.py'}
        baseline.update({'src/bmrga/engine/runner.py': b'# training\n',
                         'src/bmrga/models/network.py': b'# model\n',
                         'src/bmrga/data/loader.py': b'# data\n',
                         'scripts/run.py': b'# entrypoint\n', 'requirements.txt': b'torch>=2.6,<3\n'})
        current = dict(baseline)
        for name in recovery.APPROVED_FILES: current[name] = b'# approved evaluation patch\n'
        for name, value in current.items():
            path = source_root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(value)
        registry = {'format_version': 1, 'baseline_revision': recovery.BASELINE_REVISION,
                    'approved_files': {name: hashlib.sha256(current[name]).hexdigest() for name in recovery.APPROVED_FILES},
                    'failed_evaluations_dir': 'failed_evaluations', 'receipt_filename': 'evaluation_recovery_receipt.yaml'}
        (source_root/'config').mkdir()
        (source_root/'config'/'evaluation_recovery.yaml').write_text(yaml.safe_dump(registry), encoding='utf8')
        old_source = recovery._source_digest(baseline)
        cfg = self.config(); run = self.root/'runs'/cfg['project']['run_name']; run.mkdir(parents=True)
        (run/'last.pt').write_bytes(b'untouched terminal checkpoint fixture')
        marker = run/'environment_versions.yaml'
        with patch.object(recovery, 'ROOT', source_root), \
             patch.object(recovery, '_baseline_source_files', return_value=baseline), \
             patch.object(recovery, '_load_checkpoint', return_value={'epoch': 1, 'early_stopped': False}):
            self.assertEqual(recovery.compatible_evaluation_source(old_source)['kind'], 'approved_evaluation_patch')
            previous = dict(baseline)
            previous[recovery.APPROVED_FILES[0]] = b'# previous reviewed evaluation repair\n'
            with patch.object(recovery, '_baseline_source_files',
                              side_effect=lambda revision: baseline if revision == recovery.BASELINE_REVISION else previous):
                proof = recovery.compatible_evaluation_source(recovery._source_digest(previous))
                self.assertEqual(proof['baseline_revision'], recovery.COMPATIBLE_REVISIONS[1])
            self.assertIsNone(recovery.compatible_evaluation_source('f'*64))
            for name in ('src/bmrga/engine/runner.py', 'src/bmrga/models/network.py',
                         'src/bmrga/data/loader.py', 'scripts/run.py', 'requirements.txt',
                         'src/bmrga/engine/calibration.py', recovery.APPROVED_FILES[0]):
                with self.subTest(changed=name):
                    path = source_root/name; path.write_bytes(current[name]+b'# unreviewed change\n')
                    self.assertIsNone(recovery.compatible_evaluation_source(old_source))
                    marker.write_text(yaml.safe_dump({'source_sha256': old_source}), encoding='utf8')
                    with self.assertRaisesRegex(ValueError, 'refusing to retrain'):
                        recovery.prepare_terminal_evaluation_repair(cfg)
                    path.write_bytes(current[name])
            marker.write_text(yaml.safe_dump({'source_sha256': 'f'*64}), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'refusing to retrain'):
                recovery.prepare_terminal_evaluation_repair(cfg)
        self.assertEqual((run/'last.pt').read_bytes(), b'untouched terminal checkpoint fixture')
        self.assertFalse((run/'failed_evaluations').exists())
        self.assertFalse((run/registry['receipt_filename']).exists())


if __name__ == '__main__': unittest.main()
