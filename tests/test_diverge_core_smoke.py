"""Hard-bounded CPU lifecycle: Full and a real matched control, ten updates total.

All encoders/processors are test-only injections. No production execute action,
pretrained download, real dataset or measured result is generated.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tools')]

from test_diverge_integration import TinyEncoders, Tokenizer, Processor
from bmrga.utils.config import read_config, output_dir
from bmrga.utils.io import dump_yaml
from bmrga.engine import runner
from bmrga.engine.curriculum import train_curriculum, stage_configuration, config_digest
from bmrga.experiments.diverge import _evaluate_or_resume
from bmrga.experiments.roadmap import _commit_results
from bmrga.models.discriminative import DiscriminativeGeometry
from bmrga.reporting.diverge_loading import load_run, matching_qualification
from diverge_core.registry import VARIANTS


class CoreSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        logger = logging.getLogger()
        self.original_handlers = list(logger.handlers)
        self.original_level = logger.level
        def restore():
            for handler in list(logger.handlers):
                if handler not in self.original_handlers:
                    handler.close();logger.removeHandler(handler)
            for handler in self.original_handlers:
                if handler not in logger.handlers:
                    logger.addHandler(handler)
            logger.setLevel(self.original_level)
        self.addCleanup(restore)

    def _configuration(self, data, output, variant):
        budget = yaml.safe_load((ROOT / 'tests/fixtures/diverge_cpu.yaml').read_text(encoding='utf8'))
        self.assertEqual(budget['epochs'], 1)
        self.assertLessEqual(budget['samples_per_train_split'], 4)
        self.assertLessEqual(budget['samples_per_evaluation_split'], 2)
        self.assertLessEqual(budget['batch_size'], 4)
        cfg = read_config('config/diverge_mirage_news.yaml')
        cfg['experiments'] = {'enabled': False}
        cfg['project'].update(output_dir=str(output / 'runs'), run_name=variant + '__seed_42',
            variant=variant, protocol_sha256='synthetic_test_core_protocol', evidence_status='synthetic_test',
            data_lock_file=str(output / 'all_splits_lock.yaml'))
        cfg['data'].update(root=str(data), raw_dir=str(data / 'raw'), parquet_dir=str(data / 'raw'),
            prepared_dir=str(data / 'prepared'), image_dir=str(data / 'prepared/images'),
            prepare_log=str(data / 'prepared/preparation.log'), max_samples_per_split=4)
        cfg['model'].update(embed_dim=8, metric_rank=4, subprototypes_per_class=2,
            text_max_length=4, image_size=8, local_files_only=True, gradient_checkpointing=False,
            geometry_mode='bmrga' if variant == 'full' else variant)
        cfg['geometry']['discriminative'].update(evidence_hidden_dim=4, correctness_hidden_dim=3)
        cfg['training'].update(device='cpu', precision='fp32', epochs=1, batch_size=2, eval_batch_size=2,
            accumulation_steps=1, effective_batch_size=2, batch_size_candidates=[2], num_workers=0,
            cpu_threads=1, persistent_workers=False, use_fused_adamw=False,
            data_lock_file=str(output / 'train_validation_lock.yaml'))
        cfg['training']['curriculum'].update(partition_file=str(output / 'train_partition.yaml'),
            displacement_reference_run=str(output / 'runs/full__seed_42') if variant == 'direct_logit' else None)
        for options in cfg['training']['curriculum']['stages'].values():
            options['epochs'] = 1
        cfg['training']['threshold'].update(min=.25, max=.75, num_steps=3)
        cfg['environment'].update(check_on_start=False, probe_on_start=False, require_cuda=False)
        cfg['logging'].update(tqdm=True, tqdm_mininterval=100., log_every_steps=1)
        cfg['evaluation']['data_lock_file'] = str(output / 'test_lock.yaml')
        cfg['evaluation']['profile']['enabled'] = False
        cfg['evaluation']['discriminative']['enabled'] = variant == 'full'
        cfg['evaluation']['discriminative']['settings'].update(reference_sample_limit=2, reference_max_iterations=200)
        cfg['diverge']['correctness']['enabled'] = False
        cfg['diverge']['sensitivity']['enabled'] = False
        cfg['diverge']['diagnostics'].update(enabled=variant == 'full', trace_sample_limit=2,
                                            reference_sample_limit=2, profile_solver=False)
        return cfg

    def _data(self, cfg):
        data = Path(cfg['data']['root'])
        prepared = Path(cfg['data']['prepared_dir']);prepared.mkdir(parents=True)
        for split_index, split in enumerate(cfg['data']['required_splits']):
            rows = []
            for index in range(4 if split == 'train' else 2):
                path = prepared / 'images' / f'{split}_{index}.png'
                path.parent.mkdir(exist_ok=True)
                Image.new('RGB', (8, 8), (15 + split_index * 20 + index, 40 + index * 13, 90 + index * 7)).save(path)
                rows.append({'id': f'{split}_{index}', 'split': split, 'label': index % 2,
                             'text': f'{split} paired sentence {index}', 'image_path': str(path)})
            (prepared / (split + '.jsonl')).write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf8')
        dump_yaml(prepared / 'preparation_config.yaml', {'data': cfg['data']})

    def test_P10_P11_P12_P14_P16_P21_P23_full_and_matched_lifecycle(self):
        parent = ROOT / 'data/mirage_news';parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.core-smoke-', dir=parent) as data_name, \
             tempfile.TemporaryDirectory(prefix='.core-smoke-', dir=ROOT / 'outputs') as output_name:
            data, output = Path(data_name), Path(output_name)
            full = self._configuration(data, output, 'full');self._data(full)
            control = self._configuration(data, output, 'direct_logit')
            from diverge_core.worker import _data_preflight
            settings = {'execution': {'require_cuda': False},
                        'expected_samples': {split: 4 if split == 'train' else 2 for split in full['data']['required_splits']}}
            with patch('bmrga.utils.environment.inspect_environment', return_value={
                    'problems': [], 'hardware': {'device': 'cpu', 'evidence_status': 'synthetic_test'}}):
                audit = _data_preflight(full, settings)
            self.assertEqual(audit['status'], 'verified')
            self.assertFalse(audit['data']['source_level_isolation_certified'])
            self.assertEqual(audit['data']['counts'], settings['expected_samples'])
            stream = io.StringIO();updates = [];interrupted = [False]
            actual_update, actual_dump = runner._optimizer_update, dump_yaml
            def bounded_update(model, *args, **kwargs):
                if len(updates) >= 10:
                    raise AssertionError('Hard CPU smoke budget exceeded: ten optimizer updates')
                active = [p for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0]
                self.assertTrue(active)
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in active))
                if model.geometry.stage == 'car':
                    self.assertTrue(all(p.grad is None for p in model.encoders.parameters()))
                before = [p.detach().clone() for p in active]
                result = actual_update(model, *args, **kwargs)
                self.assertTrue(any(not torch.equal(a, p.detach()) for a, p in zip(before, active)))
                updates.append(model.geometry.stage)
                return result
            def interrupt_receipt(path, value):
                if Path(path) == output / 'runs/full__seed_42/stages/evidence/stage_completion.yaml' and not interrupted[0]:
                    interrupted[0] = True
                    raise OSError('Test-only interruption after a committed evidence epoch')
                return actual_dump(path, value)
            logger = logging.getLogger();handlers = self.original_handlers
            try:
                with contextlib.ExitStack() as stack:
                    stack.enter_context(patch('bmrga.models.network.DualEncoders', TinyEncoders))
                    stack.enter_context(patch('bmrga.engine.runner.load_processors', return_value=(Tokenizer(), Processor())))
                    stack.enter_context(patch('bmrga.engine.evaluation.load_processors', return_value=(Tokenizer(), Processor())))
                    stack.enter_context(patch('bmrga.engine.runner._optimizer_update', side_effect=bounded_update))
                    stack.enter_context(contextlib.redirect_stdout(stream))
                    with patch('bmrga.engine.curriculum.dump_yaml', side_effect=interrupt_receipt):
                        with self.assertRaisesRegex(OSError, 'Test-only interruption'):
                            train_curriculum(full)
                    self.assertEqual(len(updates), 3)
                    trained = train_curriculum(full)
                    self.assertEqual(len(updates), 5)
                    for stage, record in trained['stages'].items():
                        self.assertEqual(record['completed_epochs'], 1)
                    run = output_dir(full)
                    checkpoint = runner._safe_load(run / 'last.pt')
                    selected = runner._safe_load(run / 'best.pt')
                    self.assertEqual(checkpoint['epoch'], 1)
                    self.assertEqual(checkpoint['scheduler']['last_epoch'], checkpoint['scheduler_updates'])
                    self.assertEqual([row['epoch'] for row in checkpoint['history']], [1])
                    # A complete joint resume performs no additional optimizer updates.
                    resumed = copy.deepcopy(trained['config']);resumed['training']['checkpoint']['resume'] = True
                    runner.train(resumed)
                    self.assertEqual(len(updates), 5)
                    incomplete = run / 'evaluation';incomplete.mkdir()
                    (incomplete / 'notes.txt').write_text('Preserve interrupted evaluation', encoding='utf8')
                    evaluation = _evaluate_or_resume(full, trained)
                    self.assertTrue((run / 'evaluation_incomplete_1/notes.txt').is_file())
                    self.assertEqual(evaluation['manifest']['identity']['threshold'], selected['threshold'])
                    _commit_results(full, trained['selected'], cleanup=False)
                    matched = train_curriculum(control)
                    self.assertEqual(len(updates), 10)
                    current = runner._safe_load(output_dir(control) / 'best.pt')
                    lifecycle = current['training_matching']
                    self.assertEqual(lifecycle['initial']['epoch'], 0)
                    self.assertEqual(lifecycle['initial']['fit_phase'], 'before_joint')
                    self.assertTrue(lifecycle['initial']['training_rng_preserved'])
                    self.assertTrue(lifecycle['initial']['loader_rng_preserved'])
                    self.assertEqual(lifecycle['initial']['reference_checkpoint_sha256'], trained['selected']['checkpoint_sha256'])
                    self.assertEqual(len(lifecycle['initial']['target']), 1)
                    resumed = copy.deepcopy(matched['config']);resumed['training']['checkpoint']['resume'] = True
                    runner.train(resumed)
                    self.assertEqual(len(updates), 10)
                    result = _evaluate_or_resume(control, matched)
                    self.assertEqual(result['manifest']['identity']['threshold'], current['threshold'])
                    _commit_results(control, matched['selected'], cleanup=False)
                    for cfg in (full, control):
                        definition = {'run_id': cfg['project']['run_name'], 'training_variant': cfg['project']['variant'],
                                      'seed': 42, 'config_sha256': config_digest(cfg)}
                        evidence = load_run(output_dir(cfg), definition, cfg, {})
                        self.assertTrue(evidence['excluded'])
                        self.assertEqual(evidence['identity']['evidence_status'], 'synthetic_test')
                        # Exercise the actual read-only schema validators even
                        # though production correctly excludes these fixtures.
                        from diverge_core.evidence import _stage_evidence, _validation_evidence, verify_membership
                        stage_identity = {**evidence['identity'],
                            '_train_validation_fingerprints': evidence['manifest']['train_validation_fingerprints']}
                        records = _stage_evidence(output_dir(cfg), cfg, stage_identity, {})
                        self.assertEqual(set(records), {'base', 'evidence', 'joint'})
                        _validation_evidence(output_dir(cfg), cfg, evidence, {}, audit['data']['memberships']['validation'])
                        wrong = copy.deepcopy(evidence)
                        wrong['identity']['threshold'] = .12345
                        with self.assertRaisesRegex(ValueError, 'validation receipt'):
                            _validation_evidence(output_dir(cfg), cfg, wrong, {})
                        for split, rows in evidence['predictions'].items():
                            membership = {row['id']: {'target': int(row['target']),
                                'group_pair_sha256': row['group_pair_sha256']} for row in rows}
                            verify_membership(rows, membership, split)
                            bad = copy.deepcopy(membership)
                            bad[next(iter(bad))]['target'] ^= 1
                            with self.assertRaisesRegex(ValueError, 'target/image-text pair'):
                                verify_membership(rows, bad, split)
                    quality = matching_qualification({'identity': result['manifest']['identity'], 'manifest': result['manifest']}, 'direct_logit', control)
                    self.assertEqual(quality['matching_training_status'], 'initialized_before_joint')
                    self.assertTrue(quality['matching_rng_preserved'])
                    self.assertEqual(stream.getvalue().count('=== VALIDATION classification_report'), 6)
                    self.assertEqual(stream.getvalue().count('=== TEST classification_report'), 10)
            finally:
                for handler in list(logger.handlers):
                    if handler not in handlers:
                        handler.close();logger.removeHandler(handler)
                for handler in handlers:
                    if handler not in logger.handlers:
                        logger.addHandler(handler)
            print('Synthetic CPU core smoke: 2 curricula, 1 epoch/stage, 10 optimizer updates, 4 train/2 per evaluation split; not benchmark evidence', file=sys.stderr)

    def test_P13_P15_all_seven_modes_tiny_forward_backward_and_bounds(self):
        cfg = read_config('config/diverge_mirage_news.yaml')
        options = copy.deepcopy(cfg['geometry'])
        options['discriminative'].update(evidence_hidden_dim=4, correctness_hidden_dim=3)
        for variant in VARIANTS:
            with self.subTest(variant=variant), torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                head = DiscriminativeGeometry(8, 2, 2, 4, options, 'bmrga' if variant == 'full' else variant)
                text = torch.randn(2, 8, requires_grad=True);vision = torch.randn(2, 8, requires_grad=True)
                result = head(text, vision)
                self.assertEqual(result['logits'].shape, (2, 2))
                self.assertTrue(torch.isfinite(result['logits']).all())
                result['logits'].square().sum().backward()
                self.assertTrue(torch.isfinite(text.grad).all())
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters()))
                for suffix in ('t', 'v'):
                    w, base = result['weights_' + suffix], result['base_weights_' + suffix]
                    self.assertTrue((w >= 0).all())
                    self.assertTrue((w - base).abs().max() <= options['trust_radius'] + 1e-6)
                if variant == 'jde_only':
                    torch.testing.assert_close(result['logits'], result['evidence_logits'])


if __name__ == '__main__':
    unittest.main()
