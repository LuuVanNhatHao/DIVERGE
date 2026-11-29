"""One-epoch, four-example training regressions with no pretrained downloads.

The test-only encoder isolates the training pipeline and feeds the real BMRGA
geometry. Smoke metrics are assertions about software behavior, not results for
either research benchmark. Fixtures/checkpoints/logs are automatically removed.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import logging
import random
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from bmrga.engine import runner
from bmrga.models.geometry import BMRGAGeometry
from bmrga.utils.config import read_config


class FixtureEncoders(nn.Module):
    """Small test-only modality adapters; never selected by production YAML."""
    def __init__(self, shared_dim: int):
        super().__init__()
        self.text = nn.Embedding(32, 8)
        self.vision = nn.Linear(3, 8)
        self.text_proj = nn.Sequential(nn.Linear(8, shared_dim), nn.LayerNorm(shared_dim))
        self.vision_proj = nn.Sequential(nn.Linear(8, shared_dim), nn.LayerNorm(shared_dim))
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask, pixel_values):
        weights = attention_mask.to(torch.float32).unsqueeze(-1)
        text = (self.text(input_ids) * weights).sum(1) / weights.sum(1)
        vision = self.vision(pixel_values.mean(dim=(-2, -1)))
        return self.text_proj(self.dropout(text)), self.vision_proj(self.dropout(vision))


class FixtureNetwork(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        model = cfg['model']
        self.encoders = FixtureEncoders(model['embed_dim'])
        self.geometry = BMRGAGeometry(
            model['embed_dim'], model['num_classes'], model['subprototypes_per_class'],
            model['metric_rank'], cfg['geometry'], model['geometry_mode'],
        )
        self.forward_calls = 0
        self.training_calls = self.validation_calls = 0

    def forward(self, input_ids, attention_mask, pixel_values):
        self.forward_calls += 1
        if self.training:
            self.training_calls += 1
        else:
            self.validation_calls += 1
        return self.geometry(*self.encoders(input_ids, attention_mask, pixel_values))


class TensorRecords(torch.utils.data.Dataset):
    def __init__(self, inputs, labels):
        self.inputs, self.labels = inputs, labels
        self.rows = [{'id': f'synthetic-{i}', 'label': int(label)} for i, label in enumerate(labels)]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {'input_ids': self.inputs[index], 'attention_mask': torch.ones(2, dtype=torch.long),
                'pixel_values': torch.zeros(3, 1, 1), 'labels': self.labels[index],
                'id': self.rows[index]['id']}


class LinearLossFixture(nn.Module):
    """Analytic loss fixture for accumulation; no production model substitution."""
    def __init__(self, fixed_logits=False, nonfinite=False):
        super().__init__()
        self.linear = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[0.2, -0.4], [0.1, 0.3]]))
        self.fixed_logits, self.nonfinite = fixed_logits, nonfinite

    def forward(self, input_ids, attention_mask, pixel_values):
        logits = input_ids if self.fixed_logits else self.linear(input_ids)
        if self.nonfinite:
            logits = logits * float('nan')
        zero = logits.new_zeros(())
        return {'logits': logits, 'relation_regularizer': 0.2 * logits[:, 0].square().mean(),
                'diagnostics': {'delta_t': zero, 'delta_v': zero,
                                'max_projected_residual': zero, 'constraint_violation': zero}}


class TrainingEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='.training-audit-', dir=ROOT / 'data' / 'mirage_news')
        self.root = Path(temporary.name)
        self.original_handlers = list(logging.getLogger().handlers)
        self.original_log_level = logging.getLogger().level
        for handler in self.original_handlers:
            logging.getLogger().removeHandler(handler)
        self.addCleanup(temporary.cleanup)
        self.addCleanup(self.close_training_handlers)

    def close_training_handlers(self):
        logger = logging.getLogger()
        for handler in list(logger.handlers):
            if handler not in self.original_handlers:
                handler.close()
                logger.removeHandler(handler)
        for handler in self.original_handlers:
            if handler not in logger.handlers:
                logger.addHandler(handler)
        logger.setLevel(self.original_log_level)

    def fixture(self):
        cfg = read_config(str(ROOT / 'config' / 'archive' / 'mirage_news_alignment.yaml'))
        cfg['environment'].update(check_on_start=False,probe_on_start=False,require_cuda=False)
        cfg['project'].update(seed=731, deterministic=True,
                              output_dir=str(self.root / 'outputs'), run_name='one-epoch-smoke')
        cfg['data'].update(storage_root='data', root=str(self.root),
                           raw_dir=str(self.root / 'raw'), parquet_dir=str(self.root / 'raw' / 'data'),
                           prepared_dir=str(self.root / 'prepared'),
                           image_dir=str(self.root / 'prepared' / 'images'),
                           prepare_log=str(self.root / 'prepared' / 'preparation.log'),
                           max_samples_per_split=4)
        cfg['model'].update(embed_dim=16, metric_rank=8, subprototypes_per_class=2,
                            text_max_length=8, image_size=16, cache_dir=str(self.root / 'unused-cache'),
                            local_files_only=True, gradient_checkpointing=False,
                            text_id='test-only/text-fixture', vision_id='test-only/vision-fixture',
                            text_revision='fixture-v1', vision_revision='fixture-v1')
        cfg['training'].update(device='cpu', precision='fp32', epochs=1, batch_size=2,
                               eval_batch_size=2, accumulation_steps=2, num_workers=0,
                               cpu_threads=1, persistent_workers=False, use_fused_adamw=False,
                               learning_rate=0.001, head_learning_rate=0.003, warmup_ratio=0.0)
        cfg['training']['threshold'].update(enabled=True, min=0.25, max=0.75, num_steps=5,
                                           objective='macro_f1', tie_break='closest_to_0.5')
        cfg['logging'].update(tqdm=True, tqdm_mininterval=0.0, log_every_steps=1, save_history_csv=True)
        prepared = Path(cfg['data']['prepared_dir'])
        prepared.mkdir(parents=True)
        for split, color_offset in (('train', 0), ('validation', 30)):
            rows = []
            for index in range(4):
                label = index % 2 if split == 'train' else 1 - index % 2
                path = Path(cfg['data']['image_dir']) / split / f'{split}-{index}.jpg'
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (12, 12), (30 + color_offset + index * 20, 70 + label * 50, 120)).save(path)
                rows.append({'id': f'{split}-{index}', 'text': f'{split} article {index} {cfg["data"]["labels"][label]}',
                             'image_path': str(path), 'label': label, 'split': split})
            (prepared / f'{split}.jsonl').write_text(
                ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf8')
        config_path = self.root / 'fixture.yaml'
        config_path.write_text(yaml.safe_dump(cfg), encoding='utf8')
        return cfg, config_path

    def processors(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, SiglipImageProcessor
        vocabulary = {'[PAD]': 0, '[UNK]': 1, 'train': 2, 'validation': 3, 'article': 4,
                      'real': 5, 'fake': 6, '0': 7, '1': 8, '2': 9, '3': 10}
        backend = Tokenizer(WordLevel(vocabulary, unk_token='[UNK]'))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='[PAD]', unk_token='[UNK]')
        return tokenizer, SiglipImageProcessor(size={'height': 16, 'width': 16})

    def assert_nested_equal(self, first, second):
        if isinstance(first, torch.Tensor):
            self.assertTrue(torch.equal(first.cpu(), second.cpu()))
        elif isinstance(first, np.ndarray):
            np.testing.assert_array_equal(first, second)
        elif isinstance(first, dict):
            self.assertEqual(set(first), set(second))
            for key in first:
                self.assert_nested_equal(first[key], second[key])
        elif isinstance(first, (list, tuple)):
            self.assertEqual(len(first), len(second))
            for left, right in zip(first, second):
                self.assert_nested_equal(left, right)
        else:
            self.assertEqual(first, second)

    def run_entrypoint(self, config_path):
        with patch.object(sys, 'argv', ['scripts/train.py', str(config_path)]):
            runpy.run_path(str(ROOT / 'scripts' / 'train.py'), run_name='__main__')

    def unit_config(self):
        cfg = read_config(str(ROOT / 'config' / 'archive' / 'mirage_news_alignment.yaml'))
        cfg['training'].update(device='cpu', precision='fp32', batch_size=2,
                               eval_batch_size=2, accumulation_steps=2, max_grad_norm=1000.0,
                               num_workers=0, use_fused_adamw=False)
        cfg['logging'].update(tqdm=False, log_every_steps=1)
        return cfg

    def test_partial_accumulation_matches_combined_weighted_ce_and_regularizer(self):
        cfg = self.unit_config()
        cfg['training']['accumulation_steps'] = 4  # Only two minibatches exist.
        inputs = torch.tensor([[0.4, -0.1], [-0.2, 0.6], [0.5, 0.8]])
        labels = torch.tensor([0, 1, 1])
        loader = torch.utils.data.DataLoader(TensorRecords(inputs, labels), batch_size=2)
        model, expected = LinearLossFixture(), LinearLossFixture()
        weights = torch.tensor([1.0, 3.0])
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        expected_optimizer = torch.optim.SGD(expected.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        scaler = runner._grad_scaler('fp32', torch.device('cpu'))
        logits = expected.linear(inputs)
        classification = F.cross_entropy(logits, labels, weight=weights, reduction='sum') / weights[labels].sum()
        regularizer = 0.2 * logits[:, 0].square().mean()
        loss = classification + regularizer
        loss.backward()
        expected_optimizer.step()
        result = runner._train_epoch(model, loader, cfg, torch.device('cpu'), optimizer,
                                     scheduler, scaler, weights, 0)
        self.assertTrue(torch.allclose(model.linear.weight, expected.linear.weight, atol=2e-7, rtol=2e-7))
        self.assertAlmostEqual(result['train_loss'], loss.item(), places=6)
        self.assertAlmostEqual(result['train_classification_loss'], classification.item(), places=6)
        self.assertAlmostEqual(result['train_relation_regularizer'], regularizer.item(), places=6)
        self.assertEqual(result['optimizer_steps'], 1)
        self.assertEqual(result['skipped_steps'], 0)
        self.assertEqual(scheduler.last_epoch, 1)

    def test_validation_loss_is_sample_mean_with_a_short_last_batch(self):
        cfg = self.unit_config()
        logits = torch.tensor([[5.0, 0.0], [0.0, 5.0], [5.0, 0.0]])
        labels = torch.tensor([0, 1, 1])
        loader = torch.utils.data.DataLoader(TensorRecords(logits, labels), batch_size=2)
        actual, probabilities, ids, loss = runner._batches(
            LinearLossFixture(fixed_logits=True), loader, cfg, torch.device('cpu'), 'Synthetic validation')
        np.testing.assert_array_equal(actual, labels.numpy())
        self.assertEqual(ids, ['synthetic-0', 'synthetic-1', 'synthetic-2'])
        np.testing.assert_allclose(probabilities, logits.softmax(-1).numpy(), rtol=1e-7, atol=1e-7)
        self.assertAlmostEqual(loss, F.cross_entropy(logits, labels).item(), places=6)

    def test_amp_skipped_update_does_not_advance_scheduler(self):
        class SkippingScaler:
            """Unit-only simulation of GradScaler's overflow/scale-decrease signal."""
            def __init__(self):
                self.scale = 8.0
            def is_enabled(self):
                return True
            def get_scale(self):
                return self.scale
            def unscale_(self, optimizer):
                return None
            def step(self, optimizer):
                return None  # A real overflow similarly skips optimizer.step().
            def update(self):
                self.scale /= 2

        cfg = self.unit_config()
        model = LinearLossFixture()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        before = copy.deepcopy(model.state_dict())
        model.linear(torch.tensor([[0.4, -0.1]])).sum().backward()
        updated, norm = runner._optimizer_update(model, optimizer, scheduler, SkippingScaler(), cfg)
        self.assertFalse(updated)
        self.assertTrue(norm is None or np.isfinite(norm))
        self.assertEqual(scheduler.last_epoch, 0)
        self.assert_nested_equal(model.state_dict(), before)

    def test_optimizer_scheduler_state_roundtrip_preserves_the_next_update(self):
        """Two tiny update steps, not two training epochs or benchmark batches."""
        cfg = self.unit_config()
        cfg['training']['warmup_ratio'] = 0.0
        inputs, labels = torch.tensor([[0.4, -0.1], [-0.2, 0.6]]), torch.tensor([0, 1])
        model = LinearLossFixture()
        optimizer = runner._optimizer(cfg, model)
        scheduler = runner._scheduler(optimizer, cfg, 4)
        scaler = runner._grad_scaler('fp32', torch.device('cpu'))

        def update(current, current_optimizer, current_scheduler, current_scaler):
            current_optimizer.zero_grad(set_to_none=True)
            logits = current.linear(inputs)
            current_scaler.scale(F.cross_entropy(logits, labels)).backward()
            changed, _ = runner._optimizer_update(current, current_optimizer, current_scheduler,
                                                 current_scaler, cfg)
            self.assertTrue(changed)

        update(model, optimizer, scheduler, scaler)
        saved = copy.deepcopy({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                               'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict()})
        restored = LinearLossFixture()
        restored_optimizer = runner._optimizer(cfg, restored)
        restored_scheduler = runner._scheduler(restored_optimizer, cfg, 4)
        restored_scaler = runner._grad_scaler('fp32', torch.device('cpu'))
        restored.load_state_dict(saved['model'])
        restored_optimizer.load_state_dict(saved['optimizer'])
        restored_scheduler.load_state_dict(saved['scheduler'])
        restored_scaler.load_state_dict(saved['scaler'])
        update(model, optimizer, scheduler, scaler)
        update(restored, restored_optimizer, restored_scheduler, restored_scaler)
        self.assert_nested_equal(model.state_dict(), restored.state_dict())
        self.assert_nested_equal(optimizer.state_dict(), restored_optimizer.state_dict())
        self.assert_nested_equal(scheduler.state_dict(), restored_scheduler.state_dict())
        self.assert_nested_equal(scaler.state_dict(), restored_scaler.state_dict())
        self.assertEqual(restored_scheduler.last_epoch, 2)

    def test_nonfinite_loss_fails_before_optimizer_or_scheduler_update(self):
        cfg = self.unit_config()
        model = LinearLossFixture(nonfinite=True)
        before = copy.deepcopy(model.state_dict())
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        scaler = runner._grad_scaler('fp32', torch.device('cpu'))
        loader = torch.utils.data.DataLoader(TensorRecords(torch.ones(2, 2), torch.tensor([0, 1])), batch_size=2)
        with self.assertRaises((FloatingPointError, RuntimeError, ValueError)):
            runner._train_epoch(model, loader, cfg, torch.device('cpu'), optimizer,
                                scheduler, scaler, None, 0)
        self.assert_nested_equal(model.state_dict(), before)
        self.assertEqual(scheduler.last_epoch, 0)

    def test_resume_config_preserves_schedule_and_selection_semantics(self):
        saved = self.unit_config()
        allowed = copy.deepcopy(saved)
        allowed['training']['checkpoint']['resume'] = True
        allowed['logging']['log_every_steps'] += 1
        allowed['environment']['check_imports'] = False
        runner._validate_resume_config(allowed, saved)
        for section, key, value in (
            ('training', 'epochs', saved['training']['epochs'] + 1),
            ('training', 'batch_size', 4),
            ('model', 'freeze_text', not saved['model']['freeze_text']),
            ('geometry', 'qp_steps', saved['geometry']['qp_steps'] + 1),
            ('project', 'seed', saved['project']['seed'] + 1),
            ('data', 'root', str(self.root)),
        ):
            changed = copy.deepcopy(allowed)
            changed[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                runner._validate_resume_config(changed, saved)

    def test_history_append_preserves_completed_rows_and_rejects_gaps(self):
        first = {'epoch': 1, 'threshold': 0.3}
        completed = [first]
        second = {'epoch': 2, 'threshold': 0.7}
        appended = runner._append_history(completed, second)
        self.assertEqual(completed, [first], 'Append mutated committed history')
        self.assertEqual(appended, [first, second])
        for history, row in ((completed, first), (completed, {'epoch': 3}),
                             ([{'epoch': 2}], {'epoch': 2})):
            with self.subTest(history=history, row=row), self.assertRaises(ValueError):
                runner._append_history(history, row)

    def test_checkpoint_serializes_current_and_best_thresholds_separately(self):
        """Serialization-only metadata fixture; no additional training epoch."""
        cfg = self.unit_config()
        model = LinearLossFixture()
        optimizer = runner._optimizer(cfg, model)
        scheduler = runner._scheduler(optimizer, cfg, 2)
        scaler = runner._grad_scaler('fp32', torch.device('cpu'))
        state = {'threshold': 0.7, 'best_threshold': 0.3, 'best_epoch': 1,
                 'best_score': 0.5, 'bad_epochs': 1, 'early_stopped': False,
                 'optimizer_steps': 0}
        history = [{'epoch': 1, 'threshold': 0.3}, {'epoch': 2, 'threshold': 0.7}]
        before = copy.deepcopy(model.state_dict())
        payload = runner._checkpoint_payload(model, optimizer, scheduler, scaler, 2,
                                             state, cfg, history, 2,
                                             {'train': 'fixture', 'validation': 'fixture'},
                                             {'scope': 'serialization-only'})
        path = self.root / 'threshold-metadata.pt'
        runner._save_checkpoint(path, payload)
        restored = runner._safe_load(path, torch.device('cpu'))
        self.assertEqual(restored['threshold'], 0.7)
        self.assertEqual(restored['best_threshold'], 0.3)
        self.assertEqual(restored['best_epoch'], 1)
        self.assertEqual(restored['epoch'], 2)
        self.assertEqual(restored['threshold_source'], 'validation')
        self.assert_nested_equal(restored['model'], before)
        self.assert_nested_equal(restored['optimizer'], optimizer.state_dict())
        self.assert_nested_equal(restored['scheduler'], scheduler.state_dict())
        self.assertEqual(restored['history'], history)
        self.assertFalse(list(self.root.glob('*.tmp')), 'Atomic save left temporary files')

    def test_invalid_training_settings_fail_before_model_loading(self):
        from bmrga.utils.config import validate_training_settings
        cfg = self.unit_config()
        validate_training_settings(cfg)
        cases = [
            ('accumulation_steps', 0),
            ('class_weights', [1.0, 0.0]),
        ]
        for key, value in cases:
            invalid = copy.deepcopy(cfg)
            invalid['training'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_training_settings(invalid)
        for section, key, value in (('threshold', 'num_steps', 0), ('early_stopping', 'patience', 0)):
            invalid = copy.deepcopy(cfg)
            invalid['training'][section][key] = value
            with self.subTest(section=section), self.assertRaises(ValueError):
                validate_training_settings(invalid)

    def test_early_stopping_state_uses_mode_min_delta_and_patience(self):
        early = {'enabled': True, 'metric': 'macro_f1', 'mode': 'max', 'patience': 2, 'min_delta': 0.01}
        state = {'best_score': -float('inf'), 'best_threshold': 0.5, 'best_epoch': 0,
                 'bad_epochs': 0, 'improved': False, 'early_stopped': False}
        state = runner._selection_update(early, 0.6, 0.4, 1, state)
        self.assertTrue(state['improved'])
        self.assertEqual(state['best_epoch'], 1)
        self.assertEqual(state['best_threshold'], 0.4)
        state = runner._selection_update(early, 0.605, 0.8, 2, state)
        self.assertFalse(state['improved'])
        self.assertEqual(state['bad_epochs'], 1)
        self.assertEqual(state['best_threshold'], 0.4)
        state = runner._selection_update(early, 0.59, 0.9, 3, state)
        self.assertTrue(state['early_stopped'])
        self.assertEqual(state['bad_epochs'], 2)
        minimum = {**early, 'metric': 'val_loss', 'mode': 'min'}
        state = {'best_score': float('inf'), 'best_threshold': 0.5, 'best_epoch': 0,
                 'bad_epochs': 0, 'improved': False, 'early_stopped': False}
        state = runner._selection_update(minimum, 0.5, 0.3, 1, state)
        self.assertTrue(state['improved'])
        state = runner._selection_update(minimum, 0.495, 0.7, 2, state)
        self.assertFalse(state['improved'])
        self.assertEqual(state['best_threshold'], 0.3)

    def test_test_only_csv_one_epoch_keeps_checkpoint_history_and_resume(self):
        from sklearn.metrics import classification_report
        cfg, config_path = self.fixture()
        cfg['logging']['save_history_csv'] = False
        cfg['training']['auxiliary_losses'] = {'eta_base':0.1,'eta_modality':0.1}
        # This is one BMRGA training run. Its auxiliary objective is not a
        # declaration that conventional suite controls expose modality logits.
        cfg['experiments']['enabled'] = False
        config_path.write_text(yaml.safe_dump(cfg), encoding='utf8')
        models, initial = [], []
        def construct(settings):
            model = FixtureNetwork(settings)
            models.append(model); initial.append(copy.deepcopy(model.state_dict()))
            return model
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(runner, 'load_processors', return_value=self.processors()), \
             patch.object(runner, 'BMRGANet', side_effect=construct), \
             patch('sklearn.metrics.classification_report', wraps=classification_report) as report, \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            self.run_entrypoint(config_path)
            dest = Path(cfg['project']['output_dir'])/cfg['project']['run_name']
            last = runner._safe_load(dest/'last.pt')
            self.assertEqual(len(last['history']), 1)
            self.assertEqual(last['optimizer_steps'], 1)
            self.assertEqual(models[0].training_calls, 2)
            self.assertEqual(models[0].validation_calls, 2)
            self.assertTrue(any(not torch.equal(value, initial[0][name])
                                for name, value in models[0].state_dict().items()))
            self.assertFalse((dest/'train_history.csv').exists())
            self.assertEqual(report.call_count, 1)
            resumed = copy.deepcopy(cfg); resumed['training']['checkpoint']['resume'] = True
            config_path.write_text(yaml.safe_dump(resumed), encoding='utf8')
            original = (dest/'last.pt').read_bytes()
            self.run_entrypoint(config_path)
            self.assertEqual(models[1].forward_calls, 0)
            self.assertFalse((dest/'train_history.csv').exists())
            self.assertEqual((dest/'last.pt').read_bytes(), original)
            self.assertEqual(report.call_count, 1)
        self.assertIn('VALIDATION classification_report', stdout.getvalue())
        self.assertIn('2/2', stderr.getvalue())

    def test_one_epoch_real_loader_report_threshold_checkpoint_and_noop_resume(self):
        from sklearn.metrics import classification_report

        cfg, config_path = self.fixture()
        tokenizer, processor = self.processors()
        models, initial_weights, optimizers, schedulers, scalers = [], [], [], [], []
        requested_splits, threshold_inputs, update_events, validation_outputs = [], [], [], []
        originals = {name: getattr(runner, name) for name in
                     ('make_loader', 'tune_binary_threshold', '_optimizer', '_scheduler', '_grad_scaler', '_optimizer_update', '_batches')}

        def model_factory(config):
            model = FixtureNetwork(config)
            initial_weights.append(copy.deepcopy(model.state_dict()))
            models.append(model)
            return model

        def loader_factory(config, split, tok, proc, train):
            self.assertIn(split, ('train', 'validation'), 'Training accessed a test split')
            requested_splits.append((split, train))
            return originals['make_loader'](config, split, tok, proc, train)

        def threshold_factory(y_true, probabilities, settings, **kwargs):
            threshold_inputs.append((np.array(y_true, copy=True), np.array(probabilities, copy=True)))
            np.testing.assert_array_equal(y_true, [1, 0, 1, 0])
            self.assertEqual(probabilities.shape, (4, 2))
            self.assertEqual(len(validation_outputs), 1)
            np.testing.assert_array_equal(y_true, validation_outputs[-1][0])
            np.testing.assert_array_equal(probabilities, validation_outputs[-1][1])
            return originals['tune_binary_threshold'](y_true, probabilities, settings, **kwargs)

        def validation_factory(*args, **kwargs):
            result = originals['_batches'](*args, **kwargs)
            validation_outputs.append((np.array(result[0], copy=True), np.array(result[1], copy=True)))
            return result

        def capture_factory(name, target):
            def construct(*args, **kwargs):
                result = originals[name](*args, **kwargs)
                target.append(result)
                return result
            return construct

        def checked_update(model, *args, **kwargs):
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
            self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients), 0.0)
            result = originals['_optimizer_update'](model, *args, **kwargs)
            update_events.append(result)
            return result

        stdout, stderr = io.StringIO(), io.StringIO()
        patches = [
            patch.object(runner, 'load_processors', return_value=(tokenizer, processor)),
            patch.object(runner, 'BMRGANet', side_effect=model_factory),
            patch.object(runner, 'make_loader', side_effect=loader_factory),
            patch.object(runner, 'tune_binary_threshold', side_effect=threshold_factory),
            patch.object(runner, '_batches', side_effect=validation_factory),
            patch.object(runner, '_optimizer', side_effect=capture_factory('_optimizer', optimizers)),
            patch.object(runner, '_scheduler', side_effect=capture_factory('_scheduler', schedulers)),
            patch.object(runner, '_grad_scaler', side_effect=capture_factory('_grad_scaler', scalers)),
            patch.object(runner, '_optimizer_update', side_effect=checked_update),
        ]
        with contextlib.ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            report = stack.enter_context(patch('sklearn.metrics.classification_report',
                                               wraps=classification_report))
            self.run_entrypoint(config_path)
            destination = Path(cfg['project']['output_dir']) / cfg['project']['run_name']
            best = runner._safe_load(destination / 'best.pt', torch.device('cpu'))
            last = runner._safe_load(destination / 'last.pt', torch.device('cpu'))
            mandatory = ('model', 'optimizer', 'scheduler', 'scaler', 'epoch', 'config',
                         'threshold', 'best_score', 'best_threshold', 'best_epoch', 'bad_epochs',
                         'early_stopped', 'rng_python', 'rng_numpy', 'rng_torch', 'rng_cuda',
                         'format_version', 'history', 'data_fingerprints', 'versions',
                         'optimizer_steps', 'total_steps')
            for checkpoint in (best, last):
                self.assertTrue(all(key in checkpoint for key in mandatory), set(checkpoint))
                self.assertEqual(checkpoint['epoch'], 1)
                self.assertTrue(np.isfinite(checkpoint['threshold']))
                self.assertGreaterEqual(checkpoint['threshold'], cfg['training']['threshold']['min'])
                self.assertLessEqual(checkpoint['threshold'], cfg['training']['threshold']['max'])
                self.assertEqual(checkpoint['format_version'], 2)
                self.assertEqual(set(checkpoint['data_fingerprints']), {'train', 'validation'})
                self.assertEqual(checkpoint['optimizer_steps'], 1)
                self.assertEqual(checkpoint['total_steps'], 1)
                self.assertEqual(len(checkpoint['history']), 1)
            self.assertEqual(len(models), 1)
            self.assertEqual(models[0].training_calls, 2)
            self.assertEqual(models[0].validation_calls, 2)
            self.assertTrue(any(not torch.equal(value, initial_weights[0][name])
                                for name, value in models[0].state_dict().items()))
            self.assert_nested_equal(models[0].state_dict(), last['model'])
            self.assert_nested_equal(optimizers[0].state_dict(), last['optimizer'])
            self.assert_nested_equal(schedulers[0].state_dict(), last['scheduler'])
            self.assert_nested_equal(scalers[0].state_dict(), last['scaler'])
            self.assertTrue(optimizers[0].state)
            self.assertTrue(all(int(state['step']) == 1 for state in optimizers[0].state.values()))
            self.assertEqual(last['bad_epochs'], 0)
            self.assertFalse(last['early_stopped'])
            self.assertEqual(last['best_epoch'], 1)
            self.assertEqual(best['threshold'], last['threshold'])
            inconsistent = copy.deepcopy(last)
            inconsistent['bad_epochs'] = 1
            with self.assertRaisesRegex(ValueError, 'Strict-best/patience state differs'):
                runner.validate_resume(inconsistent, cfg, last['data_fingerprints'],
                                       last['total_steps'], last['versions'])
            self.assertEqual(len(threshold_inputs), 1)
            self.assertEqual(report.call_count, 1, 'Validation must call sklearn classification_report directly')
            self.assertEqual(len(update_events), 1)
            self.assertTrue(update_events[0][0])
            history_path = destination / 'train_history.csv'
            history = pd.read_csv(history_path)
            self.assertEqual(history['epoch'].tolist(), [1])
            # AUC for the inapplicable multiclass formulation is explicitly
            # undefined for binary tasks and serializes as a blank, not zero.
            self.assertTrue(history['roc_auc_ovr'].isna().all())
            defined=history.select_dtypes(include='number').drop(columns=['roc_auc_ovr'])
            self.assertTrue(np.isfinite(defined).all().all())
            self.assertAlmostEqual(history.iloc[0]['threshold'], last['threshold'])
            self.assertTrue((destination / 'resolved_config.yaml').is_file())
            original_csv = history_path.read_bytes()
            original_checkpoint = (destination / 'last.pt').read_bytes()
            reference_python = random.Random()
            reference_python.setstate(last['rng_python'])
            reference_numpy = np.random.RandomState()
            reference_numpy.set_state(last['rng_numpy'])
            reference_torch = torch.Generator()
            reference_torch.set_state(last['rng_torch'].cpu())
            expected_random = (reference_python.random(), reference_numpy.rand(),
                               torch.rand(2, generator=reference_torch))

            resumed = copy.deepcopy(cfg)
            resumed['training']['checkpoint']['resume'] = True
            config_path.write_text(yaml.safe_dump(resumed), encoding='utf8')
            self.run_entrypoint(config_path)
            self.assertEqual(len(models), 2)
            self.assertEqual(models[1].forward_calls, 0, 'Completed epoch was trained again during resume')
            self.assert_nested_equal(models[1].state_dict(), last['model'])
            self.assert_nested_equal(optimizers[1].state_dict(), last['optimizer'])
            self.assert_nested_equal(schedulers[1].state_dict(), last['scheduler'])
            self.assert_nested_equal(scalers[1].state_dict(), last['scaler'])
            self.assertEqual(history_path.read_bytes(), original_csv)
            self.assertEqual((destination / 'last.pt').read_bytes(), original_checkpoint)
            self.assertEqual(len(threshold_inputs), 1, 'No-op resume unexpectedly retuned validation')
            self.assertEqual(random.random(), expected_random[0])
            self.assertEqual(np.random.rand(), expected_random[1])
            self.assertTrue(torch.equal(torch.rand(2), expected_random[2]))

            # Last.pt is the committed epoch: derived artifacts can be recovered
            # without another forward, optimizer update, or validation selection.
            history_path.unlink()
            (destination / 'best.pt').unlink()
            self.run_entrypoint(config_path)
            self.assertEqual(len(models), 3)
            self.assertEqual(models[2].forward_calls, 0)
            self.assertEqual(history_path.read_bytes(), original_csv)
            self.assert_nested_equal(runner._safe_load(destination / 'best.pt'), best)
            self.assertEqual((destination / 'last.pt').read_bytes(), original_checkpoint)
            self.assertEqual(len(threshold_inputs), 1)
            self.assertEqual(report.call_count, 1, 'No-op resume must not emit a new validation report')
            self.assertEqual(len(update_events), 1)
            fixture_image = Path(cfg['data']['image_dir']) / 'train' / 'train-0.jpg'
            Image.new('RGB', (12, 12), 'yellow').save(fixture_image)
            with self.assertRaisesRegex((ValueError, RuntimeError), 'records or image bytes differ'):
                self.run_entrypoint(config_path)
            self.assertEqual(history_path.read_bytes(), original_csv)
            self.assertEqual((destination / 'last.pt').read_bytes(), original_checkpoint)
        output, progress_output = stdout.getvalue(), stderr.getvalue()
        self.assertIn('VALIDATION classification_report', output)
        self.assertIn('precision', output)
        self.assertIn('recall', output)
        self.assertIn('f1-score', output)
        self.assertIn('support', output)
        self.assertIn('train', progress_output.lower())
        self.assertIn('validation', progress_output.lower())
        self.assertIn('threshold', progress_output.lower())
        self.assertIn('2/2', progress_output)
        self.assertIn('%', progress_output)
        self.assertIn('loss=', progress_output)
        self.assertIn('lr=', progress_output)
        self.assertTrue(any(marker in progress_output for marker in ('dT=', 'delta_t=', 'pg=', 'geom_')))
        self.assertTrue(all(split in ('train', 'validation') for split, _ in requested_splits))
        print('One-epoch smoke: 4 train / 4 validation, batch2, real loader and BMRGA backward; '
              'tqdm/report/validation-only threshold/checkpoints/no-op resume verified (not benchmark results)')


if __name__ == '__main__':
    unittest.main(verbosity=2)
