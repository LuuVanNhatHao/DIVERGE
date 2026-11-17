"""Download-free encoder/runtime regressions with two tiny random-model examples.

Real Transformers architectures below are initialized from local configurations.
Their results do not validate either target pretrained checkpoint or an untested
Transformers/CUDA version. Synthetic output containers only isolate schema paths.
"""
from __future__ import annotations

import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image
from torch.nn import functional as F
from transformers import AutoModel, DebertaV2Config, SiglipConfig, SiglipVisionConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from bmrga.engine.runner import _optimizer
from bmrga.data.loader import make_loader
from bmrga.models.encoders import DualEncoders, _load_auto, _pooled, load_processors
from bmrga.models.network import BMRGANet
from bmrga.utils.config import read_config
from bmrga.utils.runtime import autocast_context, move_batch, resolve_device, validate_hardware


class EncoderRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        torch.manual_seed(2026)
        self.cfg = read_config(str(ROOT / 'config' / 'mirage_news.yaml'))
        self.cfg['model'].update(text_max_length=8, image_size=16)
        self.cfg['training'].update(device='cpu', precision='fp32', num_workers=0,
                                    use_fused_adamw=False, non_blocking_transfer=True)
        self.cfg['logging']['tqdm'] = False

    def text_config(self):
        return DebertaV2Config(
            vocab_size=32, hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=32,
            max_position_embeddings=16, relative_attention=False,
            hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        )

    def vision_config(self):
        return SiglipVisionConfig(
            hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, image_size=16, patch_size=8,
            attention_dropout=0.0,
        )

    def towers(self):
        return (AutoModel.from_config(self.text_config()),
                AutoModel.from_config(self.vision_config()))

    def inputs(self, device='cpu'):
        ids = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0], [5, 6, 7, 0, 0, 0, 0, 0]], device=device)
        return {'input_ids': ids, 'attention_mask': ids.ne(0).long(),
                'pixel_values': torch.randn(2, 3, 16, 16, device=device)}

    def encoder(self):
        text, vision = self.towers()
        return DualEncoders(self.cfg, text_model=text, vision_model=vision)

    def network(self):
        encoder = self.encoder()
        with patch('bmrga.models.network.DualEncoders', return_value=encoder):
            model = BMRGANet(self.cfg)
        return model

    def assert_finite_gradients(self, module, require_nonzero=True):
        gradients = [p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
        self.assertTrue(gradients, f'No gradients for {type(module).__name__}')
        self.assertTrue(all(torch.isfinite(grad).all() for grad in gradients))
        if require_nonzero:
            self.assertTrue(any(torch.count_nonzero(grad).item() for grad in gradients))

    def test_actual_tiny_architecture_schemas_and_projected_backward(self):
        text, vision = self.towers()
        batch = self.inputs()
        text_output = text(input_ids=batch['input_ids'], attention_mask=batch['attention_mask'], return_dict=True)
        vision_output = vision(pixel_values=batch['pixel_values'], return_dict=True)
        self.assertEqual(tuple(text_output.last_hidden_state.shape), (2, 8, 16))
        self.assertIsNone(getattr(text_output, 'pooler_output', None))
        self.assertEqual(tuple(vision_output.pooler_output.shape), (2, 16))
        encoder = DualEncoders(self.cfg, text_model=text, vision_model=vision)
        t, v = encoder(**batch)
        self.assertEqual(tuple(t.shape), (2, 256))
        self.assertEqual(tuple(v.shape), (2, 256))
        self.assertTrue(torch.isfinite(t).all() and torch.isfinite(v).all())
        scale = torch.linspace(-1, 1, 256)
        ((t * scale).mean() + (v * scale.flip(0)).mean()).backward()
        for module in (encoder.text, encoder.vision, encoder.text_proj, encoder.vision_proj):
            self.assert_finite_gradients(module)

    def test_freezing_and_unfreezing_preserves_projection_training(self):
        self.cfg['model'].update(freeze_text=True, freeze_vision=True)
        encoder = self.encoder()
        encoder.train()
        self.assertFalse(encoder.text.training)
        self.assertFalse(encoder.vision.training)
        self.assertTrue(encoder.text_proj.training and encoder.vision_proj.training)
        t, v = encoder(**self.inputs())
        (t[:, 0].mean() + v[:, 1].mean()).backward()
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in encoder.text.parameters()))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in encoder.vision.parameters()))
        self.assert_finite_gradients(encoder.text_proj)
        self.assert_finite_gradients(encoder.vision_proj)
        encoder.zero_grad(set_to_none=True)
        encoder.set_encoder_trainable(text=True, vision=True)
        self.assertTrue(encoder.text.training and encoder.vision.training)
        self.assertTrue(all(p.requires_grad for p in encoder.text.parameters()))
        self.assertTrue(all(p.requires_grad for p in encoder.vision.parameters()))
        t, v = encoder(**self.inputs())
        (t[:, 0].mean() + v[:, 1].mean()).backward()
        self.assert_finite_gradients(encoder.text)
        self.assert_finite_gradients(encoder.vision)
        encoder.eval()
        encoder.set_encoder_trainable(text=False)
        encoder.set_encoder_trainable(text=True)
        self.assertFalse(encoder.text.training)

    def test_gradient_checkpointing_actual_tiny_models(self):
        self.cfg['model']['gradient_checkpointing'] = True
        encoder = self.encoder()
        self.assertTrue(encoder.text.is_gradient_checkpointing)
        self.assertTrue(encoder.vision.is_gradient_checkpointing)
        t, v = encoder(**self.inputs())
        (t[:, 0].mean() + v[:, 1].mean()).backward()
        self.assert_finite_gradients(encoder.text)
        self.assert_finite_gradients(encoder.vision)

    def test_full_siglip_injection_retains_only_vision_tower(self):
        config = SiglipConfig(
            text_config={'vocab_size': 32, 'hidden_size': 16, 'intermediate_size': 32,
                         'num_hidden_layers': 1, 'num_attention_heads': 2, 'max_position_embeddings': 16},
            vision_config=self.vision_config().to_dict(),
        )
        full = AutoModel.from_config(config)
        encoder = DualEncoders(self.cfg, text_model=AutoModel.from_config(self.text_config()), vision_model=full)
        self.assertFalse(any('text_model' in name for name, _ in encoder.vision.named_parameters()))
        t, v = encoder(**self.inputs())
        self.assertEqual(tuple(t.shape), (2, 256))
        self.assertEqual(tuple(v.shape), (2, 256))

    def test_local_random_checkpoint_automodel_factories(self):
        with tempfile.TemporaryDirectory(prefix='.encoder-audit-', dir=ROOT) as folder:
            root = Path(folder)
            text, vision = self.towers()
            text.save_pretrained(root / 'text')
            vision.save_pretrained(root / 'vision')
            loaded_text = _load_auto(str(root / 'text'), False, modality='text', local_files_only=True)
            loaded_vision = _load_auto(str(root / 'vision'), False, modality='vision', local_files_only=True)
            self.assertEqual(type(loaded_text).__name__, 'DebertaV2Model')
            self.assertEqual(type(loaded_vision).__name__, 'SiglipVisionModel')
            self.assertTrue(torch.equal(next(text.parameters()), next(loaded_text.parameters())))
            self.assertTrue(torch.equal(next(vision.parameters()), next(loaded_vision.parameters())))
            full_config = SiglipConfig(
                text_config={'vocab_size': 32, 'hidden_size': 16, 'intermediate_size': 32,
                             'num_hidden_layers': 1, 'num_attention_heads': 2, 'max_position_embeddings': 16},
                vision_config=self.vision_config().to_dict(),
            )
            full = AutoModel.from_config(full_config)
            full.save_pretrained(root / 'full-vision-checkpoint')
            loaded_full_vision = _load_auto(str(root / 'full-vision-checkpoint'), False,
                                           modality='vision', local_files_only=True)
            self.assertEqual(set(full.vision_model.state_dict()), set(loaded_full_vision.vision_model.state_dict()))
            self.assertTrue(all(torch.equal(value, loaded_full_vision.vision_model.state_dict()[key])
                                for key, value in full.vision_model.state_dict().items()))

    def test_actual_local_auto_tokenizer_and_image_processor_roundtrip(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, SiglipImageProcessor
        with tempfile.TemporaryDirectory(prefix='.encoder-audit-', dir=ROOT) as folder:
            root = Path(folder)
            backend = Tokenizer(WordLevel({'[PAD]': 0, '[UNK]': 1, 'article': 2, 'text': 3}, unk_token='[UNK]'))
            backend.pre_tokenizer = Whitespace()
            original_tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='[PAD]', unk_token='[UNK]')
            original_processor = SiglipImageProcessor(size={'height': 16, 'width': 16})
            original_tokenizer.save_pretrained(root / 'text')
            original_processor.save_pretrained(root / 'vision')
            cfg = copy.deepcopy(self.cfg)
            cfg['model'].update(text_id=str(root / 'text'), vision_id=str(root / 'vision'),
                                cache_dir=str(root / 'cache'), local_files_only=True,
                                text_tokenizer_use_fast=True, image_processor_use_fast=False,
                                image_processor_backend='auto')
            auto_tokenizer, auto_processor = load_processors(cfg)
            text = ['article text', 'text article']
            images = [Image.new('RGB', (12, 12), 'red'), Image.new('RGB', (12, 12), 'blue')]
            expected_tokens = original_tokenizer(text, padding='max_length', max_length=8, return_tensors='pt')
            actual_tokens = auto_tokenizer(text, padding='max_length', max_length=8, return_tensors='pt')
            self.assertTrue(torch.equal(actual_tokens['input_ids'], expected_tokens['input_ids']))
            auto_pixels = auto_processor(images=images, return_tensors='pt')['pixel_values']
            self.assertEqual(tuple(auto_pixels.shape), (2, 3, 16, 16))
            encoder = self.encoder()
            t, v = encoder(input_ids=actual_tokens['input_ids'],
                           attention_mask=actual_tokens['attention_mask'], pixel_values=auto_pixels)
            self.assertEqual(tuple(t.shape), (2, 256))
            self.assertEqual(tuple(v.shape), (2, 256))
            self.assertTrue(torch.isfinite(t).all() and torch.isfinite(v).all())
            (t[:, 0].mean() + v[:, 1].mean()).backward()
            for module in (encoder.text, encoder.vision, encoder.text_proj, encoder.vision_proj):
                self.assert_finite_gradients(module)
            cfg['model']['image_processor_backend'] = 'siglip'
            _, explicit_processor = load_processors(cfg)
            self.assertTrue(torch.equal(auto_pixels, explicit_processor(images=images, return_tensors='pt')['pixel_values']))

    def test_pooling_accepts_mapping_tuple_tensor_and_hidden_fallback(self):
        hidden = torch.tensor([[[1., 2.], [3., 4.], [50., 60.]],
                               [[2., 4.], [30., 40.], [50., 60.]]])
        mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
        expected = torch.tensor([[2., 3.], [2., 4.]])
        for output in ({'last_hidden_state': hidden}, SimpleNamespace(last_hidden_state=hidden),
                       (hidden,), hidden):
            with self.subTest(schema=type(output).__name__):
                self.assertTrue(torch.equal(_pooled(output, mask, expected_dim=2), expected))
        wrong_pooled = {'pooler_output': torch.ones(2, 7), 'last_hidden_state': hidden}
        self.assertTrue(torch.equal(_pooled(wrong_pooled, mask, expected_dim=2), expected))
        direct = torch.randn(2, 2)
        self.assertTrue(torch.equal(_pooled(direct, expected_dim=2), direct))
        self.assertTrue(torch.equal(_pooled({'pooler_output': direct}, expected_dim=2), direct))

    def test_pooling_rejects_unsupported_nonfinite_and_empty_masks(self):
        hidden = torch.ones(2, 3, 4)
        cases = [
            ({'unknown': hidden}, None),
            ({'last_hidden_state': hidden}, torch.zeros(2, 3)),
            ({'last_hidden_state': hidden}, torch.ones(2, 2)),
            ({'pooler_output': torch.full((2, 4), float('nan'))}, None),
            (torch.ones(2, 3, 4, 5), None),
        ]
        for output, mask in cases:
            with self.subTest(schema=type(output).__name__), self.assertRaises((ValueError, RuntimeError, FloatingPointError)):
                _pooled(output, mask, expected_dim=4)

    def test_processor_explicit_fallback_and_download_errors_are_not_hidden(self):
        cfg = copy.deepcopy(self.cfg)
        cfg['model'].update(image_processor_backend='siglip', local_files_only=True)
        tokenizer, processor = Mock(name='synthetic-tokenizer'), Mock(name='synthetic-image-processor')
        with patch('transformers.AutoTokenizer.from_pretrained', return_value=tokenizer), \
             patch('transformers.SiglipImageProcessor.from_pretrained', return_value=processor) as fallback, \
             patch('transformers.AutoImageProcessor.from_pretrained') as automatic:
            actual = load_processors(cfg)
        self.assertEqual(actual, (tokenizer, processor))
        fallback.assert_called_once()
        automatic.assert_not_called()
        cfg['model']['image_processor_backend'] = 'auto'
        with patch('transformers.AutoTokenizer.from_pretrained', return_value=tokenizer), \
             patch('transformers.AutoImageProcessor.from_pretrained', side_effect=OSError('offline missing processor')):
            with self.assertRaises(OSError):
                load_processors(cfg)

    def test_network_geometry_is_fp32_under_cpu_bf16_autocast(self):
        model = self.network()
        with torch.autocast('cpu', dtype=torch.bfloat16):
            result = model(**self.inputs())
            loss = F.cross_entropy(result['logits'], torch.tensor([0, 1])) + result['relation_regularizer']
        self.assertEqual(result['logits'].dtype, torch.float32)
        self.assertEqual(result['relation_regularizer'].dtype, torch.float32)
        self.assertTrue(torch.isfinite(result['logits']).all())
        loss.backward()
        self.assert_finite_gradients(model.encoders.text)
        self.assert_finite_gradients(model.encoders.vision)
        self.assert_finite_gradients(model.geometry)

    def test_optimizer_groups_cover_only_trainable_backbones_and_heads(self):
        for freeze in (False, True):
            with self.subTest(freeze=freeze):
                self.cfg['model'].update(freeze_text=freeze, freeze_vision=freeze)
                model = self.network()
                optimizer = _optimizer(self.cfg, model)
                groups = optimizer.param_groups
                actual = [{id(p) for p in group['params']} for group in groups]
                expected_backbone = {id(p) for name, p in model.named_parameters() if p.requires_grad
                                     and name.startswith(('encoders.text.', 'encoders.vision.'))}
                expected_heads = {id(p) for name, p in model.named_parameters() if p.requires_grad
                                  and name.startswith(('encoders.text_proj.', 'encoders.vision_proj.', 'geometry.'))}
                self.assertEqual(actual[0], expected_backbone)
                self.assertEqual(actual[1], expected_heads)
                self.assertFalse(actual[0] & actual[1])
                self.assertEqual(actual[0] | actual[1], {id(p) for p in model.parameters() if p.requires_grad})
                self.assertEqual(groups[0]['lr'], self.cfg['training']['learning_rate'])
                self.assertEqual(groups[1]['lr'], self.cfg['training']['head_learning_rate'])

    def test_cpu_device_fallback_transfer_and_invalid_precision(self):
        self.cfg['training'].update(device='auto', precision='bf16')
        with patch('torch.cuda.is_available', return_value=False):
            self.assertEqual(resolve_device(self.cfg), torch.device('cpu'))
        original = {'input_ids': torch.ones(2, 8, dtype=torch.long),
                    'pixel_values': torch.randn(2, 3, 16, 16), 'labels': torch.tensor([0, 1]),
                    'id': ['a', 'b']}
        moved = move_batch(original, self.cfg, torch.device('cpu'))
        self.assertEqual(set(moved), set(original))
        self.assertIs(moved['id'], original['id'])
        self.assertTrue(all(v.device.type == 'cpu' for v in moved.values() if isinstance(v, torch.Tensor)))
        with autocast_context('bf16', torch.device('cpu')):
            self.assertEqual((torch.ones(2, 2) @ torch.ones(2, 2)).dtype, torch.float32)
        with self.assertRaises(ValueError):
            autocast_context('invalid', torch.device('cpu'))
        self.cfg['training']['device'] = 'invalid'
        with self.assertRaises(ValueError):
            resolve_device(self.cfg)
        self.cfg['training']['device'] = 'cuda'
        with patch('torch.cuda.is_available', return_value=False), self.assertRaises(RuntimeError):
            resolve_device(self.cfg)
        self.cfg['training']['precision'] = 'bf16'
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.is_bf16_supported', return_value=False), self.assertRaises(RuntimeError):
            resolve_device(self.cfg)

    def test_environment_requirement_check_retains_all_version_failures(self):
        spec = importlib.util.spec_from_file_location('bmrga_check_env_test', ROOT / 'scripts' / 'check_env.py')
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        with tempfile.TemporaryDirectory(prefix='.encoder-audit-', dir=ROOT) as folder:
            requirements = Path(folder) / 'requirements.txt'
            requirements.write_text('torch>=999\ntransformers>=999\n', encoding='utf8')
            cfg = copy.deepcopy(self.cfg)
            cfg.setdefault('environment', {}).update(requirements_file=str(requirements), check_imports=False)
            with patch.object(checker.importlib.metadata, 'version', return_value='1.0'), \
                 self.assertLogs(level='ERROR'):
                problems = checker.verify_requirements(cfg)
        self.assertEqual(len(problems), 2)
        self.assertTrue(any('torch' in problem for problem in problems))
        self.assertTrue(any('transformers' in problem for problem in problems))

    def test_cpu_hardware_report_does_not_claim_cuda_validation(self):
        with patch('torch.cuda.is_available', return_value=False):
            result = validate_hardware(self.cfg, torch.device('cpu'))
        self.assertFalse(result['cuda_available'])
        self.assertEqual(result['cuda_probe'], 'not_run')
        self.assertIsNone(result['peak_allocated_bytes'])

    def test_loader_worker_options_follow_yaml_without_spawning_workers(self):
        dataset = torch.utils.data.TensorDataset(torch.arange(2))
        self.cfg['training'].update(num_workers=0, pin_memory=True, persistent_workers=True, prefetch_factor=2)
        with patch('bmrga.data.loader.ImageTextDataset', return_value=dataset), \
             patch('torch.cuda.is_available', return_value=True):
            loader = make_loader(self.cfg, 'train', None, None, train=True)
        self.assertEqual(loader.num_workers, 0)
        self.assertIsNone(loader.prefetch_factor)
        self.assertFalse(loader.persistent_workers)
        self.assertFalse(loader.pin_memory)
        self.cfg['training']['num_workers'] = 2
        with patch('bmrga.data.loader.ImageTextDataset', return_value=dataset):
            loader = make_loader(self.cfg, 'train', None, None, train=True)
        self.assertEqual(loader.num_workers, 2)
        self.assertEqual(loader.prefetch_factor, 2)
        self.assertTrue(loader.persistent_workers)
        # No iterator is created: this asserts configuration, not worker throughput.

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable: local PyTorch build cannot measure VRAM')
    def test_optional_cuda_two_example_forward_backward_and_peak_vram(self):
        self.cfg['training'].update(device='cuda', precision='bf16' if torch.cuda.is_bf16_supported() else 'fp32')
        device = resolve_device(self.cfg)
        model = self.network().to(device)
        torch.cuda.reset_peak_memory_stats(device)
        with autocast_context(self.cfg['training']['precision'], device):
            result = model(**self.inputs(device))
            loss = F.cross_entropy(result['logits'], torch.tensor([0, 1], device=device))
        self.assertEqual(result['logits'].dtype, torch.float32)
        loss.backward()
        torch.cuda.synchronize(device)
        self.assertGreater(torch.cuda.max_memory_allocated(device), 0)
        print(f'Tiny random-model peak allocated VRAM: {torch.cuda.max_memory_allocated(device)} bytes')


if __name__ == '__main__':
    unittest.main(verbosity=2)
