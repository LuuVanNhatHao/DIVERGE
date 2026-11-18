"""Tokenizer dependency regressions without pretrained downloads or training."""
from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from bmrga.utils import environment


class TokenizerDependencyTests(unittest.TestCase):
    def setUp(self):
        environment.clear_preflight_cache()
        temporary = tempfile.TemporaryDirectory(prefix='.tokenizer-dependency-', dir=ROOT)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.requirements = self.directory / 'requirements.txt'
        self.requirements.write_text('torch>=2.6,<3\n', encoding='utf8')
        self.real_import = importlib.import_module

    def cfg(self, *, fast=True, imports=True):
        return {'model': {'text_tokenizer_use_fast': fast},
                'training': {'device': 'cpu', 'precision': 'auto'},
                'environment': {'check_on_start': True, 'probe_on_start': False,
                                'require_cuda': False, 'check_imports': imports,
                                'cuda_probe_size': 16,
                                'requirements_file': str(self.requirements)},
                'logging': {'tqdm': False, 'tqdm_mininterval': 0.}}

    def test_actual_generated_proto_and_converter_import_succeed(self):
        # This certifies the locally installed libraries only, not a checkpoint.
        self.assertEqual(environment.verify_tokenizer_dependencies(self.cfg()), [])

    def test_exact_gencode_runtime_error_is_aggregated_before_model_loading(self):
        # Match the direct-Exception inheritance without requiring runtime_version,
        # which is absent from some older supported Protobuf runtimes.
        VersionError = type('VersionError', (Exception,), {})
        detail = ('Detected incompatible Protobuf Gencode/Runtime versions when '
                  'loading sentencepiece_model.proto: gencode 7.36.1 runtime 6.33.6.')

        def broken_import(name, *args, **kwargs):
            if name == 'sentencepiece.sentencepiece_model_pb2':
                raise VersionError(detail)
            return self.real_import(name, *args, **kwargs)

        with patch.object(environment.importlib, 'import_module', side_effect=broken_import), \
             self.assertLogs(level='ERROR'), \
             self.assertRaises(RuntimeError) as error:
            environment.preflight(self.cfg())
        message = str(error.exception)
        self.assertIn('Startup checks failed before dataset/model loading', message)
        self.assertIn('VersionError', message)
        self.assertIn('gencode 7.36.1 runtime 6.33.6', message)

    def test_invalid_generated_descriptor_is_not_certified(self):
        invalid = SimpleNamespace(DESCRIPTOR=SimpleNamespace(name='sentencepiece_model.proto'),
                                  ModelProto=Mock(side_effect=TypeError('invalid ModelProto descriptor')))

        def invalid_import(name, *args, **kwargs):
            if name == 'sentencepiece.sentencepiece_model_pb2':
                return invalid
            return self.real_import(name, *args, **kwargs)

        with patch.object(environment.importlib, 'import_module', side_effect=invalid_import), \
             self.assertLogs(level='ERROR'):
            problems = environment.verify_tokenizer_dependencies(self.cfg(fast=False))
        self.assertTrue(any('TypeError' in issue and 'invalid ModelProto descriptor' in issue
                            for issue in problems))

    def test_wrong_schema_provider_is_rejected_before_certification(self):
        wrong = SimpleNamespace(DESCRIPTOR=SimpleNamespace(name='unrelated.proto'), ModelProto=Mock())

        def wrong_import(name, *args, **kwargs):
            if name == 'sentencepiece.sentencepiece_model_pb2':
                return wrong
            return self.real_import(name, *args, **kwargs)

        with patch.object(environment.importlib, 'import_module', side_effect=wrong_import), \
             self.assertLogs(level='ERROR'):
            problems = environment.verify_tokenizer_dependencies(self.cfg(fast=False))
        self.assertTrue(any('unrelated.proto' in issue for issue in problems))
        wrong.ModelProto.assert_not_called()

    def test_fast_conversion_dependency_failure_is_reported(self):
        with patch('transformers.convert_slow_tokenizer.import_protobuf',
                   side_effect=RuntimeError('converter protobuf provider unavailable')), \
             self.assertLogs(level='ERROR'):
            problems = environment.verify_tokenizer_dependencies(self.cfg())
        self.assertTrue(any('converter protobuf provider unavailable' in issue for issue in problems))

    def test_slow_tokenizer_keeps_proto_validation_without_fast_conversion(self):
        with patch('transformers.convert_slow_tokenizer.import_protobuf',
                   side_effect=AssertionError('A slow tokenizer must not convert')) as converter:
            problems = environment.verify_tokenizer_dependencies(self.cfg(fast=False))
        self.assertEqual(problems, [])
        converter.assert_not_called()

    def test_imports_disabled_still_checks_versions_without_tokenizer_probe(self):
        with patch.object(environment, 'verify_tokenizer_dependencies',
                          side_effect=AssertionError('Disabled imports must not probe')) as tokenizer:
            problems = environment.verify_requirements(self.cfg(imports=False))
        self.assertEqual(problems, [])
        tokenizer.assert_not_called()

    def test_fast_path_is_rechecked_after_a_cached_slow_path(self):
        slow = environment.preflight(self.cfg(fast=False))
        self.assertTrue(slow['checked'])
        with patch('transformers.convert_slow_tokenizer.import_protobuf',
                   side_effect=RuntimeError('fast converter requires unavailable protobuf')), \
             self.assertLogs(level='ERROR'), \
             self.assertRaisesRegex(RuntimeError, 'fast converter requires unavailable protobuf'):
            environment.preflight(self.cfg(fast=True))

    def test_actual_sentencepiece_to_deberta_fast_conversion_tokenizes_two_texts(self):
        import sentencepiece
        from transformers import DebertaV2TokenizerFast

        texts = ['A reliable medical report contains evidence.',
                 'An unreliable headline makes unsupported claims.']
        prefix = self.directory / 'tiny'
        sentencepiece.SentencePieceTrainer.train(
            sentence_iterator=iter(texts), model_prefix=str(prefix), model_type='unigram',
            vocab_size=64, hard_vocab_limit=False, num_threads=1,
            shuffle_input_sentence=False, minloglevel=2,
            pad_id=0, unk_id=1, bos_id=2, eos_id=3,
            pad_piece='[PAD]', unk_piece='[UNK]', bos_piece='[CLS]', eos_piece='[SEP]',
            user_defined_symbols=['[MASK]'])
        tokenizer = DebertaV2TokenizerFast(vocab_file=str(prefix.with_suffix('.model')))
        batch = tokenizer(texts, padding='max_length', truncation=True,
                          max_length=24, return_tensors='pt')
        self.assertTrue(tokenizer.is_fast)
        self.assertEqual(tuple(batch['input_ids'].shape), (2, 24))
        self.assertEqual(tuple(batch['attention_mask'].shape), (2, 24))
        self.assertEqual(batch['input_ids'].dtype, torch.long)
        self.assertTrue(torch.isfinite(batch['input_ids']).all())
        self.assertTrue((batch['attention_mask'].sum(dim=1) > 0).all())
        self.assertNotEqual(tokenizer.encode(texts[0]), tokenizer.encode(texts[1]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
