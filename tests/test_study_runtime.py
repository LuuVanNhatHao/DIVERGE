"""Reproduce the missing public TorchScript API in a fresh offline interpreter."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, call


ROOT = Path(__file__).resolve().parents[1]


class DependencyImportTests(unittest.TestCase):
    def test_preflight_uses_distribution_import_names(self):
        from diverge import environment

        folder = ROOT/'outputs/verification'
        folder.mkdir(parents=True, exist_ok=True)
        packages = {'Pillow': '11.0', 'protobuf': '5.29', 'PyYAML': '6.0',
                    'scikit-learn': '1.6', 'huggingface-hub': '0.33'}
        with TemporaryDirectory(dir=folder) as temporary:
            requirements = Path(temporary)/'requirements.txt'
            requirements.write_text('Pillow>=10\nprotobuf>=4.25\nPyYAML>=6\n'
                                    'scikit-learn>=1.4\nhuggingface-hub>=0.27\n', encoding='utf-8')
            cfg = {'environment': {'requirements_file': str(requirements), 'check_imports': True},
                   'logging': {'tqdm': False, 'tqdm_mininterval': .2}}
            with patch.object(environment.importlib.metadata, 'version', side_effect=packages.__getitem__), \
                    patch.object(environment.importlib, 'import_module') as imported, \
                    patch.object(environment, 'verify_tokenizer_dependencies', return_value=[]):
                self.assertEqual(environment.verify_requirements(cfg), [])
            self.assertEqual(imported.call_args_list, [call('PIL'), call('google.protobuf'),
                call('yaml'), call('sklearn'), call('huggingface_hub'), call('transformers')])


class VastRuntimeTests(unittest.TestCase):
    def test_installed_compiler_restores_deberta_and_the_meta_estimate(self):
        program = '''
import torch
import sys
from unittest.mock import patch

sys.path.insert(0, 'src')
from diverge.runtime import import_deberta

torch.set_num_threads(1)
if hasattr(torch.jit, 'script'):
    del torch.jit.script
deberta, compiler = import_deberta()
assert compiler == 'installed_internal_compiler'
assert not hasattr(torch.jit, 'script')
assert isinstance(deberta.make_log_bucket_position, torch._C.ScriptFunction)

from transformers import AutoConfig, AutoModel, DebertaV2Config, SiglipVisionConfig
from diverge import protocol
from diverge.core.storage import estimate_storage_layout

text = DebertaV2Config(vocab_size=32, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
    intermediate_size=16, max_position_embeddings=32, max_relative_positions=32,
    relative_attention=True, position_buckets=8, pos_att_type=['c2p', 'p2c'])
vision = SiglipVisionConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=1,
    num_attention_heads=2, image_size=8, patch_size=4)
spec = protocol.load('config/study.yaml')
cfg, base = protocol.model_context(spec, 'mirage_news')
plan = {'arms': protocol.variants(cfg)}

def cached_config(repo, **options):
    assert options['local_files_only'] is True
    return text if 'deberta' in repo else vision

with patch.object(AutoConfig, 'from_pretrained', side_effect=cached_config), \\
     patch.object(AutoModel, 'from_pretrained', side_effect=AssertionError('no weight loading')):
    estimated = estimate_storage_layout(cfg, base, plan)
assert estimated['status'] == 'estimated_from_cached_meta_shapes', estimated
assert estimated['pretrained_weights_loaded'] is False

encoder = AutoModel.from_config(text).eval()
assert isinstance(encoder, deberta.DebertaV2Model)
with torch.no_grad():
    result = encoder(input_ids=torch.tensor([[1, 2, 3], [3, 2, 1]]),
        attention_mask=torch.ones(2, 3, dtype=torch.long)).last_hidden_state
assert result.shape == (2, 3, 8)
assert torch.isfinite(result).all()
'''
        environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        result = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', program], cwd=ROOT,
                                env=environment, capture_output=True, text=True, encoding='utf-8', timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
