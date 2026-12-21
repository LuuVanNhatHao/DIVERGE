"""Reproduce the missing public TorchScript API in a fresh offline interpreter."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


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
from diverge_v2.phase_b_retention import estimate_storage_layout

text = DebertaV2Config(vocab_size=32, hidden_size=8, num_hidden_layers=1, num_attention_heads=2,
    intermediate_size=16, max_position_embeddings=32, max_relative_positions=32,
    relative_attention=True, position_buckets=8, pos_att_type=['c2p', 'p2c'])
vision = SiglipVisionConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=1,
    num_attention_heads=2, image_size=8, patch_size=4)
spec = protocol.load('config/study.yaml')
cfg, base = protocol.model_context(spec, 'mirage_news')
plan = {'arms': {name: {k: v for k, v in variant.items() if k not in ('recipient', 'direction')}
    for name, variant in protocol.variants(cfg).items()}}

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
