"""Epoch-boundary checkpoint identity, history and RNG protocol.

Only normalized training/validation records are fingerprinted here. This module
never opens a test split. Checkpoints are trusted project artifacts, not inputs
from untrusted sources.
"""

from __future__ import annotations


import random


import numpy as np

import torch


def capture_rng():
    return {'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),
            'rng_torch':torch.get_rng_state(),
            'rng_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}

def restore_rng(checkpoint):
    random.setstate(checkpoint['rng_python'])
    np.random.set_state(checkpoint['rng_numpy'])
    torch.set_rng_state(checkpoint['rng_torch'].cpu())
    if checkpoint['rng_cuda'] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError('Checkpoint CUDA RNG cannot be restored without CUDA')
        if len(checkpoint['rng_cuda'])!=torch.cuda.device_count():
            raise ValueError('Visible CUDA device count differs from checkpoint RNG state')
        torch.cuda.set_rng_state_all([value.cpu() for value in checkpoint['rng_cuda']])
