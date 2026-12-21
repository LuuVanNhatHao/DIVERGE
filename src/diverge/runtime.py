"""Execution host and encoder runtime requirements."""
from __future__ import annotations

import os
from importlib import import_module


def remote_only():
    if os.environ.get('DIVERGE_REMOTE_EXECUTION') != 'vast':
        raise RuntimeError('Full study execution is remote only. Set DIVERGE_REMOTE_EXECUTION=vast on Vast.ai.')


def import_deberta():
    """Expose the compiler only while the Transformers DeBERTa module imports."""
    import torch

    module = 'transformers.models.deberta_v2.modeling_deberta_v2'
    if callable(getattr(torch.jit, 'script', None)):
        return import_module(module), 'public'

    from torch.jit import _script

    compiler = getattr(_script, 'script', None)
    if not callable(compiler):
        raise RuntimeError('DeBERTa requires a working TorchScript compiler in the installed PyTorch wheel')

    missing = object()
    previous = getattr(torch.jit, 'script', missing)
    torch.jit.script = compiler
    try:
        deberta = import_module(module)
    finally:
        if previous is missing:
            del torch.jit.script
        else:
            torch.jit.script = previous

    bucket = deberta.make_log_bucket_position
    if not isinstance(bucket, torch._C.ScriptFunction):
        raise RuntimeError('The installed TorchScript compiler did not compile DeBERTa position bucketing')
    relative_positions = torch.tensor([-16, -4, 0, 4, 16], device='cpu')
    expected = torch.tensor([-7, -4, 0, 4, 7], device='cpu')
    if not torch.equal(bucket(relative_positions, 8, 32), expected):
        raise RuntimeError('The compiled DeBERTa position-bucketing probe failed')
    return deberta, 'installed_internal_compiler'
