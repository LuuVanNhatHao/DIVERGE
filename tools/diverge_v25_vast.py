"""Run the frozen V2.5 jobs with the installed TorchScript compiler on Vast."""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]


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


def main(argv=None):
    from tools.diverge_core.common import project_path, read_yaml
    from tools.diverge_v25 import main as run_job

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file')
    args = parser.parse_args(argv)
    job = read_yaml(project_path(args.yaml_file))
    if job.get('action') in ('preflight', 'run_all'):
        from diverge_v25.protocol import remote_only
        from importlib.metadata import version

        remote_only()
        _, compiler = import_deberta()
        print(f'V2.5 DeBERTa import passed | torch={version("torch")} | '
              f'transformers={version("transformers")} | TorchScript={compiler}', flush=True)
    return run_job([args.yaml_file])


if __name__ == '__main__':
    raise SystemExit(main())
