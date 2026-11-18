"""Reproducible runtime selection, explicit precision and small hardware checks."""
from __future__ import annotations

import logging
import os
import random
import inspect
from contextlib import nullcontext

import numpy as np
import torch
from packaging.version import Version
from tqdm.auto import tqdm

from pathlib import Path

from .config import output_dir,cpu_threads,num_workers,available_cpus


def resolve_precision(precision: str, device: torch.device) -> str:
    """Select encoder AMP from actual hardware; geometry remains FP32.

    Automatic BF16 selects native support where PyTorch exposes that distinction.
    Explicit choices retain their existing validation/CPU fallback behavior.
    """
    device=torch.device(device)
    if precision not in ('auto','fp32','fp16','bf16'):
        raise ValueError('training.precision must be auto, fp32, fp16 or bf16')
    if device.type!='cuda':
        return 'fp32'
    if precision=='auto':
        support=torch.cuda.is_bf16_supported
        options={'including_emulation':False} if 'including_emulation' in inspect.signature(support).parameters else {}
        return 'bf16' if support(**options) else 'fp16'
    if precision=='bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 was explicitly requested but this CUDA device does not support it; use precision: auto for hardware selection')
    return precision


def _validate_precision(precision: str, device: torch.device) -> None:
    resolve_precision(precision,device)


def resolve_device(cfg: dict) -> torch.device:
    """CPU is an explicit supported smoke path, including with a CUDA-capable host."""
    selected = cfg['training'].get('device', 'auto')
    if selected not in ('auto', 'cpu', 'cuda'):
        raise ValueError('training.device must be auto, cpu or cuda')
    if selected == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable to this PyTorch build/driver; choose device: cpu or install a compatible CUDA wheel')
    device = torch.device('cuda' if selected == 'cuda' or
                          (selected == 'auto' and torch.cuda.is_available()) else 'cpu')
    _validate_precision(cfg['training']['precision'], device)
    return device


def init_runtime(cfg: dict, phase: str) -> None:
    filename = cfg['environment']['log_file'] if phase == 'ENVIRONMENT_CHECK' else cfg['logging']['log_file']
    directory=output_dir(cfg).resolve()
    relative=Path(filename)
    log_path=(directory/relative).resolve()
    # TEST deliberately uses a nested exclusive evaluation directory. Resolve
    # and check it here too, so direct runtime callers cannot append to a
    # checkpoint, manifest, absolute path or escaping symlink.
    if relative.is_absolute() or ':' in str(relative) or not log_path.is_relative_to(directory) or log_path.suffix.lower()!='.log':
        raise ValueError('Runtime log must be a confined .log path inside the run directory')
    log_path.parent.mkdir(parents=True,exist_ok=True)
    handlers = [logging.StreamHandler(), logging.FileHandler(log_path, encoding='utf8')]
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s',
                        handlers=handlers, force=True)
    deterministic = bool(cfg['project']['deterministic'])
    if deterministic:
        workspace = cfg['training']['cublas_workspace_config']
        if workspace not in (':4096:8', ':16:8'):
            raise ValueError('training.cublas_workspace_config must be :4096:8 or :16:8')
        if torch.cuda.is_initialized() and os.environ.get('CUBLAS_WORKSPACE_CONFIG') != workspace:
            raise RuntimeError('Configure deterministic CUBLAS_WORKSPACE_CONFIG before CUDA initialization; restart the process with the YAML setting')
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = workspace
    device = resolve_device(cfg)
    seed = int(cfg['project']['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    workers=cpu_threads(cfg)
    torch.set_num_threads(int(workers))
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    tf32 = bool(cfg['training']['tf32'])
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision('high' if tf32 else 'highest')
    logging.info('Phase=%s | PyTorch=%s | torch CUDA=%s | selected device=%s | seed=%d',
                 phase, torch.__version__, torch.version.cuda, device, seed)
    logging.info('Encoder precision requested=%s resolved=%s | geometric optimization=fp32',
                 cfg['training']['precision'],resolve_precision(cfg['training']['precision'],device))
    logging.info('CPU threads=%d | deterministic algorithms=%s | TF32=%s',
                 torch.get_num_threads(), deterministic, tf32)
    pool_budget=cfg['training']['worker_pool_budget']
    loader_workers=num_workers(cfg)
    logging.info('CPU affinity capacity=%d | workers/loader=%d | concurrent pool budget=%d',
                 available_cpus(),loader_workers,pool_budget)
    if loader_workers*pool_budget+workers>available_cpus():
        logging.warning('Explicit CPU settings exceed affinity capacity; profile worker/thread contention before deployment')
    if device.type == 'cpu':
        logging.info('No CUDA device selected; running explicit CPU fallback in FP32. This is not GPU execution.')
        if cfg['training'].get('device','auto')=='auto':
            logging.warning('Automatic device selection found no usable CUDA. On Vast, check that the current image provides a CUDA-enabled PyTorch wheel and compatible driver; CPU fallback will not use the rented GPU.')


def move_batch(batch: dict, cfg: dict, device: torch.device) -> dict:
    """Move tensor fields while retaining sample identity and other host metadata."""
    selected = cfg['training'].get('non_blocking_transfer', True)
    if type(selected) is not bool:
        raise ValueError('training.non_blocking_transfer must be boolean')
    non_blocking = selected and device.type == 'cuda'
    return {key: value.to(device, non_blocking=non_blocking) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def validate_hardware(cfg: dict, device: torch.device | None = None) -> dict:
    """Probe tiny runtime kernels only; this does not validate a pretrained encoder."""
    device = resolve_device(cfg) if device is None else torch.device(device)
    precision=resolve_precision(cfg['training']['precision'],device)
    report = {'device': str(device), 'cuda_available': torch.cuda.is_available(),
              'torch_cuda': torch.version.cuda, 'cuda_probe': 'not_run',
              'capability': None, 'compiled_arches': [], 'peak_allocated_bytes': None,
              'encoder_precision':precision,'geometry_precision':'fp32'}
    if device.type == 'cpu':
        logging.info('CPU selected | CUDA wheel=%s | CUDA available=%s; GPU and Blackwell execution remain unverified',
                     torch.version.cuda, report['cuda_available'])
        return report
    if not torch.cuda.is_available():
        raise RuntimeError('Selected CUDA device cannot execute: PyTorch CUDA is unavailable')
    prop = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    architectures = torch.cuda.get_arch_list()
    report.update(gpu_name=prop.name, capability=capability,
                  compiled_arches=architectures, vram_bytes=prop.total_memory,
                  bf16_supported=torch.cuda.is_bf16_supported())
    logging.info('GPU=%s | capability=%s | VRAM=%.2f GiB | BF16=%s | compiled arches=%s',
                 prop.name, capability, prop.total_memory / 1024**3, report['bf16_supported'], architectures)
    if capability[0] in (10, 12):
        report['blackwell'] = True
        if Version(torch.__version__.split('+')[0]) < Version('2.7') or (
                torch.version.cuda is None or Version(torch.version.cuda) < Version('12.8')):
            logging.warning('Blackwell detected: official PyTorch Blackwell wheels begin at 2.7 with CUDA 12.8. '
                            'Older/custom builds require compatible PTX; testing actual runtime kernels below.')
        target = f'sm_{capability[0]}{capability[1]}'
        if not any(arch.startswith(target) for arch in architectures):
            logging.warning('Native %s not listed; forward-compatible PTX may still work. An architecture list alone cannot establish compatibility.', target)
    size = cfg['environment']['cuda_probe_size']
    if type(size) is not int or not 1 <= size <= 64:
        raise ValueError('environment.cuda_probe_size must be an integer in [1,64]')
    index = device.index if device.index is not None else torch.cuda.current_device()
    precisions = ['fp32']
    if precision!='fp32':
        precisions.append(precision)
    logging.info('Checking tiny CUDA forward/backward kernels; no dataset or pretrained model is loaded')
    with torch.random.fork_rng(devices=[index]):
        for precision in progress(precisions, cfg, desc='CUDA precision probe', unit='dtype'):
            matrix = torch.randn(size, size, device=device, dtype=torch.float32, requires_grad=True)
            with autocast_context(precision, device):
                result = matrix @ matrix.transpose(0, 1)
                loss = result.float().square().mean()
            if not torch.isfinite(result).all() or not torch.isfinite(loss):
                raise RuntimeError(f'CUDA {precision} probe returned nonfinite values')
            loss.backward()
            if matrix.grad is None or not torch.isfinite(matrix.grad).all():
                raise RuntimeError(f'CUDA {precision} probe returned nonfinite or missing gradients')
            torch.cuda.synchronize(device)
            logging.info('CUDA %s forward/backward finite | result dtype=%s', precision, result.dtype)
    report.update(cuda_probe='passed', peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    logging.info('Tiny CUDA probes passed | current process peak allocated=%.3f MiB; full encoder compatibility remains a separate check',
                 report['peak_allocated_bytes'] / 1024**2)
    return report


def log(message: str, *args) -> None:
    logging.info(message,*args)


def progress(items, cfg: dict, **kwargs):
    return tqdm(items, disable=not cfg['logging']['tqdm'], mininterval=cfg['logging']['tqdm_mininterval'],
                dynamic_ncols=True, **kwargs)


def worker_seed(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed); np.random.seed(seed)


def autocast_context(precision: str, device: torch.device):
    device = torch.device(device)
    selected=resolve_precision(precision,device)
    if device.type != 'cuda' or selected == 'fp32':
        return nullcontext()
    dtype = torch.bfloat16 if selected == 'bf16' else torch.float16
    return torch.autocast(device_type='cuda', dtype=dtype)
