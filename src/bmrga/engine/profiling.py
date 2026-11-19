"""Synchronized, fixed-batch inference profiling on real preprocessed inputs."""
from __future__ import annotations

import statistics
import time
import platform
from pathlib import Path

import yaml

import torch

from .checkpoint import capture_rng, restore_rng
from ..utils.runtime import autocast_context, move_batch, resolve_precision


def validate_profile_settings(settings: dict) -> None:
    if not isinstance(settings, dict) or type(settings.get('enabled', False)) is not bool:
        raise ValueError('evaluation.profile must be a mapping with boolean enabled')
    for key, default in (('batch_size', 8), ('warmup_batches', 5), ('measured_batches', 20)):
        value = settings.get(key, default)
        if type(value) is not int or value < (0 if key == 'warmup_batches' else 1):
            raise ValueError(f'evaluation.profile.{key} must be an integer >= {0 if key == "warmup_batches" else 1}')


def validate_profile_reuse(cfg: dict, destination: Path, manifest: dict) -> None:
    """A completed score table cannot stand in for a newly requested benchmark."""
    settings = cfg['evaluation'].get('profile', {})
    validate_profile_settings(settings)
    if not settings.get('enabled', False):
        return
    path = Path(destination) / 'inference_profile.yaml'
    recorded = manifest.get('runtime', {}).get('inference_profile')
    if not path.is_file() or not isinstance(recorded, dict):
        raise FileExistsError('Completed evaluation lacks the requested profiling artifact; choose a fresh evaluation.output_subdir')
    stored = yaml.safe_load(path.read_text(encoding='utf8'))
    expected = {'requested_batch_size': settings.get('batch_size', 8),
                'warmup_batches': settings.get('warmup_batches', 5),
                'measured_batches': settings.get('measured_batches', 20)}
    if (stored != recorded or any(recorded.get(key) != value for key, value in expected.items())
            or recorded.get('evaluation_id') != manifest.get('identity', {}).get('evaluation_id')):
        raise FileExistsError('Completed evaluation profiling settings/provenance differ; choose a fresh evaluation.output_subdir')


def profile_inference(model, original: dict, cfg: dict, device: torch.device) -> dict:
    """Time repeated forwards, excluding disk, preprocessing and device transfer.

    The batch stays fixed across warmup/repetitions; the report declares its
    actual shape, device and numerical policy. GPU peaks are measured after
    warmup, include resident model/input memory, and exclude optimizer state.
    RNG and module training flags are restored even after a failed forward.
    """
    settings = cfg['evaluation'].get('profile', {})
    validate_profile_settings(settings)
    warmup = settings.get('warmup_batches', 5)
    repeats = settings.get('measured_batches', 20)
    batch = move_batch(original, cfg, device)
    inputs = {key: batch[key] for key in ('input_ids', 'attention_mask', 'pixel_values')}
    samples = inputs['input_ids'].shape[0]
    if samples < 1 or any(value.shape[0] != samples for value in inputs.values()):
        raise ValueError('Profiling requires a nonempty correctly paired batch')
    flags = [(module, module.training) for module in model.modules()]
    rng = capture_rng()
    elapsed = []

    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    try:
        model.eval()
        with torch.inference_mode():
            for _ in range(warmup):
                with autocast_context(cfg['training']['precision'], device):
                    output = model(**inputs)
                if not torch.isfinite(output['logits']).all():
                    raise FloatingPointError('Nonfinite warmup logits')
                del output
            synchronize()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            for _ in range(repeats):
                synchronize()
                start = time.perf_counter()
                with autocast_context(cfg['training']['precision'], device):
                    output = model(**inputs)
                synchronize()
                elapsed.append((time.perf_counter() - start) * 1000.0)
                if not torch.isfinite(output['logits']).all():
                    raise FloatingPointError('Nonfinite measured logits')
                del output
        allocated = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
        reserved = torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None
        return {'format_version': 1, 'device': str(device),
                'device_name': (torch.cuda.get_device_name(device) if device.type == 'cuda'
                                else platform.processor().strip() or 'unknown_cpu'),
                'device_type': device.type,
                'torch_version': str(torch.__version__), 'cpu_threads': torch.get_num_threads(),
                'precision': resolve_precision(cfg['training']['precision'], device),
                'tf32': cfg['training']['tf32'], 'batch_size': samples,
                'requested_batch_size': settings.get('batch_size', 8),
                'input_shapes': {key: list(value.shape) for key, value in inputs.items()},
                'warmup_batches': warmup, 'measured_batches': repeats,
                'timing_scope': 'model_forward_only_fixed_preprocessed_device_batch',
                'latency_ms_per_sample': statistics.mean(elapsed) / samples,
                'median_latency_ms_per_sample': statistics.median(elapsed) / samples,
                'batch_latency_ms_sd': statistics.stdev(elapsed) if repeats > 1 else None,
                'samples_per_second': 1000.0 * samples / statistics.mean(elapsed),
                'batch_latencies_ms': elapsed,
                'peak_allocated_bytes': allocated, 'peak_reserved_bytes': reserved,
                'peak_vram_gib': allocated / 1024**3 if allocated is not None else None}
    finally:
        restore_rng(rng)
        for module, flag in flags:
            module.training = flag
