"""Bounded, offline implementation checks. Never verifies an experimental cohort."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'tests')]


class Tee(io.TextIOBase):
    def __init__(self, *streams): self.streams = streams
    def write(self, value):
        for stream in self.streams: stream.write(value); stream.flush()
        return len(value)
    def flush(self):
        for stream in self.streams: stream.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='docs/verification/diverge_v2_phase_b_local')
    parser.add_argument('--contracts-only', action='store_true', help='Only small existing algebra/model unit tests; zero optimizer steps')
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    scratch = ROOT / 'outputs' / 'phase_b_local_tmp'
    scratch.mkdir(parents=True, exist_ok=True)
    # This process and its workers use existing project storage, including on D:.
    for key in ('TEMP', 'TMP', 'TMPDIR'): os.environ[key] = str(scratch)
    tempfile.tempdir = str(scratch)
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
        HF_HOME=str(scratch / 'hf'), TORCH_HOME=str(scratch / 'torch'),
        DIVERGE_REMOTE_VERIFICATION='0', DIVERGE_V2_SMOKE_MAX_SAMPLES='8',
        DIVERGE_V2_SMOKE_MAX_STEPS='3', PYTHONDONTWRITEBYTECODE='1')
    import torch
    torch.set_num_threads(1)
    from diverge_v2.provenance import source_manifest, file_hash, write_json
    before = source_manifest()
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with output.with_suffix('.txt').open('w', encoding='utf8') as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            suite = unittest.TestSuite()
            if not args.contracts_only:
                suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_diverge_phase_b_*.py'))
            # Reuse the existing algebra and gradient contracts, excluding the
            # 2,500-step convergence study and ten-item role/full-stage fixtures.
            names = [
                'test_M01_affine_distances_equal_explicit_SPD_metric',
                'test_M02_M03_temperature_marginal_and_CE_decomposition',
                'test_M04_analytic_gradient_autograd_finite_difference_and_numpy',
                'test_M06_prototype_task_rank_and_fixed_class_perturbation',
                'test_M07_box_zero_radius_zero_steps_batch_and_permutation',
                'test_M07_active_nonnegative_boundary_and_one_sided_behavior',
                'test_M12_unrolled_outer_gradients_and_finite_difference',
            ]
            suite.addTests(unittest.defaultTestLoader.loadTestsFromNames([
                'test_diverge_v2_mathematics.PrototypeMathematicsTests.' + name for name in names]))
            suite.addTests(unittest.defaultTestLoader.loadTestsFromName('test_diverge_v2_model.PrototypeModelTests'))
            result = unittest.TextTestRunner(verbosity=2).run(suite)
    after = source_manifest()
    unchanged = all(before[k] == after[k] for k in ('training_sha256', 'evaluation_sha256', 'reporter_sha256'))
    successful = result.wasSuccessful() and unchanged
    receipt = {
        'kind': 'phase_b_bounded_local_implementation_tests', 'evidence_status': 'smoke',
        'LOCAL_IMPLEMENTATION_READY': successful and not args.contracts_only,
        'unit_contracts_passed': successful, 'REMOTE_EXPERIMENT_VERIFIED': False,
        'command': 'python -B tools/verify_phase_b_local.py' + (' --contracts-only' if args.contracts_only else ''),
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'skipped': [{'test': str(t), 'reason': reason} for t, reason in result.skipped],
        'elapsed_seconds': time.perf_counter() - started, 'device': 'cpu',
        'python': sys.version, 'torch': torch.__version__, 'temporary_root': str(scratch),
        'maximum_fixture_samples': 8, 'maximum_batch_size': 2,
        'pipeline_optimizer_steps': {'main': 0 if args.contracts_only else 1,
            'CAR': 0 if args.contracts_only else 1, 'utility': 0 if args.contracts_only else 1,
            'total': 0 if args.contracts_only else 3},
        'source_unchanged_during_tests': unchanged,
        'source': {k: after[k] for k in ('git_revision', 'training_sha256', 'evaluation_sha256', 'reporter_sha256', 'legacy_inventory_sha256')},
        'test_files': {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted([
            *(ROOT / 'tests').glob('test_diverge_phase_b_*.py'),
            ROOT / 'tests/test_diverge_v2_mathematics.py', ROOT / 'tests/test_diverge_v2_model.py'])},
        'log_sha256': file_hash(output.with_suffix('.txt')),
        'not_executed': ['historical cohort replay or full CSV audit', 'full dataset processing',
            'pretrained encoders', 'CUDA/AMP', 'multi-seed training', 'official OOD inference'],
    }
    write_json(output.with_suffix('.json'), receipt)
    print(json.dumps({k: receipt[k] for k in ('LOCAL_IMPLEMENTATION_READY', 'REMOTE_EXPERIMENT_VERIFIED', 'tests_run', 'failures', 'errors', 'elapsed_seconds')}, indent=2))
    return 0 if successful else 1


if __name__ == '__main__': raise SystemExit(main())
