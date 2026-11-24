"""A pinned evaluation repair for already finished baseline training.

Training resume keeps its exact source/environment contract. This exception
only reuses terminal checkpoints after proving an explicitly reviewed patch.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
from pathlib import Path
import subprocess
import tarfile

import yaml

from ..utils.config import ROOT, output_dir

BASELINE_REVISION = '6ac4c36d23baf85558367c308fdabe83c8f9e741'
COMPATIBLE_REVISIONS = (BASELINE_REVISION, '00ffee0b3b39d86c4a0af0ee4688c434657011c4',
                        '8a62dbe62d05f3f8a630070fe45167d29da5036d',
                        '5c4f5eb690c75722943178b14bc724c3f83055fd',
                        '667211a5c839df3347cc3f9923a62df81cd3e6a9')
APPROVED_FILES = (
    'src/bmrga/engine/research.py',
    'src/bmrga/engine/workflow.py',
    'src/bmrga/engine/evaluation_recovery.py',
    'src/bmrga/experiments/suite.py',
    'src/bmrga/experiments/scientific.py',
    'src/bmrga/experiments/controller.py',
    'src/bmrga/utils/config.py',
    'src/bmrga/reporting/tables.py',
    'src/bmrga/experiments/retention.py',
    'src/bmrga/experiments/policy.py',
    'src/bmrga/reporting/loading.py',
    'src/bmrga/engine/calibration.py',
)
_VALIDATED_TERMINALS = {}


def _source_files():
    paths = (sorted((ROOT/'src'/'bmrga').rglob('*.py'))
             + sorted((ROOT/'scripts').glob('*.py')) + [ROOT/'requirements.txt'])
    files = {}
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError('Evaluation recovery requires ordinary source files')
        files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    return files


def _source_digest(files):
    names = (sorted(name for name in files if name.startswith('src/bmrga/') and name.endswith('.py'))
             + sorted(name for name in files if name.startswith('scripts/')
                      and name.count('/') == 1 and name.endswith('.py'))
             + ['requirements.txt'])
    digest = hashlib.sha256()
    for name in names:
        relative = name.encode('utf8'); contents = files[name]
        digest.update(len(relative).to_bytes(8, 'big')+relative)
        digest.update(len(contents).to_bytes(8, 'big')+contents)
    return digest.hexdigest()


def _baseline_source_files(revision):
    # Read committed bytes without checking out, extracting, or changing files.
    result = subprocess.run(
        ['git', '-c', f'safe.directory={ROOT.as_posix()}', 'archive', revision,
         '--', 'src/bmrga', 'scripts', 'requirements.txt'],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    files = {}
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode='r:') as archive:
        for member in archive.getmembers():
            name = member.name
            protected = (name == 'requirements.txt'
                         or name.startswith('src/bmrga/') and name.endswith('.py')
                         or name.startswith('scripts/') and name.count('/') == 1 and name.endswith('.py'))
            if protected:
                if not member.isfile():
                    raise ValueError('Baseline source archive contains a non-file')
                files[name] = archive.extractfile(member).read()
    if 'requirements.txt' not in files:
        raise ValueError('Baseline source archive is incomplete')
    return files


def _confined_name(value, label):
    if (not isinstance(value, str) or not value or Path(value).name != value
            or value in ('.', '..') or any(char in value for char in ('/', '\\', ':'))):
        raise ValueError(f'Evaluation recovery {label} must be a confined name')
    return value


def _registry():
    path = ROOT/'config'/'evaluation_recovery.yaml'
    if path.is_symlink() or not path.is_file():
        return None
    saved = yaml.safe_load(path.read_text(encoding='utf8'))
    if (not isinstance(saved, dict) or set(saved) != {
            'format_version', 'baseline_revision', 'approved_files',
            'failed_evaluations_dir', 'receipt_filename'}
            or saved['format_version'] != 1 or saved['baseline_revision'] != BASELINE_REVISION
            or not isinstance(saved['approved_files'], dict)
            or set(saved['approved_files']) != set(APPROVED_FILES)):
        return None
    for digest in saved['approved_files'].values():
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in '0123456789abcdef' for char in digest)):
            return None
    _confined_name(saved['failed_evaluations_dir'], 'failed_evaluations_dir')
    _confined_name(saved['receipt_filename'], 'receipt_filename')
    return saved


def compatible_evaluation_source(old_sha):
    """Return exact-source or pinned-patch evidence; never bless unknown code."""
    try:
        current_files = _source_files()
        current_sha = _source_digest(current_files)
        if old_sha == current_sha:
            return {'kind': 'same_source', 'training_source_sha256': old_sha,
                    'evaluation_source_sha256': current_sha}
        registry = _registry()
        if registry is None:
            return None
        for name, digest in registry['approved_files'].items():
            if name not in current_files or hashlib.sha256(current_files[name]).hexdigest() != digest:
                return None
        baseline = None
        matched_revision = None
        for revision in COMPATIBLE_REVISIONS:
            candidate = _baseline_source_files(revision)
            if old_sha == _source_digest(candidate):
                baseline, matched_revision = candidate, revision
                break
        if baseline is None:
            return None
        protected = (set(baseline) | set(current_files))-set(APPROVED_FILES)
        if any(baseline.get(name) != current_files.get(name) for name in protected):
            return None
        return {'kind': 'approved_evaluation_patch',
                'baseline_revision': matched_revision,
                'training_source_sha256': old_sha, 'evaluation_source_sha256': current_sha,
                'approved_files': dict(registry['approved_files'])}
    except (OSError, ValueError, KeyError, yaml.YAMLError, subprocess.SubprocessError, tarfile.TarError) as exc:
        logging.warning('Cannot verify the approved evaluation-only repair: %s: %s',type(exc).__name__,exc)
        return None


def _stat(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Evaluation recovery requires an ordinary retained file: {path}')
    value = path.stat()
    return [value.st_ino, value.st_size, value.st_mtime_ns]


def _load_checkpoint(path):
    import torch
    print(f'Validate completed-training state without loading encoders: {path.name}',flush=True)
    # These are trusted project checkpoints. mmap avoids duplicating gigabytes
    # during orchestration checks; numerical validation still scans saved state.
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)


def _hash_file(path,cfg):
    print(f'Hash retained checkpoint for evaluation recovery: {path.name}',flush=True)
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(cfg['evaluation']['hash_chunk_bytes']), b''):
            digest.update(block)
    return digest.hexdigest()


def _config_digest(cfg):
    value = copy.deepcopy(cfg)
    value['training']['checkpoint'].pop('resume', None)
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                      allow_nan=False).encode('utf8')).hexdigest()


def _terminal(checkpoint, cfg):
    return (isinstance(checkpoint, dict)
            and (checkpoint.get('epoch') == cfg['training']['epochs']
                 or checkpoint.get('early_stopped') is True))


def _preserve_failed_evaluation(run, cfg, registry, receipt):
    destination = run/cfg['evaluation']['output_subdir']
    if destination.is_symlink() or destination.resolve() == run or not destination.resolve().is_relative_to(run):
        raise ValueError('Evaluation recovery destination escaped its run')
    if not destination.exists():
        return
    if not destination.is_dir():
        raise ValueError('Evaluation recovery destination must be a directory')
    manifest_path = destination/'evaluation_manifest.yaml'
    if manifest_path.is_symlink():
        raise ValueError('Evaluation recovery manifest cannot be a symlink')
    manifest = yaml.safe_load(manifest_path.read_text(encoding='utf8')) if manifest_path.is_file() else None
    if isinstance(manifest, dict) and manifest.get('status') == 'complete':
        return
    # Bind failed artifacts when provenance exists. An interrupted reservation
    # may have stopped before either metadata file was written.
    saved_config = destination/'evaluation_config.yaml'
    if saved_config.is_symlink():
        raise ValueError('Failed evaluation configuration cannot be a symlink')
    if saved_config.is_file() and yaml.safe_load(saved_config.read_text(encoding='utf8')) != cfg:
        # workflow toggles resume only on its private training request.
        saved = yaml.safe_load(saved_config.read_text(encoding='utf8'))
        if not isinstance(saved, dict) or _config_digest(saved) != _config_digest(cfg):
            raise ValueError('Failed evaluation configuration differs from the requested run')
    identity = manifest.get('identity', {}) if isinstance(manifest, dict) else {}
    if not isinstance(identity, dict):
        raise ValueError('Failed evaluation identity must be a mapping')
    for key, value in (('checkpoint_sha256', receipt['best_checkpoint_sha256']),
                       ('threshold', receipt['selected_threshold']),
                       ('seed', cfg['project']['seed']), ('run_name', cfg['project']['run_name'])):
        if key in identity and identity[key] != value:
            raise ValueError('Failed evaluation provenance differs from the retained checkpoint')
    archive = run/registry['failed_evaluations_dir']
    if (archive.is_symlink() or archive.resolve().is_relative_to(destination.resolve())
            or not archive.resolve().is_relative_to(run)):
        raise ValueError('Failed evaluation archive escaped its run')
    archive.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    target = archive/f'{destination.name}__{stamp}'
    if target.exists() or target.is_symlink() or not target.resolve().is_relative_to(archive.resolve()):
        raise ValueError('Unsafe failed evaluation preservation target')
    record = {'source': str(destination), 'destination': str(target), 'status': 'preserving',
              'failed_evaluation_id': identity.get('evaluation_id')}
    receipt.setdefault('preserved_evaluations', []).append(record)
    from ..utils.io import dump_yaml
    dump_yaml(run/registry['receipt_filename'], receipt)
    destination.rename(target)
    record['status'] = 'preserved'
    dump_yaml(run/registry['receipt_filename'], receipt)
    print(f'Preserved failed evaluation at {target}; reusing completed training without retraining', flush=True)


def prepare_terminal_evaluation_repair(cfg):
    """Verify terminal baseline state and preserve only incomplete evaluation.

    False leaves ordinary exact-source training/resume behavior intact. A
    terminal run with changed, unapproved code raises before a suite can restart
    it. No training checkpoint, history, threshold, or environment is rewritten.
    """
    if (not cfg['project'].get('scientific_framework',False)
            or not cfg['workflow']['resume_existing'] or not cfg['workflow']['evaluate_after_training']):
        return False
    configured_run = output_dir(cfg)
    if configured_run.is_symlink():
        raise ValueError('Evaluation recovery run cannot be a symlink')
    run = configured_run.resolve()
    last_path = run/'last.pt'; marker = run/'environment_versions.yaml'
    if not last_path.exists() or not marker.exists():
        return False
    last_stat = _stat(last_path); marker_stat = _stat(marker)
    versions = yaml.safe_load(marker.read_text(encoding='utf8'))
    old_source = versions.get('source_sha256') if isinstance(versions, dict) else None
    proof = compatible_evaluation_source(old_source)
    if proof is not None and proof['kind'] == 'same_source':
        return False
    # A previous suite probe already validated the complete saved tensors.
    key = str(run); cached = _VALIDATED_TERMINALS.get(key)
    signature = {'last': last_stat, 'environment': marker_stat, 'config': _config_digest(cfg),
                 'source_proof': proof}
    if cached is not None and cached['signature'] == signature:
        if cached['best_stat'] == _stat(run/'best.pt'):
            registry = _registry()
            receipt_path = run/registry['receipt_filename']
            if (receipt_path.is_symlink() or not receipt_path.is_file()
                    or yaml.safe_load(receipt_path.read_text(encoding='utf8')) != cached['receipt']):
                raise ValueError('Evaluation recovery receipt changed after terminal verification')
            _preserve_failed_evaluation(run, cfg, registry, cached['receipt'])
            return True
    checkpoint = _load_checkpoint(last_path)
    if not _terminal(checkpoint, cfg):
        return False
    if proof is None or proof['kind'] != 'approved_evaluation_patch':
        raise ValueError('Completed training has a different, unapproved source identity; checkpoints were preserved. '
                         'Evaluation-only recovery requires the exact reviewed baseline patch; refusing to retrain.')
    if not cfg['training']['checkpoint']['save_best'] or not cfg['evaluation']['test_only_best_checkpoint']:
        raise ValueError('Evaluation-only recovery requires retained validation-selected best.pt and last.pt')
    if checkpoint.get('versions') != versions:
        raise ValueError('Retained training environment differs from terminal last.pt')
    from .checkpoint import validate_resume
    validate_resume(checkpoint, cfg, checkpoint.get('data_fingerprints'),
                    checkpoint.get('total_steps'), checkpoint.get('versions'))
    best_path = run/'best.pt'; best_stat = _stat(best_path)
    best = _load_checkpoint(best_path)
    validate_resume(best, cfg, checkpoint['data_fingerprints'], checkpoint['total_steps'], versions)
    if (best['epoch'] != checkpoint['best_epoch'] or best['epoch'] != best['best_epoch']
            or best['threshold'] != checkpoint['best_threshold']
            or best['best_score'] != checkpoint['best_score']
            or best['history'] != checkpoint['history'][:best['epoch']]):
        raise ValueError('Retained best.pt differs from the terminal validation-selected state')
    receipt = {'format_version': 1, 'status': 'verified_terminal_training',
               'run_id': cfg['project']['run_name'], 'config_sha256': signature['config'],
               'source_compatibility': proof, 'completed_epochs': checkpoint['epoch'],
               'early_stopped': checkpoint['early_stopped'], 'selected_epoch': best['epoch'],
               'selected_threshold': best['threshold'], 'threshold_source': 'validation',
               'best_checkpoint_sha256': _hash_file(best_path,cfg),
               'last_checkpoint_sha256': _hash_file(last_path,cfg),
               'training_versions': copy.deepcopy(versions)}
    if last_stat != _stat(last_path) or best_stat != _stat(best_path) or marker_stat != _stat(marker):
        raise RuntimeError('Retained training artifacts changed during evaluation-only verification')
    registry = _registry(); receipt_path = run/registry['receipt_filename']
    if receipt_path.is_symlink():
        raise ValueError('Evaluation recovery receipt cannot be a symlink')
    if receipt_path.exists():
        previous = yaml.safe_load(receipt_path.read_text(encoding='utf8'))
        if (not isinstance(previous, dict)
                or any(previous.get(field) != value for field, value in receipt.items())):
            raise ValueError('Existing evaluation recovery receipt differs from retained training')
        receipt = previous
    else:
        from ..utils.io import dump_yaml
        dump_yaml(receipt_path, receipt)
    state = {field: copy.deepcopy(checkpoint[field]) for field in
             ('best_score', 'best_threshold', 'best_epoch', 'bad_epochs', 'threshold',
              'optimizer_steps', 'early_stopped', 'history')}
    for field in ('selection_rule', 'patience_anchor', 'patience_epoch'):
        if field in checkpoint:
            state[field] = copy.deepcopy(checkpoint[field])
    result = {'completed_epochs': checkpoint['epoch'], 'resumed': True,
              'evaluation_only_recovery': True, **state}
    _VALIDATED_TERMINALS[key] = {'signature': signature, 'best_stat': best_stat,
                                'receipt': receipt, 'result': result}
    _preserve_failed_evaluation(run, cfg, registry, receipt)
    return True


def terminal_training_result(cfg):
    """Return the verified saved history without reopening model tensors."""
    key = str(output_dir(cfg).resolve())
    if key not in _VALIDATED_TERMINALS:
        raise ValueError('Terminal evaluation recovery must be verified before reusing its history')
    return copy.deepcopy(_VALIDATED_TERMINALS[key]['result'])
