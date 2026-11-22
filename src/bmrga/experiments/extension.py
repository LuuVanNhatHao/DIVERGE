"""Append sealed seed runs without changing an existing plan or result identity."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from .suite import _atomic_json, _digest, _digest_bytes, _now, stamp_scientific_run


def _file(root, relative):
    path = root/relative
    if not path.resolve().is_relative_to(root):
        raise ValueError('Plan extension path escaped its suite')
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError('Plan extension paths cannot contain symlinks')
        if part == root:
            break
    if path.exists() and not path.is_file():
        raise ValueError('Plan extension artifacts must be regular files')
    return path


def _sealed(value):
    return (isinstance(value, dict) and value.get('definition_sha256') ==
            _digest({key: item for key, item in value.items() if key != 'definition_sha256'}))


def _seal(value):
    value['definition_sha256'] = _digest(value)
    return value


def _validate(extension, base):
    fields = {'format_version', 'created_at', 'base_plan_sha256', 'previous_extension_sha256',
              'runs', 'definition_sha256'}
    if (not _sealed(extension) or set(extension) != fields or extension['format_version'] != 1
            or extension['base_plan_sha256'] != base['definition_sha256']
            or not isinstance(extension['runs'], list) or not extension['runs']):
        raise ValueError('Plan extension seal or base-plan binding is invalid')
    templates = {entry['variant']: entry for entry in base['runs']}
    identifiers = {entry['id'] for entry in base['runs']}
    for entry in extension['runs']:
        if (not isinstance(entry, dict) or set(entry) != set(base['runs'][0])
                or entry.get('variant') not in templates or type(entry.get('seed')) is not int
                or not 0 <= entry['seed'] <= 2**32-1):
            raise ValueError('Invalid appended run identity')
        identity = f'{entry["variant"]}__seed_{entry["seed"]}'
        template = templates[entry['variant']]
        expected_run = str(Path(template['run_dir']).parent/identity)
        if (entry['id'] != identity or identity in identifiers
                or entry['config'] != f'configs/{identity}.yaml'
                or entry['run_dir'] != expected_run or entry['status'] != 'pending'
                or entry['overrides'] != template['overrides']):
            raise ValueError('Appended run changed its variant, destination or identity')
        identifiers.add(identity)
    return extension


def load_extension(root, base):
    path = _file(root, 'plan_extension.json')
    extension = _validate(json.loads(path.read_text(encoding='utf8')), base) if path.exists() else None
    if extension is not None:
        extension_ancestors(root, extension, base)
    return extension


def extension_ancestors(root, extension, base):
    """Verify the immutable append chain, permitting a prior policy during recovery."""
    result, current = [], extension
    while current['previous_extension_sha256'] is not None:
        checksum = current['previous_extension_sha256']
        if (not isinstance(checksum, str) or len(checksum) != 64
                or any(c not in '0123456789abcdef' for c in checksum) or checksum in result):
            raise ValueError('Invalid plan-extension revision chain')
        path = _file(root, f'plan_extension_revisions/{checksum}.json')
        previous = _validate(json.loads(path.read_text(encoding='utf8')), base)
        if (previous['definition_sha256'] != checksum
                or len(previous['runs']) >= len(current['runs'])
                or current['runs'][:len(previous['runs'])] != previous['runs']):
            raise ValueError('Plan-extension revision changed previous runs')
        result.append(checksum); current = previous
    return result


def _write_new_text(path, text):
    temporary = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf8', newline='\n', dir=path.parent,
                                prefix=f'.{path.name}.', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text); handle.flush(); os.fsync(handle.fileno())
        if path.exists() or path.is_symlink():
            raise FileExistsError('New extension artifact appeared during materialization')
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _write_config(path, text):
    _write_new_text(path, text)


def _snapshot(path, value):
    """Keep immutable revision evidence, refusing collisions instead of overwriting."""
    if path.exists():
        if json.loads(path.read_text(encoding='utf8')) != value:
            raise ValueError('Immutable plan-extension revision changed')
    else:
        _write_new_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def recover_pending_extension(root, base):
    """Finish a durable append intent under the caller's exclusive suite lock."""
    pending = _file(root, 'plan_extension.pending.json')
    if not pending.exists():
        return
    intent = json.loads(pending.read_text(encoding='utf8'))
    fields = {'format_version', 'created_at', 'previous_extension', 'extension',
              'configs_utf8', 'definition_sha256'}
    if not _sealed(intent) or set(intent) != fields or intent['format_version'] != 1:
        raise ValueError('Plan-extension pending intent is invalid')
    previous, target = intent['previous_extension'], _validate(intent['extension'], base)
    if previous is not None:
        _validate(previous, base)
    old_runs = [] if previous is None else previous['runs']
    new_runs = target['runs'][len(old_runs):]
    if (target['runs'][:len(old_runs)] != old_runs or not new_runs
            or target['previous_extension_sha256'] != (None if previous is None else previous['definition_sha256'])):
        raise ValueError('Plan extension must append runs without changing previous entries')
    current = load_extension(root, base)
    if current != previous and current != target:
        raise ValueError('Pending extension disagrees with the currently published extension')
    contents = intent['configs_utf8']
    if not isinstance(contents, dict) or set(contents) != {entry['config'] for entry in new_runs}:
        raise ValueError('Pending extension configuration inventory is invalid')
    templates = {entry['variant']: entry for entry in base['runs']}
    # Validate every precondition before materializing anything. Exact intent-owned
    # bytes can be adopted after interruption; unrelated files are never replaced.
    for entry in new_runs:
        path = _file(root, entry['config'])
        encoded = contents[entry['config']].encode('utf8')
        if _digest_bytes(encoded) != entry['config_sha256']:
            raise ValueError('Pending extension configuration checksum changed')
        template = yaml.safe_load(_file(root, templates[entry['variant']]['config']).read_text(encoding='utf8'))
        template['project'].update(seed=entry['seed'], run_name=entry['id'])
        stamp_scientific_run(template,root,entry['variant'],entry['seed'])
        if yaml.safe_load(encoded) != template:
            raise ValueError('Pending extension changed scientific run settings')
        if path.exists() and path.read_bytes() != encoded:
            raise ValueError('Pending extension would overwrite an unrelated configuration')
        if Path(entry['run_dir']).exists() or Path(entry['run_dir']).is_symlink():
            raise ValueError('Pending extension run destination already exists')
    history = root/'plan_extension_revisions'
    if history.is_symlink() or not history.resolve().is_relative_to(root):
        raise ValueError('Unsafe plan-extension revision directory')
    history.mkdir(exist_ok=True)
    if previous is not None:
        _snapshot(_file(root, f'plan_extension_revisions/{previous["definition_sha256"]}.json'), previous)
    _snapshot(_file(root, f'plan_extension_revisions/intent_{intent["definition_sha256"]}.json'), intent)
    print(f'Appending {len(new_runs)} seed configurations; original plan/results remain unchanged', flush=True)
    for entry in new_runs:
        path = _file(root, entry['config'])
        if not path.exists():
            _write_config(path, contents[entry['config']])
    # Publish only after every added configuration is durable. A pending intent
    # blocks ordinary loading until this controller finishes or recovers it.
    _atomic_json(_file(root, 'plan_extension.json'), target)
    pending.unlink()


def extend_seed_plan(root, plan, selection):
    """Append only missing requested pairs; preserve base/ledger/config bytes."""
    from .policy import load_execution_policy
    base = json.loads(_file(root, 'plan.json').read_text(encoding='utf8'))
    previous = load_extension(root, base)
    if set(selection) != {entry['variant'] for entry in base['runs']}:
        raise ValueError('Seed extension cannot change the original scientific variants')
    available = {(entry['variant'], entry['seed']) for entry in plan['runs']}
    missing = [(variant, seed) for variant, seeds in selection.items()
               for seed in seeds if (variant, seed) not in available]
    if not missing:
        return False
    # Reject a foreign policy/ledger before recording any intent or new files.
    load_execution_policy(root, plan)
    ledger_path = _file(root, 'execution.json')
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding='utf8'))
        if (ledger.get('definition_sha256') != base['definition_sha256']
                or not isinstance(ledger.get('runs'), dict)
                or set(ledger['runs']) - {entry['id'] for entry in plan['runs']}):
            raise ValueError('Execution ledger belongs to a different experiment definition')
    templates = {entry['variant']: entry for entry in base['runs']}
    additions, contents = [], {}
    for variant, seed in missing:
        template = templates[variant]
        identity = f'{variant}__seed_{seed}'
        entry = copy.deepcopy(template)
        entry.update(id=identity, seed=seed, config=f'configs/{identity}.yaml',
                     run_dir=str(Path(template['run_dir']).parent/identity), status='pending')
        path = _file(root, entry['config'])
        if path.exists() or Path(entry['run_dir']).exists() or Path(entry['run_dir']).is_symlink():
            raise FileExistsError(f'New seed destination exists without an owned append intent: {identity}')
        cfg = yaml.safe_load(_file(root, template['config']).read_text(encoding='utf8'))
        cfg['project'].update(seed=seed, run_name=identity)
        stamp_scientific_run(cfg,root,variant,seed)
        text = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        entry['config_sha256'] = _digest_bytes(text.encode('utf8'))
        additions.append(entry); contents[entry['config']] = text
    extension = _seal({'format_version': 1, 'created_at': _now(),
                       'base_plan_sha256': base['definition_sha256'],
                       'previous_extension_sha256': None if previous is None else previous['definition_sha256'],
                       'runs': ([] if previous is None else previous['runs'])+additions})
    _validate(extension, base)
    intent = _seal({'format_version': 1, 'created_at': _now(), 'previous_extension': previous,
                    'extension': extension, 'configs_utf8': contents})
    pending = _file(root, 'plan_extension.pending.json')
    if pending.exists():
        raise ValueError('Recover the pending plan extension before appending more runs')
    _atomic_json(pending, intent)
    recover_pending_extension(root, base)
    return True
