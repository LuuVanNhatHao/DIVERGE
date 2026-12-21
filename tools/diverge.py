"""Prepare data and execute the DIVERGE study protocol."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_COMMANDS = {
    'acquire-data': 'data_unzip.py',
    'prepare-data': 'scripts/prepare_data.py',
    'cache-encoders': 'tools/cache_pretrained.py',
}
READ_ACTIONS = ('plan', 'status')
APPROVALS = {'approve_data': 'mechanistic', 'approve_training': 'mechanistic',
             'approve_access': 'mechanistic', 'approve': 'correction'}
MECHANISTIC_REPORTS = ('verify', 'report', 'export')
STUDY_ACTIONS = {
    'mechanistic': (*READ_ACTIONS, 'prepare_data', 'bootstrap', 'prepare', 'preflight',
                    'run_all', *MECHANISTIC_REPORTS, 'release_download'),
    'correction': (*READ_ACTIONS, 'prepare', 'run_all', 'verify'),
}


def mechanistic_action(action, path, job):
    from diverge import mechanistic, protocol

    if action == 'plan':
        return protocol.plan(path)
    if action in ('prepare_data', 'approve_data'):
        from diverge import data
        return data.prepare_raw(path) if action == 'prepare_data' else data.approve_data(path, job)
    if action in ('approve_training', 'approve_access'):
        return protocol.approve(path, job, action.removeprefix('approve_'))
    if action in MECHANISTIC_REPORTS:
        from diverge import reporting
        return getattr(reporting, action)(path)
    return getattr(mechanistic, action)(path)


def correction_action(action, path, job, spec, parent):
    from diverge import correction_protocol as protocol

    if action == 'plan':
        return protocol.plan(spec, parent)
    if action == 'status':
        return protocol.status(spec, parent)
    if action == 'prepare':
        return protocol.prepare(spec, parent, path)
    if action == 'approve':
        return protocol.approve(spec, parent, job)
    from diverge import correction_workflow as workflow
    parent_reg, reg = protocol.approved_registration(spec, parent)
    if action == 'run_all':
        return workflow.run_all(spec, parent, parent_reg, reg)
    return workflow.verify(spec, reg)


def run_study(study, action, path, job):
    from diverge import protocol
    from diverge.runtime import remote_only
    from tools.diverge_core.common import writer_lock

    if study == 'correction':
        from diverge import correction_protocol
        spec, parent = correction_protocol.load(path)
    else:
        spec = protocol.load(path)
    lock = nullcontext()
    if action not in READ_ACTIONS:
        remote_only()
        lock = writer_lock(protocol.root(spec))
    print(f'DIVERGE {study} | {action}', flush=True)
    with lock:
        if study == 'correction':
            return correction_action(action, path, job, spec, parent)
        return mechanistic_action(action, path, job)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='Example: python tools/diverge.py config/study.yaml mechanistic plan',
    )
    parser.add_argument('yaml_file', help='Study, dataset, acquisition or generated approval YAML')
    parser.add_argument('study', nargs='?', choices=(*STUDY_ACTIONS, *DATA_COMMANDS))
    parser.add_argument('action', nargs='?', help='Study action, such as plan, status, prepare, run_all or verify')
    words = sys.argv[1:] if argv is None else argv
    if len(words) == 2 and words[0] in DATA_COMMANDS:
        words = [words[1], words[0]]
    args = parser.parse_args(words)
    if args.study in DATA_COMMANDS:
        if args.action:
            parser.error('Dataset and cache commands take only their YAML')
        script = ROOT/DATA_COMMANDS[args.study]
        return subprocess.run([sys.executable, '-B', str(script), args.yaml_file], cwd=ROOT).returncode

    sys.path[:0] = [str(ROOT), str(ROOT/'src')]
    study, action, path = args.study, args.action, args.yaml_file
    job = None
    if study is None:
        from tools.diverge_core.common import project_path, read_yaml, regular_path
        job = read_yaml(regular_path(project_path(path), ROOT))
        action, path = job.get('action'), job.get('specification')
        if not isinstance(action, str) or action not in APPROVALS or not isinstance(path, str) or not path.strip():
            parser.error('Use a generated approval YAML or specify the study and action')
        study = APPROVALS[action]
    elif action not in STUDY_ACTIONS[study]:
        parser.error(f'{study} actions: '+', '.join(STUDY_ACTIONS[study]))
    result = run_study(study, action, path, job)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
