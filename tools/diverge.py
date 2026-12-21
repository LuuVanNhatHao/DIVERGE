"""Prepare data and execute the DIVERGE study protocol."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_COMMANDS = ('acquire-data', 'prepare-data', 'cache-encoders')
READ_ACTIONS = ('plan', 'status')
APPROVALS = {'approve_data': 'mechanistic', 'approve_training': 'mechanistic',
             'approve_access': 'mechanistic', 'approve': 'correction',
             'approve_external_training': 'external', 'approve_external_access': 'external'}
MECHANISTIC_REPORTS = ('verify', 'report', 'export')
STUDY_ACTIONS = {
    'mechanistic': (*READ_ACTIONS, 'prepare_data', 'bootstrap', 'prepare', 'preflight',
                    'run_all', *MECHANISTIC_REPORTS, 'release_download'),
    'correction': (*READ_ACTIONS, 'prepare', 'run_all', 'verify'),
    'external': (*READ_ACTIONS, 'prepare', 'preflight', 'run_training', 'run_evaluation', 'verify', 'report'),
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
    from diverge.records import writer_lock

    if study == 'external':
        from diverge import external
        spec, cfg, base = external.load(path)
    elif study == 'correction':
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
        if study == 'external':
            if action.startswith('approve_external_'):
                return external.approve(spec, cfg, base, job, action.removeprefix('approve_external_'))
            return getattr(external, action)(spec, cfg, base)
        if study == 'correction':
            return correction_action(action, path, job, spec, parent)
        return mechanistic_action(action, path, job)


def data_action(action, path):
    if action == 'acquire-data':
        from diverge.datasets.acquisition import acquire_bundle
        from diverge.records import project_path, read_yaml
        from diverge.runtime import remote_only

        remote_only()
        profile = read_yaml(project_path(path))
        if profile.get('data', {}).get('dataset') == 'mami':
            from diverge import external, protocol
            from diverge.datasets import mami
            from diverge.records import writer_lock
            spec, _, base = external.load(path)
            with writer_lock(protocol.root(spec)):
                return mami.acquire(base)
        return acquire_bundle(profile)
    if action == 'cache-encoders':
        from diverge.cache import cache_benchmark
        return cache_benchmark(path)
    from diverge.config import read_config
    from diverge.datasets.prepare import prepare_benchmark
    base = read_config(path)
    if base['data']['dataset'] == 'mami':
        return run_study('external', 'prepare', path, None)
    return prepare_benchmark(base)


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
    sys.path[:0] = [str(ROOT), str(ROOT/'src')]
    if args.study in DATA_COMMANDS:
        if args.action:
            parser.error('Dataset and cache commands take only their YAML')
        print(json.dumps(data_action(args.study, args.yaml_file), indent=2, ensure_ascii=False, allow_nan=False))
        return 0

    study, action, path = args.study, args.action, args.yaml_file
    job = None
    if study is None:
        from diverge.records import project_path, read_yaml, regular_path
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
