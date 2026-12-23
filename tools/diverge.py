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
             'approve_external_training': 'external', 'approve_external_access': 'external',
             'approve_validation_data': 'e1', 'approve_validation_training': 'e1',
             'approve_validation_e1': 'e1', 'approve_validation_e2': 'e2', 'approve_rank_evaluation': 'e3',
             'approve_rank_recovery_data': 'e3', 'approve_rank_recovery': 'e3'}
MECHANISTIC_REPORTS = ('verify', 'report', 'export')
STUDY_ACTIONS = {
    'mechanistic': (*READ_ACTIONS, 'prepare_data', 'bootstrap', 'prepare', 'preflight',
                    'run_all', *MECHANISTIC_REPORTS, 'release_download'),
    'correction': (*READ_ACTIONS, 'prepare', 'run_all', 'verify'),
    'external': (*READ_ACTIONS, 'prepare', 'preflight', 'run_training', 'run_evaluation', 'verify', 'report'),
    'e1': (*READ_ACTIONS, 'prepare_data', 'prepare', 'preflight', 'run_training', 'run_evaluation', 'verify', 'report'),
    'e2': (*READ_ACTIONS, 'audit', 'prepare_evaluation', 'run_evaluation', 'verify', 'report'),
    'e3': (*READ_ACTIONS, 'prepare', 'prepare_evaluation', 'run_evaluation', 'verify', 'report',
           'prepare_recovery_data', 'prepare_recovery', 'run_recovery'),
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


def final_validation_action(study, action, path, job, spec):
    from diverge import validation_protocol as protocol

    if action == 'plan':
        return protocol.plan(path, study)
    if action == 'status':
        return protocol.status(spec, study)
    if action in ('prepare_data', 'approve_validation_data'):
        from diverge import data

        if action == 'prepare_data':
            return data.prepare_raw(path, spec=spec, approval_action='approve_validation_data')
        return data.approve_data(path, job, spec=spec)
    if action.startswith('approve_validation_'):
        return protocol.approve(path, job, action.removeprefix('approve_validation_'))
    if action == 'prepare':
        return protocol.prepare(path)
    if action in ('verify', 'report'):
        from diverge import final_reports

        return getattr(final_reports, action)(path, study)
    if study == 'e1':
        from diverge import final_validation

        actions = {'preflight': final_validation.preflight, 'run_training': final_validation.train_e1,
                   'run_evaluation': final_validation.evaluate_e1}
    else:
        from diverge import independent_validation

        actions = {'audit': independent_validation.audit_target, 'prepare_evaluation': independent_validation.prepare_e2,
                   'run_evaluation': independent_validation.evaluate_e2}
    return actions[action](path)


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
    elif study in ('e1', 'e2'):
        from diverge import validation_protocol
        spec = validation_protocol.load(path)
    elif study == 'e3':
        from diverge import rank_validation
        spec, parent = rank_validation.load(path)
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
        if study in ('e1', 'e2'):
            return final_validation_action(study, action, path, job, spec)
        if study == 'e3':
            return rank_validation.dispatch(spec, parent, path, action, job)
        return mechanistic_action(action, path, job)


def data_action(action, path):
    if action == 'acquire-data':
        from diverge.datasets.acquisition import acquire_bundle
        from diverge.records import project_path, read_yaml
        from diverge.runtime import remote_only

        remote_only()
        profile = read_yaml(project_path(path))
        dataset = profile.get('data', {}).get('dataset')
        if dataset == 'mami':
            from diverge import external, protocol
            from diverge.datasets import mami
            from diverge.records import writer_lock
            spec, _, base = external.load(path)
            with writer_lock(protocol.root(spec)):
                return mami.acquire(base)
        if dataset in ('mirage_news', 'dgm4'):
            from diverge.config import dataset_path, read_config
            from diverge.datasets import releases
            from diverge.records import writer_lock

            base = read_config(path)
            acquire = releases.acquire_mirage if dataset == 'mirage_news' else releases.acquire_dgm4
            with writer_lock(dataset_path(base, base['data']['raw_dir'])):
                return acquire(base)
        return acquire_bundle(profile)
    if action == 'cache-encoders':
        from diverge.cache import cache_benchmark
        return cache_benchmark(path)
    from diverge.config import read_config
    from diverge.datasets.prepare import prepare_benchmark
    base = read_config(path)
    if base['data']['dataset'] == 'mami':
        return run_study('external', 'prepare', path, None)
    if base['data']['dataset'] == 'dgm4':
        raise ValueError('Use data_unzip.py config/dgm4.yaml and tools/diverge.py config/study.yaml e2 audit')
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
