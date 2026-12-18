"""Vast-only locked MM-Health execution, using Python + job YAML commands."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
ACTIONS = {'plan', 'prepare', 'approve_training', 'preflight', 'train', 'verify_training',
    'fit_development', 'verify_numerics', 'diagnose_validation', 'prepare_evaluation',
    'approve_evaluation', 'evaluate', 'verify', 'bootstrap', 'report', 'export_results',
    'export_summary', 'retire_controls', 'run_training', 'run_evaluation'}


def arguments(path):
    from tools.diverge_core.common import read_yaml, project_path
    job = read_yaml(project_path(path)); keys = {'action', 'specification'}
    if job.get('action') in ('approve_training', 'approve_evaluation'):
        keys |= {'request_sha256', 'accept', 'researcher', 'rationale'}
    if (set(job) != keys or job['action'] not in ACTIONS or not isinstance(job['specification'], str)):
        raise ValueError('Use an explicit external job; unknown/incomplete action keys rejected')
    return job


def dispatch(job):
    from diverge_external import protocol as p
    spec = p.load(job['specification']); action = job['action']; path = job['specification']
    if action == 'plan': return p.plan(spec)
    p.remote_only()
    from tools.diverge_core.common import writer_lock
    from diverge_external import training as t, evaluation as e, numerics as n, reporting as r
    with writer_lock(p.output(spec)):
        if action == 'prepare': return p.prepare(path)
        if action == 'approve_training': return p.approve_training(path, job)
        if action == 'preflight': return t.preflight(path)
        if action == 'train': return t.train(path)
        if action == 'verify_training': return t.verify_training(path)
        if action == 'fit_development': return e.phase(path, 'development')
        if action == 'verify_numerics': return n.verify(path)
        if action == 'diagnose_validation':
            e.phase(path, 'validation_audit'); return e.phase(path, 'validation')
        if action == 'prepare_evaluation': return r.prepare_evaluation(path)
        if action == 'approve_evaluation': return r.approve_evaluation(path, job)
        if action == 'evaluate': return e.phase(path, 'test')
        if action == 'verify': return r.verify(path)
        if action == 'bootstrap': return r.bootstrap(path)
        if action == 'report': return r.report(path)
        if action == 'export_results': return r.export(path)
        if action == 'export_summary': return r.export(path, summary_only=True)
        if action == 'retire_controls': return r.retire_controls(path)
        if action == 'run_training':
            t.preflight(path); t.train(path); t.verify_training(path)
            e.phase(path, 'development'); n.verify(path)
            e.phase(path, 'validation_audit'); e.phase(path, 'validation')
            return r.prepare_evaluation(path)
        if action == 'run_evaluation':
            e.phase(path, 'test'); r.verify(path); r.bootstrap(path); r.report(path)
            full = r.export(path); summary = r.export(path, summary_only=True)
            return {'full_results': full, 'summary_results': summary}
    raise ValueError('Unsupported external action')


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    job = arguments(parser.parse_args(argv).yaml_file)
    print('DIVERGE MM-Health | '+job['action'], flush=True)
    result = dispatch(job)
    print(json.dumps({k: v for k, v in result.items() if k not in ('files', 'source', 'models', 'results')},
                     ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
