"""YAML-only controller for two small external benchmark studies."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]


def dispatch(job):
    from diverge_meme import protocol as p
    if job.get('action') == 'approve': return p.approve(job)
    if set(job) != {'action', 'specification'}:
        raise ValueError('Job requires exactly action and specification')
    action, path = job['action'], job['specification']
    if action == 'plan': return p.plan(path)
    if action == 'prepare': return p.register(path)
    from diverge_meme import training as t, evaluation as e, reporting as r
    if action == 'run_training':
        t.preflight(path); t.train(path); t.verify_training(path); e.numerics(path)
        return e.prepare_evaluation(path)
    if action == 'run_evaluation':
        e.evaluate(path); r.report(path); result = r.export_results(path); r.retire_controls(path)
        return result
    calls = {'preflight': t.preflight, 'train': t.train, 'verify_training': t.verify_training,
        'numerics': e.numerics, 'prepare_evaluation': e.prepare_evaluation, 'evaluate': e.evaluate,
        'report': r.report, 'export': r.export_results, 'retire_controls': r.retire_controls}
    if action not in calls: raise ValueError('Unknown external action: '+str(action))
    return calls[action](path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    args = parser.parse_args(argv)
    from tools.diverge_core.common import read_yaml, project_path, writer_lock
    from diverge_meme import protocol as p
    job = read_yaml(project_path(args.yaml_file))
    spec = p.load(job['specification'])
    print('DIVERGE small external | '+spec['dataset']+' | '+job['action'], flush=True)
    if job['action'] == 'plan': result = dispatch(job)
    else:
        p.remote_only()
        with writer_lock(p.output(spec)): result = dispatch(job)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
