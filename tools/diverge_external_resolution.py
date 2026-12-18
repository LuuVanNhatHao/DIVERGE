"""Prepare/approve a strict membership amendment, then reuse the locked external pipeline."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]


def dispatch(job):
    from tools.diverge_core.common import writer_lock
    from diverge_external import protocol as p, resolution as r
    p.remote_only(); action = job['action']; path = job['specification']
    _, _, target = r.specification(path)
    if action in {'plan', 'approve_dataset', 'prepare_qualified'}:
        with writer_lock(p.output(target)):
            if action == 'plan': return r.plan(path)
            if action == 'approve_dataset': return r.approve(path, job)
            r.apply(path)
            return p.prepare(r.specification(path)[0]['target_specification'])
    if action in {'run_training', 'run_evaluation', 'export_results', 'export_summary'}:
        from tools.diverge_external import dispatch as external
        return external({'action': action, 'specification': r.specification(path)[0]['target_specification']})
    raise ValueError('Unsupported membership resolution action')


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    from tools.diverge_core.common import read_yaml, project_path
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    job = read_yaml(project_path(parser.parse_args(argv).yaml_file)); keys = {'action', 'specification'}
    if job.get('action') == 'approve_dataset': keys |= {'request_sha256', 'accept', 'researcher', 'rationale'}
    if set(job) != keys: raise ValueError('Use a complete explicit resolution job YAML')
    result = dispatch(job)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
