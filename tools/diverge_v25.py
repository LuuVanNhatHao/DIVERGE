"""Usage: python tools/diverge_v25.py config/v25_jobs/<action>.yaml"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]


def dispatch(job):
    from diverge_v25 import protocol as p
    path = job['specification']; action = job['action']
    if action == 'plan': return p.plan(path)
    from diverge_v25 import workflow
    if action == 'status': return workflow.status(path)
    if action == 'bootstrap': return workflow.bootstrap(path)
    from diverge_v25 import data
    if action == 'prepare_data': return data.prepare_raw(path)
    if action == 'approve_data': return data.approve_data(path, job)
    if action == 'release_download': return workflow.release_download(path)
    if action == 'prepare': return workflow.prepare(path)
    if action in ('approve_training', 'approve_access'): return p.approve(path, job, action.removeprefix('approve_'))
    if action == 'preflight': return workflow.preflight(path)
    if action == 'run_all': return workflow.run_all(path)
    if action in ('verify', 'report', 'export'):
        from diverge_v25 import reporting
        return getattr(reporting, action)(path)
    raise ValueError('Unknown V2.5 action: '+str(action))


def main(argv=None):
    from tools.diverge_core.common import project_path, read_yaml, writer_lock
    from diverge_v25 import protocol as p
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file')
    args = parser.parse_args(argv)
    job = read_yaml(project_path(args.yaml_file))
    if 'action' not in job or 'specification' not in job:
        raise ValueError('V2.5 job YAML needs action and specification')
    spec = p.load(job['specification'])
    print('DIVERGE V2.5 | '+job['action'], flush=True)
    if job['action'] in ('plan', 'status'):
        result = dispatch(job)
    else:
        p.remote_only()
        with writer_lock(p.root(spec)):
            result = dispatch(job)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
