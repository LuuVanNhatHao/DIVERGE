"""Usage: python tools/diverge_v3.py config/v3_jobs/<action>.yaml"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]


def main(argv=None):
    from diverge_v3 import protocol
    from diverge_v25.protocol import remote_only
    from tools.diverge_core.common import project_path, read_yaml, writer_lock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file')
    args = parser.parse_args(argv)
    job = read_yaml(project_path(args.yaml_file))
    action = job.get('action')
    if action not in ('plan', 'status', 'prepare', 'approve', 'run_all', 'verify'):
        raise ValueError('Unknown V3 pilot action')
    spec, parent = protocol.load(job['specification'])
    print('DIVERGE V3 pilot | '+action, flush=True)
    if action == 'plan':
        result = protocol.plan(spec, parent)
    elif action == 'status':
        result = protocol.status(spec, parent)
    else:
        remote_only()
        with writer_lock(protocol.root(spec)):
            if action == 'prepare':
                result = protocol.prepare(spec, parent, job['specification'])
            elif action == 'approve':
                result = protocol.approve(spec, parent, job)
            else:
                from diverge_v3 import workflow
                parent_reg, reg = protocol.approved_registration(spec, parent)
                result = (workflow.run_all(spec, parent, parent_reg, reg) if action == 'run_all'
                          else workflow.verify(spec, reg))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
