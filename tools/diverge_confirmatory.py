"""Prepare the locked PR external protocol; this CLI never trains or scores test data."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    from diverge_confirmatory import protocol as p
    from tools.diverge_core.common import read_yaml, writer_lock
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file')
    job_path = Path(parser.parse_args(argv).yaml_file)
    if not job_path.is_absolute(): job_path = ROOT/job_path
    job = read_yaml(job_path)
    actions = {'plan': p.plan, 'prepare_protocol': p.prepare,
               'verify_protocol': p.verify, 'export_protocol': p.export}
    if set(job) != {'action', 'specification'} or job['action'] not in actions:
        raise ValueError('Use an explicit protocol-preparation job; training/test actions are not supported')
    spec = p.load(job['specification'])
    print('DIVERGE external protocol | '+job['action'], flush=True)
    if job['action'] == 'plan':
        result = p.plan(spec)
    else:
        with writer_lock(p.output(spec)):
            result = actions[job['action']](spec)
    visible = {k: v for k, v in result.items() if k not in ('files', 'source')}
    print(json.dumps(visible, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
