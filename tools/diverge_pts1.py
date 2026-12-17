"""Python + YAML entry point for the paired PTS-1 stabilization pilot."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
ACTIONS = {'plan', 'prepare', 'approve', 'preflight', 'train', 'evaluate', 'verify', 'report', 'export', 'run_all'}


def arguments(path):
    import yaml
    path = Path(path); path = path if path.is_absolute() else ROOT/path
    job = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(job, dict) or job.get('action') not in ACTIONS:
        raise ValueError('Supported PTS-1 action and specification YAML required')
    keys = {'action', 'specification'}
    if job['action'] == 'approve':
        keys |= {'registration_sha256', 'accept', 'researcher', 'rationale'}
    if set(job) != keys or not isinstance(job['specification'], str):
        raise ValueError('Unknown or incomplete PTS-1 job fields')
    return job


def dispatch(job):
    from diverge_pts1 import protocol as p
    spec, cfg, base, variant = p.load(job['specification'])
    action = job['action']
    if action == 'plan':
        planned = p.plan(spec, cfg, base, variant)
        return {'kind': planned['kind'], 'shared_warmups': 2, 'joint_continuations': 4,
            'snapshots': 6, 'seeds': spec['seeds'], 'runs': planned['runs'],
            'output_root': str(p.root_of(cfg)), 'full_training_copies': False,
            'new_training_dispatched': False, 'official_test_opened': False,
            'phase_c_authorized': False}
    p.remote_only()
    # Set before environment probes can initialize CUDA.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = base['training']['cublas_workspace_config']
    from diverge_v2.provenance import writer_lock
    from diverge_pts1 import workflow as w, training as t, evaluation as e, reporting as r
    with writer_lock(p.root_of(cfg)):
        if action == 'prepare':
            return p.prepare(job['specification'])
        if action == 'approve':
            return p.approve(job['specification'], job)
        if action == 'preflight':
            return w.preflight(job['specification'])
        if action == 'train':
            return t.train(job['specification'])
        if action == 'evaluate':
            return e.evaluate(job['specification'])
        if action in ['verify', 'report', 'export']:
            return getattr(r, action)(job['specification'])
        if action == 'run_all':
            w.preflight(job['specification'])
            t.train(job['specification'])
            e.evaluate(job['specification'])
            r.verify(job['specification'])
            return r.export(job['specification'])
    raise ValueError('Unsupported PTS-1 action')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file'); args = parser.parse_args(argv)
    job = arguments(args.yaml_file)
    print('DIVERGE PTS-1 | '+job['action'], flush=True)
    result = dispatch(job)
    print(json.dumps({k: v for k, v in result.items() if k not in ['files', 'environment', 'execution_source', 'encoder_cache']},
        indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
