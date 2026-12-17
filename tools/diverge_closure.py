"""Python + YAML commands for final readout audit A and controlled contrasts B."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
ACTIONS = {'plan', 'run_A', 'prepare_B', 'approve_training', 'preflight_B', 'train_B',
           'evaluate_B', 'verify_B', 'report_B', 'run_B', 'prepare_recipe', 'freeze_recipe', 'export_AB'}


def arguments(path):
    import yaml
    path = Path(path); path = path if path.is_absolute() else ROOT/path
    job = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(job, dict) or job.get('action') not in ACTIONS:
        raise ValueError('Supported A/B action and specification YAML required')
    keys = {'action', 'specification'}
    if job['action'] in ('approve_training', 'freeze_recipe'):
        keys |= {'request_sha256', 'accept', 'researcher', 'rationale'}
    if job['action'] == 'freeze_recipe': keys.add('candidate')
    if set(job) != keys or not isinstance(job['specification'], str):
        raise ValueError('Unknown/incomplete A/B job keys')
    return job


def dispatch(job):
    from diverge_closure import protocol as p
    spec, cfg, base, native = p.load(job['specification']); action = job['action']
    if action == 'plan':
        return {'A_new_training_runs': 0, 'A_existing_snapshots': 6,
            'B_registered_models': 25, 'B_source_PR_reuses_required': 2, 'B_fresh_runs': 23,
            'B_arms': spec['arms'], 'B_seeds': spec['seeds'], 'contrasts': p.CONTRASTS,
            'output_root': str(p.root_of(cfg)), 'new_training_dispatched': False,
            'official_test_opened': False, 'phase_c_authorized': False}
    p.parent.remote_only()
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = base['training']['cublas_workspace_config']
    from diverge_closure import audit as a, training as t, evaluation as e, reporting as r
    from diverge_v2.provenance import writer_lock
    with writer_lock(p.root_of(cfg)):
        if action == 'run_A':
            a.run(job['specification']); return r.export(job['specification'], audit_only=True)
        if action == 'prepare_B': return p.prepare(job['specification'])
        if action == 'approve_training': return p.approve_training(job['specification'], job)
        if action == 'preflight_B': return t.preflight(job['specification'])
        if action == 'train_B': return t.train(job['specification'])
        if action == 'evaluate_B': return e.evaluate(job['specification'])
        if action == 'verify_B': return r.verify(job['specification'])
        if action == 'report_B': return r.report(job['specification'])
        if action == 'prepare_recipe': return r.prepare_recipe(job['specification'])
        if action == 'freeze_recipe': return r.freeze_recipe(job['specification'], job)
        if action == 'export_AB': return r.export(job['specification'])
        if action == 'run_B':
            t.preflight(job['specification']); t.train(job['specification']); e.evaluate(job['specification'])
            return r.export(job['specification'])
    raise ValueError('Unsupported A/B dispatch')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    job = arguments(parser.parse_args(argv).yaml_file)
    print('DIVERGE closure A/B | '+job['action'], flush=True)
    result = dispatch(job)
    print(json.dumps({k: v for k, v in result.items() if k not in ['files', 'source', 'environment', 'encoder_cache']},
        indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
