"""Resume CPU preparation without deleting data, roles, approvals or completed runs."""
import argparse
import json
import os
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    from tools.diverge_core.common import read_yaml, project_path, writer_lock, read_sealed
    from diverge_external import protocol as p
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    job = read_yaml(project_path(parser.parse_args(argv).yaml_file))
    if set(job) != {'action', 'specification'} or job['action'] != 'resume_prepare':
        raise ValueError('Use the explicit resume_prepare recovery YAML')
    p.remote_only(); spec = p.load(job['specification']); root = p.output(spec)
    with writer_lock(root):
        p.context(job['specification'])
        path = root/'registration.json'
        if path.exists():
            reg = read_sealed(path); current = p.source()
            if reg['source'] != current:
                from diverge_external.audit_runtime import continuation
                continuation(root, reg, current, create=True)
            p.registered(job['specification'], approved=False)
            template = root/'approve_training.yaml'; consent_path = root/'training_approval.json'
            consent = read_sealed(consent_path) if consent_path.exists() else None
            if consent is not None and (consent['request_sha256'] != reg['sha256'] or consent['approved'] is not True
                    or consent['kind'] != 'mm_health_external_training_consent' or consent['official_test_authorized'] is not False):
                raise ValueError('Existing training consent differs from the recovered registry')
            if not template.exists():
                approval = {'action': 'approve_training', 'specification': job['specification'],
                    'request_sha256': reg['sha256'], 'accept': consent is not None,
                    'researcher': consent['researcher'] if consent else 'luuvannhathao',
                    'rationale': consent['rationale'] if consent else 'Review the recovered fixed 50-model training registry; no official test access.'}
                template.write_bytes(yaml.safe_dump(approval, sort_keys=False).encode('utf-8'))
            result = {'status': 'verified_existing_registration_preserved', 'registration_sha256': reg['sha256'],
                'approval_yaml': str(template), 'training_already_approved': consent is not None, 'training_dispatched': False}
        else:
            result = p.prepare(job['specification'])
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
