"""Resume already-trained MM-Health models through matching, FP64 and validation."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    from tools.diverge_core.common import project_path, read_yaml
    from diverge_external.matching_runtime import recover
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    job = read_yaml(project_path(parser.parse_args(argv).yaml_file))
    if set(job) != {'action', 'specification', 'expected_registration_sha256'} or job['action'] != 'resume_posttraining':
        raise ValueError('Use the explicit approved-cohort post-training recovery YAML')
    result = recover(job['specification'], job['expected_registration_sha256'])
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
