"""Small first-run sidecar tests; no real data, pretrained weights or optimizer updates."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'tests')]
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[name] = '1'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    args = parser.parse_args(argv)
    from tools.diverge_core.common import read_yaml, project_path
    expected = {'synthetic_pairs': 2, 'maximum_batch_size': 2, 'optimizer_steps': 0,
        'real_dataset_samples': 0, 'pretrained_weights_loaded': False}
    if read_yaml(project_path(args.yaml_file)) != expected: raise ValueError('Use the bounded early-run local test YAML')
    from diverge_meme.protocol import source
    from tools.meme_run_test import helper_source
    before, helper_before = source(), helper_source()
    folder = ROOT/'docs/verification'; folder.mkdir(parents=True, exist_ok=True)
    log = folder/'meme_run_test_local.txt'
    with log.open('w', encoding='utf8') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_meme_run_test'))
    log.write_bytes(log.read_bytes().replace(b'\r\n', b'\n'))
    after, helper_after = source(), helper_source()
    ready = result.wasSuccessful() and before == after and helper_before == helper_after
    record = {'LOCAL_IMPLEMENTATION_READY': ready, 'REMOTE_EXPERIMENT_VERIFIED': False,
        **expected, 'tests_run': result.testsRun, 'errors': len(result.errors), 'failures': len(result.failures),
        'tiny_development_numerical_cases': 2, 'cohort_source_unchanged': before == after,
        'cohort_source': after, 'helper_source': helper_after, 'mocked_pipeline_is_remote_evidence': False,
        'real_single_run_test_executed_locally': False,
        'remote_pending': ['complete PR seed-7 bundle qualification', '16 real frozen development reference cases',
            'explicit early-test scope approval', 'clean test_unseen inference and report on Vast']}
    (folder/'meme_run_test_local.json').write_bytes((json.dumps(record, ensure_ascii=False, indent=2)+'\n').encode('utf8'))
    print(json.dumps({k: v for k, v in record.items() if k not in ('cohort_source', 'helper_source')}, indent=2))
    if not ready: print(log.read_text(encoding='utf8')[-16000:])
    return 0 if ready else 1


if __name__ == '__main__': raise SystemExit(main())
