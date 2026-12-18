"""Metadata-only local verifier. No datasets, real models or experimental execution."""
import argparse
import contextlib
import json
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'tests')]


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    from tools.diverge_core.common import read_yaml, file_hash, digest
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    path = Path(parser.parse_args(argv).yaml_file)
    if not path.is_absolute(): path = ROOT/path
    expected = {'real_dataset_samples': 0, 'pretrained_weights_loaded': False, 'optimizer_steps': 0,
                'scope': 'metadata_only_protocol_preparation'}
    if read_yaml(path) != expected: raise ValueError('Use the exact zero-execution local fixture policy')
    # All historical source/config bytes recorded by the A/B export stay unchanged.
    inventory_path = ROOT/'outputs/geometric_value_AB_results_only/geometric_value_AB_results_only/inventory.json'
    registration_path = inventory_path.parent/'registration.json'
    nested_checked = False
    if inventory_path.exists():
        inventory = json.loads(inventory_path.read_text(encoding='utf-8'))['files']
        parent = {name[len('source/'):]: value for name, value in inventory.items() if name.startswith('source/')}
    else:
        paths = [*ROOT.glob('src/diverge_closure/*.py'), ROOT/'tools/diverge_closure.py',
            ROOT/'config/diverge_closure.yaml', *ROOT.glob('config/diverge_closure_jobs/*.yaml')]
        parent = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths}
    if registration_path.exists():
        from diverge_confirmatory.protocol import _source_files
        registration = json.loads(registration_path.read_text(encoding='utf-8'))
        parent = {**parent, **_source_files(registration['source'])}
        nested_checked = True
    before = {name: file_hash(ROOT/name) for name in parent}
    if before != parent: raise ValueError('Historical source differs from the available A/B inventory')
    folder = ROOT/'docs/verification'; folder.mkdir(parents=True, exist_ok=True)
    log = folder/'diverge_confirmatory_local.txt'; start = time.perf_counter()
    with log.open('w', encoding='utf-8') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromName('test_diverge_confirmatory'))
    log.write_bytes(log.read_bytes().replace(b'\r\n', b'\n'))
    unchanged = before == {name: file_hash(ROOT/name) for name in parent}
    record = {**expected, 'LOCAL_PROTOCOL_PREPARATION_READY': result.wasSuccessful() and unchanged,
        'REMOTE_EXPERIMENT_VERIFIED': False, 'phase_c_execution_authorized': False,
        'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'historical_source_files_checked': len(parent), 'historical_source_unchanged': unchanged,
        'nested_numerical_source_identity_checked': nested_checked,
        'historical_source_sha256': digest(parent), 'elapsed_seconds': time.perf_counter()-start,
        'pending': ['real Vast recipe lock', 'prospective protocol/budget review',
            'MM-Health data membership and leakage audit', 'external execution controller validation',
            'fresh training and separate official test authorization']}
    (folder/'diverge_confirmatory_local.json').write_bytes((json.dumps(record, indent=2)+'\n').encode('utf-8'))
    print(json.dumps(record, indent=2), flush=True)
    if not result.wasSuccessful(): print(log.read_text(encoding='utf-8')[-15000:])
    return 0 if record['LOCAL_PROTOCOL_PREPARATION_READY'] else 1


if __name__ == '__main__': raise SystemExit(main())
