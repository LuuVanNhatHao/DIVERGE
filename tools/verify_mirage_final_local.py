"""Bounded local implementation checks, never a substitute for Vast execution."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'tests')]
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'


def main(argv=None):
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    from tools.diverge_core.common import read_yaml,project_path,read_sealed
    from diverge_external.protocol import source
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    settings=read_yaml(project_path(parser.parse_args(argv).yaml_file))
    expected={'synthetic_pairs':2,'maximum_batch_size':2,'optimizer_steps':0,'real_dataset_samples':0,'pretrained_weights_loaded':False}
    if settings!=expected: raise ValueError('Use the bounded two-sample local verifier')
    original=source(); frozen=read_sealed(ROOT/'docs/verification/diverge_external_matching_patch.json')['execution_source']
    if original!=frozen: raise ValueError('The frozen external/native numerical source must remain unchanged')
    parent_lock=ROOT/'outputs/mm_health_protocol_only/mm_health_protocol_only/parent/recipe_lock.json'
    parent_files=None
    if parent_lock.is_file():
        from diverge_confirmatory.protocol import _source_files
        parent_files=len(_source_files(read_sealed(parent_lock)['source']))
    folder=ROOT/'docs/verification'; folder.mkdir(exist_ok=True); log=folder/'diverge_mirage_final_local.txt'; started=time.perf_counter()
    with log.open('w',encoding='utf-8') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_diverge_mirage_final'))
    import test_diverge_external as fixture
    record={**settings,'tests_run':result.testsRun,'errors':len(result.errors),'failures':len(result.failures),
        'actual_optimizer_steps':fixture.ACTUAL_OPTIMIZER_STEPS,'frozen_source_unchanged':source()==original,
        'original_AB_dependency_files_checked_from_available_metadata':parent_files,
        'LOCAL_IMPLEMENTATION_READY':result.wasSuccessful() and source()==original and fixture.ACTUAL_OPTIMIZER_STEPS==0,
        'REMOTE_EXPERIMENT_VERIFIED':False,'real_Mirage_restoration_training_evaluation_executed_locally':False,
        'mocked_25_snapshot_reporting_is_experimental_evidence':False,
        'elapsed_seconds':time.perf_counter()-started,'command':'python tools/verify_mirage_final_local.py config/diverge_mirage_final_local.yaml'}
    (folder/'diverge_mirage_final_local.json').write_bytes((json.dumps(record,indent=2)+'\n').encode('utf-8'))
    log.write_bytes(log.read_bytes().replace(b'\r\n',b'\n'))
    print(json.dumps(record,indent=2),flush=True)
    if not record['LOCAL_IMPLEMENTATION_READY']: print(log.read_text(encoding='utf-8')[-7000:])
    return 0 if record['LOCAL_IMPLEMENTATION_READY'] else 1


if __name__=='__main__': raise SystemExit(main())
