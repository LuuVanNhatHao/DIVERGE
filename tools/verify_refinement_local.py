"""Bounded synthetic verification of the additive post-study workflow."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'tests')]
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('yaml_file');args=parser.parse_args(argv)
    import yaml
    path=Path(args.yaml_file);path=path if path.is_absolute() else ROOT/path
    if yaml.safe_load(path.read_text(encoding='utf-8'))!={'maximum_samples':2,'maximum_batch_size':2,'optimizer_steps':0}:
        raise ValueError('Use the bounded two-pair/zero-optimizer verification YAML')
    from diverge_refinement.protocol import source_identity
    before=source_identity({});started=time.perf_counter()
    folder=ROOT/'docs/verification';folder.mkdir(parents=True,exist_ok=True)
    log=folder/'diverge_refinement_local.txt'
    with log.open('w',encoding='utf-8') as stream:
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_diverge_refinement'))
    log.write_bytes(log.read_bytes().replace(b'\r\n',b'\n'))
    after=source_identity({});passed=result.wasSuccessful() and before==after
    record={'LOCAL_IMPLEMENTATION_READY':passed,'REMOTE_EXPERIMENT_VERIFIED':False,
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'synthetic_pair_count':2,'maximum_batch_size':2,'optimizer_steps':0,'real_dataset_samples':0,
        'pretrained_weights_loaded':False,'source_unchanged_during_tests':before==after,'execution_source':after,
        'elapsed_seconds':time.perf_counter()-started,
        'remote_pending':['210 authentic frozen archives and numerical reference replay','real CUDA development sweep',
                          'strict matching on retained control bundles','fresh retraining of any selected recipe','independent confirmation']}
    (folder/'diverge_refinement_local.json').write_bytes((json.dumps(record,indent=2)+'\n').encode('utf-8'))
    print(json.dumps({k:v for k,v in record.items() if k!='execution_source'},indent=2))
    if not passed:print(log.read_text(encoding='utf-8'))
    return 0 if passed else 1


if __name__=='__main__':raise SystemExit(main())
