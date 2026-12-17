"""Bounded CPU fixtures for PTS-0. No pretrained encoders or real data."""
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
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('yaml_file');args=parser.parse_args(argv)
    import yaml
    path=Path(args.yaml_file);path=path if path.is_absolute() else ROOT/path
    expected={'synthetic_pairs':2,'view_observations':4,'maximum_batch_size':2,'optimizer_steps':0}
    if yaml.safe_load(path.read_text(encoding='utf-8'))!=expected:raise ValueError('Use the exact bounded PTS local-test YAML')
    from diverge_pts.protocol import source_identity
    before=source_identity();start=time.perf_counter();folder=ROOT/'docs/verification';folder.mkdir(parents=True,exist_ok=True)
    logfile=folder/'diverge_pts_local.txt'
    with logfile.open('w',encoding='utf-8') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('test_diverge_pts'))
    logfile.write_bytes(logfile.read_bytes().replace(b'\r\n',b'\n'));after=source_identity()
    passed=result.wasSuccessful() and before==after
    record={'LOCAL_IMPLEMENTATION_READY':passed,'REMOTE_PTS0_VERIFIED':False,'REMOTE_EXPERIMENT_VERIFIED':False,
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),**expected,
        'real_dataset_samples':0,'pretrained_weights_loaded':False,'source_unchanged':before==after,'source':after,
        'elapsed_seconds':time.perf_counter()-start,'mocked_pipeline_is_remote_evidence':False,
        'remote_pending':['authentic snapshot inventory','15 strict real bundle loads','fixed-panel canonical parity',
                          '50 real policy evaluations','saved raw-output verification'],
        'future_not_authorized':['PTS-1 fresh joint-training pilot','Phase C','architecture freeze']}
    (folder/'diverge_pts_local.json').write_bytes((json.dumps(record,indent=2)+'\n').encode('utf-8'))
    print(json.dumps({k:v for k,v in record.items() if k!='source'},indent=2))
    if not passed:print(logfile.read_text(encoding='utf-8')[-14000:])
    return 0 if passed else 1


if __name__=='__main__':raise SystemExit(main())
