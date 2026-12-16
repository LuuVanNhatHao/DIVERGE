"""Run bounded synthetic verification and emit source-bound local evidence."""
from __future__ import annotations
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'tests')]
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('yaml_file')
    args=parser.parse_args(argv)
    import yaml
    path=Path(args.yaml_file);path=path if path.is_absolute() else ROOT/path
    job=yaml.safe_load(path.read_text(encoding='utf-8'))
    expected={'schema_version':1,'study':'config/diverge_direction_45_study.yaml',
              'maximum_samples':8,'maximum_batch_size':2,'maximum_optimizer_steps':3}
    if job!=expected:raise ValueError('Use the exact bounded local verification configuration')
    import torch
    torch.set_num_threads(1)
    from diverge_direction.protocol import load,extension_source
    from diverge_v2.provenance import file_hash
    study,_,_=load(job['study']);before=extension_source(study)
    scratch=ROOT/'outputs/tmp_direction';scratch.mkdir(parents=True,exist_ok=True);tempfile.tempdir=str(scratch)
    destination=ROOT/'docs/verification';destination.mkdir(parents=True,exist_ok=True)
    log_path=destination/'diverge_direction_local.txt';started=time.perf_counter()
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in
        ('test_diverge_direction','test_diverge_direction_pipeline'))
    with log_path.open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    log_path.write_bytes(log_path.read_bytes().replace(b'\r\n',b'\n').replace(b'\r',b'\n'))
    summaries=[]
    for line in log_path.read_text(encoding='utf-8').splitlines():
        if line.startswith('{"evidence_status":'):
            try:summaries.append(json.loads(line))
            except json.JSONDecodeError:pass
    actual=summaries[-1] if summaries else {}
    after=extension_source(study);unchanged=after==before
    passed=result.wasSuccessful() and unchanged and actual.get('total_optimizer_updates')==3
    record={'kind':'direction_bounded_local_verification','LOCAL_IMPLEMENTATION_READY':passed,
        'REMOTE_EXPERIMENT_VERIFIED':False,'tests_run':result.testsRun,'failures':len(result.failures),
        'errors':len(result.errors),'skipped':len(result.skipped),'elapsed_seconds':time.perf_counter()-started,
        'maximum_fixture_samples':8,'maximum_batch_size':2,'pipeline':actual,
        'source_unchanged_during_tests':unchanged,'source':after,'device':'cpu','torch':torch.__version__,
        'pretrained_weights_loaded':False,'real_dataset_samples':0,'production_curriculum_executed':False,
        'remote_pending':['45 full training runs','real-encoder CUDA execution','complete FP64 archive verification',
                          'five-split evaluation and stress tests','raw metric recomputation and G7 report'],
        'log_sha256':file_hash(log_path),'command':'python tools/verify_direction_local.py config/diverge_direction_local.yaml',
        'test_files':{str(p.relative_to(ROOT)):file_hash(p) for p in (ROOT/'tests').glob('test_diverge_direction*.py')}}
    (destination/'diverge_direction_local.json').write_bytes((json.dumps(record,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps({k:v for k,v in record.items() if k not in ('source','test_files')},indent=2,ensure_ascii=False))
    if not passed:
        print(log_path.read_text(encoding='utf-8')[-12000:])
    return 0 if passed else 1


if __name__=='__main__':raise SystemExit(main())
