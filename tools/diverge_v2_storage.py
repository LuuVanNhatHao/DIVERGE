"""Read-only disk budget comparison: python tools/diverge_v2_storage.py config.yaml."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]


def report(path):
    from diverge_v2.config import load
    from diverge_v2.registry import build_plan
    from diverge_v2.phase_b_retention import estimate_storage_layout,storage_plan
    from diverge_v2.provenance import root_of,read_sealed
    cfg,base=load(path)
    if 'phase_b' not in cfg:raise ValueError('Use a Phase B model YAML')
    plan=build_plan(cfg,base,'development')
    layout=estimate_storage_layout(cfg,base,plan)
    current=storage_plan(cfg,plan,layout=layout)
    compact=copy.deepcopy(cfg);compact['phase_b']['retention']['delete_resume_states']=True
    preview=storage_plan(compact,plan,layout=layout)
    def summary(value):
        keys=('status','remaining_runs','estimate_source','free_bytes','required_free_bytes','shortfall_bytes',
            'working_set_bytes','future_retained_bytes','per_stage_checkpoint_bytes','per_inference_bundle_bytes',
            'configured_reserve_bytes','default_is_nondestructive')
        result={k:value[k] for k in keys}
        result.update(free_GiB=value['free_bytes']/2**30,required_GiB=value['required_free_bytes']/2**30,
            shortfall_GiB=value['shortfall_bytes']/2**30)
        return result
    result={'kind':'phase_b_storage_diagnostic','protocol_id':cfg['protocol_id'],'starts_training':False,
        'deletes_files':False,'changes_retention_policy':False,'configured_policy':summary(current),
        'compact_policy_preview':summary(preview),'compact_preview_is_approval':False,
        'estimator_status':layout['status'],'estimator_failure':layout.get('reason'),
        'next_step':'Choose the separate compact profile before approvals; do not edit an existing plan/lock'}
    marker=root_of(cfg)/'development/preflight.json'
    if marker.is_file():
        previous=read_sealed(marker)
        result['saved_preflight_status']=previous['status']
        result['saved_storage_budget']=previous.get('phase_b_storage')
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('yaml_file')
    args=parser.parse_args(argv)
    print(json.dumps(report(args.yaml_file),ensure_ascii=False,indent=2,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
