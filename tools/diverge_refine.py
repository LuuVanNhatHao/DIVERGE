"""Python + YAML: read-only historical audit and development-only investigation."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
for name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE'):os.environ[name]='1'
ACTIONS={'plan','audit','numerics','development','matching','report','prepare_recipe','freeze_recipe','investigate'}


def arguments(path):
    import yaml
    path=Path(path);path=path if path.is_absolute() else ROOT/path
    job=yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(job,dict) or job.get('action') not in ACTIONS or not isinstance(job.get('specification'),str):
        raise ValueError('Explicit refinement action and specification YAML required')
    fields={'action','specification'} | ({'accept','request_sha256','researcher','rationale'} if job['action']=='freeze_recipe' else set())
    if set(job)-fields:raise ValueError('Unknown job field; approval fields are only for freeze_recipe')
    return job


def dispatch(job):
    from diverge_refinement import protocol as p
    path=job['specification'];action=job['action']
    spec,study,cfg,base,origin,dest=p.load(path)
    if action=='plan':
        registry=p.policies(spec['solver_steps'])
        return {'source':str(origin),'output':str(dest),'source_report_sha256':spec['source_report_sha256'],
            'policies':registry,'policies_per_bundle':len(registry),'retained_D8_bundles':5,
            'new_training_runs':0,'optimizer_steps':0,'official_test_inference':False,
            'scope':'audit + development investigation; prospective retraining and independent test remain separate'}
    from diverge_direction.protocol import remote_only
    remote_only()
    from diverge_v2.provenance import writer_lock
    from diverge_refinement import workflow as w,development as d
    with writer_lock(dest):
        if action in {'audit','numerics','report','prepare_recipe'}:return getattr(w,action)(path)
        if action=='development':return d.sweep(path)
        if action=='matching':return d.matching(path)
        if action=='freeze_recipe':return w.freeze_recipe(path,job)
        if action=='investigate':
            w.audit(path);w.numerics(path);d.sweep(path);d.matching(path)
            proposal=w.prepare_recipe(path);result=w.report(path)
            return {**result,'recipe_request_sha256':proposal['sha256'],'recipe_request_file':str(dest/'recipe_request.json'),
                    'recipe_approval_yaml':str(dest/'recipe_approval.yaml'),
                    'recipe_automatically_frozen':False}
    raise ValueError('Unknown action')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('yaml_file');args=parser.parse_args(argv)
    job=arguments(args.yaml_file);print('DIVERGE refinement | '+job['action'],flush=True)
    result=dispatch(job)
    shown={k:v for k,v in result.items() if k not in ('files','input_files','execution_source','ranking','rows')}
    print(json.dumps(shown,ensure_ascii=False,indent=2,allow_nan=False),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
