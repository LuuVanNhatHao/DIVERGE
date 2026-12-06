"""Generate source-bound handoff metadata; no encoders, datasets or approvals."""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
sys.path[:0]=[str(ROOT),str(ROOT/'src')]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file',nargs='?',default='config/diverge_v2_phase_b_mirage_news.yaml')
    args=parser.parse_args(argv)
    os.chdir(ROOT)
    from diverge_v2.config import load,SCHEMA
    from diverge_v2.registry import build_plan,development_arms
    from diverge_v2.provenance import (source_manifest,config_identity,digest,sealed,
        file_hash,write_json,read_csv)
    from diverge_v2.controller import audit
    config_path=Path(args.yaml_file).resolve().relative_to(ROOT).as_posix()
    cfg,base=load(config_path)
    source=source_manifest();receipt_path=ROOT/'docs/verification/diverge_v2_phase_b_local.json'
    receipt=json.loads(receipt_path.read_text(encoding='utf8'))
    same=all(receipt['source'][k]==source[k] for k in ('training_sha256','evaluation_sha256','reporter_sha256','legacy_inventory_sha256'))
    same=same and all(file_hash(ROOT/name)==value for name,value in receipt['test_files'].items())
    ready=(same and receipt['LOCAL_IMPLEMENTATION_READY'] and not receipt['errors'] and not receipt['failures'] and
        receipt['pipeline_optimizer_steps']['total']==3 and receipt['tests_run']>=45)
    if not ready:raise ValueError('Full bounded implementation receipt is missing/stale/failed; run tools/verify_phase_b_local.py')
    local=audit(cfg,base)
    if not local['numerical_files_preserved']:raise ValueError('Protected V1 source differs; inspect the source audit')
    write_json(ROOT/'docs/verification/diverge_v2_phase_b_source.json',source)
    write_json(ROOT/'docs/verification/diverge_v2_phase_b_local_audit.json',
        {k:v for k,v in local.items() if k!='source'})
    proposals={}
    for candidate in ('A6','A7'):
        for b11 in (False,True):
            plan=build_plan(cfg,base,'core',candidate=development_arms(cfg)[candidate],approved_b11=b11,approved_extras=[])
            plan.update(official_test_allowed=False,candidate_is_frozen=False,status='proposed_not_approved')
            proposals[candidate+('_with_proposed_B11' if b11 else '_without_B11')]=plan
    amended=build_plan(cfg,base,'core',candidate=development_arms(cfg)['A7'],approved_b11=True,
        approved_extras=[],core_amendment='exact_a2_reference')
    amended.update(official_test_allowed=False,candidate_is_frozen=False,status='proposed_not_approved')
    proposals['A7_with_B11_and_exact_A2_reference']=amended
    registry=sealed({'kind':'phase_b_registry_proposals','evidence_status':'unapproved_proposals_only',
        'candidate_frozen':False,'researcher_approval':False,'official_test_authorized':False,
        'training_sha256':source['training_sha256'],'config_sha256':config_identity(cfg,base),
        'strict_config_schema':{k:v.split() for k,v in SCHEMA.items()},
        'phase_b_required_fields':list(cfg['phase_b']),'proposals':proposals})
    write_json(ROOT/'docs/DIVERGE_V2_PHASE_B_REGISTRY.json',registry)
    scratch=ROOT/'outputs/phase_b_local_tmp';scratch.mkdir(parents=True,exist_ok=True)
    # Metadata-only empty report: no tensor fixture or optimizer work is repeated.
    from diverge_v2.reporting import report
    with tempfile.TemporaryDirectory(prefix='phase_b_metadata_',dir=scratch) as temporary:
        fixture=copy.deepcopy(cfg);fixture['output_root']=temporary;fixture['protocol_id']='metadata_example'
        plan=copy.deepcopy(proposals['A7_with_B11_and_exact_A2_reference'])
        plan.update(evidence_status='smoke',selection_lock_sha256=None,role_policy=fixture['roles'],
            training_budget=fixture['training'],config_sha256=config_identity(fixture,base),
            numerical_sha256=source['training_sha256'],
            comparison_families={'primary':cfg['statistics']['primary_core_controls']+['B11','B_A2_reference'],
                'matched_controls':['B9','B10'],'coupling':['B11']})
        plan=sealed(plan);result=report(fixture,base,'core',fixture_plan=plan)
        if result['consistency']['measured_test_runs']!=0 or result['consistency']['G7_passed']:
            raise ValueError('Metadata fixture must never qualify experimental evidence')
        destination=ROOT/'docs/verification/diverge_v2_phase_b_report_example'/result['index']['revision']
        destination.mkdir(parents=True,exist_ok=True)
        for path in Path(result['directory']).iterdir():
            if path.is_file():shutil.copyfile(path,destination/path.name)
        write_json(destination/'SMOKE_ONLY.json',{'evidence_status':'smoke_metadata_only','samples':0,
            'optimizer_steps':0,'scientific_results':False,'all_real_metrics':'pending'})
        if len(list(destination.glob('Table_*.csv')))!=12:raise ValueError('Twelve-table fixture incomplete')
        if any(row.get('mean') or row.get('macro_f1') for row in read_csv(destination/'Table_T2.csv')):
            raise ValueError('Pending example contains a fabricated score')
        example_path=destination.relative_to(ROOT).as_posix()
    write_json(ROOT/'docs/verification/diverge_v2_phase_b_report_example/latest.json',{'path':example_path})
    def command(job):return 'python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/'+job+'.yaml'
    gates={
        'G0':{'status':'pending','owner':'researcher_on_Vast_ai','local_source_inventory':'pass',
            'reason':'Historical artifact/source/role full audit is remote; local code inventory and V1 preservation pass',
            'required_environment':['PHASE_A_RESULTS'],
            'next_command':command('audit_phase_a')},
        'G1':{'status':'pass','owner':'coding_agent','receipt':receipt_path.relative_to(ROOT).as_posix(),
            'tests_run':receipt['tests_run'],'passed':receipt['tests_run']-len(receipt['skipped']),
            'skipped':len(receipt['skipped']),'elapsed_seconds':receipt['elapsed_seconds']},
        'G2':{'status':'pending','owner':'researcher_on_Vast_ai','dependencies':['G0'],
            'reason':'24 qualified canonical selection records, both A6/A7 seeds, numerical and membership receipts required',
            'next_commands':[command('prepare_development'),command('audit_membership'),
                command('verify_development_numerics'),command('prepare_selection')],
            'existing_completed_development_next_command':command('prepare_core_65'),
            'exact_registry_storage_continuation':'docs/verification/diverge_v2_phase_b_65_source_transition.json'},
        'G3':{'status':'pending','owner':'researcher','dependencies':['G2'],
            'reason':'No researcher 65-run approval supplied to this implementation handoff; no production selection lock created locally',
            'next_command':command('prepare_core_65')},
        'G4':{'status':'pending','owner':'researcher_on_Vast_ai','dependencies':['G3'],
            'reason':'Actual CUDA/environment, pinned cache, data and cumulative storage preflight',
            'next_command':command('preflight_core_65')},
        'G5':{'status':'pending','owner':'researcher_on_Vast_ai','dependencies':['G3','G4'],
            'reason':'No measured Phase B training performed; fixed bundles/parity/matching required',
            'next_command':command('train_core_65')},
        'G6':{'status':'blocked','owner':'researcher','dependencies':['G2','G3','G4','G5'],
            'reason':'Official inference closed until qualified bundles and explicit researcher authorization',
            'next_command':command('prepare_evaluation')},
        'G7':{'status':'pending','owner':'researcher_on_Vast_ai','dependencies':['G6'],
            'next_commands':[command('report_core'),command('verify_core'),command('export_core')]},
        'G8':{'status':'pending','owner':'researcher','dependencies':['G7'],
            'reason':'Scientific interpretation and architecture decision require actual results; Phase C is separate'},
    }
    handoff=sealed({'kind':'DIVERGE_v2_Phase_B_implementation_handoff','schema_version':1,
        'LOCAL_IMPLEMENTATION_READY':True,'REMOTE_EXPERIMENT_VERIFIED':False,'OFFICIAL_EVALUATION_READY':False,
        'candidate_frozen':False,'B11_approved':False,'optional_extra_controls':[],
        'expected_planned_unique_runs':{'B0_to_B10':55,'with_proposed_B11_if_approved':60,
            'A7_with_B11_and_exact_A2_if_amendment_approved':65},
        'proposed_core_amendment':'exact_a2_reference','reference_arm':'B_A2_reference',
        'development_training_identity_preserved':True,
        'seed_roster':cfg['seeds'],'gates':gates,
        'active_model_config':config_path,'protocol_id':cfg['protocol_id'],
        'job_config_environment':{'PHASE_B_CONFIG':config_path},
        'storage_policy':{'active_resume_states_preserved':True,
            'completed_best_last_retirement_configured':cfg['phase_b']['retention']['delete_resume_states'],
            'retirement_requires_completed_handoffs_reload_parity_and_prospective_training_scope':True,
            'full_inference_state_retained_for_matching_evaluation_diagnostics':True,
            'server_capacity_verified':False},
        'source':{k:source[k] for k in ('git_revision','training_sha256','evaluation_sha256','reporter_sha256','legacy_inventory_sha256')},
        'working_tree_source_included':True,'base_git_commit_alone_is_not_delivery':True,
        'local_test_receipt_sha256':file_hash(receipt_path),
        'full_training_executed':False,'historical_full_audit_executed_this_handoff':False,
        'official_test_inference_executed':False,'pretrained_weights_downloaded':False,
        'local_limits':{'samples_per_fixture':8,'batch_size':2,'optimizer_steps_per_pipeline':3},
        'artifacts':{'runbook':'docs/DIVERGE_V2_PHASE_B_RUNBOOK.md','audit':'docs/DIVERGE_V2_PHASE_B_AUDIT.md',
            'amended_core_runbook':'docs/DIVERGE_V2_PHASE_B_65_RUNBOOK.md',
            'evaluation_source_continuation':'docs/verification/diverge_v2_phase_b_65_source_transition.json',
            'active_model_config':config_path,
            'compact_model_config':'config/diverge_v2_phase_b_compact_mirage_news.yaml',
            'storage_diagnostic':'tools/diverge_v2_storage.py',
            'registry':'docs/DIVERGE_V2_PHASE_B_REGISTRY.json','pending_report_example':example_path,
            'source_inventory':'docs/verification/diverge_v2_phase_b_source.json',
            'source_zip':'outputs/phase_b_delivery/phase_b_source.zip',
            'source_zip_receipt':'outputs/phase_b_delivery/source_delivery.json'},
        'next_action':'On Vast.ai, preserve the completed 24 development runs, preview 65-run storage, export current review metadata, then prepare/review/approve/freeze the amendment before core preflight and training; official inference remains separately authorized'})
    write_json(ROOT/'PHASE_B_HANDOFF.json',handoff)
    # Include the source closure and support files, never datasets, weights,
    # experimental output directories, Git internals or credentials.
    members=[]
    for folder in ('src','tools','scripts','config','tests'):
        members += [p for p in (ROOT/folder).rglob('*') if p.is_file() and
            p.suffix in ('.py','.yaml','.yml','.json') and '__pycache__' not in p.parts and 'approvals' not in p.parts]
    for name in ('README.md','requirements.txt','.gitignore','.gitattributes',
        'DIVERGE_V2_MAJOR_UPDATE.md','DIVERGE_V2_PHASE_B_EXECUTION.md','PHASE_B_HANDOFF.json'):
        members.append(ROOT/name)
    members += list((ROOT/'docs').glob('DIVERGE_V2_*'))
    members += [p for p in (ROOT/'docs/verification').glob('diverge_v2_phase_b_*') if p.is_file()]
    members += [ROOT/'docs/verification'/name for name in ('diverge_v2_preservation.json','diverge_v2_probe_precision_patch.json')]
    members += [p for p in (ROOT/example_path).rglob('*') if p.is_file()]
    members=sorted({p for p in members if p.is_file()})
    inventory={p.relative_to(ROOT).as_posix():file_hash(p) for p in members}
    target=ROOT/'outputs/phase_b_delivery/phase_b_source.zip';target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in members:archive.write(path,path.relative_to(ROOT).as_posix())
        archive.writestr('SOURCE_FILES.json',json.dumps({'files':inventory,'source':handoff['source']},sort_keys=True,indent=2))
    with zipfile.ZipFile(target) as archive:
        import hashlib
        for name,expected in inventory.items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=expected:raise ValueError('Source ZIP byte mismatch: '+name)
    delivery=sealed({'kind':'phase_b_source_delivery','archive':str(target.relative_to(ROOT).as_posix()),
        'archive_sha256':file_hash(target),'bytes':target.stat().st_size,'files':len(inventory),
        'roundtrip_hashes_verified':True,'source':handoff['source'],'contains_datasets_or_weights':False})
    write_json(target.parent/'source_delivery.json',delivery)
    print(json.dumps({'handoff':'PHASE_B_HANDOFF.json','LOCAL_IMPLEMENTATION_READY':True,
        'REMOTE_EXPERIMENT_VERIFIED':False,'source_delivery':delivery},indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
