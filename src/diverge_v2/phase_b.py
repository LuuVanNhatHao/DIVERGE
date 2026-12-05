"""Phase B research gates, explicit approvals and the bounded execution registry.

This orchestrator reuses V2 models and curricula. It never chooses a candidate
or authorizes official data on behalf of the researcher.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path
import numpy as np

from .provenance import (ROOT,root_of,digest,sealed,read_sealed,write_json,write_immutable,
                         write_csv,file_hash,verify_files,config_identity,bound_source,source_manifest)
from .registry import development_arms,build_plan,register


def _path(value):
    path=Path(value)
    return path if path.is_absolute() else ROOT/path


def _request(cfg,base,kind,scope):
    body=sealed({'schema_version':1,'kind':kind,'protocol_id':cfg['protocol_id'],
        'config_sha256':config_identity(cfg,base),'training_sha256':bound_source(cfg)['numerical_sha256'],
        'scope':scope,'official_test_opened':False,'automatic_approval':False})
    path=root_of(cfg)/'approval_requests'/(kind+'_'+body['sha256']+'.json')
    write_immutable(path,body)
    template={'schema_version':1,'kind':kind,'approved':False,'researcher':'','rationale':'',
              'request_sha256':body['sha256']}
    template_path=path.with_name(path.stem+'_response_template.json')
    if not template_path.exists():write_json(template_path,template)
    return {'request':body,'request_file':str(path),'response_template':str(template_path)}


def approved(cfg,base,kind,path=None):
    configured={'development':'development_approval','selection':'selection_approval','evaluation':'evaluation_approval'}[kind]
    location=_path(path or cfg['phase_b'][configured])
    if not location.is_file():raise ValueError(f'Explicit researcher {kind} approval is missing: {location}')
    response=json.loads(location.read_text(encoding='utf8'))
    expected={'schema_version','kind','approved','researcher','rationale','request_sha256'}
    if set(response)!=expected or response['schema_version']!=1 or response['kind']!=kind or response['approved'] is not True:
        raise ValueError('Approval must explicitly accept one sealed request; templates are not approvals')
    if not str(response['researcher']).strip() or not str(response['rationale']).strip():raise ValueError('Researcher identity and prospective rationale are required')
    request=read_sealed(root_of(cfg)/'approval_requests'/(kind+'_'+response['request_sha256']+'.json'))
    if request['kind']!=kind or request['config_sha256']!=config_identity(cfg,base) or request['training_sha256']!=bound_source(cfg)['numerical_sha256']:
        raise ValueError('Approval request source/configuration differs from current protocol')
    receipt=sealed({'request':request,'response':response,'response_file_sha256':file_hash(location)})
    write_immutable(root_of(cfg)/'approvals'/(kind+'_'+receipt['sha256']+'.json'),receipt)
    return receipt


def record_approval(cfg,base,request_path,researcher,rationale,accept):
    if not accept or not request_path or not researcher or not rationale:
        raise ValueError('Approval requires --request, --researcher, --rationale and explicit --accept')
    request=read_sealed(_path(request_path));kind=request['kind']
    if kind not in ('development','selection','evaluation'):raise ValueError('Unknown researcher approval kind')
    if request['config_sha256']!=config_identity(cfg,base) or request['training_sha256']!=bound_source(cfg)['numerical_sha256']:
        raise ValueError('Requested approval source/config differs')
    canonical=root_of(cfg)/'approval_requests'/(kind+'_'+request['sha256']+'.json')
    if read_sealed(canonical)!=request:raise ValueError('Approval request is not the registered immutable proposal')
    response={'schema_version':1,'kind':kind,'approved':True,'researcher':researcher,'rationale':rationale,
              'request_sha256':request['sha256']}
    destination=root_of(cfg)/'approval_responses'/(kind+'_'+request['sha256']+'.json')
    if destination.exists() and json.loads(destination.read_text(encoding='utf8'))!=response:raise ValueError('Researcher response is immutable')
    write_json(destination,response)
    receipt=approved(cfg,base,kind,destination)
    return {'approval_file':str(destination),'approval_receipt_sha256':receipt['sha256'],
            'candidate_automatically_frozen':False,'official_test_opened':False}


def prepare_development(cfg,base,run_ids=None):
    plan=register(cfg,base,'development')
    eligible={r['run_id']:r for r in plan['runs']}
    selected=list(run_ids) if run_ids else [r['run_id'] for r in plan['runs'] if r['variant']['kind']=='geometry']
    if len(set(selected))!=len(selected) or not selected or set(selected)-eligible.keys():raise ValueError('Explicit recovery IDs must belong to the 24-run development plan')
    return _request(cfg,base,'development',{'run_ids':selected,'action':'fresh_researcher_training',
        'plan_sha256':plan['sha256'],'numerical_repair':'literal_CE_target_mass_gradient_and_Hessian',
        'impact':'training_numerical','historical_namespace_read_only':cfg['phase_b']['historical_results'],
        'historical_runs_substituted':False,'official_test_authorized':False,
        'retention':cfg['phase_b']['retention'],
        'non_geometry_recovery':'authentic source-bound replay or separately approved rerun still required',
        'automatic_dispatch':False})


def preview(cfg,base,candidate=None):
    selected=candidate or 'A7'
    if selected not in ('A6','A7'):raise ValueError('Phase B preview is scoped to A6/A7; another candidate requires an explicit protocol amendment')
    plan=build_plan(cfg,base,'core',candidate=development_arms(cfg)[selected],
                    approved_b11=cfg['phase_b']['propose_b11'],approved_extras=cfg['phase_b']['extra_controls'])
    record=sealed({**plan,'status':'proposed_pending_researcher_selection','candidate_proposal':selected,
        'candidate_is_frozen':False,'b11_is_approved':False,'automatic_training':False,'official_test_allowed':False,
        'config_sha256':config_identity(cfg,base),'source':{k:v for k,v in source_manifest().items() if not k.endswith('files')}})
    root=root_of(cfg)/'registry_previews'/record['sha256']
    write_immutable(root/'registry.json',record)
    write_csv(root/'registry.csv',[{'arm':k,'variant':v,'seeds':plan['seed_roster'],
        'alias_of':plan['aliases'].get(k),'status':'proposed_not_approved'} for k,v in plan['arms'].items()])
    return {'directory':str(root),'plan':record}


def qualify_run(root,plan,item,*,measured=True):
    root=Path(root);receipt=read_sealed(root/'completion.json');verify_files(root,receipt['files'])
    if (receipt['binding']['plan_sha256']!=plan['sha256'] or receipt['binding']['run_id']!=item['run_id'] or
        receipt['binding']['variant_sha256']!=item['numerical_recipe_sha256'] or receipt['binding']['seed']!=item['seed'] or
        receipt['binding']['config_sha256']!=plan['config_sha256'] or
        receipt['binding']['numerical_sha256']!=plan['numerical_sha256'] or receipt['binding']['phase']!=plan['phase']):
        raise ValueError('Phase B run identity differs from immutable registry')
    if measured and receipt['evidence_status']!='measured':raise ValueError('Smoke evidence cannot qualify a scientific gate')
    if measured:
        if (item['variant']['transfer']=='directed' and item['variant']['kind'] in ('geometry','direct_logit','metric_gate') and
            not receipt['qualified_transfer']):
            raise ValueError('Directed-transfer recipe has unqualified CAR/utility calibration; fallback is not the registered method')
        roles=read_sealed(root.parent.parent/'data_roles.json')
        if receipt['binding']['roles_sha256']!=roles['sha256']:raise ValueError('Run role identity differs from the protocol')
    if item['variant']['kind'] in ('direct_logit','metric_gate') and measured:
        matching=read_sealed(root/'matching/matching.json')
        if matching['completion_sha256']!=receipt['sha256'] or matching.get('matching_source_sha256')!=source_manifest()['evaluation_sha256']:
            raise ValueError('Control development matching is missing or belongs to another source/snapshot')
        reference_arm='A6' if item['phase']=='development' else 'B8'
        reference_arm=plan['aliases'].get(reference_arm,reference_arm)
        reference=root.parent/(reference_arm+f'__seed_{item["seed"]}')
        target=read_sealed(reference/'completion.json');verify_files(reference,target['files'])
        if any(target['binding'][k]!=receipt['binding'][k] for k in ('plan_sha256','roles_sha256','seed','numerical_sha256')):
            raise ValueError('Matching reference seed/source/roles/plan differs')
        if matching['reference_sha256']!=digest(json.loads((reference/'diagnostics/development_reference.json').read_text(encoding='utf8'))):
            raise ValueError('Matching reference snapshot differs')
    for name in ('prediction_parity.json','diagnostic_prediction_parity.json'):
        parity=read_sealed(root/name)
        if parity['status']!='passed' or parity['decision_disagreements']!=0:raise ValueError('Canonical parity not qualified')
    bundle=read_sealed(root/'evaluation_bundle.json')
    if bundle['binding']!=receipt['binding'] or bundle['threshold']!=receipt['threshold']:raise ValueError('Bundle and training selection differ')
    from .phase_b_retention import available_bundle
    path=available_bundle(root)
    if file_hash(path)!=bundle['bundle_file_sha256']:raise ValueError('Qualified inference bundle unavailable or changed')
    return receipt


def remote_development_gates(cfg,base,plan):
    """Small receipt checks; missing remote execution never blocks code delivery."""
    root=root_of(cfg);gates={}
    for name,filename in (('membership','membership_audit'),('numerics','numerical_verification')):
        try:
            pointer=json.loads((root/filename/'latest.json').read_text(encoding='utf8'))
            from .provenance import regular_path
            record=read_sealed(regular_path(root/pointer['path'],root))
            if record['source_sha256']!=source_manifest()['evaluation_sha256'] or record['config_sha256']!=config_identity(cfg,base):
                raise ValueError('Remote verification source/config differs')
            if record['roles_sha256']!=read_sealed(root/'data_roles.json')['sha256']:raise ValueError('Remote role identity differs')
            if name=='membership':
                if record['status']!='passed_with_coverage_limitations' or record['material_overlap_count'] or record['cross_role_group_count']:
                    raise ValueError('Material membership overlap requires a new researcher-reviewed protocol')
                inputs=record['input_files']
            else:
                required={r['run_id'] for r in plan['runs'] if r['variant']['kind']=='geometry'}
                if (record['derivative_failures'] or not record['cases'] or not record['current_development_evidence'] or
                    record['phase']!='development' or not required<=set(record['covered_run_ids'])):
                    raise ValueError('Current development derivative coverage incomplete or failed')
                inputs={str(Path(record['input_root'])/k):v for k,v in record['input_files'].items()}
            if any(file_hash(Path(p))!=value for p,value in inputs.items()):raise ValueError('Remote verification inputs changed')
            gates[name]={'status':'pass','receipt_sha256':record['sha256'],
                'reference_failures_scope':'unqualified references limit reference-based claims; derivative failures block freeze' if name=='numerics' else 'bounded near-duplicate and source-ID limitations remain'}
        except FileNotFoundError as error:gates[name]={'status':'pending','owner':'researcher_on_Vast_ai','reason':str(error)}
        except (ValueError,KeyError) as error:gates[name]={'status':'fail','owner':'researcher_on_Vast_ai','reason':str(error)}
    return gates


def prepare_selection(cfg,base,candidate=None):
    plan=register(cfg,base,'development');root=root_of(cfg);rows=[]
    for item in plan['runs']:
        run=root/'development'/item['run_id']
        row={'run_id':item['run_id'],'arm':item['arm'],'seed':item['seed'],'status':'blocked_missing_canonical_evidence',
             'historical_reuse':False,'selection_qualified':False}
        if (run/'completion.json').is_file():
            completion=qualify_run(run,plan,item)
            selected=json.loads((run/'selected_development.json').read_text(encoding='utf8'))
            row.update(status='canonical_training_complete',selection_qualified=True,**selected['score'],
                completion_sha256=completion['sha256'],qualified_transfer=completion['qualified_transfer'])
        elif (root/'historical_replays'/item['run_id']/'latest.json').is_file():
            locator=json.loads((root/'historical_replays'/item['run_id']/'latest.json').read_text(encoding='utf8'))
            replay=read_sealed(root/locator['path']);roles=read_sealed(root/'data_roles.json')
            if replay['selection_qualified'] and item['variant']['kind']!='geometry':
                if (replay['roles_sha256']!=roles['sha256'] or replay['variant_sha256']!=item['numerical_recipe_sha256'] or
                    replay['replay_source_sha256']!=source_manifest()['evaluation_sha256']):
                    raise ValueError('Replayed historical development control source/roles/variant differs')
                row.update(status='qualified_replayed_historical_control',selection_qualified=True,historical_reuse=True,
                    **replay['score'],completion_sha256=replay['historical_completion_sha256'],
                    qualified_transfer=replay['qualified_transfer'],replay_sha256=replay['sha256'])
        rows.append(row)
    summaries=[]
    for arm in plan['arms']:
        samples=[r for r in rows if r['arm']==arm and r['selection_qualified']]
        per_view={view:float(np.mean([r['views'][view]['macro_f1'] for r in samples])) for view in cfg['selection']['views']} if samples else {}
        summaries.append({'arm':arm,'complete':len(samples)==len(plan['seed_roster']),
            'mean_macro_f1':float(np.mean([r['mean_macro_f1'] for r in samples])) if samples else None,
            'worst_view_macro_f1':min(per_view.values()) if samples else None,'per_view_seed_means':per_view,
            'paired_seeds':[r['seed'] for r in samples],'all_transfer_qualified':bool(samples) and all(r['qualified_transfer'] for r in samples),
            'completion_sha256':[r['completion_sha256'] for r in samples]})
    complete=[r for r in summaries if r['complete'] and r['arm'] in cfg['selection']['eligible_arms']]
    recommendation=None;tol=cfg['selection']['tie_tolerance']
    if complete:
        maximum=max(r['mean_macro_f1'] for r in complete);tied=[r for r in complete if r['mean_macro_f1']>=maximum-tol]
        worst=max(r['worst_view_macro_f1'] for r in tied);tied=[r for r in tied if r['worst_view_macro_f1']>=worst-tol]
        recommendation=min(tied,key=lambda r:(cfg['solver']['steps'] if plan['arms'][r['arm']]['kind']=='geometry' else 0,r['arm']))['arm']
    remote_gates=remote_development_gates(cfg,base,plan)
    report=sealed({'kind':'phase_b_canonical_selection_evidence','plan_sha256':plan['sha256'],'rows':rows,
        'summaries':summaries,'recommendation':recommendation,'automatic_freeze':False,
        'G2_passed':all(r['selection_qualified'] for r in rows) and all(g['status']=='pass' for g in remote_gates.values()),
        'remote_verification_gates':remote_gates,'official_test_opened':False,
        'historical_scores_are_separate':True,'selection_policy':cfg['selection']})
    output=root/'selection_evidence'/report['sha256'];write_immutable(output/'selection_evidence.json',report)
    write_csv(output/'selection_evidence.csv',summaries)
    result={'directory':str(output),'evidence':report}
    if candidate is not None:
        if candidate not in ('A6','A7'):raise ValueError('A new principal architecture requires a separate prospective amendment')
        preview_plan=preview(cfg,base,candidate)['plan']
        primary=list(cfg['statistics']['primary_core_controls'])
        if cfg['phase_b']['propose_b11']:primary.append('B11')
        result['approval']=_request(cfg,base,'selection',{'candidate':candidate,'selected_variant':plan['arms'][candidate],
            'evidence_sha256':report['sha256'],'G2_passed':report['G2_passed'],'recommendation':recommendation,
            'b11_approved':cfg['phase_b']['propose_b11'],'approved_extra_controls':cfg['phase_b']['extra_controls'],
            'comparison_families':{'primary':primary,'matched_controls':['B9','B10'],'coupling':['B11'] if cfg['phase_b']['propose_b11'] else []},
            'seed_roster':cfg['seeds'],'proposed_run_count':preview_plan['run_count'],
            'retention':cfg['phase_b']['retention'],'official_test_authorized':False,
            'training_authorized_after_preflight':True,'selection_is_exploratory':True})
    return result


def freeze(cfg,base,candidate,approval=None):
    consent=approved(cfg,base,'selection',approval);scope=consent['request']['scope']
    evidence=prepare_selection(cfg,base)['evidence']
    if not evidence['G2_passed'] or not scope['G2_passed'] or scope['evidence_sha256']!=evidence['sha256']:
        raise ValueError('G2 unresolved: candidate selection needs complete canonical, source-bound development evidence')
    if candidate!=scope['candidate']:raise ValueError('Candidate differs from the explicit researcher approval')
    chosen=next(r for r in evidence['summaries'] if r['arm']==candidate)
    if not chosen['all_transfer_qualified']:raise ValueError('CAR/utility calibration for selected candidate is unqualified')
    settings={name:cfg[name] for name in ('geometry','evidence','transfer','dynamic','solver','reference','calibration','degradation')}
    settings['training']={k:v for k,v in cfg['training'].items() if k!='runtime_overrides'}
    roles=read_sealed(root_of(cfg)/'data_roles.json')
    record=sealed({'mechanism':'diverge_v2','status':'researcher_frozen_from_development','candidate':candidate,
        'selected_variant':scope['selected_variant'],'recipe_settings':settings,'roles_sha256':roles['sha256'],
        'numerical_sha256':bound_source(cfg)['numerical_sha256'],'source_inventory':source_manifest(),
        'config_sha256':config_identity(cfg,base),'development_summary_sha256':evidence['sha256'],
        'development_completion_sha256':chosen['completion_sha256'],'approval_sha256':consent['sha256'],
        'researcher':consent['response']['researcher'],'rationale':consent['response']['rationale'],
        'agrees_with_registered_tie_rule':candidate==evidence['recommendation'],'b11_approved':scope['b11_approved'],
        'approved_extra_controls':scope['approved_extra_controls'],'comparison_families':scope['comparison_families'],
        'threshold_policy':base['training']['threshold'],'matching_policy':cfg['diagnostics'],
        'seed_roster':cfg['seeds'],'protocol_id':cfg['protocol_id'],'official_test_authorized':False,
        'test_predictions_used':False,'research_status':cfg['selection']['test_status']})
    write_immutable(root_of(cfg)/'selection_lock.json',record)
    register(cfg,base,'core');return record


def evaluation_request(cfg,base,run_ids=None):
    plan=register(cfg,base,'core');root=root_of(cfg);qualified=[]
    from .controller import selected_runs
    for item in plan['runs']:
        try:qualify_run(root/'core'/item['run_id'],plan,item);qualified.append(item['run_id'])
        except FileNotFoundError:continue
    selected=[r['run_id'] for r in selected_runs(plan,run_ids)]
    if set(selected)-set(qualified):raise ValueError('G5 failed: evaluation scope contains unfinished or unqualified training bundles')
    return _request(cfg,base,'evaluation',{'plan_sha256':plan['sha256'],'selection_lock_sha256':plan['selection_lock_sha256'],
        'run_ids':selected,'qualified_run_ids':qualified,'entire_cohort_trained':len(qualified)==len(plan['runs']),
        'partial_evaluation_requires_explicit_rationale':len(qualified)!=len(plan['runs']),
        'evaluation_source_sha256':source_manifest()['evaluation_sha256'],
        'official_test_authorized':True,'test_splits':base['data']['test_splits'],'no_test_fitting':True})


def authorize_evaluation(cfg,base,approval=None):
    consent=approved(cfg,base,'evaluation',approval);scope=consent['request']['scope'];plan=register(cfg,base,'core')
    if scope['plan_sha256']!=plan['sha256'] or scope['evaluation_source_sha256']!=source_manifest()['evaluation_sha256']:
        raise ValueError('Official evaluation source/plan changed after researcher approval')
    from .controller import selected_runs
    for item in selected_runs(plan,scope['run_ids']):qualify_run(root_of(cfg)/'core'/item['run_id'],plan,item)
    receipt=sealed({'kind':'phase_b_official_evaluation_authorization','approval_sha256':consent['sha256'],
        **scope,'test_opened_by_authorization':False})
    write_immutable(root_of(cfg)/'official_evaluation_authorization.json',receipt);return receipt


def require_evaluation(cfg,plan,item):
    receipt=read_sealed(root_of(cfg)/'official_evaluation_authorization.json')
    if (receipt['kind']!='phase_b_official_evaluation_authorization' or receipt['plan_sha256']!=plan['sha256'] or
        receipt['selection_lock_sha256']!=plan['selection_lock_sha256'] or item['run_id'] not in receipt['run_ids'] or
        receipt['evaluation_source_sha256']!=source_manifest()['evaluation_sha256'] or receipt['official_test_authorized'] is not True):
        raise ValueError('G6 failed: official evaluation is not authorized for this run/source/selection')
    return receipt


def execute(cfg,base,phase,*,run_ids=None,seeds=None,resume=False,evaluate=False,approval=None):
    from . import controller
    if phase=='external':raise ValueError('Phase C is outside this assignment and is not dispatched by Phase B')
    if phase=='development':
        if evaluate:raise ValueError('Development cannot open official test data')
        consent=approved(cfg,base,'development',approval);allowed=consent['request']['scope']['run_ids']
        if consent['request']['scope'].get('action')!='fresh_researcher_training':raise ValueError('Replay approval does not authorize optimizer updates')
        selected=controller.selected_runs(register(cfg,base,phase),run_ids or allowed,seeds)
        if any(r['run_id'] not in allowed for r in selected):raise ValueError('Unapproved development rerun scope')
        run_ids=[r['run_id'] for r in selected]
    else:
        plan=register(cfg,base,phase)
        if evaluate:
            for item in controller.selected_runs(plan,run_ids,seeds):require_evaluation(cfg,plan,item)
    return controller.execute(cfg,base,phase,run_ids=run_ids,seeds=seeds,resume=resume,evaluate=evaluate)


def require_training(cfg,base,phase,items):
    """Protect generic Python callers as well as the public CLI."""
    if phase=='core':
        lock=read_sealed(root_of(cfg)/'selection_lock.json')
        if lock['config_sha256']!=config_identity(cfg,base) or lock['numerical_sha256']!=bound_source(cfg)['numerical_sha256']:
            raise ValueError('Core training source/config no longer matches the researcher lock')
        return
    allowed=set()
    for path in (root_of(cfg)/'approvals').glob('development_*.json'):
        record=read_sealed(path);request=record['request']
        if (record['response']['approved'] is True and request['config_sha256']==config_identity(cfg,base) and
            request['training_sha256']==bound_source(cfg)['numerical_sha256'] and
            request['scope'].get('action')=='fresh_researcher_training'):allowed.update(request['scope']['run_ids'])
    if any(item['run_id'] not in allowed for item in items):raise ValueError('Fresh development training was not approved for these exact IDs/source/config')


def status(cfg,base,phase):
    plan=register(cfg,base,phase);root=root_of(cfg);rows=[]
    for item in plan['runs']:
        run=root/phase/item['run_id'];state='planned';reason=None
        try:
            if (run/'completion.json').is_file():
                record=read_sealed(run/'completion.json')
                if record['binding']['plan_sha256']!=plan['sha256'] or record['binding']['seed']!=item['seed']:
                    raise ValueError('Completion differs from the locked run identity')
                state='trained_pending_evaluation' if phase=='core' else 'trained_pending_qualification'
                if (run/'evaluation/manifest.json').is_file():
                    evaluated=read_sealed(run/'evaluation/manifest.json')
                    if evaluated['training_sha256']!=record['sha256']:raise ValueError('Evaluation belongs to another trained state')
                    state='complete' if all((run/'evaluation/diagnostics'/s/'manifest.json').is_file() for s in base['data']['test_splits']) else 'evaluated_pending_diagnostics'
            elif (run/'failure.json').is_file():state=read_sealed(run/'failure.json')['status']
            elif run.exists():state='interrupted'
        except (ValueError,KeyError) as error:state='invalid';reason=str(error)
        attempts=list((root/'attempts'/phase/item['run_id']).glob('*/started.json'))
        unfinished=sum(not p.with_name('finished.json').is_file() for p in attempts)
        rows.append({'run_id':item['run_id'],'status':state,'reason':reason,'attempts':len(attempts),
            'unfinished_attempts':unfinished,'unfinished_attempt_note':'running or terminated before receipt' if unfinished else None,
            'test_complete':(run/'evaluation/manifest.json').is_file(),
            'checkpoint_available':(run/'best.pt').is_file(),
            'inference_bundle_manifest_available':(run/'evaluation_bundle.json').is_file()})
    return {'phase':phase,'planned':len(rows),'runs':rows,'aliases':plan['aliases'],
        'complete':sum(r['status']=='complete' for r in rows),
        'missing_training_run_ids':[r['run_id'] for r in rows if r['status'] in ('planned','interrupted','failed','invalid')],
        'pending_evaluation_run_ids':[r['run_id'] for r in rows if not r['test_complete']],
        'verification_scope':'metadata_only; use verify --remote-verification for file hashes and raw recomputation'}


def verify(cfg,base,phase='core',*,persist=True,remote=False):
    if not remote:
        return {'kind':'phase_b_local_metadata_inventory','status':status(cfg,base,phase),
            'full_numerical_verification':'pending_researcher_on_Vast_ai',
            'REMOTE_EXPERIMENT_VERIFIED':False,'official_test_opened':False}
    plan=register(cfg,base,phase);rows=[]
    for item in plan['runs']:
        try:
            receipt=qualify_run(root_of(cfg)/phase/item['run_id'],plan,item)
            rows.append({'run_id':item['run_id'],'status':'qualified_training_bundle','completion_sha256':receipt['sha256']})
        except (FileNotFoundError,ValueError) as error:rows.append({'run_id':item['run_id'],'status':'blocked','reason':str(error)})
    report_result=None
    if phase=='core' and any((root_of(cfg)/phase/r['run_id']/'evaluation/manifest.json').is_file() for r in plan['runs']):
        from .reporting import report
        report_result=report(cfg,base,phase)
    G5=all(r['status']=='qualified_training_bundle' for r in rows)
    G7=bool(report_result and report_result['consistency'].get('G7_passed'))
    record=sealed({'kind':'phase_b_verification','phase':phase,'plan_sha256':plan['sha256'],'runs':rows,
        'qualified':sum(r['status']=='qualified_training_bundle' for r in rows),'required':len(rows),
        'G5_passed':G5,'G7_passed':G7,'REMOTE_EXPERIMENT_VERIFIED':G5 and G7,
        'raw_recomputation':report_result,'official_test_inference_executed':False})
    if persist:write_json(root_of(cfg)/phase/'verification.json',record)
    return record
