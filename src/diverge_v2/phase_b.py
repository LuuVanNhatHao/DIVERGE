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


def evaluation_continuation(recorded_source=None):
    """Exact release-bound orchestration/storage proof, never a numerical recheck.

    Original receipts retain their original source hashes. Only the four named
    registry/approval/CLI/storage files may change; every training and numerical
    audit/matching file and the protected pre-existing callables must agree.
    The subsequent researcher selection request binds this proof explicitly.
    """
    source=source_manifest();active=source['evaluation_sha256']
    if recorded_source==active:return None
    path=ROOT/'docs/verification/diverge_v2_phase_b_65_source_transition.json'
    if not path.is_file():
        if recorded_source is not None:raise ValueError('No qualified evaluation-source continuation; reverify affected evidence on Vast.ai')
        return None
    descriptor=read_sealed(path);origin=descriptor['origin'];target=descriptor['destination']
    if active!=target['evaluation_sha256']:
        if recorded_source is not None:raise ValueError('Active evaluation source differs from the exact release continuation')
        return None
    if descriptor['kind']!='phase_b_registry_storage_evaluation_continuation':raise ValueError('Unknown source continuation kind')
    if recorded_source is not None and recorded_source!=origin['evaluation_sha256']:
        raise ValueError('Historical source is not the qualified Phase B continuation origin')
    allowed={'src/diverge_v2/registry.py','src/diverge_v2/phase_b.py','src/diverge_v2/cli.py','src/diverge_v2/phase_b_retention.py'}
    changed={name for name in set(origin['evaluation_files'])|set(target['evaluation_files'])
             if origin['evaluation_files'].get(name)!=target['evaluation_files'].get(name)}
    if (changed!=allowed or set(descriptor['changed_files'])!=allowed or
        any(descriptor['changed_files'][name]!={'before':origin['evaluation_files'][name],
             'after':target['evaluation_files'][name]} for name in allowed)):
        raise ValueError('Source continuation exceeds the reviewed registry/storage change set')
    for value in (origin,target):
        if digest(value['evaluation_files'])!=value['evaluation_sha256'] or digest(value['training_files'])!=value['training_sha256']:
            raise ValueError('Source continuation inventory digest differs')
    if (source['evaluation_files']!=target['evaluation_files'] or source['training_files']!=origin['training_files'] or
        origin['training_files']!=target['training_files'] or source['training_sha256']!=origin['training_sha256'] or
        source['legacy_inventory_sha256']!=origin['legacy_inventory_sha256'] or
        target['legacy_inventory_sha256']!=origin['legacy_inventory_sha256']):
        raise ValueError('Training or numerical dependencies changed; completed evidence cannot be continued')
    import ast
    protected={'src/diverge_v2/registry.py':('development_arms','effective_identity'),
        'src/diverge_v2/phase_b_retention.py':('available_bundle','model_storage_layout','estimate_storage_layout'),
        'src/diverge_v2/phase_b.py':('approved','record_approval','prepare_development','require_evaluation','evaluation_request')}
    expected={name+':'+function for name,functions in protected.items() for function in functions}
    if set(descriptor.get('protected_callables',{}))!=expected:
        raise ValueError('Protected numerical/inference/approval callable inventory is incomplete')
    for name,functions in protected.items():
        content=(ROOT/name).read_text(encoding='utf8');tree=ast.parse(content)
        definitions={node.name:node for node in tree.body if isinstance(node,ast.FunctionDef)}
        for function in functions:
            before_after=descriptor['protected_callables'][name+':'+function]
            if (before_after['before']!=before_after['after'] or
                digest(ast.get_source_segment(content,definitions[function]))!=before_after['after']):
                raise ValueError('Protected pre-existing computation or approval callable changed')
    return sealed({'kind':'phase_b_registry_storage_evaluation_continuation_proof',
        'descriptor_sha256':descriptor['sha256'],'origin_evaluation_sha256':origin['evaluation_sha256'],
        'active_evaluation_sha256':active,'training_sha256':source['training_sha256'],
        'changed_files':descriptor['changed_files'],'numerical_dependencies_identical':True,
        'protected_callable_hashes':descriptor['protected_callables'],
        'original_receipts_preserved':True,'remote_numerical_verification_reexecuted':False,
        'scope':'completed_development_matching_and_remote_development_receipts_only'})


def _development_evaluation_source(recorded_source):
    if not isinstance(recorded_source,str) or len(recorded_source)!=64 or any(c not in '0123456789abcdef' for c in recorded_source):
        raise ValueError('Development evaluation evidence has no valid recorded source identity')
    if recorded_source==source_manifest()['evaluation_sha256']:return None
    return evaluation_continuation(recorded_source)


def _core_storage_policy(cfg,archive_root=None):
    policy=copy.deepcopy(cfg['phase_b']['retention'])
    if archive_root is not None:
        path=Path(archive_root)
        if not path.is_absolute() or not path.is_dir():raise ValueError('Core archive must be an existing absolute researcher-provided storage path')
        if path.resolve().is_relative_to(root_of(cfg).resolve()):raise ValueError('Core archive must be outside the active protocol directory')
        if not policy['compact_completed'] or not policy['delete_resume_states']:
            raise ValueError('Core archival requires the approved compact completed-checkpoint policy')
        policy['archive_root']=str(path.resolve())
    return policy


def storage_preview(cfg,base,candidate,core_amendment,archive_root=None):
    """Prospective 65-run budget; no plan, lock, data or weights are written."""
    from .phase_b_retention import estimate_storage_layout,storage_plan
    if candidate!='A7' or core_amendment!='exact_a2_reference':raise ValueError('Select the explicit A7/A6/exact-A2 proposal')
    plan=build_plan(cfg,base,'core',candidate=development_arms(cfg)[candidate],approved_b11=cfg['phase_b']['propose_b11'],
        approved_extras=cfg['phase_b']['extra_controls'],core_amendment=core_amendment)
    policy=_core_storage_policy(cfg,archive_root)
    storage=storage_plan(cfg,plan,layout=estimate_storage_layout(cfg,base,plan),retention=policy)
    return {'kind':'phase_b_prospective_core_storage','proposed_run_count':plan['run_count'],
        'core_amendment':core_amendment,'storage':storage,'proposed_retention':policy,
        'free_GiB':storage['free_bytes']/2**30,'required_GiB':storage['required_free_bytes']/2**30,
        'shortfall_GiB':storage['shortfall_bytes']/2**30,
        'archive_free_GiB':None if storage['archive_free_bytes'] is None else storage['archive_free_bytes']/2**30,
        'archive_required_GiB':None if storage['archive_required_bytes'] is None else storage['archive_required_bytes']/2**30,
        'approval_created':False,'starts_training':False,'deletes_files':False,
        'LOCAL_IMPLEMENTATION_READY':True,'REMOTE_EXPERIMENT_VERIFIED':False}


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


def preview(cfg,base,candidate=None,core_amendment=None):
    selected=candidate or 'A7'
    if selected not in ('A6','A7'):raise ValueError('Phase B preview is scoped to A6/A7; another candidate requires an explicit protocol amendment')
    plan=build_plan(cfg,base,'core',candidate=development_arms(cfg)[selected],
        approved_b11=cfg['phase_b']['propose_b11'],approved_extras=cfg['phase_b']['extra_controls'],core_amendment=core_amendment)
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
        if matching['completion_sha256']!=receipt['sha256']:
            raise ValueError('Control development matching is missing or belongs to another source/snapshot')
        if matching.get('matching_source_sha256')!=source_manifest()['evaluation_sha256']:
            if plan['phase']!='development':raise ValueError('Core matching belongs to another evaluation source')
            _development_evaluation_source(matching.get('matching_source_sha256'))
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
            if record['config_sha256']!=config_identity(cfg,base):
                raise ValueError('Remote verification source/config differs')
            continuation=_development_evaluation_source(record['source_sha256'])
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
            if continuation is not None:
                gates[name].update(original_source_sha256=record['source_sha256'],
                    evaluation_continuation_sha256=continuation['sha256'],
                    numerical_verification_reexecuted=False)
        except FileNotFoundError as error:gates[name]={'status':'pending','owner':'researcher_on_Vast_ai','reason':str(error)}
        except (ValueError,KeyError) as error:gates[name]={'status':'fail','owner':'researcher_on_Vast_ai','reason':str(error)}
    return gates


def prepare_selection(cfg,base,candidate=None,core_amendment=None,archive_root=None):
    if core_amendment is not None and (core_amendment!='exact_a2_reference' or candidate!='A7'):
        raise ValueError('The exact-A2 core amendment must explicitly propose A7 before test access')
    if archive_root is not None and core_amendment is None:raise ValueError('A core archive override requires the prospective core amendment')
    existing_lock=root_of(cfg)/'selection_lock.json'
    if core_amendment is not None and existing_lock.is_file():
        locked=read_sealed(existing_lock)
        if locked.get('core_amendment')!=core_amendment or locked['candidate']!=candidate:
            raise ValueError('An existing immutable core lock has another scope; preserve it and its runs rather than editing or restarting it')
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
                if (replay['roles_sha256']!=roles['sha256'] or replay['variant_sha256']!=item['numerical_recipe_sha256']):
                    raise ValueError('Replayed historical development control source/roles/variant differs')
                _development_evaluation_source(replay['replay_source_sha256'])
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
    report={'kind':'phase_b_canonical_selection_evidence','plan_sha256':plan['sha256'],'rows':rows,
        'summaries':summaries,'recommendation':recommendation,'automatic_freeze':False,
        'G2_passed':all(r['selection_qualified'] for r in rows) and all(g['status']=='pass' for g in remote_gates.values()),
        'remote_verification_gates':remote_gates,'official_test_opened':False,
        'historical_scores_are_separate':True,'selection_policy':cfg['selection']}
    continuation=evaluation_continuation()
    if continuation is not None:report['evaluation_continuation']=continuation
    report=sealed(report)
    output=root/'selection_evidence'/report['sha256'];write_immutable(output/'selection_evidence.json',report)
    write_csv(output/'selection_evidence.csv',summaries)
    write_json(root/'selection_evidence/latest.json',{'path':str((output/'selection_evidence.json').relative_to(root).as_posix()),
        'report_sha256':report['sha256'],'evaluation_source_sha256':source_manifest()['evaluation_sha256']})
    result={'directory':str(output),'evidence':report}
    if candidate is not None:
        if candidate not in ('A6','A7'):raise ValueError('A new principal architecture requires a separate prospective amendment')
        preview_plan=preview(cfg,base,candidate,core_amendment)['plan']
        primary=list(cfg['statistics']['primary_core_controls'])
        if cfg['phase_b']['propose_b11']:primary.append('B11')
        if core_amendment is not None:primary.append('B_A2_reference')
        scope={'candidate':candidate,'selected_variant':plan['arms'][candidate],
            'evidence_sha256':report['sha256'],'G2_passed':report['G2_passed'],'recommendation':recommendation,
            'b11_approved':cfg['phase_b']['propose_b11'],'approved_extra_controls':cfg['phase_b']['extra_controls'],
            'comparison_families':{'primary':primary,'matched_controls':['B9','B10'],'coupling':['B11'] if cfg['phase_b']['propose_b11'] else []},
            'seed_roster':cfg['seeds'],'proposed_run_count':preview_plan['run_count'],
            'retention':cfg['phase_b']['retention'],'official_test_authorized':False,
            'training_authorized_after_preflight':True,'selection_is_exploratory':True}
        if continuation is not None:scope['evaluation_continuation_sha256']=continuation['sha256']
        if core_amendment is not None:
            scope.update(core_amendment=core_amendment,registered_development_recommendation=report['recommendation'],
                selection_policy_deviation=candidate!=report['recommendation'],
                additional_reference={'arm':'B_A2_reference','variant':plan['arms']['A2'],
                    'source_development_arm':'A2','fresh_core_training':True,'reuse_development_weights':False},
                preserve_completed_development=True,scientific_recipe_changed=False,
                core_storage_policy=_core_storage_policy(cfg,archive_root))
            if preview_plan['run_count']!=65:raise ValueError('The prospective exact-A2 cohort must contain 65 unique runs')
        result['approval']=_request(cfg,base,'selection',scope)
        if core_amendment is not None:
            request=result['approval']['request']
            write_json(root/'approval_requests/latest_core_65.json',sealed({
                'kind':'phase_b_core_65_request_pointer','request_sha256':request['sha256'],
                'config_sha256':request['config_sha256'],'training_sha256':request['training_sha256']}))
    return result


def latest_core_amendment_request(cfg,base):
    pointer=read_sealed(root_of(cfg)/'approval_requests/latest_core_65.json')
    key=pointer['request_sha256']
    if not isinstance(key,str) or len(key)!=64 or any(c not in '0123456789abcdef' for c in key):
        raise ValueError('Malformed core-amendment request pointer')
    path=root_of(cfg)/'approval_requests'/('selection_'+key+'.json');request=read_sealed(path);scope=request['scope']
    if (pointer.get('kind')!='phase_b_core_65_request_pointer' or pointer['config_sha256']!=config_identity(cfg,base) or
        request['config_sha256']!=pointer['config_sha256'] or request['training_sha256']!=bound_source(cfg)['numerical_sha256'] or
        pointer['training_sha256']!=request['training_sha256'] or request['kind']!='selection' or
        scope.get('core_amendment')!='exact_a2_reference' or scope.get('candidate')!='A7' or
        scope.get('proposed_run_count')!=65 or scope.get('b11_approved') is not True):
        raise ValueError('The latest request is not the exact current-source A7/A6/A2 65-run proposal')
    return path,request


def approve_core_amendment(cfg,base,researcher,rationale,accept):
    if accept is not True:raise ValueError('Review the 65-run request and explicitly set accept: true in your approval job')
    path,request=latest_core_amendment_request(cfg,base)
    if request['scope'].get('G2_passed') is not True:raise ValueError('Cannot approve the amended core while G2 is unresolved')
    return record_approval(cfg,base,str(path),researcher,rationale,True)


def require_core_amendment(cfg,base,lock):
    """A 65-run lock must trace to the exact prospectively approved scope."""
    if lock.get('core_amendment')!='exact_a2_reference':raise ValueError('Unknown core amendment lock')
    consent=read_sealed(root_of(cfg)/'approvals'/('selection_'+lock['approval_sha256']+'.json'))
    request=consent['request'];scope=request['scope'];response=consent['response']
    if not isinstance(scope.get('core_storage_policy'),dict):raise ValueError('Approved core storage policy is missing')
    registered=read_sealed(root_of(cfg)/'approval_requests'/('selection_'+request['sha256']+'.json'))
    expected_primary=list(cfg['statistics']['primary_core_controls'])+['B11','B_A2_reference']
    expected_families={'primary':expected_primary,'matched_controls':['B9','B10'],'coupling':['B11']}
    if (registered!=request or request.get('kind')!='selection' or response.get('kind')!='selection' or
        response.get('approved') is not True or response.get('request_sha256')!=request['sha256'] or
        not str(response.get('researcher','')).strip() or not str(response.get('rationale','')).strip() or
        request['config_sha256']!=config_identity(cfg,base) or request['training_sha256']!=bound_source(cfg)['numerical_sha256'] or
        scope.get('core_amendment')!='exact_a2_reference' or scope.get('proposed_run_count')!=65 or
        scope['candidate']!='A7' or scope['selected_variant']!=development_arms(cfg)['A7'] or
        scope.get('additional_reference',{}).get('variant')!=development_arms(cfg)['A2'] or
        scope.get('additional_reference',{}).get('arm')!='B_A2_reference' or
        scope.get('additional_reference',{}).get('source_development_arm')!='A2' or
        scope.get('additional_reference',{}).get('fresh_core_training') is not True or
        scope.get('additional_reference',{}).get('reuse_development_weights') is not False or
        scope.get('b11_approved') is not True or scope.get('approved_extra_controls')!=[] or
        scope.get('retention')!=cfg['phase_b']['retention'] or
        scope.get('core_storage_policy')!=_core_storage_policy(cfg,scope.get('core_storage_policy',{}).get('archive_root')) or
        scope['comparison_families']!=expected_families or lock.get('proposed_run_count')!=65 or
        any(lock.get(k)!=scope.get(k) for k in ('candidate','selected_variant','core_amendment','comparison_families',
            'b11_approved','approved_extra_controls','core_storage_policy','additional_reference')) or
        lock['config_sha256']!=config_identity(cfg,base) or lock['numerical_sha256']!=bound_source(cfg)['numerical_sha256']):
        raise ValueError('The 65-run amendment is not the exact approved candidate/reference/family/source scope')
    evidence=read_sealed(root_of(cfg)/'selection_evidence'/scope['evidence_sha256']/'selection_evidence.json')
    if not evidence['G2_passed'] or lock['development_summary_sha256']!=evidence['sha256']:
        raise ValueError('The core amendment lacks its qualified development decision evidence')
    recommendation=evidence['recommendation'];deviation=lock['candidate']!=recommendation
    if (scope.get('registered_development_recommendation')!=recommendation or scope.get('recommendation')!=recommendation or
        lock.get('registered_development_recommendation')!=recommendation or
        scope.get('selection_policy_deviation')!=deviation or lock.get('selection_policy_deviation')!=deviation or
        lock.get('agrees_with_registered_tie_rule') is not (not deviation) or
        lock['roles_sha256']!=read_sealed(root_of(cfg)/'data_roles.json')['sha256'] or
        evidence['plan_sha256']!=read_sealed(root_of(cfg)/'development/plan.json')['sha256']):
        raise ValueError('The candidate decision, development winner, roles or original development plan changed')
    continuation=evidence.get('evaluation_continuation')
    if continuation is not None and (scope.get('evaluation_continuation_sha256')!=continuation['sha256'] or
            continuation!=evaluation_continuation()):
        raise ValueError('The approved evaluation continuation no longer matches the active source')
    return consent


def freeze(cfg,base,candidate,approval=None,core_amendment=None):
    if approval is None and core_amendment=='exact_a2_reference':
        _,request=latest_core_amendment_request(cfg,base)
        approval=root_of(cfg)/'approval_responses'/('selection_'+request['sha256']+'.json')
    consent=approved(cfg,base,'selection',approval);scope=consent['request']['scope']
    amendment=scope.get('core_amendment')
    if core_amendment is not None and core_amendment!=amendment:raise ValueError('Approval does not authorize the requested core amendment')
    evidence=prepare_selection(cfg,base)['evidence']
    if not evidence['G2_passed'] or not scope['G2_passed'] or scope['evidence_sha256']!=evidence['sha256']:
        raise ValueError('G2 unresolved: candidate selection needs complete canonical, source-bound development evidence')
    if candidate!=scope['candidate']:raise ValueError('Candidate differs from the explicit researcher approval')
    continuation=evidence.get('evaluation_continuation')
    if continuation is not None and scope.get('evaluation_continuation_sha256')!=continuation['sha256']:
        raise ValueError('Selection approval must explicitly bind the evaluation-source continuation')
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
    if amendment is not None:
        record=sealed({**{k:v for k,v in record.items() if k!='sha256'},'core_amendment':amendment,
            'additional_reference':scope['additional_reference'],'proposed_run_count':scope['proposed_run_count'],
            'registered_development_recommendation':evidence['recommendation'],
            'selection_policy_deviation':candidate!=evidence['recommendation'],
            'core_storage_policy':scope['core_storage_policy'],
            'evaluation_continuation_sha256':scope.get('evaluation_continuation_sha256')})
        require_core_amendment(cfg,base,record)
    write_immutable(root_of(cfg)/'selection_lock.json',record)
    register(cfg,base,'core');return record


def export_development_review(cfg,base):
    """Current-protocol review packet; no checkpoints, NPZ or raw predictions."""
    import os
    import tempfile
    import zipfile
    from .provenance import regular_path
    result=prepare_selection(cfg,base);root=root_of(cfg);report=result['evidence']
    if not report['G2_passed']:raise ValueError('Development review export requires all 24 qualified records and remote gates')
    paths={}
    def include(name,path):
        path=Path(path)
        if path.is_file():
            path=regular_path(path,root)
            if path.stat().st_size>32*2**20:raise ValueError('Review metadata exceeds its 32 MiB per-file limit: '+name)
            paths[name]=path
    for name in ('selection_evidence.json','selection_evidence.csv'):
        include(name,Path(result['directory'])/name)
    for name in ('data_roles.json','selection_lock.json'):
        include(name,root/name)
    for name in ('plan.json','preflight.json'):include('development/'+name,root/'development'/name)
    run_names=('completion.json','selected_development.json','evaluation_bundle.json','prediction_parity.json',
        'diagnostic_prediction_parity.json','auxiliary.json','efficiency.json','environment.json','history.json','stage_completion.json')
    diagnostic_names=('manifest.json','development_reference.json','calibration.csv','correctness_baselines.csv',
        'geometry.csv','gradient_ownership.csv','prototype_usage.csv','reference.csv','solver.csv','teacher_usage.csv',
        'utility.csv','utility_bins.csv','subgroups.csv','flops.csv')
    for row in report['rows']:
        run=root/'development'/row['run_id'];prefix='development/'+row['run_id']+'/'
        for name in run_names:include(prefix+name,run/name)
        for stage in ('base','evidence'):
            for name in ('stage_completion.json','selected_development.json','history.json','auxiliary.json'):
                include(prefix+'stages/'+stage+'/'+name,run/'stages'/stage/name)
        for name in diagnostic_names:include(prefix+'diagnostics/'+name,run/'diagnostics'/name)
        for path in (run/'matching').glob('*.json'):include(prefix+'matching/'+path.name,path)
    for folder in ('source_manifests','approval_requests','approval_responses','approvals','membership_audit','numerical_verification'):
        for path in (root/folder).rglob('*.json'):include(path.relative_to(root).as_posix(),path)
    inventory={name:file_hash(path) for name,path in sorted(paths.items())}
    scope=sealed({'kind':'phase_b_development_review_export_scope','protocol_id':cfg['protocol_id'],
        'selection_report_sha256':report['sha256'],'plan_sha256':report['plan_sha256'],
        'qualified_run_count':len(report['rows']),'G2_passed':report['G2_passed'],
        'files':inventory,'contains_checkpoints':False,'contains_raw_predictions':False,
        'contains_frozen_reference_tensors':False,'official_test_inference_executed':False,
        'metadata_only_not_full_experiment_export':True})
    destination=root/'exports'/('development_review_'+scope['sha256']+'.zip')
    destination.parent.mkdir(parents=True,exist_ok=True)
    descriptor=ROOT/'docs/verification/diverge_v2_phase_b_65_source_transition.json'
    with tempfile.NamedTemporaryFile(prefix='development_review_',suffix='.zip',dir=destination.parent,delete=False) as handle:
        temporary=Path(handle.name)
    try:
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            def add(name,content):
                info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
                archive.writestr(info,content)
            for name,path in sorted(paths.items()):add(name,path.read_bytes())
            add('EXPORT_SCOPE.json',json.dumps(scope,sort_keys=True,ensure_ascii=False,indent=2).encode('utf8'))
            if report.get('evaluation_continuation') is not None:add('evaluation_source_transition.json',descriptor.read_bytes())
        if destination.exists():
            if file_hash(destination)!=file_hash(temporary):raise ValueError('An immutable development-review archive already has different bytes')
        else:os.replace(temporary,destination)
    finally:temporary.unlink(missing_ok=True)
    receipt=sealed({'kind':'phase_b_development_review_export','archive':str(destination),
        'archive_sha256':file_hash(destination),'bytes':destination.stat().st_size,'files':len(paths),
        'selection_report_sha256':report['sha256'],'qualified_runs':len(report['rows']),
        'checkpoints_included':False,'raw_predictions_included':False,'protocol_id':cfg['protocol_id']})
    write_immutable(destination.with_suffix('.json'),receipt)
    return receipt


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


def execute(cfg,base,phase,*,run_ids=None,seeds=None,resume=False,evaluate=False,approval=None,core_amendment=None):
    from . import controller
    if phase=='external':raise ValueError('Phase C is outside this assignment and is not dispatched by Phase B')
    if core_amendment is not None:
        if phase!='core':raise ValueError('An amended core job cannot dispatch development training')
        lock=read_sealed(root_of(cfg)/'selection_lock.json')
        if lock.get('core_amendment')!=core_amendment:raise ValueError('The requested core amendment is not frozen')
        require_core_amendment(cfg,base,lock)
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
        if lock.get('core_amendment') is not None:require_core_amendment(cfg,base,lock)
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
