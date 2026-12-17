"""Remote-only audit commands. No training dispatch or official test inference."""
from __future__ import annotations
import collections
import json
from pathlib import Path
from diverge_v2.provenance import read_csv,read_sealed,write_csv,write_json,file_hash,verify_files,digest
from .protocol import context,receipt,read_result


def finish(destination, name, investigation, result):
    folder=destination/name
    record=receipt(folder/'receipt.json',{'kind':'refinement_'+name,'investigation_sha256':investigation['sha256'],
        **result,'official_test_inference_executed':False,'training_dispatched':False,
        'files':{p.relative_to(folder).as_posix():file_hash(p) for p in folder.rglob('*') if p.is_file() and p.name!='receipt.json'}})
    return record


def audit(path):
    spec,study,cfg,base,origin,dest,plan,index,report=context(path)
    investigation=read_sealed(dest/'investigation.json')
    if (dest/'audit/receipt.json').exists():return read_result(dest,'audit')
    verify_files(report,index['files'])
    provenance=json.loads((report/'provenance.json').read_text(encoding='utf-8'))
    rows=[];histories=[];missing=[]
    from diverge_v2.phase_b_retention import available_bundle
    from bmrga.utils.runtime import progress
    for item in progress(plan['runs'],base,desc='Audit 45 completed selections',unit='run'):
        run=origin/'core'/item['run_id'];complete=read_sealed(run/'completion.json');meta=read_sealed(run/'evaluation_bundle.json')
        if complete['sha256']!=provenance['completed_training'].get(item['run_id']):raise ValueError('Completion differs from exported report')
        evaluation=read_sealed(run/'evaluation/manifest.json')
        if evaluation['sha256']!=provenance['evaluations'].get(item['run_id']):raise ValueError('Evaluation differs from exported report')
        touched=['evaluation_bundle.json','selected_development.json','direction_initialization.json',
                 'prediction_parity.json','diagnostic_prediction_parity.json']
        touched += [f'{"" if stage=="joint" else "stages/"+stage+"/"}{name}'
                    for stage in ('base','evidence','joint') for name in ('history.json','selected_development.json')]
        for name in touched:
            if complete['files'].get(name)!=file_hash(run/name):raise ValueError('Original selection artifact changed: '+name)
        if meta['binding']!=complete['binding'] or complete['binding']['plan_sha256']!=plan['sha256']:
            raise ValueError('Bundle/completion plan binding differs')
        for name in ('prediction_parity.json','diagnostic_prediction_parity.json'):
            check=read_sealed(run/name)
            if check['status']!='passed' or check.get('decision_disagreements')!=0:raise ValueError('Original canonical parity failed')
        selected=json.loads((run/'selected_development.json').read_text(encoding='utf-8'))
        if selected['epoch']!=meta['selected_epoch'] or selected['threshold']!=meta['threshold']:
            raise ValueError('Final selected epoch/threshold differs from inference bundle')
        for stage in ('base','evidence','joint'):
            folder=run if stage=='joint' else run/'stages'/stage
            history=json.loads((folder/'history.json').read_text(encoding='utf-8'))
            chosen=json.loads((folder/'selected_development.json').read_text(encoding='utf-8'))
            best=max(h['mean_macro_f1'] for h in history)
            expected=next(h for h in history if h['mean_macro_f1']==best)
            if expected['epoch']!=chosen['epoch'] or abs(best-chosen['score']['mean_macro_f1'])>1e-12:
                raise ValueError('Selected checkpoint does not match first strictly best development epoch: '+str(folder))
            histories.extend({'run_id':item['run_id'],'stage':stage,**h,'role':'development'} for h in history)
        initial=read_sealed(run/'direction_initialization.json')
        baseline=read_sealed(origin/'core'/f'D0__seed_{item["seed"]}'/'direction_initialization.json')
        if initial['shared_initial_state_sha256']!=baseline['shared_initial_state_sha256']:
            raise ValueError('Unpaired initial shared state')
        try:bundle=available_bundle(run);exists=bundle.is_file()
        except FileNotFoundError:exists=False
        if not exists:missing.append(item['run_id'])
        rows.append({'run_id':item['run_id'],'selected_epoch':meta['selected_epoch'],'threshold':meta['threshold'],
            'selected_development':complete['selected_development'],'bundle_available':exists,
            'checkpoint_selection_consistent':True,'completion_sha256':complete['sha256']})
    write_csv(dest/'audit/selections.csv',rows);write_csv(dest/'audit/epoch_history.csv',histories)
    original_matching=read_csv(report/'matching_audit.csv')
    write_csv(dest/'audit/original_matching.csv',original_matching)
    return finish(dest,'audit',investigation,{'status':'passed','completed_runs':len(rows),
        'report_files_verified':len(index['files']),'missing_inference_bundles':missing,
        'weak_runs_for_manual_review':['D8__seed_7','D5__seed_46'],
        'strict_matching_original_qualified':sum(r['qualified']=='True' for r in original_matching),
        'optimizer_resume_checkpoints_required':False,'historical_artifacts_modified':False})


def numerics(path):
    spec,study,cfg,base,origin,dest,plan,index,report=context(path)
    investigation=read_sealed(dest/'investigation.json')
    if (dest/'numerics/receipt.json').exists():return read_result(dest,'numerics')
    if read_result(dest,'audit')['status']!='passed':raise ValueError('Run artifact audit before numerical replay')
    from .numerics import archived_cases,task_spectrum,reference_replay
    from bmrga.utils.runtime import progress
    spectra=[];references=[];inventory={};expected=0
    for item in progress(plan['runs'],base,desc='FP64 frozen archive audit',unit='run'):
        if item['variant']['kind']!='geometry':continue
        run=origin/'core'/item['run_id'];complete=read_sealed(run/'completion.json')
        evaluated=read_sealed(run/'evaluation/manifest.json')
        locations=[('development',run/'diagnostics',complete['files'],run)]
        locations += [(split,run/'evaluation/diagnostics'/split,evaluated['files'],run/'evaluation') for split in base['data']['test_splits']]
        for split,folder,files,relative_root in locations:
            expected+=1;archive=folder/'frozen_problems.npz';ref=folder/'reference.csv'
            for p in (archive,ref):
                sha=file_hash(p)
                if files.get(p.relative_to(relative_root).as_posix())!=sha:raise ValueError('Frozen archive/reference digest differs: '+str(p))
                inventory[p.relative_to(origin).as_posix()]=sha
            partial=dest/'numerics/archives'/item['run_id']/(split+'.json')
            input_hashes={'archive':file_hash(archive),'reference':file_hash(ref)}
            if partial.exists():
                saved=read_sealed(partial)
                if saved['investigation_sha256']!=investigation['sha256'] or saved['input_hashes']!=input_hashes:
                    raise ValueError('Stale frozen-archive audit result')
                spectra.extend(saved['spectra']);references.extend(saved['references']);continue
            current_spectra=[];current_references=[]
            originals=read_csv(ref)
            for sample,problem,delta in archived_cases(archive):
                common={'run_id':item['run_id'],'scope':split,'sample_index':sample,
                        'archive':archive.relative_to(origin).as_posix(),'official_test_used_for_selection':False}
                for m in range(2):current_spectra.append({**common,**task_spectrum(problem,delta,m,cfg['diagnostics']['spectrum_tolerance'])})
                for old in originals:
                    if int(old.get('sample_index',-1))==sample:
                        current_references.append({**common,**reference_replay(problem,old,cfg['reference'])})
            receipt(partial,{'investigation_sha256':investigation['sha256'],'input_hashes':input_hashes,
                             'spectra':current_spectra,'references':current_references})
            spectra.extend(current_spectra);references.extend(current_references)
    if expected!=210:raise ValueError('Audit requires all 35 geometry runs x (development + five test archives)')
    write_csv(dest/'numerics/task_spectra_fp64.csv',spectra)
    write_csv(dest/'numerics/reference_replay.csv',references)
    violations=sum(r['rank_bound_violated'] for r in spectra)
    remaining=sum(not (r.get('retry_qualified',r['replayed_qualified'])) for r in references)
    return finish(dest,'numerics',investigation,{'status':'passed' if violations==0 else 'rank_bound_violation',
        'archives':expected,'rank_records':len(spectra),'rank_bound_violations':violations,
        'reference_records':len(references),'unqualified_after_same_settings_retry':remaining,
        'reference_qualification_claim':'unqualified cases retained; same tolerances and settings',
        'input_files':inventory,'original_reference_settings':cfg['reference'],
        'scope':'frozen archived problems only; no models, encoders or predictions replayed',
        'coverage_limit':'16 original label-blind frozen cases per archive, not all 225000 historical spectrum rows',
        'official_test_used_for_selection':False,'historical_artifacts_modified':False})


def report(path):
    spec,study,cfg,base,origin,dest,plan,index,source=context(path)
    records={name:read_result(dest,name) for name in ('audit','numerics','development','matching')}
    ranking=records['development']['ranking'];winner=records['development']['winner']
    folder=dest/'report';folder.mkdir(parents=True,exist_ok=True)
    write_csv(folder/'development_ranking.csv',ranking)
    import html
    paragraphs=[
        'This investigation ran no new training and no official test inference. Policies are fixed-checkpoint development interventions, not retrained methods.',
        'The selected recipe is exploratory and requires fresh retraining before an independent confirmation. Matching failures and unqualified references remain visible.',
        'Uniform q with coupling disabled makes transfer none/fixed/directed exact aliases; the registry evaluates one copy. Solver budget is selected only from development.',
        'Simple score controls retain train-fitted coefficients. Every policy/control receives development-only threshold selection. Native old-model diagnostics and frozen-backbone controls must be distinguished.',
    ]
    page='<html lang="en"><meta charset="utf-8"><title>DIVERGE development refinement</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:35px auto;padding:15px}td,th{padding:9px;border-bottom:1px solid #ddd}table{border-collapse:collapse;width:100%}pre{white-space:pre-wrap}</style><h1>DIVERGE: development investigation</h1>'
    page+=''.join('<p>'+html.escape(p)+'</p>' for p in paragraphs)
    page+='<h2>Development winner</h2><pre>'+html.escape(json.dumps(winner,indent=2))+'</pre>'
    page+='<table><tr><th>Policy</th><th>Development MF1</th><th>SD</th><th>Worst view</th><th>Recipe eligible</th></tr>'
    for r in ranking:page+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['policy_id'],f'{100*r["mean_macro_f1"]:.3f}%',f'{100*r["sample_sd"]:.3f}',f'{100*r["worst_view_macro_f1"]:.3f}%',r['eligible_recipe']])+'</tr>'
    page+='</table><h2>Audit and matching receipts</h2><pre>'+html.escape(json.dumps({k:{a:b for a,b in v.items() if a not in ('files','ranking','input_files')} for k,v in records.items()},indent=2))+'</pre></html>'
    (folder/'summary.html').write_text(page,encoding='utf-8')
    result={'kind':'refinement_report','source_report_sha256':index['sha256'],'winner':winner,
        'stage_receipts':{k:v['sha256'] for k,v in records.items()},'LOCAL_IMPLEMENTATION_READY':True,
        'REMOTE_DEVELOPMENT_INVESTIGATION_COMPLETE':True,'REMOTE_EXPERIMENT_VERIFIED':False,
        'new_recipe_fresh_training_verified':False,'independent_test_authorized':False,
        'scientific_superiority_claimed':False,'strict_matching_qualified':records['matching']['qualified'],
        'strict_matching_required':records['matching']['required'],'numerical_unqualified_retained':records['numerics']['unqualified_after_same_settings_retry']}
    write_json(folder/'summary.json',result)
    import zipfile
    archive=dest/'development_results_only.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('audit','numerics','development','matching','report'):
            for p in (dest/name).rglob('*'):
                if p.is_file():z.write(p,p.relative_to(dest))
        z.write(dest/'investigation.json','investigation.json')
        for name in ('recipe_request.json','recipe_approval.yaml','recipe_lock.json'):
            if (dest/name).is_file():z.write(dest/name,name)
    return {**result,'directory':str(folder),'results_only_zip':str(archive),'zip_sha256':file_hash(archive)}


def prepare_recipe(path):
    spec,study,cfg,base,origin,dest,plan,index,source=context(path)
    records={name:read_result(dest,name) for name in ('audit','numerics','development','matching')}
    if records['audit']['status']!='passed' or records['numerics']['status']!='passed':
        raise ValueError('Artifact/rank audit must pass before proposing a recipe')
    winner=records['development']['winner']
    request=receipt(dest/'recipe_request.json',{'kind':'development_only_retraining_recipe_request',
        'investigation_sha256':read_sealed(dest/'investigation.json')['sha256'],
        'evidence_sha256':{k:v['sha256'] for k,v in records.items()},'recipe':winner,
        'training_backbone':'fresh retraining required, not historical D8 checkpoint reuse',
        'selection_role':'development','official_test_used_for_selection':False,
        'matching':{'qualified':records['matching']['qualified'],'required':records['matching']['required']},
        'numerical_unqualified_retained':records['numerics']['unqualified_after_same_settings_retry'],
        'scope':'lock an investigational recipe for future training design; no training or independent evaluation consent',
        'independent_test_authorized':False,'automatic_approval':False})
    template=dest/'recipe_approval.yaml'
    if not template.exists():
        import yaml
        template.write_text(yaml.safe_dump({'action':'freeze_recipe','specification':str(path),'accept':False,
            'request_sha256':request['sha256'],'researcher':'luuvannhathao',
            'rationale':'Lock the reviewed development-only recipe for future fresh training; no official test authorization.'},sort_keys=False),encoding='utf-8')
    return request


def freeze_recipe(path,job):
    spec,study,cfg,base,origin,dest,plan,index,source=context(path)
    req=read_sealed(dest/'recipe_request.json')
    if (req.get('kind')!='development_only_retraining_recipe_request' or req.get('selection_role')!='development'
        or req.get('official_test_used_for_selection') is not False or req.get('independent_test_authorized') is not False
        or set(req.get('evidence_sha256',{}))!={'audit','numerics','development','matching'}):
        raise ValueError('Only the reviewed development-only request can be locked')
    if job.get('accept') is not True or not job.get('researcher','').strip() or not job.get('rationale','').strip():
        raise ValueError('Review the concrete recipe request, then explicitly set accept:true in a copied freeze YAML')
    if job.get('request_sha256')!=req['sha256']:
        raise ValueError('Copy the printed recipe request SHA256 into the approval YAML')
    if req['investigation_sha256']!=read_sealed(dest/'investigation.json')['sha256']:
        raise ValueError('Recipe request uses another source/specification')
    for name,sha in req['evidence_sha256'].items():
        if read_result(dest,name)['sha256']!=sha:raise ValueError('Recipe evidence changed')
    return receipt(dest/'recipe_lock.json',{'kind':'investigational_recipe_lock','request':req,
        'researcher':job['researcher'].strip(),'rationale':job['rationale'].strip(),
        'approved':True,'fresh_training_pending':True,'independent_test_authorized':False,
        'lock_is_not_training_or_ood_authorization':True})
