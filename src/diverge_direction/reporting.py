"""Remote raw-metric verification and fixed-family recipient-study reports."""
from __future__ import annotations
import json
from pathlib import Path
import statistics
import zipfile
import math
from numbers import Real

from diverge_v2.provenance import (ROOT,root_of,read_sealed,sealed,digest,file_hash,
    write_json,write_csv,write_immutable,read_csv,verify_files,writer_lock)
from diverge_v2.metrics import score_records
from diverge_v2.statistics import paired,holm
from .protocol import registered,qualify_run,remote_only
from .execution import require_membership,require_numerics


def paired_contrasts(seed_metrics,contrasts,seeds,options):
    lookup={(r['arm'],int(r['seed'])):float(r['primary_macro_f1']) for r in seed_metrics}
    rows=[]
    for left,right in contrasts:
        values=[lookup[left,s]-lookup[right,s] for s in seeds if (left,s) in lookup and (right,s) in lookup]
        row={'control':left+'-'+right,'candidate':left,'comparator':right,
             'eligible_for_holm':len(values)==len(seeds)}
        if values: row.update(paired(values,options['confidence']))
        rows.append(row)
    return holm(rows,[a+'-'+b for a,b in contrasts],options['alpha'])


def checked_metric(rows,labels,threshold):
    keys=[(r['id'],r.get('view','clean')) for r in rows]
    if not rows or len(set(keys)) != len(keys): raise ValueError('Prediction identities are empty/duplicated')
    if any(float(r['threshold']) != threshold for r in rows): raise ValueError('Per-row threshold mismatch')
    metric,pred,_=score_records(rows,labels,threshold)
    if any(int(r['prediction']) != int(p) for r,p in zip(rows,pred)): raise ValueError('Stored decisions do not match probabilities/threshold')
    return metric


def metrics_agree(calculated,record):
    for name,value in calculated.items():
        if isinstance(value,Real) and not isinstance(value,bool):
            if name not in record: return False
            try: actual=float(record[name])
            except (TypeError,ValueError): return False
            if not math.isclose(float(value),actual,rel_tol=1e-9,abs_tol=1e-12): return False
    return True


def _report(study,cfg,base):
    remote_only(); plan=registered(study,cfg,base)
    audit=require_membership(cfg,base); numeric=require_numerics(cfg,plan)
    root=root_of(cfg); runs={}; evaluations={}; matching={}
    for item in plan['runs']:
        run=root/'core'/item['run_id']; complete=qualify_run(run,plan,item)
        evaluation=read_sealed(run/'evaluation/manifest.json')
        if evaluation.get('evidence_status') != 'measured': raise ValueError('Smoke evaluation cannot qualify measured results')
        if evaluation['training_sha256'] != complete['sha256']: raise ValueError('Evaluation uses another selected model')
        from .protocol import require_evaluation
        authorization=require_evaluation(cfg,plan,item)
        if evaluation['authorization_sha256'] != authorization['sha256']: raise ValueError('Evaluation consent differs')
        verify_files(run/'evaluation',evaluation['files'])
        if set(evaluation['split_receipts']) != set(base['data']['test_splits']): raise ValueError('Incomplete five-split evaluation')
        runs[item['run_id']]=complete; evaluations[item['run_id']]=evaluation
        for target in ('D8','D1'):
            folder='matching' if target=='D8' else 'matching_D1'
            if (run/folder/'matching.json').is_file(): matching[item['run_id']+'/'+target]=read_sealed(run/folder/'matching.json')
    revision=digest({'plan':plan['sha256'],'evaluations':{k:v['sha256'] for k,v in evaluations.items()},
        'matching':{k:v['sha256'] for k,v in matching.items()},'numerics':numeric['sha256']})
    destination=root/'reports'/revision; index_path=destination/'report_index.json'
    if index_path.exists():
        index=read_sealed(index_path);verify_files(destination,index['files'])
        return {'directory':str(destination),'index':index,'readiness':json.loads((destination/'readiness.json').read_text(encoding='utf-8'))}
    seed_rows=[]; split_rows=[]; interventions=[]; geometry=[]; calibration=[]; factorial=[]; failures=[]; latency=[]; stress=[]; restricted=[]
    native={}; matched_scores={}
    for item in plan['runs']:
        run=root/'core'/item['run_id']; evaluated=evaluations[item['run_id']]
        selected=read_sealed(run/'evaluation_bundle.json'); threshold=selected['threshold']
        summaries=read_csv(run/'evaluation/summary.csv'); per_split={}
        for split in base['data']['test_splits']:
            rows=read_csv(run/'evaluation'/('predictions_'+split+'.csv'))
            metric=checked_metric(rows,base['data']['labels'],threshold)
            saved=next(r for r in summaries if r['split']==split and r['condition']=='native')
            if not metrics_agree(metric,saved):
                raise ValueError('Raw metric mismatch: '+item['run_id']+'/'+split)
            per_split[split]=metric['macro_f1'];native[item['run_id'],split]=rows
            common={'arm':item['arm'],'seed':item['seed'],'run_id':item['run_id'],'split':split}
            split_rows.append({**common,**metric,'threshold':threshold,'role':'ID' if split==base['data']['test_splits'][0] else 'OOD'})
            latency.append({**common,**json.loads((run/'evaluation'/('latency_'+split+'.json')).read_text(encoding='utf-8'))})
            diag=run/'evaluation/diagnostics'/split
            for name,table in [('utility.csv',interventions),('geometry.csv',geometry),('calibration.csv',calibration),('recipient_factorial.csv',factorial),('restricted_spectrum.csv',restricted)]:
                if not (diag/name).is_file(): raise ValueError('Missing diagnostic '+str(diag/name))
                table.extend({**common,**r} for r in read_csv(diag/name))
            stress_summary=read_csv(diag/'stress/summary.csv')
            if {r['condition'] for r in stress_summary} != {'vision_shift','text_shift','both_shift'}:
                raise ValueError('Incomplete three-condition stress evaluation')
            for summary in stress_summary:
                shifted=read_csv(diag/'stress'/(summary['condition']+'_predictions.csv'))
                if {(r['id'],int(r['target'])) for r in shifted} != {(r['id'],int(r['target'])) for r in rows}:
                    raise ValueError('Stress evaluation changed source membership/labels')
                shifted_metric=checked_metric(shifted,base['data']['labels'],threshold)
                if not metrics_agree(shifted_metric,summary):
                    raise ValueError('Stress raw metric mismatch')
                stress.append({**common,**summary})
            conditions={r['condition'] for r in read_csv(diag/'utility.csv')}
            required={'base','full','no_transfer','text_to_vision','vision_to_text','vision_side_only','text_side_only','zero_coupling'}
            if not required.issubset(conditions): raise ValueError('Incomplete mandatory interventions')
            for target in ('D8','D1'):
                key=item['run_id']+'/'+target
                if key not in matching: continue
                name='matched_predictions_'+split+'.csv' if target=='D8' else 'matched_D1_predictions_'+split+'.csv'
                adjusted=read_csv(run/'evaluation'/name)
                if {(r['id'],int(r['target'])) for r in adjusted} != {(r['id'],int(r['target'])) for r in rows}:
                    raise ValueError('Matched prediction membership/labels differ')
                adjusted_metric=checked_metric(adjusted,base['data']['labels'],threshold)
                matched_scores[item['run_id'],target,split]=adjusted_metric['macro_f1']
        ood=[per_split[s] for s in base['data']['test_splits'][1:]]
        seed_rows.append({'arm':item['arm'],'seed':item['seed'],'primary_macro_f1':statistics.mean(ood),
            'worst_domain_macro_f1':min(ood),'ID_macro_f1':per_split[base['data']['test_splits'][0]],
            'threshold':threshold,'split_macro_f1':per_split,'completion_sha256':runs[item['run_id']]['sha256']})
        for path in run.glob('**/reference.csv'):
            failures.extend({'run_id':item['run_id'],'path':path.relative_to(root).as_posix(),**r}
                for r in read_csv(path) if r.get('qualified')=='False' or r.get('gap_status')=='negative_gap_investigate')
    rankings=[]
    for arm in plan['arms']:
        values=[r['primary_macro_f1'] for r in seed_rows if r['arm']==arm]
        rankings.append({'arm':arm,'mean':statistics.mean(values),'sample_sd':statistics.stdev(values),'n_seeds':len(values),'unit':'fraction'})
    rankings.sort(key=lambda r:r['mean'],reverse=True)
    effects=paired_contrasts(seed_rows,plan['contrasts'],plan['seed_roster'],cfg['statistics'])
    matches=[]
    for target in ('D1','D8'):
        deltas=[]; qualified=[]
        for seed in plan['seed_roster']:
            match=matching[f'D5__seed_{seed}/'+target]
            if match['qualified']:
                left=next(r['primary_macro_f1'] for r in seed_rows if r['arm']==target and r['seed']==seed)
                right=statistics.mean(matched_scores[f'D5__seed_{seed}',target,s] for s in base['data']['test_splits'][1:])
                deltas.append(left-right);qualified.append(seed)
        row={'control':target+'-D5','candidate':target,'comparator':'D5','eligible_for_holm':len(qualified)==5,
             'qualified_seeds':qualified,'status':'complete' if len(qualified)==5 else 'unqualified_matches_preserved'}
        if deltas: row.update(paired(deltas,cfg['statistics']['confidence']))
        matches.append(row)
    matches=holm(matches,['D1-D5','D8-D5'],cfg['statistics']['alpha'])
    readiness={'LOCAL_IMPLEMENTATION_READY':True,'REMOTE_EXPERIMENT_VERIFIED':True,'G7_passed':True,
        'G8_scientific_review':'pending_researcher_review','measured_test_runs':45,'raw_metric_mismatches':0,
        'unqualified_numerical_reference_records':len(failures),'scientific_superiority_claimed':False,
        'test_status':'exploratory_previously_inspected_benchmarks','primary_candidate':'D8',
        'utility_conditioning_necessity_proven':False,'adaptive_recipient_selection_implemented':False}
    tables={'seed_metrics.csv':seed_rows,'ranking.csv':rankings,'split_metrics.csv':split_rows,
        'paired_effects.csv':effects,'matched_effects.csv':matches,'interventions.csv':interventions,
        'recipient_factorial.csv':factorial,'geometry.csv':geometry,'calibration.csv':calibration,
        'numerical_failures.csv':failures or [{'status':'no_unqualified_records_among_measured_cases'}],
        'latency.csv':latency,'stress_metrics.csv':stress,'restricted_spectrum.csv':restricted,
        'matching_audit.csv':[{'run_and_target':k,**v} for k,v in matching.items()]}
    for name,rows in tables.items(): write_csv(destination/name,rows)
    write_json(destination/'readiness.json',readiness)
    write_json(destination/'provenance.json',{'plan':plan,'completed_training':{k:v['sha256'] for k,v in runs.items()},
        'evaluations':{k:v['sha256'] for k,v in evaluations.items()},'membership':audit['sha256'],'numerics':numeric['sha256']})
    write_json(destination/'statistical_plan.json',{'primary_metric':'four_OOD_split_macro_f1_mean',
        'family':plan['contrasts'],'holm_family_size':len(plan['contrasts']),'primary_test':'paired_t',
        'exact_sign_flip':'sensitivity_only','matched_family':['D1-D5','D8-D5'],
        'seed_uncertainty':'five paired training seeds; not guaranteed statistical power'})
    import html
    def table(headers,rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr>'+''.join(
            '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
    page='<!doctype html><html lang="en"><meta charset="utf-8"><title>DIVERGE recipient study</title>'
    page+='<style>body{font:16px/1.65 system-ui;max-width:1100px;margin:40px auto;padding:20px;color:#18364a}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{border-bottom:1px solid #ccd9df;padding:10px;text-align:left}th{background:#edf5f6}code{overflow-wrap:anywhere}</style>'
    page+='<h1>DIVERGE recipient study: 45 measured runs</h1><p>Mean of four OOD split Macro-F1 values per seed; five paired training seeds. Values below are percentages; ± is sample SD across seeds.</p>'
    page+=table(['Arm','OOD Macro-F1 mean ± SD'],[[r['arm'],f"{100*r['mean']:.2f} ± {100*r['sample_sd']:.2f}"] for r in rankings])
    page+='<p>Artifact verification passed. Scientific review remains pending. Mirage-news results are exploratory; the highest observed mean does not establish superiority.</p>'
    page+='<h2>Prespecified paired contrasts</h2>'+table(['Contrast','Mean delta (pp)','Holm p','Rejected'],[[r['control'],f"{100*r['mean_delta']:+.2f}",r['holm_adjusted_p'],r['holm_reject_exploratory']] for r in effects])
    page+='<p>D6 is the vision-recipient affine-class/local-only control, distinct from the historical both-side exact A2 reference. D1 and D8 are both compared with D5. A transfer-vs-none contrast does not isolate learned utility conditioning.</p>'
    page+='<p>Unqualified numerical records: '+str(len(failures))+'. Failed displacement matching is preserved. Restricted task-Hessian rank excludes frozen coordinates, proximal and coupling terms; it measures capacity, not classification usefulness.</p>'
    page+='<p>Report revision: <code>'+revision+'</code></p><ul>'+''.join('<li><a href="'+name+'">'+name+'</a></li>' for name in tables)+'</ul></html>'
    (destination/'summary.html').write_text(page,encoding='utf-8')
    index=sealed({'kind':'direction_report','revision':revision,'plan_sha256':plan['sha256'],
        'extension_source_sha256':plan['extension_source_sha256'],
        'files':{p.name:file_hash(p) for p in destination.iterdir() if p.is_file() and p.name!='report_index.json'}})
    write_immutable(index_path,index);write_json(root/'reports/latest.json',{'path':str(index_path.relative_to(root))})
    return {'directory':str(destination),'index':index,'readiness':readiness}


def report(study,cfg,base):
    with writer_lock(root_of(cfg)):
        return _report(study,cfg,base)


def _export(study,cfg,base):
    remote_only(); result=_report(study,cfg,base);root=root_of(cfg)
    target=root/'exports'/('direction_45_'+result['index']['sha256']+'.zip');target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        receipt=read_sealed(target.with_suffix('.json'))
        if file_hash(target)!=receipt['sha256_zip']: raise ValueError('Existing export ZIP changed')
        return receipt
    files={}
    paths=[p for p in root.rglob('*') if p.is_file() and p.suffix not in ('.pt','.pth','.safetensors')
           and 'exports' not in p.relative_to(root).parts and p.name!='.writer.lock']
    source=registered(study,cfg,base)['source'];parent=__import__('diverge_v2.provenance',fromlist=['source_manifest']).source_manifest()
    source_files={**parent['files'],**parent['evaluation_files'],**source['files']}
    # Reporter code is not included in the old numerical inventory.
    source_files.update({p.relative_to(ROOT).as_posix():file_hash(p) for p in (ROOT/'src/diverge_v2').glob('*.py')})
    source_files.update({p.relative_to(ROOT).as_posix():file_hash(p) for p in (ROOT/'config').glob('*.yaml')})
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for path in sorted(paths):
            name=path.relative_to(root).as_posix();archive.write(path,name);files[name]=file_hash(path)
        for name,sha in sorted(source_files.items()):
            path=ROOT/name
            if file_hash(path)!=sha: raise ValueError('Source changed during export')
            archive.write(path,'source/'+name);files['source/'+name]=sha
    receipt=sealed({'kind':'direction_full_experimental_export','zip':str(target),'bytes':target.stat().st_size,
        'sha256_zip':file_hash(target),'report_sha256':result['index']['sha256'],'files':files,
        'checkpoints_included':False,'raw_predictions_included':True,'REMOTE_EXPERIMENT_VERIFIED':True})
    write_immutable(target.with_suffix('.json'),receipt)
    return receipt


def export(study,cfg,base):
    with writer_lock(root_of(cfg)):
        return _export(study,cfg,base)
