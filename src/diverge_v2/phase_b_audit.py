"""Read-only Phase A recovery audit. Never opens images or loads a model."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np

from .metrics import score_records
from .provenance import (ROOT,root_of,read_csv,read_sealed,sealed,verify_files,file_hash,
                         digest,write_json,write_csv,source_manifest)
from .reference import value_gradient
from bmrga.utils.runtime import progress


def _join(rows):
    values={(r['id'],r['view'],r['role']):r for r in rows}
    if len(values)!=len(rows):raise ValueError('Historical prediction keys are duplicated')
    return values


def audit(cfg,base,results=None):
    origin=Path(results or cfg['phase_b']['historical_results'])
    if not origin.is_absolute():origin=ROOT/origin
    origin=origin.resolve();destination=root_of(cfg)/'recovery'
    if origin==root_of(cfg).resolve() or root_of(cfg).resolve().is_relative_to(origin):
        raise ValueError('Recovery outputs must be outside the historical evidence tree')
    plan=read_sealed(origin/'development/plan.json');roles=read_sealed(origin/'data_roles.json')
    rows=[];reference_rows=[];links=0;source_records={}
    for item in progress(plan['runs'],base,desc='Read-only Phase A parity/provenance audit',unit='run'):
        run=origin/'development'/item['run_id'];completion=read_sealed(run/'completion.json')
        if completion['binding']['plan_sha256']!=plan['sha256'] or completion['binding']['roles_sha256']!=roles['sha256']:
            raise ValueError('Historical plan/role binding differs')
        verify_files(run,completion['files']);links+=len(completion['files'])
        selected=_join(read_csv(run/'development_predictions.csv'))
        with (run/'diagnostics/predictions.csv').open(encoding='utf8',newline='') as stream:
            full=_join([r for r in csv.DictReader(stream) if r['condition']=='full'])
        if selected.keys()!=full.keys():raise ValueError('Historical canonical/full coverage differs; no rows may be dropped')
        metadata=0;flips=0;maximum=0.;by_view=Counter();view_metrics={}
        for key,left in selected.items():
            right=full[key]
            if int(left['target'])!=int(right['target']) or float(left['threshold'])!=float(right['threshold']):metadata+=1
            if int(left['prediction'])!=int(float(left['prob_1'])>=float(left['threshold'])):raise ValueError('Historical selection threshold convention differs')
            if int(right['prediction'])!=int(float(right['prob_1'])>=float(right['threshold'])):raise ValueError('Historical diagnostic threshold convention differs')
            different=int(left['prediction'])!=int(right['prediction']);flips+=different;by_view[key[1]]+=different
            maximum=max(maximum,max(abs(float(left[k])-float(right[k])) for k in ('prob_0','prob_1')))
        for view in cfg['selection']['views']:
            a=[r for r in selected.values() if r['view']==view];b=[r for r in full.values() if r['view']==view]
            threshold=float(a[0]['threshold'])
            view_metrics[view]={'selected_macro_f1':score_records(a,base['data']['labels'],threshold)[0]['macro_f1'],
                                'diagnostic_macro_f1':score_records(b,base['data']['labels'],threshold)[0]['macro_f1']}
        best=run/'best.pt';available=best.is_file()
        if available and file_hash(best)!=completion['checkpoint_sha256']:raise ValueError('Historical checkpoint differs from its receipt')
        trained_repair=item['variant']['kind']=='geometry'
        retention=read_sealed(run/'retention.json') if (run/'retention.json').is_file() else None
        rows.append({'run_id':item['run_id'],'arm':item['arm'],'seed':item['seed'],'samples':len(selected),
            'decision_disagreements':flips,'metadata_disagreements':metadata,'maximum_probability_difference':maximum,
            'per_view_disagreements':dict(by_view),'per_view_macro_f1':view_metrics,
            'input_hash_status':'unavailable_in_historical_export','checkpoint_available':available,
            'checkpoint_sha256':completion['checkpoint_sha256'],
            'historical_retention_best_retained':retention.get('best_retained') if retention else None,
            'replay_status':'authentic_artifact_available_not_replayed' if available else 'replay_blocked_missing_artifact',
            'training_repair_required':trained_repair,'numerical_training_equivalence_claim':False,
            'repair_impact':'training_numerical' if trained_repair else 'diagnostic_only',
            'selection_qualified':False,'completion_sha256':completion['sha256']})
        frozen=run/'diagnostics/frozen_problems.npz'
        if frozen.is_file():
            refs=[r for r in read_csv(run/'diagnostics/reference.csv') if r.get('reference_kind')=='native_objective']
            with np.load(frozen,allow_pickle=False) as arrays:
                for record in refs:
                    index=int(record['sample_index']);prefix=f'sample_{index}__'
                    problem={k.removeprefix(prefix):arrays[k] for k in arrays.files if k.startswith(prefix) and not k.removeprefix(prefix).startswith(('native_delta','affine_class__','exact_class__'))}
                    if not problem:continue
                    for name in ('objective','classes'):problem[name]=problem[name].item()
                    delta=np.asarray(json.loads(record['reference_delta']),dtype=np.float64)
                    value,gradient=value_gradient(problem,delta.ravel())
                    eta=cfg['reference']['residual_eta']
                    residual=float(np.linalg.norm(delta-np.clip(delta-eta*gradient.reshape(delta.shape),problem['lower'],problem['upper']))/eta)
                    tolerance=cfg['reference']['qualification_tolerance']*max(1.,float(np.linalg.norm(delta)))
                    reference_rows.append({'run_id':item['run_id'],'sample_index':index,
                        'original_qualified':record.get('qualified')=='True','literal_objective':value,
                        'objective_recompute_error':abs(value-float(record['objective'])),
                        'literal_projected_residual':residual,'residual_tolerance':tolerance,
                        'independently_qualified':residual<=tolerance,
                        'maximum_target_mass_error':float(np.max(abs(problem['targets'].sum(-1)-1))),
                        'old_record_preserved':True,'re_solved':False})
        source_records[item['run_id']]={'binding':completion['binding'].get('numerical_sha256'),
                                       'execution':completion.get('execution_source_sha256')}
    counts={k:v['samples'] for k,v in roles['counts'].items()}
    expected={'fit':6499,'reliability_fit':1501,'calibration_A':500,'calibration_B':501,'development':999}
    if counts!=expected:raise ValueError('Phase A role manifest differs from the authoritative completed cohort')
    record=sealed({'kind':'phase_a_recovery_audit','historical_root':str(origin),'plan_sha256':plan['sha256'],
        'roles_sha256':roles['sha256'],'role_counts':counts,'runs':rows,'reference_records':len(reference_rows),
        'decision_disagreements':sum(r['decision_disagreements'] for r in rows),'prediction_rows':sum(r['samples'] for r in rows),
        'verified_file_links':links,'training_numerical_rerun_ids':[r['run_id'] for r in rows if r['training_repair_required']],
        'source_records':source_records,'historical_files_written':0,'official_test_opened':False,
        'candidate_freeze_allowed':False,'role_grouping_coverage':roles.get('source_grouping_status'),
        'numerical_source':source_manifest()['evaluation_sha256']})
    revision=destination/record['sha256'];revision.mkdir(parents=True,exist_ok=True)
    write_csv(revision/'prediction_parity_audit.csv',rows)
    write_csv(revision/'historical_fp64_recheck.csv',reference_rows or [{'status':'no_native_reference_artifacts'}])
    write_json(revision/'prediction_parity_summary.json',record)
    write_json(destination/'latest.json',{'path':revision.relative_to(root_of(cfg)).as_posix(),'audit_sha256':record['sha256']})
    return {'directory':str(revision),'summary':record}
