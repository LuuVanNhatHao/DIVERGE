"""Phase B coverage, qualified matched contrasts and export provenance.

Missing or failed scientific evidence is retained as a record, never converted
to a zero score, a successful comparison, or a completed table.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from .provenance import read_sealed,read_csv,write_csv,write_json,file_hash,digest,source_manifest
from .metrics import score_records
from .statistics import paired,holm


REQUIRED_INTERVENTIONS={'base','full','no_transfer','text_to_vision','vision_to_text',
    'uniform_reliability','entropy_reliability','uniform_evidence','base_anchors','uniform_anchors',
    'zero_coupling','text_side_only','vision_side_only','shuffled_donor','shuffled_anchors',
    'shuffled_reliability','shuffled_anchors_fixed_q','no_transfer_base_anchors',
    'base_fixed_05','full_fixed_05','base_development_threshold'}


def enrich(cfg,base,plan,root,tables,inventory,run_records,raw,effects):
    rows=[];parity=[];failures=[];claims=[];matched_effects=[];matched_raw=[]
    aliases=plan['aliases'];phase=plan['phase']
    canonical=lambda arm:aliases.get(arm,arm)
    for item in plan['runs']:
        run=root/phase/item['run_id'];complete=run_records.get(item['run_id']);missing=[]
        for name in ('prediction_parity.json','diagnostic_prediction_parity.json','evaluation_bundle.json'):
            path=run/name
            if not path.exists():missing.append(name);continue
            record=read_sealed(path)
            if 'parity' in name:
                parity.append({'run_id':item['run_id'],'path':name,**record})
                if record['status']!='passed':missing.append(name+':failed')
        if phase=='core':
            if not (run/'evaluation/manifest.json').exists():missing.append('official_evaluation')
            if item['arm'] in ('B8','B2','B11'):
                for split in base['data']['test_splits']:
                    path=run/'evaluation/diagnostics'/split
                    if not (path/'manifest.json').exists():missing.append('diagnostics/'+split);continue
                    conditions={r['condition'] for r in read_csv(path/'utility.csv')}
                    required=REQUIRED_INTERVENTIONS|{f'solver_{n}' for n in cfg['diagnostics']['solver_steps']}
                    if item['arm']=='B2':required.add('solver_on_static')
                    missing.extend('intervention/'+split+'/'+name for name in sorted(required-conditions))
            if item['variant']['kind'] in ('direct_logit','metric_gate') and not (run/'matching/matching.json').exists():
                missing.append('development_matching')
        if complete is not None:
            for path in sorted(run.glob('**/reference.csv')):
                for reference in read_csv(path):
                    if reference.get('qualified')=='False' or reference.get('gap_status')=='negative_gap_investigate':
                        failures.append({'run_id':item['run_id'],'path':path.relative_to(root).as_posix(),**reference})
        rows.append({'run_id':item['run_id'],'status':'complete_required_artifacts' if complete and not missing else 'incomplete',
                     'missing':missing,'measured':complete is not None})
    # An independently trained direct-logit/gate and its post-training matched
    # operating point are separate families. Failed matching stays in the plan.
    if phase=='core':
        for control in plan['comparison_families']['matched_controls']:
            values=[];qualified_seeds=[];unqualified=[]
            for seed in cfg['seeds']:
                reference_id=f'{canonical("B8")}__seed_{seed}';control_id=f'{canonical(control)}__seed_{seed}'
                path=root/phase/control_id
                if reference_id not in raw or control_id not in raw or not (path/'matching/matching.json').exists():
                    unqualified.append(seed);continue
                matching=read_sealed(path/'matching/matching.json')
                if not matching['qualified']:unqualified.append(seed);continue
                differences=[]
                for split in base['data']['test_splits'][1:]:
                    left=[r for r in raw[reference_id] if r['split']==split]
                    right=read_csv(path/'evaluation'/('matched_predictions_'+split+'.csv'))
                    if {(r['id'],int(r['target'])) for r in left}!={(r['id'],int(r['target'])) for r in right}:
                        raise ValueError('Matched-family prediction membership differs')
                    threshold=float(right[0]['threshold'])
                    if any(float(r['threshold'])!=threshold for r in right):raise ValueError('Matched threshold differs across rows')
                    differences.append(score_records(left,base['data']['labels'],float(left[0]['threshold']))[0]['macro_f1']-
                                       score_records(right,base['data']['labels'],threshold)[0]['macro_f1'])
                delta=float(np.mean(differences));values.append(delta);qualified_seeds.append(seed)
                matched_raw.append({'control':control,'seed':seed,'delta_macro_f1':delta,'scope':'post_training_matched'})
            record={'control':control,'candidate':'B8','eligible_for_holm':len(qualified_seeds)==len(cfg['seeds']),
                'qualified_seeds':qualified_seeds,'unqualified_or_missing_seeds':unqualified,'family':'matched_controls',
                'status':'pending_or_unqualified' if len(qualified_seeds)!=len(cfg['seeds']) else 'complete'}
            if values:record.update(paired(values,cfg['statistics']['confidence']))
            matched_effects.append(record)
        matched_effects=holm(matched_effects,plan['comparison_families']['matched_controls'],cfg['statistics']['alpha'])
        tables['S2'] += [{**r,'record_type':'matched_paired_effect'} for r in matched_effects]
    audit=None;pointer=root/'recovery/latest.json'
    if pointer.exists():
        location=root/json.loads(pointer.read_text(encoding='utf8'))['path']
        audit=read_sealed(location/'prediction_parity_summary.json')
        for r in read_csv(location/'prediction_parity_audit.csv'):
            tables['S1'].append({**r,'record_type':'original_phase_a_audit','evidence_level':'historical_development_only',
                                 'not_a_phase_b_training_run':True})
    else:tables['S1'].append({'status':'pending_remote_historical_audit','evidence_level':'none','record_type':'original_phase_a'})
    all_complete=phase=='core' and bool(rows) and all(r['status']=='complete_required_artifacts' for r in rows)
    for name,eligible,limitation in [
        ('trained_coupling_contrast','B11' in plan['arms'],'B11 omitted or not approved'),
        ('training_time_CAR_contribution',False,'No separately trained CAR-removal arm; inference interventions do not establish a training-time contribution'),
        ('matched_control_superiority',bool(matched_effects) and all(r['eligible_for_holm'] for r in matched_effects),'All five same-seed matches must qualify'),
        ('numerically_converged_default_solver',False,'Finite unrolled solver; convergence is measured per observation'),
        ('global_source_leakage_absence',False,'Original source IDs are incomplete and near-duplicate audit is bounded'),
        ('untouched_confirmatory_benchmark',False,'Previously inspected benchmarks; all Phase B results remain exploratory')]:
        claims.append({'claim':name,'design_eligible':eligible,'empirically_established':False,
            'claim_status':'not_tested' if not raw else 'unqualified',
            'review_owner':'researcher','interpretation_pending':bool(raw),'limitation':limitation})
    competitiveness=['B1','B2']+(['B_A2_reference'] if 'B_A2_reference' in plan['arms'] else [])
    if 'B_A2_reference' in plan['arms']:
        tables['S1'].append({'record_type':'prospective_core_reference','arm':'B_A2_reference',
            'source_development_arm':'A2','planned_core_seeds':plan['seed_roster'],
            'reuse_development_weights':False,'interpretation':'Exact recipe reference; B4 retains the selected evidence/coupling policy'})
    for name,contrasts in [('overall_competitiveness',competitiveness),('geometry_specific_utility',['B4','B9','B10']),
        ('learned_anchor_utility',['B5']),('directed_transfer_utility',['B6','B7']),('inference_adaptation_utility',['same_checkpoint_base_full'])]:
        claims.append({'claim':name,'contrasts':contrasts,'claim_status':'not_tested' if not raw else 'unqualified',
            'empirically_established':False,'review_owner':'researcher','interpretation_pending':bool(raw),
            'limitation':'Measured effects and uncertainty require scientific review; artifact completeness is not claim support'})
    tables['T3']=[{'status':'pending_phase_C_not_executed','evidence_level':'none','dataset':'mm_health',
                   'phase_b_is_not_external_validation':True}]
    return {'coverage':{'G7_passed':all_complete,'G8_scientific_review':'pending_researcher_review',
                'REMOTE_EXPERIMENT_VERIFIED':all_complete,'historical_recovery_audit_present':audit is not None,
                'unqualified_numerical_reference_records':len(failures)},
            'required_artifact_coverage':rows,'parity_records':parity,'numerical_failures':failures,
            'matched_effects':matched_effects,'matched_seed_effects':matched_raw,'claims':claims,
            'historical_audit_sha256':audit['sha256'] if audit else None,
            'approval_files':{p.relative_to(root).as_posix():file_hash(p) for p in (root/'approvals').glob('*.json')},
            'source_hashes':{k:source_manifest()[k] for k in ('training_sha256','evaluation_sha256','reporter_sha256')}}


def exports(cfg,root,destination,evidence):
    write_csv(destination/'required_artifact_coverage.csv',evidence['required_artifact_coverage'])
    write_csv(destination/'prediction_parity_audit.csv',evidence['parity_records'] or [{'status':'pending_remote_canonical_replay'}])
    write_csv(destination/'numerical_failures.csv',evidence['numerical_failures'] or [{'status':'no_failures_among_available_evidence','coverage_is_not_implied':True}])
    write_csv(destination/'matched_paired_effects.csv',evidence['matched_effects'] or [{'status':'pending'}])
    write_csv(destination/'matched_seed_effects.csv',evidence['matched_seed_effects'] or [{'status':'pending'}])
    write_csv(destination/'claim_eligibility.csv',evidence['claims'])
    write_json(destination/'approval_inventory.json',evidence['approval_files'])
    for name in ('selection_lock.json','official_evaluation_authorization.json'):
        if (root/name).exists():write_json(destination/name,read_sealed(root/name))
    write_json(destination/'readiness.json',{'LOCAL_IMPLEMENTATION_READY':'see source-bound PHASE_B_HANDOFF.json',
        **evidence['coverage'],'scientific_superiority_claimed':False,'test_status':cfg['selection']['test_status']})
