"""Validation-gated research execution for discriminative metric adaptation.

The default phase runs an oracle capacity diagnostic, not a full multi-seed
sweep. Test outcomes never decide whether to run a seed or tune a setting.
"""
from __future__ import annotations
import copy
import csv
import gc
import hashlib
import json
import logging
from pathlib import Path
import numpy as np
import torch
import yaml

from ..utils.config import output_dir,path_of,validate_config
from ..utils.io import dump_yaml,write_csv,lock_fingerprints
from ..utils.runtime import init_runtime,progress,resolve_device
from ..engine.curriculum import train_curriculum,retire_stage_checkpoints,stage_configuration,config_digest
from ..engine.checkpoint import environment_identity


def _variant_name(mode):
    return 'full' if mode=='bmrga' else mode


def make_run_config(cfg,mode,seed,protocol_sha):
    result=copy.deepcopy(cfg)
    roadmap=cfg['experiments']['roadmap']
    result['project'].update(seed=seed,variant=_variant_name(mode),protocol_sha256=protocol_sha,
        mechanism_version='discriminative_utility',output_dir=str(path_of(roadmap['output_dir'])/'runs'),
        run_name=f'{_variant_name(mode)}__seed_{seed}')
    result['model']['geometry_mode']=mode
    if mode=='displacement_matched_gating':
        result['training']['curriculum']['displacement_reference_run']=str(
            path_of(roadmap['output_dir'])/'runs'/f'full__seed_{seed}')
    result['experiments']={'enabled':False}
    result.pop('paper_reporting',None)
    validate_config(result,purpose='training')
    return result


def _planned_configuration(cfg,item,protocol_sha):
    result=make_run_config(cfg,item['mode'],item['seed'],protocol_sha)
    if item['variant']=='without_utility':
        result['project'].update(variant=item['variant'],run_name=item['run_name'])
        result['training']['curriculum']['losses']['eta_utility']=0.
    return result


def _load_selected(cfg,record):
    from ..models.network import BMRGANet
    from ..models.encoders import load_processors
    from ..engine.runner import _safe_load
    device=resolve_device(cfg)
    saved=_safe_load(Path(record['checkpoint']))
    if saved['versions']['source_sha256']!=environment_identity(device)['source_sha256']:
        raise ValueError('Diagnostic checkpoint source differs from current objective implementation')
    if saved['versions']['source_sha256']!=record['source_sha256']:
        raise ValueError('Diagnostic checkpoint source differs from the selected stage provenance')
    tokenizer,processor=load_processors(cfg)
    model=BMRGANet(cfg).to(device)
    model.load_state_dict(saved['model'],strict=True)
    if record.get('car_handoff'):
        from ..engine.correctness_selection import load_handoff
        load_handoff(model,record['car_handoff'],record['checkpoint_sha256'])
    model.configure_stage('joint');model.requires_grad_(False);model.eval()
    del saved
    return model,tokenizer,processor,device


def _validation_diagnostic(cfg,record,name,*,oracle=False,locked_threshold=None):
    from ..engine.curriculum import validation_diagnostic_loader
    from ..engine.discriminative_diagnostics import capture_diagnostics
    if not record.get('source_sha256'):
        raise ValueError('Validation diagnostic selected-stage provenance requires source_sha256')
    root=output_dir(cfg)/'roadmap_diagnostics'/name
    threshold=record['threshold'] if locked_threshold is None else locked_threshold
    identity={'checkpoint_sha256':record['checkpoint_sha256'],'source_sha256':record['source_sha256'],'threshold':threshold,
        'threshold_source':'selected_checkpoint_validation' if locked_threshold is None else 'base_checkpoint_validation',
        'seed':cfg['project']['seed'],'dataset':cfg['data']['dataset'],
        'protocol_sha256':cfg['project']['protocol_sha256'],'mechanism_version':cfg['project']['mechanism_version'],
        'evidence_status':cfg['project'].get('evidence_status','pending'),
        'variant':cfg['project']['variant'],'stage':record['stage']}
    identity.update(validation_sha256=record['data_fingerprints']['validation']['sha256'],
                    validation_records=record['data_fingerprints']['validation']['records'])
    if record.get('car_handoff'):identity['car_handoff_sha256']=record['car_handoff']['sha256']
    saved=root/'result.yaml'
    binding={'identity':identity,'options':cfg['evaluation']['discriminative']['settings'],'oracle':oracle}
    if saved.is_file():
        result=yaml.safe_load(saved.read_text(encoding='utf8'))
        if result.get('binding')!=binding:raise ValueError('Diagnostic identity/configuration changed')
        manifest=yaml.safe_load((root/'manifest.yaml').read_text(encoding='utf8'))
        if manifest.get('status')!='complete':raise ValueError('Diagnostic is incomplete')
        for filename,checksum in manifest['files'].items():
            if hashlib.sha256((root/filename).read_bytes()).hexdigest()!=checksum:
                raise ValueError('Diagnostic artifact bytes changed')
        return result
    model,tokenizer,processor,device=_load_selected(cfg,record)
    loader,selected=validation_diagnostic_loader(model,cfg,device,tokenizer,processor)
    result=capture_diagnostics(model,loader,selected,device,threshold,root,identity,oracle=oracle)
    record={'binding':binding,'utility':result['utility'],'correctness':result['correctness']}
    dump_yaml(saved,record)
    del model,loader,result
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return record


def _gates(phase,result,settings):
    criteria=settings['gates'];passed=False;details={}
    if phase=='oracle':
        row=next(row for row in result['utility'] if row['condition']=='oracle_expanded')
        value=row['oracle_corrected_fraction']
        numerical=row['reference_corrected_fraction']
        passed=(value is not None and value>=criteria['oracle_corrected_fraction'] or
                numerical is not None and numerical>=criteria['oracle_corrected_fraction'])
        details={'corrected_fraction':value,'minimum':criteria['oracle_corrected_fraction'],
                 'numerical_reference_corrected_fraction':numerical,'numerical_reference_samples':row['reference_samples'],
                 'reference_sampling':'up to the configured number of validation base errors, in manifest order',
                 'interpretation':'Feasible correction diagnostic, not an accuracy guarantee or an expressiveness impossibility proof'}
    elif phase=='reliability':
        quality=result['correctness']
        gains=[{'modality':row['modality'],
                'auroc_gain':row['car_auroc']-row['entropy_auroc'] if row['car_auroc'] is not None else None,
                'brier_gain':row['entropy_brier']-row['car_brier']} for row in quality]
        passed=len(gains)==2 and all(row['auroc_gain'] is not None and
            row['auroc_gain']>criteria['correctness_min_auroc_gain'] and
            row['brier_gain']>criteria['correctness_min_brier_gain'] for row in gains)
        details={'modalities':gains,'missing_auroc_is_failure':True}
    elif phase=='utility':
        rows={row['condition']:row for row in result['utility']}
        full=rows['full'];gain=full['macro_f1']-rows['base']['macro_f1']
        ratio=full['beneficial_harmful_ratio']
        passed=gain>criteria['utility_min_gain'] and (full['beneficial_without_harm'] or ratio is not None and ratio>=criteria['beneficial_harmful_ratio'])
        details={'validation_macro_f1_gain':gain,'beneficial_harmful_ratio':ratio,
                 'beneficial_without_harm':full['beneficial_without_harm'],
                 'maximum_possible_macro_f1_gain':1-rows['base']['macro_f1'],
                 'ceiling_note':'If clean validation is perfect, correction utility is unidentifiable; predeclare a validation stress protocol, never use test for this gate'}
    return {'phase':phase,'passed':bool(passed),'selection_split':'validation','details':details,
            'is_scientific_acceptance':False}


def _read_csv(path):
    with Path(path).open(encoding='utf8',newline='') as handle:return list(csv.DictReader(handle))


def summarize(cfg,plan,root):
    from .seed_statistics import seed_contrasts,_scores
    summary=[];inventory=[]
    for item in progress(plan,cfg,desc='Collect completed test runs',unit='run'):
        run=root/'runs'/item['run_name'];destination=run/cfg['evaluation']['output_subdir']
        marker=destination/'evaluation_manifest.yaml'
        if not marker.is_file():
            inventory.append({**item,'status':'unexecuted'});continue
        manifest=yaml.safe_load(marker.read_text(encoding='utf8'))
        if manifest.get('status')!='complete':
            inventory.append({**item,'status':'incomplete_evaluation'});continue
        checksum=manifest['identity']['checkpoint_sha256']
        rows=_read_csv(destination/'summary.csv')
        if ([row['split'] for row in rows]!=cfg['data']['test_splits'] or
                any(row['checkpoint_sha256']!=checksum or row['variant']!=item['variant'] or
                    int(row['seed'])!=item['seed'] for row in rows)):
            raise ValueError('Summary checkpoint/seed/variant/split provenance differs from plan')
        receipt_path=run/'result_completion.yaml'
        if not receipt_path.is_file():
            inventory.append({**item,'status':'evaluation_complete_pending_result_commit'});continue
        receipt=yaml.safe_load(receipt_path.read_text(encoding='utf8'))
        for name,expected in receipt['files'].items():
            if hashlib.sha256((run/name).read_bytes()).hexdigest()!=expected:raise ValueError('Completed result artifact changed')
        summary.extend(rows);inventory.append({**item,'status':'complete','checkpoint_sha256':checksum})
    dump_yaml(root/'run_inventory.yaml',{'runs':inventory,'completed':sum(row['status']=='complete' for row in inventory),'expected':len(plan)})
    if not summary:return {'status':'unexecuted','completed':0,'expected':len(plan)}
    write_csv(root/'summary.csv',progress(summary,cfg,desc='Write test summary only',unit='split'))
    statistics=cfg['experiments']['roadmap']['statistics']
    scopes=statistics['scopes']
    settings={'reference':'full','scopes':scopes,'metrics':statistics['metrics'],'confidence':statistics['confidence'],
              'primary_controls':statistics['primary_controls'],
              'primary_scope':statistics['primary_scope'],'primary_metric':statistics['primary_metric'],'expected_seeds':cfg['experiments']['roadmap']['seeds']}
    contrasts=seed_contrasts(summary,settings)
    if contrasts:write_csv(root/'paired_seed_statistics.csv',contrasts)
    aggregates=[]
    for variant in sorted({row['variant'] for row in summary}):
        for split in scopes:
            for metric in statistics['metrics']:
                seeds=sorted({row['seed'] for row in summary if row['variant']==variant})
                scores=[value for seed in seeds if (value:=_scores(
                    [row for row in summary if row['variant']==variant and row['seed']==seed],split,metric)) is not None]
                if scores:aggregates.append({'variant':variant,'split':split,'metric':metric,'seed_count':len(scores),
                    'mean':float(np.mean(scores)),'sample_sd':float(np.std(scores,ddof=1)) if len(scores)>1 else None})
    write_csv(root/'aggregate.csv',aggregates)
    complete=all(item['status']=='complete' for item in inventory)
    result={'status':'complete' if complete else 'partial','completed':sum(row['status']=='complete' for row in inventory),
            'expected':len(plan),'targets':cfg['experiments']['roadmap']['targets'],
            'research_readiness':'unproven_independent_replication_and_mechanism_comparisons_required',
            'historical_reference':cfg['experiments']['roadmap']['historical_reference'],
            'benchmark_interpretation_declaration':cfg['experiments']['roadmap']['benchmark_interpretation'],
            'independent_holdout_certified':False}
    dump_yaml(root/'research_status.yaml',result)
    return result


def _commit_results(cfg,record,cleanup):
    run=output_dir(cfg);destination=run/cfg['evaluation']['output_subdir']
    manifest=yaml.safe_load((destination/'evaluation_manifest.yaml').read_text(encoding='utf8'))
    if manifest.get('status')!='complete' or manifest['identity']['checkpoint_sha256']!=record['checkpoint_sha256']:
        raise ValueError('Cannot clean weights before validation-selected test artifacts are complete')
    stage=yaml.safe_load((run/'stage_completion.yaml').read_text(encoding='utf8'))
    if stage.get('checkpoint_sha256')!=record['checkpoint_sha256'] or stage.get('source_sha256')!=environment_identity(torch.device('cpu'))['source_sha256']:
        raise ValueError('Selected stage checkpoint/source differs from the completed evaluation')
    from ..engine.checkpoint import _hash_artifact
    if _hash_artifact(run/'best.pt',cfg)!=record['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed before result commitment')
    rows=_read_csv(destination/'summary.csv')
    if ([row['split'] for row in rows]!=cfg['data']['test_splits'] or
            set(manifest.get('test_fingerprints',{}))!=set(cfg['data']['test_splits']) or
            any(row.get('checkpoint_sha256')!=record['checkpoint_sha256'] or
                int(row.get('seed',-1))!=cfg['project']['seed'] or
                float(row.get('threshold',-1))!=record['threshold'] for row in rows)):
        raise ValueError('Test summary lacks complete selected-checkpoint/split/seed/threshold evidence')
    for split in cfg['data']['test_splits']:
        expected=manifest['test_fingerprints'][split]['samples']
        if cfg['evaluation']['save_predictions']:
            predictions=_read_csv(destination/f'predictions_{split}.csv')
            if (len(predictions)!=expected or len({row['id'] for row in predictions})!=expected or
                    any(row.get('checkpoint_sha256')!=record['checkpoint_sha256'] or row.get('split')!=split for row in predictions)):
                raise ValueError('Test prediction inventory is incomplete or belongs to another checkpoint')
        if cfg['evaluation']['save_confusion_matrix']:
            confusion=_read_csv(destination/f'confusion_matrix_{split}.csv')
            if len(confusion)!=cfg['model']['num_classes'] or sum(int(row[f'pred_{c}']) for row in confusion for c in range(cfg['model']['num_classes']))!=expected:
                raise ValueError('Test confusion counts do not cover the evaluated split')
    evidence_roots=(destination,run/cfg['evaluation']['discriminative']['validation_output_subdir'])
    if 'diverge' in cfg and cfg['diverge']['correctness']['enabled']:
        evidence_roots+=(run/cfg['diverge']['correctness']['output_subdir'],)
    files={str(path.relative_to(run)):hashlib.sha256(path.read_bytes()).hexdigest()
           for evidence_root in evidence_roots for path in evidence_root.rglob('*')
           if path.is_file() and path.suffix in (('.csv','.yaml','.json','.npz') if 'diverge' in cfg else ('.csv','.yaml','.json'))}
    if str((destination/'summary.csv').relative_to(run)) not in files:raise ValueError('Test summary is missing')
    receipt={'status':'complete','checkpoint_sha256':record['checkpoint_sha256'],'files':files,
             'checkpoint_retired':cleanup,'config_sha256':config_digest(cfg)}
    dump_yaml(run/'result_completion.yaml',receipt)
    if cleanup:
        dump_yaml(run/'stage_completion.yaml',{**stage,'retired_after_stage':'verified_test_serialization'})
        for name in ('last.pt','best.pt'):
            path=run/name
            if path.is_symlink():raise ValueError('Refusing checkpoint symlink cleanup')
            if path.is_file():
                print(f'Retire completed {cfg["project"]["run_name"]}/{name}: {path.stat().st_size:,} bytes; verified test CSVs preserved',flush=True)
                path.unlink()


def run_roadmap(cfg):
    settings=cfg['experiments']['roadmap'];root=path_of(settings['output_dir'])
    root.mkdir(parents=True,exist_ok=True)
    protocol=copy.deepcopy(cfg)
    for key in ('phase','reporting','cleanup_checkpoints','historical_reference'):
        protocol['experiments']['roadmap'].pop(key)
    source=environment_identity(torch.device('cpu'))['source_sha256']
    protocol_sha=lock_fingerprints(root/'protocol.yaml',{'configuration':protocol,'source_sha256':source},'discriminative_utility_roadmap')['sha256']
    plan=[]
    for mode in settings['variants']:
        for seed in settings['seeds'] if mode in settings['multiseed_variants'] else [settings['pilot_seed']]:
            plan.append({'variant':_variant_name(mode),'mode':mode,'seed':seed,'run_name':f'{_variant_name(mode)}__seed_{seed}'})
    if cfg['training']['curriculum']['losses']['eta_utility']>0:
        seed=settings['pilot_seed']
        plan.append({'variant':'without_utility','mode':'bmrga','seed':seed,'run_name':f'without_utility__seed_{seed}'})
    dump_yaml(root/'plan.yaml',{'protocol_sha256':protocol_sha,'runs':plan,'run_count':len(plan)})
    for item in plan:
        dump_yaml(root/'configs'/(item['run_name']+'.yaml'),_planned_configuration(cfg,item,protocol_sha))
    if settings['phase']=='summarize':return summarize(cfg,plan,root)
    pilot=make_run_config(cfg,'bmrga',settings['pilot_seed'],protocol_sha)
    init_runtime(pilot,'DISCRIMINATIVE ROADMAP')
    from ..engine.workflow import ensure_prepared
    ensure_prepared(pilot)
    print(f'Roadmap phase={settings["phase"]}; registered comparison runs={len(plan)}; progression uses validation only',flush=True)
    for phase,stage in (('oracle','base'),('reliability','evidence'),('utility','evidence')):
        result=train_curriculum(pilot,through=stage)
        diagnostics=_validation_diagnostic(pilot,result['selected'],'oracle' if phase=='oracle' else 'frozen_adaptation',
            oracle=phase=='oracle',locked_threshold=result['stages']['base']['threshold'])
        gate=_gates(phase,diagnostics,settings)
        dump_yaml(root/f'{phase}_gate.yaml',gate)
        print(f'Validation gate {phase}: {"PASS" if gate["passed"] else "STOP"} | {gate["details"]}',flush=True)
        if not gate['passed'] or settings['phase']==phase:
            return {'status':'phase_complete' if gate['passed'] else 'stopped_at_validation_gate','phase':phase,'gate':gate}
    from ..engine.runner import evaluate
    for item in progress(plan,cfg,desc='Controlled matched comparisons',unit='run'):
        effective=_planned_configuration(cfg,item,protocol_sha)
        destination=output_dir(effective)
        committed=destination/'result_completion.yaml'
        if committed.is_file():
            receipt=yaml.safe_load(committed.read_text(encoding='utf8'))
            if receipt.get('config_sha256')!=config_digest(effective):raise ValueError('Completed run configuration changed')
            for name,checksum in receipt['files'].items():
                if hashlib.sha256((destination/name).read_bytes()).hexdigest()!=checksum:raise ValueError('Retained test result bytes changed')
            if settings['cleanup_checkpoints'] and not receipt.get('checkpoint_retired'):
                completed=train_curriculum(effective)
                retire_stage_checkpoints(effective,completed)
                _commit_results(effective,completed['selected'],True)
                continue
            if receipt.get('checkpoint_retired'):
                for name in ('best.pt','last.pt'):
                    path=destination/name
                    if path.is_symlink():raise ValueError('Retirement refuses symlinks')
                    if path.is_file():
                        from ..engine.checkpoint import _hash_artifact
                        if name=='best.pt' and _hash_artifact(path,effective)!=receipt['checkpoint_sha256']:
                            raise ValueError('Leftover selected checkpoint differs from retirement receipt')
                        path.unlink()
            continue
        trained=train_curriculum(effective)
        # Frozen validation analyses and test evaluation use the ordinary common
        # engine, including its exact selected-checkpoint/threshold checks.
        evaluation_dir=destination/effective['evaluation']['output_subdir']
        if evaluation_dir.exists():
            marker=evaluation_dir/'evaluation_manifest.yaml'
            previous=yaml.safe_load(marker.read_text(encoding='utf8')) if marker.is_file() else None
            if previous and previous.get('status')=='complete':
                if previous['identity']['checkpoint_sha256']!=trained['selected']['checkpoint_sha256']:
                    raise ValueError('Existing evaluation belongs to another checkpoint')
                result=previous
            else:
                index=1
                while evaluation_dir.with_name(evaluation_dir.name+f'_incomplete_{index}').exists():index+=1
                archived=evaluation_dir.with_name(evaluation_dir.name+f'_incomplete_{index}')
                if not archived.resolve().is_relative_to(destination.resolve()):raise ValueError('Evaluation recovery path escapes run')
                evaluation_dir.rename(archived)
                logging.warning('Preserved interrupted evaluation in %s; recomputing from the selected checkpoint',archived)
                result=evaluate(trained['config'])
        else:
            result=evaluate(trained['config'])
        if settings['cleanup_checkpoints']:retire_stage_checkpoints(effective,trained)
        _commit_results(effective,trained['selected'],settings['cleanup_checkpoints'])
        del trained,result
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    return summarize(cfg,plan,root)
