"""Dependency-complete DIVERGE experiments using the existing training engine."""
from __future__ import annotations
import copy
import gc
import hashlib
import json
import logging
from datetime import datetime,timezone
from pathlib import Path

import torch
import yaml

from ..utils.config import path_of,output_dir,validate_config
from ..utils.io import dump_yaml,lock_fingerprints
from ..utils.runtime import progress,init_runtime
from ..utils.diverge_config import seeds_for_variant
from ..engine.checkpoint import source_identity
from ..engine.curriculum import train_curriculum,config_digest


def _hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def _override(cfg,key,value):
    target=cfg
    fields=key.split('.')
    for part in fields[:-1]:
        if part not in target or not isinstance(target[part],dict):raise ValueError(f'Unknown override {key}')
        target=target[part]
    target[fields[-1]]=copy.deepcopy(value)


def ordered_variants(variants):
    result=[];active=set()
    def visit(name):
        if name in result:return
        if name in active:raise ValueError('Cyclic DIVERGE run dependencies')
        active.add(name)
        for dep in variants[name]['depends_on']:visit(dep)
        active.remove(name);result.append(name)
    for name in variants:visit(name)
    return result


def run_configuration(cfg,variant,seed,protocol_sha256):
    result=copy.deepcopy(cfg);suite=result['experiments']['diverge']
    definition=suite['variants'][variant]
    root=path_of(suite['output_dir'])
    for key,value in definition['overrides'].items():_override(result,key,value)
    result['experiments']={'enabled':False}
    result['project'].update(output_dir=str(root/'runs'),run_name=f'{variant}__seed_{seed}',
        seed=seed,variant=variant,protocol_sha256=protocol_sha256,method_display_name='DIVERGE' if variant=='full' else variant,
        encoder_regime='frozen' if result['model']['freeze_text'] and result['model']['freeze_vision'] else 'fine_tuned',
        seed_cohort='five_seed_pilot' if len(seeds_for_variant(cfg,variant))>1 else 'single_seed_exploratory')
    result['project']['data_lock_file']=str(root/'all_splits_lock.yaml')
    result['training']['data_lock_file']=str(root/'train_validation_lock.yaml')
    result['evaluation']['data_lock_file']=str(root/'test_lock.yaml')
    result['training']['curriculum'].update(partition_file=str(root/'train_partition.yaml'),
        displacement_reference_run=str(root/'runs'/f'full__seed_{seed}') if variant in ('displacement_matched_gating','direct_logit') else None)
    conventional=result['model'].get('fusion_mode','bmrga')!='bmrga'
    if conventional:
        result['evaluation']['discriminative']['enabled']=False
        result['training']['auxiliary_losses'].update(eta_base=0.,eta_modality=0.)
    if result['model']['geometry_mode']=='direct_logit':
        # Retain the same JDE/CAR observable features, held-out supervision and
        # head widths. The functional CAR->correction readout adds 2*C weights;
        # all are used, and there is no dormant parameter padding.
        m=cfg['model'];o=cfg['geometry']['discriminative'];f=4*m['embed_dim']+3*m['num_classes']+2*m['num_classes']*m['subprototypes_per_class']+4
        c=m['num_classes'];budget=(f+c+1)*o['evidence_hidden_dim']+c+(f+3)*o['correctness_hidden_dim']+2
        actual=budget+2*c
        if abs(actual-budget)/budget>cfg['diverge']['capacity_relative_tolerance']:
            raise ValueError('Direct-logit effective head capacity cannot meet declared tolerance')
        result['project']['capacity_matching']={'reference_head_parameters':budget,'control_head_parameters':actual,'difference':actual-budget}
    if variant=='capacity_matched_mlp':
        from ..models.discriminative import DiscriminativeGeometry
        # Count actual Full geometry using a private fork of RNG, without
        # changing subsequent model initialization for this training seed.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            m=cfg['model'];head=DiscriminativeGeometry(m['embed_dim'],m['num_classes'],m['subprototypes_per_class'],m['metric_rank'],cfg['geometry'])
            budget=sum(p.numel() for p in head.parameters());del head
        dim=cfg['model']['embed_dim'];classes=cfg['model']['num_classes']
        width=max(1,round((budget-classes)/(2*dim+classes+1)))
        result['model']['fusion_hidden_dim']=width
        result['project']['capacity_matching']={'reference_head_parameters':budget,'control_head_parameters':width*(2*dim+classes+1)+classes,
            'difference':width*(2*dim+classes+1)+classes-budget}
    # Detailed auxiliary fitting/sweeps apply to Full checkpoints. Ordinary
    # controls retain the same test protocol without unnecessary S4 refitting.
    result['diverge']['correctness']['enabled']=variant in ('full','original_frozen','alternative_ft','alternative_frozen')
    result['diverge']['diagnostics']['enabled']=not conventional and variant in ('full','original_frozen','alternative_ft','alternative_frozen')
    result['evaluation']['discriminative']['enabled']=result['diverge']['diagnostics']['enabled']
    result['diverge']['sensitivity']['enabled']=variant=='full'
    validate_config(result,purpose='training')
    return result


def build_plan(cfg,protocol_sha256='unlocked_plan'):
    suite=cfg['experiments']['diverge'];plan=[];seen={}
    for variant in ordered_variants(suite['variants']):
        definition=suite['variants'][variant]
        for seed in seeds_for_variant(cfg,variant):
            effective=run_configuration(cfg,variant,seed,protocol_sha256)
            semantic=copy.deepcopy(effective)
            for name in ('variant','method_display_name','run_name'):semantic['project'].pop(name,None)
            key=_hash(semantic)
            if key in seen:raise ValueError(f'Duplicate effective training configuration: {variant} and {seen[key]}')
            seen[key]=variant
            plan.append({'benchmark':cfg['data']['dataset'],'method':effective['project']['method_display_name'],
                'training_variant':variant,'seed':seed,'run_id':f'{variant}__seed_{seed}',
                'backbone_pair':[effective['model']['text_id'],effective['model']['vision_id']],
                'freeze_policy':[effective['model']['freeze_text'],effective['model']['freeze_vision']],
                'stages':effective['training']['curriculum']['stages'],'loss_config':{
                    **effective['training']['curriculum']['losses'],**effective['training']['auxiliary_losses']},
                'tables':definition['tables'],'dependencies':[f'{dep}__seed_{seed}' for dep in definition['depends_on']],
                'metric_estimand':suite['primary_estimand'],'status':'pending','config_sha256':config_digest(effective),
                'data_role_hash':None,'checkpoint_ref':None,'compute_estimate_seconds':None})
    registered={item['run_id'] for item in plan}
    if any(dependency not in registered for item in plan for dependency in item['dependencies']):
        raise ValueError('Seed policy omits a same-seed dependency; include the parent in multiseed_variants')
    return plan


def _event(root,value):
    record={'time_utc':datetime.now(timezone.utc).isoformat(),**value}
    with (root/'registry.jsonl').open('a',encoding='utf8') as handle:
        handle.write(json.dumps(record,sort_keys=True,allow_nan=False)+'\n');handle.flush()


def _evaluate_or_resume(cfg,trained):
    from ..engine.runner import evaluate
    destination=output_dir(cfg)/cfg['evaluation']['output_subdir']
    marker=destination/'evaluation_manifest.yaml'
    if destination.exists():
        if marker.is_file():
            saved=yaml.safe_load(marker.read_text(encoding='utf8'))
            if saved.get('status')=='complete':
                if saved['identity']['checkpoint_sha256']!=trained['selected']['checkpoint_sha256']:
                    raise ValueError('Existing evaluation differs from selected checkpoint')
                return saved
        # Preserve interrupted output. Completed, byte-committed results are
        # reused by verified_completed_result before reaching this branch.
        index=1
        while destination.with_name(destination.name+f'_incomplete_{index}').exists():index+=1
        archive=destination.with_name(destination.name+f'_incomplete_{index}')
        if not archive.resolve().is_relative_to(output_dir(cfg).resolve()):raise ValueError('Recovery destination escapes run')
        destination.rename(archive)
        logging.warning('Preserved incomplete evaluation in %s',archive)
    return evaluate(trained['config'])


def run_suite(cfg):
    suite=cfg['experiments']['diverge'];root=path_of(suite['output_dir'])
    if suite['action']=='cleanup':
        if not suite['cleanup_checkpoints']:raise ValueError('Enable cleanup_checkpoints and declare retention before cleanup')
        from .diverge_retention import registered_cleanup
        print('Verify and retire completed checkpoints only; no model loading, training or evaluation',flush=True)
        return registered_cleanup(cfg)
    if suite['action']=='summarize':
        from ..reporting.diverge import export_tables
        return export_tables(cfg)
    from .source_execution import run_pinned_source
    delegated=run_pinned_source(cfg)
    if delegated is not None:return delegated
    root.mkdir(parents=True,exist_ok=True)
    protocol=copy.deepcopy(cfg)
    for name in ('action','reporting','continue_on_error','cleanup_checkpoints','retention'):
        protocol['experiments']['diverge'].pop(name,None)
    source=source_identity()
    protocol_sha=lock_fingerprints(root/'protocol.yaml',{'configuration':protocol,'source_sha256':source},'diverge_completion_protocol')['sha256']
    plan=build_plan(cfg,protocol_sha)
    dump_yaml(root/'plan.yaml',{'protocol_sha256':protocol_sha,'source_sha256':source,'training_runs':len(plan),
        'compute_estimate_status':'unknown_until_actual_profiling','gate_policy':suite['gate_policy'],'runs':plan})
    for item in plan:
        dump_yaml(root/'configs'/(item['run_id']+'.yaml'),run_configuration(cfg,item['training_variant'],item['seed'],protocol_sha))
    selected=([item for item in plan if item['seed']==suite['pilot_seed'] and item['training_variant'] in suite['pilot_variants']]
              if suite['action']=='pilot' else plan)
    print(f'DIVERGE {cfg["data"]["dataset"]}: {len(plan)} registered training runs; action={suite["action"]}; active={len(selected)}; '
          f'checkpoint policy={"dependency_aware" if suite["cleanup_checkpoints"] else "retain_all"}',flush=True)
    if suite['action']=='plan':return {'status':'planned','training_runs':len(plan),'plan':str(root/'plan.yaml')}
    from ..engine.workflow import ensure_prepared
    from ..engine.curriculum import verified_completed_result
    from .roadmap import _commit_results,_validation_diagnostic,_gates
    init_runtime(cfg,'DIVERGE COMPLETION SUITE');ensure_prepared(cfg)
    retirement=None
    if suite['cleanup_checkpoints']:
        from .diverge_retention import CheckpointRetirement
        retirement=CheckpointRetirement(cfg,plan,source)
        retirement.sweep()
    failed=set();completed=[]
    for item in progress(selected,cfg,desc='DIVERGE registered comparisons',unit='run'):
        if set(item['dependencies'])&failed:
            failed.add(item['run_id']);_event(root,{**item,'status':'pending_failed_dependency'});continue
        effective=run_configuration(cfg,item['training_variant'],item['seed'],protocol_sha)
        try:
            existing=verified_completed_result(effective)
            if existing is not None:completed.append(item['run_id']);continue
            _event(root,{**item,'status':'running','source_sha256':source})
            if item['training_variant']=='full' and item['seed']==suite['pilot_seed']:
                for phase,stage in (('oracle','base'),('reliability','evidence'),('utility','evidence')):
                    pilot=train_curriculum(effective,through=stage)
                    diagnostic=_validation_diagnostic(effective,pilot['selected'],phase,oracle=phase=='oracle',locked_threshold=pilot['stages']['base']['threshold'])
                    gate=_gates(phase,diagnostic,{'gates':cfg['diverge']['pilot_gates']})
                    gate.update(policy='report_only',evidence_status='measured',scientific_acceptance=False)
                    dump_yaml(root/f'{phase}_gate.yaml',gate)
                    print(f'Original validation heuristic {phase}: {"PASS" if gate["passed"] else "FAIL"}; recorded, completion comparisons continue',flush=True)
            trained=train_curriculum(effective)
            _evaluate_or_resume(effective,trained)
            # Commit immutable test/diagnostic evidence before managed cleanup.
            _commit_results(effective,trained['selected'],cleanup=False)
            completed.append(item['run_id'])
            _event(root,{**item,'status':'complete','checkpoint_sha256':trained['selected']['checkpoint_sha256'],
                'data_role_hash':trained['selected']['data_fingerprints']['train_roles']['sha256']})
            if retirement is not None:retirement.after_run(item)
            del trained
        except (ValueError,RuntimeError,OSError,KeyError,TypeError) as error:
            failed.add(item['run_id']);_event(root,{**item,'status':'failed','exception':type(error).__name__,'reason':str(error)})
            if not suite['continue_on_error']:raise
            logging.exception('Registered run failed; retained for the report: %s',item['run_id'])
        finally:
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
    from ..reporting.diverge import export_tables
    report=export_tables(cfg)
    return {'status':'partial' if failed or len(completed)<len(plan) else 'complete',
            'completed_active':len(completed),'failed_active':sorted(failed),'registered':len(plan),'report':report}
