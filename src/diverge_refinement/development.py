"""Development-only fixed-checkpoint policies, paired ranking and strict controls."""
from __future__ import annotations
import copy
import gc
import json
import statistics
from contextlib import contextmanager
import torch
from diverge_v2.provenance import read_sealed,read_csv,write_csv,file_hash,digest
from .protocol import context,policies,require_development,rank_candidates,receipt,read_result
from .workflow import finish


@contextmanager
def loaded(item,cfg,base,origin,dest):
    from diverge_direction.model import RecipientModel
    from diverge_v2.canonical import load_bundle
    from bmrga.utils.runtime import init_runtime,resolve_device
    run=origin/'core'/item['run_id'];meta=read_sealed(run/'evaluation_bundle.json')
    runtime=copy.deepcopy(base)
    runtime['training'].update(eval_batch_size=meta['eval_batch_size'],precision=meta['precision'])
    runtime['project'].update(seed=item['seed'],output_dir=str(dest/'runtime'/item['run_id']),run_name=item['run_id'])
    init_runtime(runtime,'REFINEMENT DEVELOPMENT '+item['run_id'])
    device=resolve_device(runtime)
    if device.type!='cuda':raise RuntimeError('Real development sweeps/matching require CUDA on Vast')
    model=RecipientModel(cfg,runtime,item['variant']).to(device)
    complete=read_sealed(run/'completion.json')
    load_bundle(run,model,expected_binding=complete['binding'],cfg=cfg,base=base)
    try:yield model,runtime,device,meta,complete
    finally:
        del model;gc.collect();torch.cuda.empty_cache()


def dataset(cfg,base,origin):
    from bmrga.models.encoders import load_processors
    from diverge_v2.controller import prepare_roles
    from diverge_direction.execution import require_membership
    require_membership(cfg,base)
    prior=file_hash(origin/'data_roles.json')
    tokenizer,processor=load_processors(base)
    roles,record=prepare_roles(cfg,base,tokenizer,processor)
    if file_hash(origin/'data_roles.json')!=prior:raise ValueError('Original role partition changed')
    return roles


def forward(model,encoded,base,policy,controls):
    from diverge_v2.canonical import classify
    from diverge_v2.diagnostics import _apply_bias
    from diverge_v2.loss import unchanged_eval
    with unchanged_eval(model),torch.no_grad():
        if policy['kind'] in ('base','bias_only','scalar_margin'):
            output=classify(model,encoded,base,adapt=False)
            if policy['kind']!='base':
                control=controls[policy['kind']]
                if not control['qualified'] or control['fit_role']!='fit':raise ValueError('Simple control needs qualified train-fit coefficients')
                output={**output,'logits':_apply_bias(output,control)}
            return output
        old_objective=model.variant['objective']
        try:
            model.variant['objective']=policy['objective']
            q=(torch.full((len(encoded['text']),2,model.classes),1/model.classes,device=encoded['text'].device)
               if policy['target']=='uniform' else None)
            return classify(model,encoded,base,adapt=True,solver_steps=policy['solver_steps'],q_override=q,
                            transfer_override=policy['transfer'],coupling_override='none')
        finally:model.variant['objective']=old_objective


def score(output,rows,policy,seed,base):
    from diverge_v2.diagnostics import _records
    from diverge_v2.metrics import choose_threshold,score_records
    require_development(rows)
    records=_records(rows,output['logits'],.5,policy['policy_id'])
    threshold,_=choose_threshold(records,base['training']['threshold'],base)
    scores={view:score_records([r for r in records if r['view']==view],base['data']['labels'],threshold)[0]['macro_f1']
            for view in sorted({r['view'] for r in rows})}
    return {**policy,'seed':seed,'threshold':threshold,'mean_macro_f1':statistics.mean(scores.values()),
        'worst_view_macro_f1':min(scores.values()),'per_view_macro_f1':scores,'role':'development',
        'official_test_used':False,'independently_retrained':False,
        'trained_checkpoint':'D8','target_or_solver_changes_are_inference_interventions':True}


def original_parity(output,rows,run,meta,cfg):
    from diverge_v2.canonical import parity
    from diverge_v2.diagnostics import _records
    actual=_records(rows,output['logits'],meta['threshold'],'native')
    probabilities=output['base_logits'].softmax(-1).cpu()
    logits=output['base_logits'].cpu()
    for i,row in enumerate(actual):
        for c in range(logits.shape[-1]):row.update({f'base_prob_{c}':float(probabilities[i,c]),f'base_logit_{c}':float(logits[i,c])})
    result=parity(read_csv(run/'development_predictions.csv'),actual,cfg['phase_b']['parity'],precision=meta['precision'])
    if result['status']!='passed':raise ValueError('Reloaded D8 cached development path does not reproduce canonical selection: '+str(result))
    return result


def sweep(path):
    spec,study,cfg,base,origin,dest,plan,index,report=context(path)
    investigation=read_sealed(dest/'investigation.json')
    if (dest/'development/receipt.json').exists():return read_result(dest,'development')
    audit=read_result(dest,'audit')
    if audit['status']!='passed':raise ValueError('Audit must pass before development sweep')
    roles=dataset(cfg,base,origin);registry=policies(spec['solver_steps']);all_rows=[];inputs={}
    from diverge_v2.diagnostics import encode
    from diverge_v2.data import role_loader
    from diverge_v2.matching import budgets
    from bmrga.utils.runtime import progress
    for seed in progress(spec['sweep_seeds'],base,desc='Development: five retained D8 bundles',unit='bundle'):
        run_id=f'D8__seed_{seed}';partial=dest/'development'/run_id/'result.json'
        item=next(r for r in plan['runs'] if r['run_id']==run_id);run=origin/'core'/run_id
        complete=read_sealed(run/'completion.json')
        evidence=['evaluation_bundle.json','development_predictions.csv','diagnostics/development_reference.json']
        for name in evidence:
            sha=file_hash(run/name)
            if complete['files'].get(name)!=sha:raise ValueError('Original development artifact changed: '+name)
            inputs[(run/name).relative_to(origin).as_posix()]=sha
        if partial.exists():
            saved=read_sealed(partial)
            if saved['investigation_sha256']!=investigation['sha256'] or saved['completion_sha256']!=complete['sha256']:
                raise ValueError('Stale partial development evidence')
            all_rows.extend(saved['rows']);continue
        with loaded(item,cfg,base,origin,dest) as (model,runtime,device,meta,complete):
            encoded,rows=encode(model,role_loader(roles['development'],cfg,runtime,seed,meta['selected_epoch'],views=cfg['selection']['views']),
                                runtime,device,'development')
            controls=json.loads((run/'diagnostics/development_reference.json').read_text(encoding='utf-8'))['bias_controls']
            native=forward(model,encoded,runtime,next(p for p in registry if p['policy_id']=='anchor_learned_directed_s10'),controls)
            parity=original_parity(native,rows,run,meta,cfg)
            results=[];references={}
            for policy in progress(registry,runtime,desc='Development q/objective/transfer/solver policies',unit='policy'):
                output=forward(model,encoded,runtime,policy,controls)
                results.append(score(output,rows,policy,seed,runtime))
                if policy['eligible_recipe']:
                    references[policy['policy_id']]={'role':'development','test_fitting':False,
                        'sample_keys_sha256':digest([(r['id'],r['view']) for r in rows]),
                        'input_keys_sha256':digest([(r['id'],r['view'],r['input_sha256']) for r in rows]),
                        'budget_distribution':budgets(output),'selected_epoch':meta['selected_epoch'],
                        'source_completion_sha256':complete['sha256']}
            saved=receipt(partial,{'investigation_sha256':investigation['sha256'],'completion_sha256':complete['sha256'],
                'rows':results,'references':references,'canonical_development_parity':parity,
                'original_bundle_state_sha256':meta['state_sha256'],'role':'development','official_test_used':False})
            all_rows.extend(saved['rows'])
    ranking=rank_candidates(all_rows,spec['sweep_seeds'])
    top=next(r for r in ranking if r['eligible_recipe'])
    policy=next(p for p in registry if p['policy_id']==top['policy_id'])
    winner={**policy,'development_score':top,'fresh_training_required':True,
            'selection_rule':'mean clean/stress development MF1, worst view mean, fewer solver steps, policy ID',
            'trained_reference':'five retained D8 bundles; not five newly trained copies of this policy',
            'uniform_transfer_aliases':'with uniform q and no coupling, all transfer gates have identical geometry' if policy['target']=='uniform' else None}
    write_csv(dest/'development/seed_metrics.csv',all_rows);write_csv(dest/'development/ranking.csv',ranking)
    return finish(dest,'development',investigation,{'role':'development','official_test_used':False,
        'seeds':spec['sweep_seeds'],'distinct_policies_per_bundle':len(registry),'head_policy_evaluations':len(all_rows),
        'ranking':ranking,'winner':winner,'input_files':inputs,'new_optimizer_steps':0,
        'fixed_q_transfer_aliases_deduplicated':True,'baseline_controls_are_recipe_candidates':False})


def matching(path):
    spec,study,cfg,base,origin,dest,plan,index,report=context(path)
    investigation=read_sealed(dest/'investigation.json')
    if (dest/'matching/receipt.json').exists():return read_result(dest,'matching')
    development=read_result(dest,'development');winner=development['winner'];roles=dataset(cfg,base,origin)
    from diverge_v2.matching import match_control
    from diverge_v2.diagnostics import encode
    from diverge_v2.data import role_loader
    from diverge_v2.canonical import classify
    from diverge_v2.loss import unchanged_eval
    from bmrga.utils.runtime import progress
    rows=[]
    for seed in progress(spec['sweep_seeds'],base,desc='Strict development control matching',unit='seed'):
        ref=read_sealed(dest/'development'/f'D8__seed_{seed}'/'result.json')['references'][winner['policy_id']]
        for arm in ('D4','D5'):
            run_id=f'{arm}__seed_{seed}';folder=dest/'matching'/run_id
            if (folder/'score.json').exists():
                saved=read_sealed(folder/'score.json')
                if saved['development_sha256']!=development['sha256']:raise ValueError('Stale matched development result')
                rows.append(saved['row']);continue
            item=next(r for r in plan['runs'] if r['run_id']==run_id)
            with loaded(item,cfg,base,origin,dest) as (model,runtime,device,meta,complete):
                encoded,observations=encode(model,role_loader(roles['development'],cfg,runtime,seed,ref['selected_epoch'],views=cfg['selection']['views']),runtime,device,'development')
                result=match_control(model,encoded,observations,cfg,runtime,meta['threshold'],ref,folder,completion_sha256=complete['sha256'])
                with unchanged_eval(model),torch.no_grad():
                    output=classify(model,encoded,runtime,adapt=True,control_scale=result['scales'])
                metric=score(output,observations,{'policy_id':run_id,'kind':'matched_control','eligible_recipe':False},seed,runtime)
                row={**metric,'qualified':result['qualified'],'normalized_errors':result['normalized_errors'],
                     'matching_sha256':result['sha256'],'comparison_target':winner['policy_id'],
                     'trained_checkpoint':arm,'threshold_refitted_on_development':True,
                     'criteria_and_tolerances_unchanged':True}
                receipt(folder/'score.json',{'row':row,'development_sha256':development['sha256']});rows.append(row)
    write_csv(dest/'matching/summary.csv',rows)
    return finish(dest,'matching',investigation,{'qualified':sum(r['qualified'] for r in rows),'required':10,
        'winner':winner['policy_id'],'development_sha256':development['sha256'],
        'matching_failures_preserved':True,'acceptance_criteria_weakened':False,
        'strict_matched_superiority_eligible':all(r['qualified'] for r in rows),'rows':rows})
