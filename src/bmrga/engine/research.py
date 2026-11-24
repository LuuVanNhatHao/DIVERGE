"""Checkpoint-bound, label-free interventions followed by retrospective metrics.

Clean encoder features are reused for geometry interventions. Corruptions operate
on raw images/tokens and therefore rerun encoders. No test fitting occurs here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from ..data.loader import make_loader, loader_from_dataset
from ..data.schema import fingerprint
from ..data.degradation import PerturbedDataset
from ..utils.io import write_csv, dump_yaml
from ..utils.runtime import move_batch, progress
from .checkpoint import capture_rng, restore_rng
from .metrics import report_and_metrics
from .mechanism import transition_details, transition_metrics
from .research_settings import artifact_names, research_settings
from .research_artifacts import finish_research
from .robustness import normalized_robustness_auc
from .adaptation_metrics import standardize_sample_record, adaptation_utility, stratified_utility
from .interventions import (InterventionConfig, split_derangement, permutation_identity,
    make_validation_relation_reference, save_validation_relation_reference, intervention_changes, fixed_head_state)
from .matching import fit_displacement_match, save_displacement_match


_LEGACY = {'base':'disable_adaptation','no_preservation':'disable_preservation',
           'text_to_vision':'vision_side_only','image_to_text':'text_side_only'}


def _numpy(value):
    return value.detach().float().cpu().numpy()


def _probabilities(scores):
    # Preserve the actual FP32 forward probabilities, but make every threshold
    # comparison in float64 so NumPy cannot round a Python threshold to FP32.
    return _numpy(scores.softmax(-1)).astype(np.float64, copy=False)


def _decision(probabilities, threshold):
    values=np.asarray(probabilities,dtype=np.float64)
    return (values[:,1]>=float(threshold)).astype(np.int64) if values.shape[1]==2 else values.argmax(1)


def _comparison_output(output):
    state=output['research_state']
    return {key:output[key].detach().cpu() for key in ('logits','weights_t','weights_v')} | {
        'research_state':{key:state[key].detach().cpu() for key in ('relation','bias')},
        'probabilities':_probabilities(output['logits'])}


def _condition_name(condition):
    return f'{condition["kind"]}:{float(condition["severity"]):g}'


def _derangement(ids, seed, split):
    """Historical import alias for the single canonical split permutation."""
    return split_derangement(ids,seed,split)


class ResearchEvaluator:
    def __init__(self, model, cfg, identity, destination, device, tokenizer, processor):
        self.model, self.cfg, self.identity = model, cfg, identity
        self.settings = research_settings(cfg)
        self.destination, self.device = Path(destination), device
        self.tokenizer, self.processor = tokenizer, processor
        self.root = self.destination/self.settings['output_subdir']
        self.root.mkdir(exist_ok=False)
        self.tables = {name: [] for name in artifact_names(self.settings)}
        self.scientific = self.settings.get('schema_version',1)==2
        self.supporting_files = []
        self.preservation_match = None
        self.geometric = cfg['model'].get('fusion_mode', 'bmrga') == 'bmrga'
        mode = cfg['model']['geometry_mode']
        self.mechanism = self.geometric and self.settings['mechanism']['enabled'] and mode in self.settings['mechanism']['modes']
        self.solver = self.geometric and self.settings['solver']['enabled'] and mode in self.settings['solver']['modes']
        self.mean_relation = None
        self.reference = None
        self.peak_allocated_bytes = self.peak_reserved_bytes = 0

    def _capture_cuda_peak(self):
        if self.device.type == 'cuda':
            self.peak_allocated_bytes = max(self.peak_allocated_bytes, torch.cuda.max_memory_allocated(self.device))
            self.peak_reserved_bytes = max(self.peak_reserved_bytes, torch.cuda.max_memory_reserved(self.device))

    def prepare(self):
        names=self.settings['mechanism']['interventions'] if self.mechanism else []
        need_mean='mean_relation' in names
        need_match='displacement_matched_preservation' in names
        if not need_mean and not need_match:
            return
        if need_match and 'matching' not in self.settings:
            raise ValueError('Matched preservation requires explicit research.matching YAML settings')
        from .evaluation import records_identity
        settings = self.settings['mechanism']
        split = settings['relation_reference_split']
        if split!='validation':raise ValueError('Research fitting is validation-only')
        loader_cfg = copy.deepcopy(self.cfg)
        loader_cfg['training']['eval_batch_size'] = self.cfg['training']['cpu_batch_size'] if self.cfg['training']['eval_batch_size'] == 'auto' else self.cfg['training']['eval_batch_size']
        loader = make_loader(loader_cfg, split, self.tokenizer, self.processor, False)
        source={row['id']:row for row in loader.dataset.rows}
        cache=[]; reference_rows=[]; relations=[]; biases=[]; ids=[]
        rng = capture_rng()
        training=self.model.training
        try:
            self.model.eval()
            with torch.inference_mode():
                for original in progress(loader, self.cfg, desc='Validation-only fixed-checkpoint references (no labels)', unit='batch'):
                    batch = move_batch(original, self.cfg, self.device)
                    encoded = self.model.encode_modalities(**{key: batch[key] for key in ('input_ids', 'attention_mask', 'pixel_values')})
                    out = self.model.classify_embeddings(encoded, return_research_state=True)
                    relations.append(_numpy(out['research_state']['relation']))
                    biases.append(_numpy(out['research_state']['bias']));ids.extend(batch['id'])
                    if need_match:
                        cache.append({'encoded':{key:value.detach().cpu() if isinstance(value,torch.Tensor) else value
                            for key,value in encoded.items()},'ids':list(batch['id'])})
                        reference_rows.extend(self._displacement_rows(out,batch['id'],source))
                    if not need_match and settings['reference_sample_limit'] is not None and len(ids)>=settings['reference_sample_limit']:
                        break
                if not ids:raise ValueError('Configured validation reference is empty')
                if need_mean:
                    limit=settings['reference_sample_limit']
                    selected=ids if limit is None else ids[:limit]
                    selected_fingerprint=records_identity([source[sample] for sample in selected],self.cfg,split)
                    self.reference=make_validation_relation_reference(np.concatenate(relations)[:len(selected)],
                        np.concatenate(biases)[:len(selected)],selected,
                        checkpoint_sha256=self.identity['checkpoint_sha256'],validation_fingerprint=selected_fingerprint)
                    self.mean_relation=(torch.tensor(self.reference['mean_relation'],dtype=torch.float32),
                                        torch.tensor(self.reference['mean_bias'],dtype=torch.float32))
                    save_validation_relation_reference(self.root/'mean_relation.yaml',self.reference)
                    self.supporting_files.append('mean_relation.yaml')
                if need_match:
                    bindings={'dataset':self.cfg['data']['dataset'],
                        'data_protocol':self.cfg['data'].get('split_protocol','official'),
                        'seed':self.cfg['project']['seed'],'purpose':'preservation',
                        'reference_checkpoint_sha256':self.identity['checkpoint_sha256'],
                        'candidate_checkpoint_sha256':self.identity['checkpoint_sha256'],
                        'validation_fingerprint':records_identity(loader.dataset.rows,self.cfg,split),
                        'decision_threshold':self.identity['threshold']}
                    def candidate(scale):
                        records=[]
                        for part in cache:
                            encoded={key:value.to(self.device) if isinstance(value,torch.Tensor) else value
                                     for key,value in part['encoded'].items()}
                            options=InterventionConfig('displacement_matched_preservation',displacement_scale=scale).geometry_kwargs()
                            out=self.model.classify_embeddings(encoded,return_research_state=True,**options)
                            records.extend(self._displacement_rows(out,part['ids'],source))
                        return records
                    self.preservation_match=fit_displacement_match(reference_rows,candidate,self.settings['matching'],bindings)
                    save_displacement_match(self.root/'preservation_match.yaml',self.preservation_match)
                    self.supporting_files.append('preservation_match.yaml')
                    if self.preservation_match['status']!='matched':
                        logging.warning('Preservation control is outside declared matching tolerance: %s',self.preservation_match['relative_mismatch'])
        finally:
            restore_rng(rng)
            self.model.train(training)

    def _displacement_rows(self,output,ids,source):
        definition=self.settings['matching']['displacement_definition']
        if definition=='mean_absolute_weight':
            text=output['research_state']['per_sample']['delta_t']
            vision=output['research_state']['per_sample']['delta_v']
        else:
            text=(output['weights_t']-output['base_weights_t']).norm(dim=-1)
            vision=(output['weights_v']-output['base_weights_v']).norm(dim=-1)
        return [{'split':'validation','sample_id':sample,'group_pair_sha256':fingerprint(source[sample]),
                 'text_displacement':float(text[index]),'vision_displacement':float(vision[index])}
                for index,sample in enumerate(ids)]

    def _record(self, filename, split, condition, **values):
        self.tables[filename].append({**self.identity, 'split': split, 'condition': condition, **values})

    def _observations(self, split, condition, ids, targets, logits, probabilities, source,
                      *, base=None, base_probabilities=None, output=None, donors=None, comparison=None):
        probabilities=np.asarray(probabilities,dtype=np.float64)
        pred = _decision(probabilities,self.identity['threshold'])
        details = transition_details(base, logits, targets, self.identity['threshold'],
            adapted_probabilities=probabilities, base_probabilities=base_probabilities) if base is not None else {}
        per_sample = output.get('research_state', {}).get('per_sample', {}) if output else {}
        class_bounds=_numpy(output['research_state']['class_logit_bounds']) if output and base is not None else None
        changes=intervention_changes(comparison,output,self.identity['threshold']) if comparison is not None else {}
        # The locked rule acts on serialized forward probabilities; recomputing
        # softmax in another precision can disagree at a threshold boundary.
        if changes:
            original_probabilities=comparison.get('probabilities')
            if original_probabilities is None:original_probabilities=_probabilities(comparison['logits'])
            changes['changed_predictions']=_decision(original_probabilities,self.identity['threshold'])!=pred
        modality={}
        if output:
            for name in ('text','vision'):
                values=output.get(f'base_{name}_logits')
                # Conventional controls expose only genuine modality heads.
                # Unavailable heads stay None; never fabricate their scores.
                if values is None:continue
                if not isinstance(values,torch.Tensor) or tuple(values.shape)!=tuple(logits.shape):
                    raise ValueError(f'Invalid base {name} logits for research capture')
                modality.update({f'{name}_prob_{index}':probability
                    for index,probability in enumerate(_probabilities(values).T)})
        created=[]
        for index, sample in enumerate(ids):
            row = {**self.identity, 'split': split, 'condition': condition, 'id': sample,
                'target': int(targets[index]), 'prediction': int(pred[index]),
                'group_pair_sha256': fingerprint(source[sample]),
                'group_image_id': source[sample].get('image_id', '')}
            for label in range(logits.shape[1]):
                row[f'logit_{label}'] = float(logits[index, label]); row[f'prob_{label}'] = float(probabilities[index, label])
                row[f'base_logit_{label}'] = float(base[index, label]) if base is not None else None
                row[f'base_prob_{label}'] = float(base_probabilities[index, label]) if base_probabilities is not None else None
            for key, values in details.items():
                value = values[index]
                row[key] = value.item() if hasattr(value, 'item') else value
            if output and base is not None and logits.shape[1]==2:
                bounds=class_bounds[index]
                boundary=np.log(self.identity['threshold'])-np.log1p(-self.identity['threshold'])
                distance=abs(float(base[index,1]-base[index,0])-boundary)
                certified=distance>float(bounds.sum())
                row['threshold_decision_stability_certified']=bool(certified)
                row['threshold_certificate_violation']=bool(certified and details['decision_flip'][index])
            row['relation_donor_id'] = donors[index] if donors is not None else None
            numeric = {key: float(value[index].detach().cpu()) for key, value in per_sample.items()}
            objective_applicable=self.cfg['model']['geometry_mode'] not in ('static','no_joint','conditional_gating')
            if per_sample and not objective_applicable:
                for key in ('objective_initial','objective_final','projected_residual','step_size','lipschitz_bound',
                            'strong_convexity_lower_bound'):
                    if key in numeric:numeric[key]=None
            row.update(numeric)
            row['geometric_objective_status']=('applicable' if per_sample and objective_applicable
                else 'not_applicable_to_configured_head')
            row.update({key:value[index].item() for key,value in changes.items()})
            if condition=='displacement_matched_preservation':
                row.update(displacement_matching_status=self.preservation_match['status'],
                           displacement_matching_scale=self.preservation_match['selected_scale'])
            row=standardize_sample_record(row,logits.shape[1],diagnostics=numeric,
                modality={key:float(value[index]) for key,value in modality.items()},
                variant=self.cfg['project'].get('variant',self.cfg['model']['geometry_mode']),
                regime=self.cfg['project'].get('encoder_regime','fine_tuned'))
            self.tables['per_sample_predictions.csv'].append(row);created.append(row)
            if per_sample:
                state=output['research_state']
                if base is not None:
                    self._record('geometry_diagnostics.csv', split, condition, id=sample,
                        optimization_ran=state['optimization_ran'],solver_iterations=state['iterations'],
                        stopping_mode=state['stopping_mode'],**numeric)
        return created

    def _scientific_aggregates(self,split,condition):
        if not self.scientific:return
        rows=[row for row in self.tables['per_sample_predictions.csv']
              if row['split']==split and row['condition']==condition]
        values=adaptation_utility(rows,self.cfg['model']['num_classes'])
        # Full compares to itself. Zeros here are measured tensor identities,
        # never claims that adaptation itself has no effect relative to Base.
        for key in ('delta_R','delta_b','delta_weights_t','delta_weights_v','delta_logits'):
            measured=[row[key] for row in rows if row.get(key) is not None]
            values[key]=float(np.mean(measured)) if len(measured)==len(rows) else None
            values['max_'+key]=float(np.max(measured)) if len(measured)==len(rows) else None
        flips=[bool(row['changed_predictions']) for row in rows if row.get('changed_predictions') is not None]
        values['changed_prediction_fraction_vs_full']=float(np.mean(flips)) if len(flips)==len(rows) else None
        values['comparison_reference']='full_same_checkpoint_fixed_threshold'
        if condition=='displacement_matched_preservation':
            values.update(displacement_matching_status=self.preservation_match['status'],
                          displacement_matching_scale=self.preservation_match['selected_scale'],
                          displacement_relative_mismatch=self.preservation_match['relative_mismatch'])
        self._record('intervention_diagnostics.csv',split,condition,**values)
        if 'strata' in self.settings:
            for record in stratified_utility(rows,self.cfg['model']['num_classes'],self.settings['strata']):
                self.tables['adaptation_strata.csv'].append({**self.identity,**record})
        elif not any(row.get('split')==split for row in self.tables['adaptation_strata.csv']):
            self.tables['adaptation_strata.csv'].append({**self.identity,'split':split,
                'status':'not_applicable_to_configured_model_or_stage','reason':'stratification_not_configured'})

    def _metrics(self, targets, logits, probabilities):
        _, _, metrics, _ = report_and_metrics(targets, probabilities, self.cfg['data']['labels'],
            self.identity['threshold'], self.cfg['evaluation']['classification_digits'])
        # PR-AUC is average precision on the positive score; no test fitting.
        from sklearn.metrics import average_precision_score
        if probabilities.shape[1] == 2 and len(np.unique(targets)) == 2:
            metrics['positive_average_precision'] = float(average_precision_score(targets, probabilities[:, 1]))
        return {key: value for key, value in metrics.items()
                if value is None or isinstance(value, (int, float, bool, str))}

    def _effectiveness(self,split,condition,base,logits,targets,base_probabilities,probabilities):
        values=transition_metrics(base,logits,targets,self.identity['threshold'],
            base_probabilities=base_probabilities,adapted_probabilities=probabilities)
        rows=[row for row in self.tables['per_sample_predictions.csv']
              if row['split']==split and row['condition']==condition]
        values.update(adaptation_utility(rows,self.cfg['model']['num_classes']))
        self._record('adaptation_effectiveness.csv',split,condition,**values)

    def _profile_geometry(self, encoded, options, split, condition):
        settings = self.settings['solver']['profile']
        if not settings['enabled']:
            return {}
        limited = {key: value[:settings['batch_size']] if isinstance(value, torch.Tensor) else value for key, value in encoded.items()}
        count = len(limited['text']); times = []
        for _ in range(settings['warmup_batches']):
            self.model.classify_embeddings(limited, **options)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
            self._capture_cuda_peak()
            torch.cuda.reset_peak_memory_stats(self.device)
        for _ in range(settings['measured_batches']):
            if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
            start = time.perf_counter(); self.model.classify_embeddings(limited, **options)
            if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
            times.append((time.perf_counter()-start)*1000/count)
        values = {'device': str(self.device), 'device_name': torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else 'cpu',
            'timing_scope': 'geometry_only_fixed_embeddings', 'batch_size': count,
            'warmup_batches': settings['warmup_batches'], 'measured_batches': settings['measured_batches'],
            'latency_ms_per_sample': float(np.mean(times)), 'samples_per_second': 1000/float(np.mean(times)),
            'peak_vram_gib': torch.cuda.max_memory_allocated(self.device)/1024**3 if self.device.type == 'cuda' else None}
        self._capture_cuda_peak()
        self._record('profiling.csv', split, condition, **values)
        return values

    def clean(self, loader, effective, split, stats):
        """Return the normal evaluator tuple, with the clean encoder run once."""
        from .runner import _diagnostics, _accumulate_diagnostics, _diagnostic_summary,_classification_numerator
        labels=[]; probabilities=[]; logits=[]; ids=[]; cache=[]; base=[]; base_probs=[]
        loss_sum=0.; totals={}; source={row['id']: row for row in loader.dataset.rows}
        with torch.inference_mode():
            for original in progress(loader, self.cfg, desc=f'TEST {split} + research capture', unit='batch'):
                batch=move_batch(original, effective, self.device)
                encoded=self.model.encode_modalities(**{key:batch[key] for key in ('input_ids','attention_mask','pixel_values')})
                out=self.model.classify_embeddings(encoded, return_research_state=self.geometric)
                scores=out['logits']; true=_numpy(batch['labels']).astype(np.int64); probs=_probabilities(scores)
                loss_sum+=float(_classification_numerator(out,batch['labels'],self.cfg))
                values=_diagnostics(out); _accumulate_diagnostics(totals,values,len(true))
                labels.extend(true.tolist()); probabilities.append(probs); logits.append(_numpy(scores)); ids.extend(batch['id'])
                baseline=_numpy(out['base_logits']) if self.geometric else None
                baseline_probs=_probabilities(out['base_logits']) if self.geometric else None
                if self.geometric:
                    base.append(baseline); base_probs.append(baseline_probs)
                    for index,sample in enumerate(batch['id']):
                        row={**self.identity,'split':split,'id':sample,'target':int(true[index]),
                             'group_pair_sha256':fingerprint(source[sample])}
                        for modality in ('text','vision'):
                            tensor=out[f'base_{modality}_logits']; values0=_probabilities(tensor)
                            for label in range(scores.shape[1]): row[f'{modality}_prob_{label}']=float(values0[index,label])
                        self.tables['modality_diagnostics.csv'].append(row)
                self._observations(split,'full',batch['id'],true,_numpy(scores),probs,source,
                    base=baseline,base_probabilities=baseline_probs,output=out,
                    comparison=_comparison_output(out) if self.geometric and self.scientific else None)
                if self.mechanism or self.solver:
                    cache.append({'encoded':{key:value.detach().cpu() if isinstance(value,torch.Tensor) else value for key,value in encoded.items()},
                        'ids':list(batch['id']),'labels':true,'base':baseline,'base_probs':baseline_probs,
                        'relation':out['research_state']['relation'].cpu(),'bias':out['research_state']['bias'].cpu(),
                        'full':_comparison_output(out)})
            if not labels: raise ValueError('Research test loader is empty')
            true=np.asarray(labels,dtype=np.int64); score=np.concatenate(logits); prob=np.concatenate(probabilities)
            stats.update(_diagnostic_summary(totals,len(true),'val_geom_'))
            self._record('robustness_summary.csv',split,'clean',kind='clean',severity=0.,**self._metrics(true,score,prob))
            if self.geometric:
                self._effectiveness(split,'full',np.concatenate(base),score,true,np.concatenate(base_probs),prob)
                self._scientific_aggregates(split,'full')
            if cache:
                self._interventions(cache,split,source)
            if self.settings['robustness']['enabled']:
                self._corruptions(loader,effective,split,true,score,prob,source)
        return true,prob,ids,loss_sum/len(true)

    def _interventions(self, cache, split, source):
        ids=[sample for batch in cache for sample in batch['ids']]
        relations=torch.cat([batch['relation'] for batch in cache]); biases=torch.cat([batch['bias'] for batch in cache])
        donor_indices=_derangement(ids,self.settings['mechanism']['shuffle_seed'],split) if self.mechanism and 'shuffled_relation' in self.settings['mechanism']['interventions'] else None
        if donor_indices is not None:
            seal=permutation_identity(ids,donor_indices,self.settings['mechanism']['shuffle_seed'],split)
            seal.update(checkpoint_sha256=self.identity['checkpoint_sha256'],
                donor_pairs=sorted((sample,ids[donor_indices[index]]) for index,sample in enumerate(ids)))
            seal['definition_sha256']=hashlib.sha256(json.dumps(seal,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf8')).hexdigest()
            filename=f'relation_permutation_{split}.yaml'
            dump_yaml(self.root/filename,seal);self.supporting_files.append(filename)
        tasks=[]
        if self.mechanism:
            for name in self.settings['mechanism']['interventions']:
                if name!='full':
                    canonical=_LEGACY.get(name,name)
                    config=InterventionConfig(canonical,
                        permutation_seed=self.settings['mechanism']['shuffle_seed'] if canonical=='shuffled_relation' else None)
                    tasks.append((name,config,False))
        if self.solver:
            tasks.extend((f'solver_{steps}',InterventionConfig('full',solver_steps=steps),True) for steps in self.settings['solver']['steps'])
            if self.settings['solver']['reference']['enabled']:
                tasks.append(('solver_reference',{'intervention':'reference','reference_options':self.settings['solver']['reference']['options'],'adaptive_stopping':False},True))
        for name,options,is_solver in progress(tasks,self.cfg,desc=f'Research interventions {split}',unit='condition'):
            scored=[]; bases=[]; truths=[]; probs=[]; bp=[]; diagnostics=[]; reference_records=[]; offset=0; profile={};evaluations=[]
            with fixed_head_state(self.model.geometry):
                for batch in cache:
                    encoded={key:value.to(self.device) if isinstance(value,torch.Tensor) else value for key,value in batch['encoded'].items()}
                    donors=None; count=len(batch['ids']);override=None;scale=None
                    if name=='mean_relation':
                        if self.mean_relation is None: raise ValueError('Mean relation was not fitted on validation')
                        override=(self.mean_relation[0].to(self.device).expand(count,-1,-1),self.mean_relation[1].to(self.device).expand(count,-1))
                    elif name=='shuffled_relation':
                        indices=donor_indices[offset:offset+count]
                        override=(relations[indices].to(self.device),biases[indices].to(self.device))
                        donors=[ids[index] for index in indices]
                    elif name=='displacement_matched_preservation':
                        if self.preservation_match is None:raise ValueError('Preservation matching was not fitted on validation')
                        scale=float(self.preservation_match['selected_scale'])
                    arguments=(options.geometry_kwargs(relation_override=override,matched_scale=scale)
                               if isinstance(options,InterventionConfig) else dict(options))
                    out=self.model.classify_embeddings(encoded,return_research_state=True,**arguments)
                    values=_numpy(out['logits']); probability=_probabilities(out['logits'])
                    self._observations(split,name,batch['ids'],batch['labels'],values,probability,source,
                        base=batch['base'],base_probabilities=batch['base_probs'],output=out,donors=donors,
                        comparison=batch['full'] if self.scientific else None)
                    scored.append(values); probs.append(probability); truths.append(batch['labels']); bases.append(batch['base']); bp.append(batch['base_probs'])
                    diagnostics.append({key:_numpy(value) for key,value in out['research_state']['per_sample'].items()})
                    reference_records.extend(out['research_state'].get('reference_records') or [])
                    if name!='solver_reference':evaluations.extend([out['research_state']['iterations']+1]*count)
                    if is_solver and not profile and name!='solver_reference':
                        profile=self._profile_geometry(encoded,arguments,split,name)
                    offset+=count
            targets=np.concatenate(truths); logits=np.concatenate(scored); probability=np.concatenate(probs)
            self._effectiveness(split,name,np.concatenate(bases),logits,targets,np.concatenate(bp),probability)
            self._scientific_aggregates(split,name)
            if is_solver:
                means={key:float(np.mean(np.concatenate([part[key] for part in diagnostics]))) for key in diagnostics[0]}
                residuals=np.concatenate([part['projected_residual'] for part in diagnostics])
                initial,final=means['objective_initial'],means['objective_final']
                reference_ok=all(row.get('success',row.get('status')=='converged') for row in reference_records) if reference_records else None
                if reference_records:
                    evaluations=[row['objective_evaluations'] for row in reference_records] if all('objective_evaluations' in row for row in reference_records) else []
                evaluation_mean=float(np.mean(evaluations)) if evaluations else None
                self._record('solver_sweep.csv',split,name,steps=options.solver_steps if isinstance(options,InterventionConfig) else None,
                    solver_status='numerical_reference' if reference_records else 'finite_unroll',
                    reference_all_converged=reference_ok,
                    converged_fraction=float(np.mean(residuals<=self.cfg['geometry']['qp_stationarity_tolerance'])),
                    reference_optimizer_elapsed_seconds=sum(row['elapsed_seconds'] for row in reference_records) if reference_records else None,
                    reference_mean_float64_objective=float(np.mean([row['objective'] for row in reference_records])) if reference_records else None,
                    initial_objective=initial,final_objective=final,objective_reduction=initial-final,
                    objective_reduction_percent=100*(initial-final)/initial if initial else None,
                    mean_projected_residual=float(residuals.mean()),max_projected_residual=float(residuals.max()),
                    objective_evaluations_mean=evaluation_mean,
                    objective_reduction_per_evaluation=(initial-final)/evaluation_mean if evaluation_mean is not None else None,
                    evaluation_count_scope='objective_and_gradient_calls_including_initial_and_final_state',
                    **self._metrics(targets,logits,probability),**means,**profile)
        reference=next((row for row in self.tables['solver_sweep.csv'] if row['split']==split and row['condition']=='solver_reference'),None)
        for row in self.tables['solver_sweep.csv']:
            if row['split']==split:
                row['objective_gap_to_reference']=(row['objective_final']-reference['reference_mean_float64_objective']
                    if reference and reference['reference_all_converged'] else None)
                row['reference_objective']=reference['reference_mean_float64_objective'] if reference and reference['reference_all_converged'] else None
                row['relative_objective_gap_to_reference']=(row['objective_gap_to_reference']/max(abs(row['reference_objective']),np.finfo(np.float64).eps)
                    if row['reference_objective'] is not None else None)
                row['reference_comparison_status']=('measured_converged_numerical_reference' if reference and reference['reference_all_converged']
                    else 'unavailable_or_reference_not_converged')
                row['relative_optimality_gap']=row['relative_objective_gap_to_reference']
                row['feasibility_violation']=row['constraint_violation']

    def _corruptions(self, loader, effective, split, true, clean_logits, clean_prob, source):
        settings=self.settings['robustness']; curves={}
        for condition in progress(settings['conditions'],self.cfg,desc=f'Raw modality degradation {split}',unit='condition'):
            name=_condition_name(condition)
            if condition['severity']==0:
                targets,logits,probability=true,clean_logits,clean_prob
            else:
                dataset=PerturbedDataset(loader.dataset,condition,settings['seed'])
                degraded=loader_from_dataset(effective,dataset,False)
                labels=[]; scores=[]; probabilities=[]
                for original in progress(degraded,self.cfg,desc=f'{split} {name}',unit='batch',leave=False):
                    batch=move_batch(original,effective,self.device)
                    out=self.model(**{key:batch[key] for key in ('input_ids','attention_mask','pixel_values')},return_research_state=self.geometric)
                    values=_numpy(out['logits']); probs=_probabilities(out['logits']); y=_numpy(batch['labels']).astype(np.int64)
                    labels.extend(y.tolist()); scores.append(values); probabilities.append(probs)
                    self._observations(split,name,batch['id'],y,values,probs,source,output=out)
                targets,logits,probability=np.asarray(labels,dtype=np.int64),np.concatenate(scores),np.concatenate(probabilities)
                if not np.array_equal(targets,true): raise ValueError('Corruption evaluation changed sample membership/order')
            metrics=self._metrics(targets,logits,probability)
            self._record('robustness_summary.csv',split,name,**condition,**metrics,
                input_protocol='raw_RGB_before_processor' if condition['kind'].startswith('image_') else 'token_corruption_before_encoder',
                clean_macro_f1=self._metrics(true,clean_logits,clean_prob)['macro_f1'])
            curves.setdefault(condition['kind'],[]).append({'split':split,'kind':condition['kind'],'severity':float(condition['severity']),'macro_f1':metrics['macro_f1']})
        for kind,rows in curves.items():
            if len(rows)>=2:
                values=normalized_robustness_auc(rows)
                self._record('robustness_summary.csv',split,f'{kind}:auc',kind=kind,**values)

    def finish(self, fingerprints):
        for name,rows in self.tables.items():
            if not rows:
                rows=[{**self.identity,'status':'not_applicable_to_configured_model_or_stage','artifact':name}]
            write_csv(self.root/name,progress(rows,self.cfg,desc=f'Write research {name}',unit='row'))
        return finish_research(self.destination,self.cfg,self.identity,fingerprints,reference=self.reference,
                               supporting_files=self.supporting_files)
