"""Checkpoint-bound, label-free interventions followed by retrospective metrics.

Clean encoder features are reused for geometry interventions. Corruptions operate
on raw images/tokens and therefore rerun encoders. No test fitting occurs here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..data.loader import make_loader, loader_from_dataset
from ..data.schema import fingerprint
from ..data.degradation import PerturbedDataset
from ..utils.io import write_csv
from ..utils.runtime import move_batch, progress
from .checkpoint import capture_rng, restore_rng
from .metrics import report_and_metrics
from .mechanism import transition_details, transition_metrics
from .research_settings import ARTIFACTS, research_settings
from .research_artifacts import finish_research
from .robustness import normalized_robustness_auc


def _numpy(value):
    return value.detach().float().cpu().numpy()


def _condition_name(condition):
    return f'{condition["kind"]}:{float(condition["severity"]):g}'


def _derangement(ids, seed, split):
    """A whole-split derangement independent of batch boundaries and labels."""
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError('Shuffled relations require at least two distinct sample IDs')
    ordered = sorted(range(len(ids)), key=lambda i: hashlib.sha256(
        json.dumps([seed, split, ids[i]], ensure_ascii=False).encode('utf8')).digest())
    result = [None]*len(ids)
    for source, donor in zip(ordered, ordered[1:]+ordered[:1]):
        result[source] = donor
    return result


class ResearchEvaluator:
    def __init__(self, model, cfg, identity, destination, device, tokenizer, processor):
        self.model, self.cfg, self.identity = model, cfg, identity
        self.settings = research_settings(cfg)
        self.destination, self.device = Path(destination), device
        self.tokenizer, self.processor = tokenizer, processor
        self.root = self.destination/self.settings['output_subdir']
        self.root.mkdir(exist_ok=False)
        self.tables = {name: [] for name in ARTIFACTS}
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
        if not self.mechanism or 'mean_relation' not in self.settings['mechanism']['interventions']:
            return
        from .evaluation import records_identity
        settings = self.settings['mechanism']
        split = settings['relation_reference_split']
        loader_cfg = copy.deepcopy(self.cfg)
        loader_cfg['training']['eval_batch_size'] = self.cfg['training']['cpu_batch_size'] if self.cfg['training']['eval_batch_size'] == 'auto' else self.cfg['training']['eval_batch_size']
        loader = make_loader(loader_cfg, split, self.tokenizer, self.processor, False)
        count = 0; relation_sum = bias_sum = None
        rng = capture_rng()
        try:
            with torch.inference_mode():
                for original in progress(loader, self.cfg, desc=f'Mean relation reference ({split}, no labels)', unit='batch'):
                    batch = move_batch(original, self.cfg, self.device)
                    encoded = self.model.encode_modalities(**{key: batch[key] for key in ('input_ids', 'attention_mask', 'pixel_values')})
                    out = self.model.classify_embeddings(encoded, return_research_state=True,
                        intervention='base',adaptive_stopping=False)
                    relation, bias = out['research_state']['relation'], out['research_state']['bias']
                    remaining = settings['reference_sample_limit']
                    take = len(relation) if remaining is None else min(len(relation), remaining-count)
                    relation_total = relation[:take].double().sum(0).cpu()
                    bias_total = bias[:take].double().sum(0).cpu()
                    relation_sum = relation_total if relation_sum is None else relation_sum+relation_total
                    bias_sum = bias_total if bias_sum is None else bias_sum+bias_total
                    count += take
                    if remaining is not None and count >= remaining:
                        break
        finally:
            restore_rng(rng)
        if not count:
            raise ValueError('Configured mean-relation reference is empty')
        self.mean_relation = (relation_sum.float()/count, bias_sum.float()/count)
        self.reference = {'split': split, 'samples_used': count,
            'source_manifest': records_identity(loader.dataset.rows, self.cfg, split),
            'checkpoint_sha256': self.identity['checkpoint_sha256'],
            'mean_relation': self.mean_relation[0].tolist(), 'mean_bias': self.mean_relation[1].tolist(),
            'fit_labels_used': False}

    def _record(self, filename, split, condition, **values):
        self.tables[filename].append({**self.identity, 'split': split, 'condition': condition, **values})

    def _observations(self, split, condition, ids, targets, logits, probabilities, source,
                      *, base=None, base_probabilities=None, output=None, donors=None):
        pred = probabilities.argmax(1) if probabilities.shape[1] != 2 else (probabilities[:, 1] >= self.identity['threshold']).astype(np.int64)
        details = transition_details(base, logits, targets, self.identity['threshold'],
            adapted_probabilities=probabilities, base_probabilities=base_probabilities) if base is not None else {}
        per_sample = output.get('research_state', {}).get('per_sample', {}) if output else {}
        class_bounds=_numpy(output['research_state']['class_logit_bounds']) if output and base is not None else None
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
            self.tables['per_sample_predictions.csv'].append(row)
            if per_sample:
                numeric = {key: float(value[index].detach().cpu()) for key, value in per_sample.items()}
                state=output['research_state']
                self._record('geometry_diagnostics.csv', split, condition, id=sample,
                    optimization_ran=state['optimization_ran'],solver_iterations=state['iterations'],
                    stopping_mode=state['stopping_mode'],**numeric)

    def _metrics(self, targets, logits, probabilities):
        _, _, metrics, _ = report_and_metrics(targets, probabilities, self.cfg['data']['labels'],
            self.identity['threshold'], self.cfg['evaluation']['classification_digits'])
        # PR-AUC is average precision on the positive score; no test fitting.
        from sklearn.metrics import average_precision_score
        if probabilities.shape[1] == 2 and len(np.unique(targets)) == 2:
            metrics['positive_average_precision'] = float(average_precision_score(targets, probabilities[:, 1]))
        return {key: value for key, value in metrics.items()
                if value is None or isinstance(value, (int, float, bool, str))}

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
                scores=out['logits']; true=_numpy(batch['labels']).astype(np.int64); probs=_numpy(scores.softmax(-1))
                loss_sum+=float(_classification_numerator(out,batch['labels'],self.cfg))
                values=_diagnostics(out); _accumulate_diagnostics(totals,values,len(true))
                labels.extend(true.tolist()); probabilities.append(probs); logits.append(_numpy(scores)); ids.extend(batch['id'])
                baseline=_numpy(out['base_logits']) if self.geometric else None
                baseline_probs=_numpy(out['base_logits'].softmax(-1)) if self.geometric else None
                if self.geometric:
                    base.append(baseline); base_probs.append(baseline_probs)
                    for index,sample in enumerate(batch['id']):
                        row={**self.identity,'split':split,'id':sample,'target':int(true[index]),
                             'group_pair_sha256':fingerprint(source[sample])}
                        for modality in ('text','vision'):
                            tensor=out[f'base_{modality}_logits']; values0=_numpy(tensor.softmax(-1))
                            for label in range(scores.shape[1]): row[f'{modality}_prob_{label}']=float(values0[index,label])
                        self.tables['modality_diagnostics.csv'].append(row)
                self._observations(split,'full',batch['id'],true,_numpy(scores),probs,source,
                    base=baseline,base_probabilities=baseline_probs,output=out)
                if self.mechanism or self.solver:
                    cache.append({'encoded':{key:value.detach().cpu() if isinstance(value,torch.Tensor) else value for key,value in encoded.items()},
                        'ids':list(batch['id']),'labels':true,'base':baseline,'base_probs':baseline_probs,
                        'relation':out['research_state']['relation'].cpu(),'bias':out['research_state']['bias'].cpu()})
            if not labels: raise ValueError('Research test loader is empty')
            true=np.asarray(labels,dtype=np.int64); score=np.concatenate(logits); prob=np.concatenate(probabilities)
            stats.update(_diagnostic_summary(totals,len(true),'val_geom_'))
            self._record('robustness_summary.csv',split,'clean',kind='clean',severity=0.,**self._metrics(true,score,prob))
            if self.geometric:
                self._record('adaptation_effectiveness.csv',split,'full',**transition_metrics(np.concatenate(base),score,true,self.identity['threshold'],base_probabilities=np.concatenate(base_probs),adapted_probabilities=prob))
            if cache:
                self._interventions(cache,split,source)
            if self.settings['robustness']['enabled']:
                self._corruptions(loader,effective,split,true,score,prob,source)
        return true,prob,ids,loss_sum/len(true)

    def _interventions(self, cache, split, source):
        ids=[sample for batch in cache for sample in batch['ids']]
        relations=torch.cat([batch['relation'] for batch in cache]); biases=torch.cat([batch['bias'] for batch in cache])
        donor_indices=_derangement(ids,self.settings['mechanism']['shuffle_seed'],split) if self.mechanism and 'shuffled_relation' in self.settings['mechanism']['interventions'] else None
        tasks=[]
        if self.mechanism:
            for name in self.settings['mechanism']['interventions']:
                if name!='full': tasks.append((name,{'intervention':name if name not in ('mean_relation','shuffled_relation') else 'override_relation',
                    'adaptive_stopping':False if name=='base' else None},False))
        if self.solver:
            tasks.extend((f'solver_{steps}',{'solver_steps':steps,'adaptive_stopping':False},True) for steps in self.settings['solver']['steps'])
            if self.settings['solver']['reference']['enabled']:
                tasks.append(('solver_reference',{'intervention':'reference','reference_options':self.settings['solver']['reference']['options'],'adaptive_stopping':False},True))
        for name,options,is_solver in progress(tasks,self.cfg,desc=f'Research interventions {split}',unit='condition'):
            scored=[]; bases=[]; truths=[]; probs=[]; bp=[]; diagnostics=[]; reference_records=[]; offset=0; profile={}
            for batch in cache:
                encoded={key:value.to(self.device) if isinstance(value,torch.Tensor) else value for key,value in batch['encoded'].items()}
                arguments=dict(options)
                donors=None; count=len(batch['ids'])
                if name=='mean_relation':
                    if self.mean_relation is None: raise ValueError('Mean relation was not fitted on its configured train/validation reference')
                    arguments['relation_override']=(self.mean_relation[0].to(self.device).expand(count,-1,-1),self.mean_relation[1].to(self.device).expand(count,-1))
                elif name=='shuffled_relation':
                    indices=donor_indices[offset:offset+count]
                    arguments['relation_override']=(relations[indices].to(self.device),biases[indices].to(self.device))
                    donors=[ids[index] for index in indices]
                out=self.model.classify_embeddings(encoded,return_research_state=True,**arguments)
                values=_numpy(out['logits']); probability=_numpy(out['logits'].softmax(-1))
                self._observations(split,name,batch['ids'],batch['labels'],values,probability,source,
                    base=batch['base'],base_probabilities=batch['base_probs'],output=out,donors=donors)
                scored.append(values); probs.append(probability); truths.append(batch['labels']); bases.append(batch['base']); bp.append(batch['base_probs'])
                diagnostics.append({key:_numpy(value) for key,value in out['research_state']['per_sample'].items()})
                reference_records.extend(out['research_state'].get('reference_records') or [])
                if is_solver and not profile and name!='solver_reference':
                    profile=self._profile_geometry(encoded,arguments,split,name)
                offset+=count
            targets=np.concatenate(truths); logits=np.concatenate(scored); probability=np.concatenate(probs)
            values=transition_metrics(np.concatenate(bases),logits,targets,self.identity['threshold'],
                base_probabilities=np.concatenate(bp),adapted_probabilities=probability)
            self._record('adaptation_effectiveness.csv',split,name,**values)
            if is_solver:
                means={key:float(np.mean(np.concatenate([part[key] for part in diagnostics]))) for key in diagnostics[0]}
                residuals=np.concatenate([part['projected_residual'] for part in diagnostics])
                initial,final=means['objective_initial'],means['objective_final']
                reference_ok=all(row.get('success',row.get('status')=='converged') for row in reference_records) if reference_records else None
                self._record('solver_sweep.csv',split,name,steps=options.get('solver_steps'),
                    solver_status='numerical_reference' if reference_records else 'finite_unroll',
                    reference_all_converged=reference_ok,
                    converged_fraction=float(np.mean(residuals<=self.cfg['geometry']['qp_stationarity_tolerance'])),
                    reference_optimizer_elapsed_seconds=sum(row['elapsed_seconds'] for row in reference_records) if reference_records else None,
                    reference_mean_float64_objective=float(np.mean([row['objective'] for row in reference_records])) if reference_records else None,
                    objective_reduction_percent=100*(initial-final)/initial if initial else None,
                    **self._metrics(targets,logits,probability),**means,**profile)
        reference=next((row for row in self.tables['solver_sweep.csv'] if row['split']==split and row['condition']=='solver_reference'),None)
        for row in self.tables['solver_sweep.csv']:
            if row['split']==split:
                row['objective_gap_to_reference']=(row['objective_final']-reference['reference_mean_float64_objective']
                    if reference and reference['reference_all_converged'] else None)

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
                    out=self.model(**{key:batch[key] for key in ('input_ids','attention_mask','pixel_values')})
                    values=_numpy(out['logits']); probs=_numpy(out['logits'].softmax(-1)); y=_numpy(batch['labels']).astype(np.int64)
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
        return finish_research(self.destination,self.cfg,self.identity,fingerprints,reference=self.reference)
