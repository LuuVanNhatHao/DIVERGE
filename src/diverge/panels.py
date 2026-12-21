"""Encode each observed panel once, then reuse embeddings for registered readouts."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch

from bmrga.utils.runtime import progress
from diverge_v2.auxiliary import move
from diverge_v2.canonical import input_hashes
from diverge_v2.loss import unchanged_eval
from tools.diverge_core.common import digest, regular_path
from .model import evaluate_encoded


@dataclass
class Panel:
    encoded: dict
    rows: list
    encoding_seconds: float = 0.

    def batches(self, size, device):
        for start in range(0, len(self.rows), size):
            stop = min(len(self.rows), start+size)
            yield start, stop, {k: v[start:stop].to(device) for k, v in self.encoded.items()}


def encode(model, loader, runtime, device, *, role):
    values = {'text': [], 'vision': []}; records = []
    if device.type == 'cuda': torch.cuda.synchronize(device)
    started = time.perf_counter()
    with unchanged_eval(model), torch.no_grad():
        for original in progress(loader, runtime, desc='V2.5 encode '+role, unit='batch'):
            hashes = input_hashes(original)
            batch = move(original, device, runtime['training']['non_blocking_transfer'])
            output = model.encode_modalities(**{k: batch[k] for k in ('input_ids', 'attention_mask', 'pixel_values')})
            for name in values:
                values[name].append(output[name].float().cpu())
            for i, identity in enumerate(original['id']):
                records.append({'id': identity, 'view': original['view'][i], 'role': role,
                    'group_id': original.get('group_id', original['id'])[i],
                    'target': int(original['labels'][i]), 'input_sha256': hashes[i]})
    if not records or len(set((r['id'], r['view'], r['role']) for r in records)) != len(records):
        raise ValueError('Panel IDs/views/roles must be nonempty and unique')
    if hasattr(loader, 'dataset') and len(records) != len(loader.dataset):
        raise ValueError('Encoded panel did not cover its complete declared dataset/view')
    if device.type == 'cuda': torch.cuda.synchronize(device)
    return Panel({k: torch.cat(v) for k, v in values.items()}, records, time.perf_counter()-started)


def donor_pool(panel, model, runtime, device):
    values = {k: [] for k in ('features', 'p', 'reliability', 'present')}
    with unchanged_eval(model), torch.no_grad():
        for _, _, encoded in panel.batches(runtime['training']['eval_batch_size'], device):
            result = model.classify_embeddings(encoded, adapt=False)
            tensors = {'features': torch.stack([r['features'] for r in result['local']], 1),
                'p': result['evidence']['p'], 'reliability': result['evidence']['reliability'], 'present': result['present']}
            for name, value in tensors.items():
                values[name].append(value.detach().cpu())
    return {name: torch.cat(value) for name, value in values.items()}


def derangement(rows, permutation, seed):
    if len(rows) < 2:
        raise ValueError('Donor shuffling requires at least two observations')
    ordered = sorted(range(len(rows)), key=lambda i: digest([seed, permutation, rows[i]['id'], rows[i]['view']]))
    output = np.empty(len(rows), dtype=int)
    for a, b in zip(ordered, ordered[1:]+ordered[:1]):
        output[a] = b
    if (output == np.arange(len(rows))).any():
        raise ValueError('Donor permutation contains a self-pair')
    return output


def predict(panel, model, runtime, device, policy, *, head=None, donor=None, permutation_seed=20261220):
    result = []; indices = None
    if policy.get('donor_mode', '').startswith('shuffle_'):
        if donor is None:
            raise ValueError('Missing observed full-panel donor pool')
        indices = derangement(panel.rows, policy.get('permutation', 0), permutation_seed)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with unchanged_eval(model), torch.no_grad():
        for start, stop, encoded in panel.batches(runtime['training']['eval_batch_size'], device):
            observed = None if indices is None else {k: v[indices[start:stop]].to(device) for k, v in donor.items()}
            output = evaluate_encoded(model, encoded, policy, head=head, donor=observed)
            logits = output['logits'].float().cpu(); base = output['base_logits'].float().cpu()
            probability, baseline = logits.softmax(-1), base.softmax(-1)
            evidence = output['evidence']['calibrated_class_logits'].float().cpu().sum(1)
            delta = output['delta'].float()
            anchor_logits = torch.einsum('bmar,bmr->bma', output['problem']['j'], delta)
            anchor = torch.stack([torch.einsum('bar,br->ba', item['q'], delta[:, m]).norm(dim=-1)
                for m, item in enumerate(output['coefficients'])], -1)
            center = output['logits']-output['base_logits']
            center = center-center.mean(-1, keepdim=True)
            tensors = {'centered_logit_delta_l2': center.norm(dim=-1),
                'delta_w_text_l2': delta[:, 0].norm(dim=-1), 'delta_w_vision_l2': delta[:, 1].norm(dim=-1),
                'legacy_weight_mae_text': delta[:, 0].abs().mean(-1),
                'legacy_weight_mae_vision': delta[:, 1].abs().mean(-1),
                'delta_anchor_l2': anchor.norm(dim=-1),
                'legacy_anchor_l2_text': anchor[:, 0], 'legacy_anchor_l2_vision': anchor[:, 1],
                'anchor_logit_delta_l2': anchor_logits.flatten(1).norm(dim=-1),
                'objective': output['solver']['objective'], 'projected_residual': output['solver']['residual'],
                'gradient_norm': output['solver']['gradient_norm'],
                'box_violation': torch.maximum((output['problem']['lower']-delta).clamp_min(0).flatten(1).amax(-1),
                    (delta-output['problem']['upper']).clamp_min(0).flatten(1).amax(-1))}
            numeric = {k: v.detach().float().cpu().numpy() for k, v in tensors.items()}
            if not all(np.isfinite(v).all() for v in numeric.values()) or not torch.isfinite(logits).all():
                raise FloatingPointError('Nonfinite V2.5 prediction/diagnostic')
            for i, row in enumerate(panel.rows[start:stop]):
                record = {**row, **{k: float(v[i]) for k, v in numeric.items()},
                    'raw_schema_version': 'v25_predictions_v1',
                    'geometry_schema': 'v25_l2_and_legacy_mae_v1',
                    'geometry_explains_logits': bool(output['geometry_explains_logits']),
                    'solver_steps': policy.get('steps', output['solver'].get('steps', 0)),
                    'solver_step': policy.get('steps', output['solver'].get('steps', 0)),
                    'solver_optimization_ran': bool(output['solver'].get('optimization_ran', False)),
                    'metric_delta': delta[i].detach().cpu().flatten().tolist(),
                    'amplitude': policy.get('alpha', 1.), 'recipient': policy.get('recipient', model.variant['recipient']),
                    'transfer': policy.get('transfer', model.variant['transfer']),
                    'trained_recipient': model.variant['recipient'], 'training_kind': model.variant['kind']}
                record['train_inference_recipient_mismatch'] = record['recipient'] != model.variant['recipient']
                record['original_training_objective'] = model.variant['objective']
                record['current_readout_objective'] = policy.get('objective', model.variant['objective'])
                if not output['geometry_explains_logits']:
                    for name in ('delta_w_text_l2', 'delta_w_vision_l2', 'legacy_weight_mae_text',
                                 'legacy_weight_mae_vision', 'delta_anchor_l2', 'objective', 'projected_residual',
                                 'gradient_norm', 'box_violation', 'metric_delta', 'legacy_anchor_l2_text',
                                 'legacy_anchor_l2_vision', 'anchor_logit_delta_l2'):
                        record[name] = None
                    record['not_applicable_reason'] = 'score/evidence readout has no latent geometric displacement'
                elif record['box_violation'] > model.cfg['reference']['box_tolerance']:
                    raise FloatingPointError('V2.5 geometric correction violates the original trust box')
                for c in (0, 1):
                    record.update({f'logit_{c}': float(logits[i, c]), f'prob_{c}': float(probability[i, c]),
                        f'base_logit_{c}': float(base[i, c]), f'base_prob_{c}': float(baseline[i, c]),
                        f'evidence_logit_{c}': float(evidence[i, c])})
                for m, name in enumerate(('text', 'vision')):
                    local_logits = output['base_modality_logits'][i, m].detach().float().cpu()
                    record['base_'+name+'_margin'] = float(local_logits[1]-local_logits[0])
                    record['gate_'+name] = float(output['evidence']['gate'][i, m])
                    record['reliability_'+name] = float(output['evidence']['reliability'][i, m])
                    record['utility_to_'+name] = float(output['evidence']['utility'][i, m])
                    local_class = output['evidence']['calibrated_class_logits'][i, m].detach().float().cpu()
                    record['evidence_'+name+'_margin'] = float(local_class[1]-local_class[0])
                record['g_v_to_t'] = record['gate_text']; record['g_t_to_v'] = record['gate_vision']
                record['local_probability'] = output['evidence']['p'][i].detach().cpu().flatten().tolist()
                if indices is not None:
                    record['donor_id'] = panel.rows[int(indices[start+i])]['id']
                    record['donor_permutation'] = policy.get('permutation', 0)
                result.append(record)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return result, {'head_and_serialization_seconds': time.perf_counter()-started, 'samples': len(result)}


def write_predictions(path, rows, *, identity):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    regular_path(path, path.parent, exists=False)
    payload = [{**identity, **r} for r in rows]
    keys = [(r['id'], r['view'], r['role']) for r in payload]
    if not payload or len(keys) != len(set(keys)):
        raise ValueError('Normalized prediction partition requires unique coverage')
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
        pq.write_table(pa.Table.from_pylist(payload), temporary, compression='zstd')
        if path.exists():
            existing = pq.read_table(path).to_pylist()
            if existing != payload:
                raise ValueError('Immutable raw prediction partition differs: '+str(path))
        else:
            os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_predictions(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()
