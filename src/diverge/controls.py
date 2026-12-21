"""Small full-information controls fitted on PR's frozen representation and fit role."""
from __future__ import annotations

from contextlib import contextmanager
import torch
from torch.nn import functional as F

from diverge.execution import progress
from diverge.core import checkpoint
from diverge.core.canonical import state_hash
from diverge.core.loss import unchanged_eval
from diverge.core.metrics import choose_threshold
from diverge.records import digest, file_hash, read_sealed, sealed, write_immutable
from diverge.model import evaluate_encoded, make_head


def load_heads(folder, model, device, spec, reg):
    saved = read_sealed(folder/'heads.json')
    if (saved['binding']['registration_sha256'] != reg['sha256']
            or saved['binding']['native_state_sha256'] != state_hash(model.state_dict())
            or file_hash(folder/'heads.pt') != saved['weights_sha256']):
        raise ValueError('Common control weights do not belong to this frozen PR snapshot')
    payload = torch.load(folder/'heads.pt', map_location='cpu', weights_only=False)
    result = {}
    for name, outputs in (('common_scalar', 1), ('common_gate', 2*model.cfg['geometry']['rank'])):
        head = make_head(saved['feature_dim'], outputs, spec['controls']['hidden']).to(device)
        head.load_state_dict(payload[name], strict=True)
        head.eval(); head.requires_grad_(False); result[name] = head
    return result


@contextmanager
def frozen_native(model):
    parameters = [(v, v.requires_grad) for v in model.parameters()]
    try:
        model.requires_grad_(False)
        with unchanged_eval(model):
            yield
    finally:
        for value, flag in parameters:
            value.requires_grad_(flag)
        model.zero_grad(set_to_none=True)


def fit_heads(panel, model, runtime, device, spec, folder, reg, seed, *, selection_panel):
    if any(r['role'] != 'fit' for r in panel.rows):
        raise ValueError('Common-snapshot control heads may only fit the train fit role')
    if any(r['role'] != 'development' for r in selection_panel.rows):
        raise ValueError('Head checkpoint selection must use development, never policy/audit/test')
    binding = {'registration_sha256': reg['sha256'], 'native_state_sha256': state_hash(model.state_dict()),
        'input_panel_sha256': digest([(r['id'], r['input_sha256']) for r in panel.rows]),
        'head_selection_panel_sha256': digest([(r['id'], r['view'], r['input_sha256']) for r in selection_panel.rows]),
        'settings': spec['controls'], 'seed': seed, 'role': 'fit'}
    metadata = folder/'heads.json'; weights = folder/'heads.pt'
    if metadata.exists():
        saved = read_sealed(metadata)
        if saved['binding'] != binding or file_hash(weights) != saved['weights_sha256']:
            raise ValueError('Common-snapshot head fit differs from its native snapshot/input/budget')
        payload = torch.load(weights, map_location='cpu', weights_only=False)
        heads = {name: make_head(saved['feature_dim'], outputs, spec['controls']['hidden']).to(device)
            for name, outputs in (('common_scalar', 1), ('common_gate', 2*model.cfg['geometry']['rank']))}
        for name, head in heads.items():
            head.load_state_dict(payload[name], strict=True); head.eval(); head.requires_grad_(False)
        return heads, saved
    before = state_hash(model.state_dict())
    with frozen_native(model):
        torch.manual_seed(seed+250000)
        _, _, example = next(panel.batches(1, device))
        with torch.no_grad():
            output = model.classify_embeddings(example, adapt=False)
            dimension = model.control_features(output['local'], output['evidence']).shape[-1]
        heads = {name: make_head(dimension, outputs, spec['controls']['hidden']).to(device)
            for name, outputs in (('common_scalar', 1), ('common_gate', 2*model.cfg['geometry']['rank']))}
        updates = {}; histories = {}; selections = {}
        counts = torch.tensor([sum(int(r['target']) == c for r in panel.rows) for c in (0, 1)], device=device, dtype=torch.float32)
        if not bool((counts > 0).all()):
            raise ValueError('Both fit classes are required for a strong common control')
        configured = runtime['training']['class_weights']
        class_weights = counts.sum()/(counts*2) if configured == 'auto' else (
            torch.as_tensor(configured, dtype=torch.float32, device=device) if isinstance(configured, list) else None)
        for name, head in heads.items():
            head.train(); optimizer = torch.optim.AdamW(head.parameters(),
                lr=spec['controls']['head_learning_rate'], weight_decay=spec['controls']['head_weight_decay'])
            updates[name] = 0; history = []; best = None; best_state = None; selected_epoch = None; selected_threshold = None
            generator = torch.Generator().manual_seed(seed+250001)
            for epoch in progress(range(spec['controls']['head_epochs']), runtime, desc='mechanistic study fit '+name, unit='epoch'):
                order = torch.randperm(len(panel.rows), generator=generator)
                total = 0.
                for begin in range(0, len(order), spec['controls']['head_batch_size']):
                    selected = order[begin:begin+spec['controls']['head_batch_size']]
                    encoded = {k: v[selected].to(device) for k, v in panel.encoded.items()}
                    labels = torch.tensor([int(panel.rows[int(i)]['target']) for i in selected], device=device)
                    optimizer.zero_grad(set_to_none=True)
                    output = evaluate_encoded(model, encoded, {'readout': name, 'transfer': 'directed',
                        'recipient': 'vision'}, head=head)
                    loss = F.cross_entropy(output['logits'], labels, weight=class_weights)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite common-snapshot control loss')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step(); updates[name] += 1
                    total += float(loss.detach())*len(labels)
                from diverge.panels import predict
                head.eval()
                observed, _ = predict(selection_panel, model, runtime, device,
                    {'readout': name, 'transfer': 'directed', 'recipient': 'vision'}, head=head)
                threshold, score = choose_threshold(observed, runtime['training']['threshold'], runtime)
                if best is None or score > best:
                    best = score; selected_epoch = epoch+1; selected_threshold = threshold
                    best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
                history.append({'epoch': epoch+1, 'mean_loss': total/len(panel.rows),
                    'development_mean_macro_f1': score, 'development_threshold': threshold})
                head.train()
            histories[name] = history
            head.load_state_dict(best_state, strict=True)
            selections[name] = {'selected_epoch': selected_epoch, 'threshold': selected_threshold,
                'development_mean_macro_f1': best, 'selection_role': 'development'}
            head.eval(); head.requires_grad_(False)
    if state_hash(model.state_dict()) != before:
        raise ValueError('Common control fitting changed PR parameters or buffers')
    checkpoint.save(weights, {name: head.state_dict() for name, head in heads.items()})
    result = sealed({'kind': 'mechanistic_common_snapshot_controls', 'binding': binding,
        'feature_dim': int(dimension), 'weights_sha256': file_hash(weights),
        'optimizer_updates': updates, 'history': histories, 'encoder_frozen': True,
        'selected_heads': selections, 'class_weights_source': 'registered_fit_role_policy',
        'head_parameters': {name: sum(v.numel() for v in head.parameters()) for name, head in heads.items()},
        'same_full_information_features': True, 'capacity_matched': False,
        'additional_head_training_not_inference_only': True, 'test_used': False})
    write_immutable(metadata, result)
    return heads, result
