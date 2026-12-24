"""Paired joint forks and checkpoint provenance for E3 attribution."""

from contextlib import contextmanager
import copy
import gc
import json

import torch

from diverge import protocol, rank_validation, training
from diverge.artifacts import checked_file
from diverge.core import checkpoint, stages
from diverge.core.canonical import load_bundle, state_hash
from diverge.core.provenance import config_identity
from diverge.core.rng import restore_rng
from diverge.model import Model, common_state, transplant_warmup
from diverge.records import digest, file_hash, read_sealed, regular_path, sealed, write_immutable


DATASET = 'mirage_news'
ARMS = ('PR', 'AFFINE', 'FROZEN_PR')
WARMUP = 'WARMUP'


class FrozenGeometry(Model):
    """Keep the warm-up geometry fixed while allowing joint encoder/evidence updates."""

    def configure_stage(self, stage):
        super().configure_stage(stage)
        if stage == 'joint':
            self.geometry.requires_grad_(False)
        return self


def recipe(arm):
    return 'AFFINE' if arm == 'AFFINE' else 'PR'


def run_path(root, seed, arm):
    return root/DATASET/'runs'/f'{arm}__seed_{seed}'


def snapshot(run, *, expected=None):
    complete = read_sealed(run/'completion.json')
    if complete['status'] != 'complete':
        raise ValueError(f'Expected a complete model at {run}')
    meta = read_sealed(checked_file(run, 'evaluation_bundle.json', complete['files']['evaluation_bundle.json']))
    parity = read_sealed(checked_file(run, 'prediction_parity.json', complete['files']['prediction_parity.json']))
    bundle = regular_path(run/'evaluation_bundle.pt', run)
    if (meta['binding'] != complete['binding'] or meta['state_sha256'] != complete['state_sha256']
            or meta['bundle_file_sha256'] != complete['files']['evaluation_bundle.pt']
            or parity['status'] != 'passed' or meta['official_test_used_for_selection'] is not False
            or meta['resumable'] is not False):
        raise ValueError(f'Unqualified checkpoint provenance at {run}')
    proof = {'completion_sha256': complete['sha256'], 'checkpoint_sha256': meta['sha256'], 'bytes': bundle.stat().st_size}
    if expected is not None and proof != expected:
        raise ValueError(f'Checkpoint identity changed at {run}')
    return proof, complete, meta


def paired_origin(run, info, warmup):
    path = checked_file(run, 'warmup_origin.json', info['files']['warmup_origin.json'])
    handoff = read_sealed(path)
    if (handoff['warmup_completion_sha256'] != warmup['completion_sha256']
            or handoff['warmup_bundle_sha256'] != warmup['checkpoint_sha256']
            or handoff['common_state_sha256'] != info['common_state_sha256']
            or info['shared_warmup_completion_sha256'] != warmup['completion_sha256']):
        raise ValueError('Joint model was not forked from the same locked warm-up')
    return handoff


def compatible_parent_source(registered, current):
    if registered['parent_training_sha256'] == current['parent_training_sha256']:
        return True
    manifest = rank_validation.EXPORT_REPAIR_MANIFEST
    if not manifest.is_file():
        return False
    repair = read_sealed(manifest)
    original_files, current_files = registered['parent_files'], current['parent_files']
    changes = {name: {'registered': original_files.get(name), 'execution': current_files.get(name)}
               for name in original_files.keys() | current_files.keys()
               if original_files.get(name) != current_files.get(name)}
    return (set(changes) == rank_validation.EXPORT_REPAIR_FILES and changes == repair['changed_files']
            and registered['sha256'] == repair['registered_source_sha256']
            and current['sha256'] == repair['execution_source_sha256'])


def reusable(source, original, unit, cfg, base):
    """Use a complete archived pair, otherwise register a fresh block for the seed."""
    seed = unit['seed']
    paths = {arm: run_path(source, seed, arm) for arm in (WARMUP, 'PR', 'AFFINE')}
    warm = paths[WARMUP]
    required = (warm/'evaluation_bundle.pt', warm/'fork_auxiliary.pt', warm/'joint_batch_plan.json',
                paths['PR']/'evaluation_bundle.pt', paths['PR']/'warmup_origin.json')
    if (not all(path.is_file() for path in required)
            or not compatible_parent_source(original['source'], protocol.source_identity())
            or config_identity(cfg, base) != original['datasets'][DATASET]['model_context_sha256']):
        return {}
    if rank_validation.checkpoint_binding(source, original, unit, unit['seed_receipt_sha256']) != unit:
        raise ValueError('The reusable PR checkpoint differs from its E3 registration')
    common, shared, _ = snapshot(warm)
    auxiliary = regular_path(warm/'fork_auxiliary.pt', warm)
    if (shared['binding']['config_sha256'] != config_identity(cfg, base)
            or shared['binding']['roles_sha256'] != original['datasets'][DATASET]['roles_sha256']
            or shared['binding']['seed'] != seed or shared['binding']['run_id'] != f'WARMUP__seed_{seed}'
            or shared['binding']['study_registration_sha256'] != original['sha256']
            or shared['official_test_used'] is not False or not shared['shared_base_evidence']):
        raise ValueError('Archived warm-up has incompatible roles, configuration or seed')
    common = {**common, 'fork_auxiliary_sha256': shared['files']['fork_auxiliary.pt'],
              'fork_auxiliary_bytes': auxiliary.stat().st_size,
              'batch_plan_sha256': file_hash(warm/'joint_batch_plan.json')}
    native, complete, _ = snapshot(paths['PR'])
    paired_origin(paths['PR'], complete, common)
    result = {WARMUP: common, 'PR': native}
    if (paths['AFFINE']/'evaluation_bundle.pt').is_file() and (paths['AFFINE']/'warmup_origin.json').is_file():
        affine, finished, meta = snapshot(paths['AFFINE'])
        if (finished['binding']['config_sha256'] != config_identity(cfg, base)
                or finished['binding']['roles_sha256'] != original['datasets'][DATASET]['roles_sha256']
                or finished['binding']['study_registration_sha256'] != original['sha256']
                or finished['binding']['seed'] != seed or finished['binding']['run_id'] != f'AFFINE__seed_{seed}'
                or meta['binding']['variant_sha256'] != digest(protocol.variants(cfg)['AFFINE'])):
            raise ValueError('Archived Affine model has incompatible training provenance')
        paired_origin(paths['AFFINE'], finished, common)
        result['AFFINE'] = affine
    return result


def freeze_record(model, before, arm):
    after = state_hash(model.geometry.state_dict())
    names = sorted(f'geometry.{name}' for name, parameter in model.geometry.named_parameters()
                   if not parameter.requires_grad)
    if arm == 'FROZEN_PR':
        if (before != after or len(names) != len(list(model.geometry.parameters()))
                or not any(p.requires_grad for p in model.encoders.parameters())
                or not any(p.requires_grad for p in model.local_heads.parameters())):
            raise ValueError('Frozen PR must preserve geometry and train the encoder/projector and evidence heads')
    return {'geometry_at_warmup_sha256': before, 'geometry_at_selection_sha256': after,
            'frozen_geometry_parameters': names, 'geometry_unchanged': before == after}


def fork(spec, reg, unit, arm, cfg, base, roles, warmup, batch_plan):
    seed = unit['seed']
    run = training.run_root(spec, DATASET, seed, arm)
    bind = training.binding(spec, reg, DATASET, cfg, base, seed, recipe(arm))
    bind.update(run_id=run.name, attribution_arm=arm)
    complete = checkpoint.verified_completion(run, bind)
    if complete is not None:
        if list(run.rglob('best.pt')) or list(run.rglob('last.pt')):
            stages.retire_resume_states(run, bind)
        return complete
    runtime, device = training._runtime(base, run, seed)
    variant = protocol.variants(cfg)[recipe(arm)]
    model_type = FrozenGeometry if arm == 'FROZEN_PR' else Model
    model = model_type(cfg, runtime, variant).to(device)
    origin, common, meta = snapshot(warmup)
    if (common['binding']['config_sha256'] != config_identity(cfg, base)
            or common['binding']['seed'] != seed or common['binding']['roles_sha256'] != bind['roles_sha256']):
        raise ValueError('Warm-up does not belong to the fixed training block')
    checked_file(warmup, 'evaluation_bundle.pt', meta['bundle_file_sha256'])
    saved = torch.load(warmup/'evaluation_bundle.pt', map_location='cpu', weights_only=False)
    handoff = torch.load(checked_file(warmup, 'fork_auxiliary.pt', common['files']['fork_auxiliary.pt']),
                         map_location='cpu', weights_only=False)
    shared_hash = transplant_warmup(model, saved['model'])
    if (handoff['binding'] != common['binding'] or handoff['model_state_sha256'] != meta['state_sha256']
            or handoff['common_state_sha256'] != shared_hash or state_hash(saved['model']) != meta['state_sha256']):
        raise ValueError('Archived common initializer or auxiliary state differs')
    del saved
    initial_geometry = state_hash(model.geometry.state_dict())
    optimizers = stages._aux_optimizers(model, runtime)
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(handoff['aux_optimizers'][name])
    restore_rng(handoff['rng'])
    write_immutable(run/'warmup_origin.json', sealed({'registration_sha256': reg['sha256'],
        'warmup_completion_sha256': origin['completion_sha256'], 'warmup_bundle_sha256': origin['checkpoint_sha256'],
        'common_state_sha256': shared_hash, 'child_variant': variant, 'initial_geometry_sha256': initial_geometry}))
    panel = {'panel_seed': spec['panel_seed'], 'panel_epoch': 0, 'views': ['clean', 'stress']}
    stage_root = run/'stages/joint'
    selected, stage = stages.run_stage(model, stage_root, 'joint', bind, cfg, runtime, roles, panel, device, optimizers,
        auxiliary=handoff['auxiliary'], paired_plan=batch_plan, reference_t0=meta['threshold'])
    runtime['training'].update(selected['resolved_runtime']['training'])
    stages.finalize(run, stage_root, model, selected, bind, cfg, base, runtime, roles, panel, device)
    record = freeze_record(model, initial_geometry, arm)
    write_immutable(run/'geometry_attribution.json', sealed(record))
    training._show_validation(run, base['data']['labels'])
    complete = training._complete(run, bind, model, selected, {'joint': stage}, **record,
        common_state_sha256=shared_hash, shared_warmup_completion_sha256=origin['completion_sha256'],
        registered_joint_schedule_and_loss=True, official_test_used=False)
    del model, selected, optimizers, handoff
    gc.collect()
    torch.cuda.empty_cache()
    return complete


def train_block(spec, reg, root, source, unit, cfg, base, roles):
    """Resolve the original block and train only the registered missing forks."""
    seed, reuse = unit['seed'], unit['reuse']
    artifacts = {arm: run_path(source if arm in reuse else root, seed, arm) for arm in (WARMUP, *ARMS)}
    warmup = artifacts[WARMUP]
    if not reuse:
        training.warmup(spec, reg, DATASET, cfg, base, roles, seed)
        training.train_branch(spec, reg, DATASET, cfg, base, roles, seed, 'PR')
    warm_expected = {key: reuse[WARMUP][key] for key in ('completion_sha256', 'checkpoint_sha256', 'bytes')} if reuse else None
    shared, common, warm_meta = snapshot(warmup, expected=warm_expected)
    if reuse:
        checked_file(warmup, 'fork_auxiliary.pt', reuse[WARMUP]['fork_auxiliary_sha256'])
        checked_file(warmup, 'joint_batch_plan.json', reuse[WARMUP]['batch_plan_sha256'])
    batch = json.loads((warmup/'joint_batch_plan.json').read_text(encoding='utf-8'))
    native, pr, _ = snapshot(artifacts['PR'], expected=reuse.get('PR'))
    paired_origin(artifacts['PR'], pr, shared)
    for arm in ('AFFINE', 'FROZEN_PR'):
        if arm not in reuse:
            fork(spec, reg, unit, arm, cfg, base, roles, warmup, batch)

    proofs, training_rows, exposures = {WARMUP: shared, 'PR': native}, [], {}
    for arm in ARMS:
        proof, completed, meta = snapshot(artifacts[arm], expected=reuse.get(arm))
        paired_origin(artifacts[arm], completed, shared)
        stage = completed['stage_records']['joint']
        if (completed['binding']['variant_sha256'] != digest(protocol.variants(cfg)[recipe(arm)])
                or completed['binding']['config_sha256'] != config_identity(cfg, base)
                or completed['binding']['roles_sha256'] != common['binding']['roles_sha256']
                or completed['common_state_sha256'] != common['common_state_sha256']
                or stage['resolved_runtime_sha256'] != digest(batch) or completed['official_test_used'] is not False):
            raise ValueError('Paired joint recipes, roles, or resolved batch schedule differ')
        training.qualify(meta, recipe(arm))
        history = json.loads(checked_file(artifacts[arm], 'stages/joint/history.json',
                                          stage['history_sha256']).read_text(encoding='utf-8'))
        exposures[arm] = [(item['exposure'], item['optimizer_updates']) for item in history]
        if arm == 'FROZEN_PR' and not completed['geometry_unchanged']:
            raise ValueError('Frozen geometry evidence was lost after training')
        proofs[arm] = proof
        training_rows.append({'training_arm': arm, 'reused': arm in reuse, **proof, 'stage': stage,
            'native_threshold': meta['threshold'], 'common_threshold': warm_meta['threshold'],
            'geometry_unchanged_verified': completed.get('geometry_unchanged'),
            'frozen_geometry_parameters': completed.get('frozen_geometry_parameters', [])})
    for name, left in exposures.items():
        for right in exposures.values():
            if any(a != b for a, b in zip(left, right)):
                raise ValueError(f'Joint data order or update count differs at a shared epoch for {name}')
    return artifacts, proofs, training_rows, warm_meta['threshold'], batch


@contextmanager
def loaded(run, arm, cfg, base, batch, target, proof):
    _, completed, meta = snapshot(run, expected=proof)
    runtime, device = training._runtime(base, target, completed['binding']['seed'])
    runtime['training'].update(eval_batch_size=batch['training']['eval_batch_size'],
                               precision=batch['training']['precision'])
    kind = FrozenGeometry if arm == 'FROZEN_PR' else Model
    model = kind(cfg, runtime, protocol.variants(cfg)[recipe(arm)]).to(device)
    if (config_identity(cfg, base) != completed['binding']['config_sha256']
            or digest({'data': base['data'], 'model': base['model']}) != meta['preprocessing_sha256']):
        raise ValueError('Shared readout configuration or preprocessing differs from training')
    load_bundle(run, model, expected_binding=completed['binding'])
    try:
        yield model, runtime, device
    finally:
        if state_hash(model.state_dict()) != meta['state_sha256']:
            raise ValueError('Attribution inference changed the trained snapshot')
        del model
        gc.collect()
        torch.cuda.empty_cache()
