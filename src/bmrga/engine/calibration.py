"""Validation-only displacement fitting before threshold/checkpoint selection.

The Full reference is read from its selected validation evidence, never loaded
as another pretrained model. Candidate encoders run once per fitting epoch; only
the metric head is repeated over the prespecified scale grid.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import logging
import math
from pathlib import Path

import torch
import yaml

from ..data.schema import fingerprint
from ..utils.config import path_of
from ..utils.runtime import move_batch, progress
from .checkpoint import capture_rng, restore_rng, environment_identity
from .matching import fit_displacement_match, validate_matching_settings


def _file(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Calibration evidence must be a regular file: {path}')
    return path


def _checksum(path,chunk):
    digest=hashlib.sha256()
    with _file(path).open('rb') as handle:
        for block in iter(lambda:handle.read(chunk),b''):digest.update(block)
    return digest.hexdigest()


def _state_checksum(model):
    """Bind predictor state without the scalar that this fit is selecting."""
    digest=hashlib.sha256();excluded=[]
    for name,value in sorted(model.state_dict().items()):
        if name.rsplit('.',1)[-1]=='_displacement_scale':
            excluded.append(name);continue
        if not isinstance(value,torch.Tensor):raise ValueError('Calibration requires tensor model state')
        descriptor=json.dumps([name,str(value.dtype),list(value.shape)],separators=(',',':')).encode('utf8')
        data=value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        digest.update(len(descriptor).to_bytes(8,'big')+descriptor)
        digest.update(len(data).to_bytes(8,'big')+data)
    if not excluded:raise ValueError('Matched gating requires its persisted displacement-scale buffer')
    return digest.hexdigest(),excluded


def _validation_identity(rows,cfg):
    digest=hashlib.sha256();pairs={}
    for row in progress(rows,cfg,desc='Bind validation displacement inputs',unit='sample'):
        sample=row.get('id')
        if not isinstance(sample,str) or not sample or sample in pairs:
            raise ValueError('Calibration needs distinct normalized validation IDs')
        if row.get('split')!='validation':raise ValueError('Calibration accepts validation membership only')
        pair=fingerprint(row);pairs[sample]=pair
        metadata=json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf8')
        digest.update(len(metadata).to_bytes(8,'big')+metadata);digest.update(pair.encode('ascii'))
    if not pairs:raise ValueError('Calibration validation set is empty')
    return {'records':len(rows),'sha256':digest.hexdigest()},pairs


def _reference_source_compatibility(reference_sha,current_sha):
    """Reuse only exact source or a pinned patch with unchanged model semantics."""
    valid=lambda value:isinstance(value,str) and len(value)==64 and all(char in '0123456789abcdef' for char in value)
    if not valid(reference_sha) or not valid(current_sha):
        raise ValueError('Reference/candidate source identity must be an actual SHA256')
    if reference_sha==current_sha:
        return {'kind':'same_source','training_source_sha256':reference_sha,
                'evaluation_source_sha256':current_sha}
    from .evaluation_recovery import compatible_evaluation_source
    proof=compatible_evaluation_source(reference_sha)
    if (proof is None or proof.get('kind')!='approved_evaluation_patch'
            or proof.get('training_source_sha256')!=reference_sha
            or proof.get('evaluation_source_sha256')!=current_sha):
        raise ValueError(f'Reference source identity differs without an approved compatibility proof: '
                         f'reference={reference_sha}, candidate={current_sha}')
    logging.info('Validation Full reference uses approved source %s; candidate source=%s | revision=%s',
                 reference_sha,current_sha,proof['baseline_revision'])
    return proof


def _reference(cfg,settings,validation_fingerprint,pairs,source_sha):
    if not isinstance(settings['reference_run'],str) or not settings['reference_run'].strip():
        raise ValueError('Calibration needs a nonempty Full reference run path')
    run=path_of(settings['reference_run'])
    if run.is_symlink():raise ValueError('Calibration reference directory cannot be a symlink')
    name=cfg['training'].get('validation_predictions_file')
    if not isinstance(name,str) or Path(name).name!=name or not name.endswith('.csv') or '/' in name or '\\' in name:
        raise ValueError('Matched gating requires a confined validation_predictions_file')
    checkpoint=_file(run/'best.pt');predictions=_file(run/name)
    manifest=yaml.safe_load(_file(predictions.with_suffix('.manifest.yaml')).read_text(encoding='utf8'))
    starting_cfg=yaml.safe_load(_file(run/'resolved_config.yaml').read_text(encoding='utf8'))
    if not isinstance(manifest,dict) or not isinstance(starting_cfg,dict):raise ValueError('Reference evidence metadata must be mappings')
    reference_cfg=manifest.get('selected_config',starting_cfg)
    if not isinstance(reference_cfg,dict):raise ValueError('Selected validation configuration must be a mapping')
    # A resumed best can legitimately differ from the initial snapshot only in
    # the explicitly non-scientific resume/logging/environment controls. Its own
    # exact configuration remains SHA-bound in selected validation provenance.
    from .checkpoint import validate_resume_config
    validate_resume_config(reference_cfg,starting_cfg)
    if manifest.get('format_version')!=1 or manifest.get('status')!='complete' or manifest.get('split')!='validation':
        raise ValueError('Reference must contain completed selected validation evidence')
    checksum=hashlib.sha256(json.dumps(reference_cfg,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf8')).hexdigest()
    if manifest.get('config_sha256')!=checksum:raise ValueError('Reference configuration differs from selected validation evidence')
    expected={'dataset':cfg['data']['dataset'],'seed':cfg['project']['seed'],
        'run_id':reference_cfg['project']['run_name'],'threshold_source':'validation','predictions_file':name}
    differences=[f'{key}: reference={manifest.get(key)!r}, expected={value!r}'
                 for key,value in expected.items() if manifest.get(key)!=value]
    if differences:
        raise ValueError('Reference dataset/seed/selection identity differs from the matched control: '+'; '.join(differences))
    source_proof=_reference_source_compatibility(manifest.get('source_sha256'),source_sha)
    if reference_cfg['data']!=cfg['data'] or reference_cfg['data'].get('split_protocol','official')!=cfg['data'].get('split_protocol','official'):
        raise ValueError('Reference and candidate must share dataset membership and preprocessing')
    from ..experiments.protocol import scientific_contract
    if scientific_contract(reference_cfg)!=scientific_contract(cfg):
        raise ValueError('Reference and candidate must share the optimizer, selection and tuning budget protocol')
    for key in ('text_id','vision_id','text_revision','vision_revision','embed_dim','num_classes','metric_rank',
                'subprototypes_per_class','text_max_length','image_size','image_processor_backend',
                'image_processor_use_fast','text_tokenizer_use_fast','freeze_text','freeze_vision'):
        if reference_cfg['model'].get(key)!=cfg['model'].get(key):
            raise ValueError(f'Reference and candidate encoder/representation settings differ in {key}')
    regime=lambda value:value['project'].get('regime',value['project'].get('encoder_regime','fine_tuned'))
    if (regime(reference_cfg)!=regime(cfg) or reference_cfg['model'].get('fusion_mode','bmrga')!='bmrga' or
            reference_cfg['model']['geometry_mode']!='bmrga'):
        raise ValueError('Matching requires the selected Full checkpoint in the same encoder regime')
    recorded=manifest.get('data_fingerprints',{}).get('validation')
    if recorded!=validation_fingerprint or manifest.get('samples')!=len(pairs):
        raise ValueError('Reference validation fingerprint differs from current candidate inputs')
    threshold=manifest.get('selected_threshold');epoch=manifest.get('checkpoint_epoch')
    if (type(threshold) not in (int,float) or not math.isfinite(threshold) or not 0<=threshold<=1 or
            type(epoch) is not int or epoch<1):raise ValueError('Reference selected epoch/threshold is invalid')
    chunk=cfg['evaluation']['hash_chunk_bytes']
    if (_checksum(checkpoint,chunk)!=manifest.get('checkpoint_sha256') or
            _checksum(predictions,chunk)!=manifest.get('predictions_sha256')):
        raise ValueError('Reference checkpoint or validation predictions changed after selection')
    with predictions.open(encoding='utf-8-sig',newline='') as handle:raw=list(csv.DictReader(handle))
    output=[];seen=set()
    for row in raw:
        sample=row.get('sample_id',row.get('id'))
        if (not isinstance(sample,str) or sample in seen or sample not in pairs or row.get('split')!='validation' or
                row.get('group_pair_sha256')!=pairs[sample] or row.get('checkpoint_sha256')!=manifest['checkpoint_sha256'] or
                row.get('dataset')!=cfg['data']['dataset'] or row.get('seed')!=str(cfg['project']['seed']) or
                row.get('checkpoint_epoch')!=str(epoch) or row.get('threshold_source')!='validation'):
            raise ValueError('Reference validation rows mix samples, checkpoints or selection identities')
        if float(row.get('decision_threshold','nan'))!=threshold:raise ValueError('Reference validation row threshold differs from selected checkpoint')
        seen.add(sample)
        try:text,vision=float(row['text_displacement']),float(row['vision_displacement'])
        except (KeyError,ValueError,TypeError) as exc:raise ValueError('Reference must retain actual unimodal metric displacements') from exc
        if not math.isfinite(text) or not math.isfinite(vision) or min(text,vision)<0:
            raise ValueError('Reference displacements must be finite nonnegative measurements')
        output.append({'id':sample,'split':'validation','group_pair_sha256':pairs[sample],
            'text_displacement':text,'vision_displacement':vision})
    if seen!=set(pairs):raise ValueError('Reference validation predictions lack complete candidate membership')
    # Do not rewrite the Full manifest: its exact bytes may bind a retention receipt.
    return output,{**manifest,'source_compatibility':source_proof}


def calibrate_validation_displacement(model,val_loader,cfg,device,epoch):
    """Fit genuine gating magnitude before this epoch's validation selection.

    An out-of-tolerance fit stays explicit: its best measured scale is applied
    for consistent validation selection, but it is not labeled a successful
    matched control. Labels and test inputs are never used by the matching loss.
    """
    settings=cfg['training'].get('displacement_matching')
    if (not isinstance(settings,dict) or set(settings)!={'enabled','reference_run','settings'} or settings['enabled'] is not True):
        raise ValueError('Validation calibration requires its enabled YAML matching protocol')
    validate_matching_settings(settings['settings'])
    if settings['settings']['displacement_definition']!='mean_absolute_weight':
        raise ValueError('Retained Full validation evidence currently records mean absolute metric-weight displacement only')
    if type(epoch) is not int or epoch<1:raise ValueError('Validation fitting epoch must be positive')
    geometry=getattr(model,'geometry',None);buffer=getattr(geometry,'_displacement_scale',None)
    if (getattr(geometry,'mode',None)!='conditional_gating' or not isinstance(buffer,torch.Tensor) or buffer.numel()!=1):
        raise ValueError('Matched calibration requires the genuine conditional gate and persisted scalar buffer')
    if getattr(val_loader.dataset,'split','validation')!='validation':raise ValueError('Displacement calibration must not consume a test loader')
    rows=getattr(val_loader.dataset,'rows',None)
    if not isinstance(rows,list):raise ValueError('Validation calibration needs normalized source rows')
    fingerprint_value,pairs=_validation_identity(rows,cfg)
    source_sha=environment_identity(device)['source_sha256']
    reference,reference_manifest=_reference(cfg,settings,fingerprint_value,pairs,source_sha)
    state_sha,excluded=_state_checksum(model)
    bindings={'dataset':cfg['data']['dataset'],'data_protocol':cfg['data'].get('split_protocol','official'),
        'seed':cfg['project']['seed'],'reference_checkpoint_sha256':reference_manifest['checkpoint_sha256'],
        'candidate_state_sha256':state_sha,'candidate_state_excluded_buffers':excluded,
        'validation_fingerprint':fingerprint_value,'purpose':'gating','epoch':epoch,
        'reference_validation_epoch':reference_manifest['checkpoint_epoch'],
        'reference_source_sha256':reference_manifest['source_sha256'],
        'candidate_source_sha256':source_sha,
        'reference_source_compatibility':reference_manifest['source_compatibility'],
        'encoder_regime':cfg['project'].get('regime',cfg['project'].get('encoder_regime','fine_tuned'))}
    flags=[(module,module.training) for module in model.modules()];rng=capture_rng();cache=[];seen=set()
    generator=getattr(val_loader,'generator',None)
    loader_rng=generator.get_state().clone() if isinstance(generator,torch.Generator) else None
    try:
        model.eval()
        with torch.inference_mode():
            for original in progress(val_loader,cfg,desc=f'Cache validation features for displacement matching (epoch {epoch})',unit='batch'):
                batch=move_batch(original,cfg,device);identities=list(batch['id'])
                if any(sample in seen or sample not in pairs for sample in identities) or len(set(identities))!=len(identities):
                    raise ValueError('Candidate encoder pass changed validation membership')
                seen.update(identities)
                encoded=model.encode_modalities(**{key:batch[key] for key in ('input_ids','attention_mask','pixel_values')})
                cache.append((identities,{key:value.detach().cpu() if isinstance(value,torch.Tensor) else value for key,value in encoded.items()}))
            if seen!=set(pairs):raise ValueError('Candidate encoder pass omitted validation examples')
            def evaluate_candidate(scale):
                actual=[]
                for identities,values in cache:
                    encoded={key:value.to(device) if isinstance(value,torch.Tensor) else value for key,value in values.items()}
                    out=model.classify_embeddings(encoded,displacement_scale=scale)
                    measurements={}
                    for name,suffix in (('text','t'),('vision','v')):
                        weights,base=out.get('weights_'+suffix),out.get('base_weights_'+suffix)
                        if (not isinstance(weights,torch.Tensor) or not isinstance(base,torch.Tensor) or weights.ndim!=2 or
                                weights.shape!=base.shape or len(weights)!=len(identities) or weights.shape[1]<1):
                            raise ValueError('Gating calibration requires actual paired metric weights')
                        values0=(weights.float()-base.float()).abs().mean(-1)
                        if not torch.isfinite(values0).all():raise FloatingPointError('Nonfinite candidate validation displacement')
                        measurements[name]=values0.cpu().tolist()
                    actual.extend({'id':sample,'split':'validation','group_pair_sha256':pairs[sample],
                        'text_displacement':measurements['text'][index],'vision_displacement':measurements['vision'][index]}
                        for index,sample in enumerate(identities))
                return actual
            manifest=fit_displacement_match(reference,evaluate_candidate,settings['settings'],bindings)
        with torch.no_grad():buffer.copy_(buffer.new_tensor(manifest['selected_scale']))
        geometry.validation_calibration=copy.deepcopy(manifest)
        return manifest
    finally:
        restore_rng(rng)
        if loader_rng is not None:generator.set_state(loader_rng)
        for module,training in flags:module.training=training
