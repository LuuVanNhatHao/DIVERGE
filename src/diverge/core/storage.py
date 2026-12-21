"""Prospectively approved inference retention and measured storage accounting."""

from __future__ import annotations


import math

from pathlib import Path


from diverge.records import file_hash, read_sealed, regular_path

def available_bundle(root):
    root=Path(root);path=root/'evaluation_bundle.pt'
    if path.is_file():return regular_path(path,root)
    receipt=read_sealed(root/'bundle_archive.json');archive=Path(receipt['archive_path'])
    metadata=read_sealed(root/'evaluation_bundle.json')
    if receipt['bundle_sha256']!=metadata['bundle_file_sha256'] or file_hash(archive)!=receipt['bundle_sha256']:
        raise ValueError('Archived inference bundle differs')
    return archive

def model_storage_layout(model):
    """Count serialization payloads from shapes, never tensor values or a forward.

    AdamW has two parameter-shaped states. Reserve all auxiliary Adam states in
    every stage, plus 15% and 16 MiB for serialization/RNG/history metadata.
    These are prospective estimates, not measured checkpoint sizes.
    """
    state=model.state_dict()
    model_bytes=sum(t.numel()*t.element_size() for t in state.values())
    auxiliary={id(p):p for group in model.auxiliary_parameters().values() for p in group}
    auxiliary_bytes=sum(p.numel()*p.element_size() for p in auxiliary.values())
    padded=lambda n:math.ceil(n*1.15)+16*2**20
    stages={};raw={}
    flags=[(p,p.requires_grad) for p in model.parameters()]
    modes=[(module,module.training,getattr(module,'stage',None)) for module in model.modules()]
    try:
        for name in ('base','evidence','joint'):
            model.configure_stage(name)
            active=[p for p in model.parameters() if p.requires_grad]
            optimizer_bytes=2*sum(p.numel()*p.element_size() for p in active)
            optimizer_bytes+=2*auxiliary_bytes+8*(len(active)+len(auxiliary))
            raw[name]={'model_bytes':model_bytes,'optimizer_state_bytes':optimizer_bytes}
            stages[name]=padded(model_bytes+optimizer_bytes)
    finally:
        for p,enabled in flags:p.requires_grad_(enabled)
        for module,training,stage in modes:
            module.training=training
            if stage is not None:module.stage=stage
    return {'bundle_bytes':padded(model_bytes),'stage_bytes':stages,'raw_stage_bytes':raw,
        'serialization_padding_fraction':.15,'metadata_reserve_bytes':16*2**20}

def estimate_storage_layout(cfg,base,plan):
    """Cache-only architecture metadata on meta device; no pretrained weights.

    Construct the declared encoder and head shapes on the meta device.
    """
    import copy
    import torch
    from transformers import AutoConfig, AutoModel
    from diverge.encoders import DualEncoders
    from diverge.config import path_of
    from diverge.core.model import RecipientClassifier
    details={}
    try:
        settings=base['model'];configs={}
        for modality in ('text','vision'):
            value=AutoConfig.from_pretrained(settings[modality+'_id'],revision=settings[modality+'_revision'],
                cache_dir=str(path_of(settings['cache_dir'])),local_files_only=True,trust_remote_code=False)
            if modality=='vision' and value.model_type=='siglip':value=value.vision_config
            allowed=('deberta-v2','roberta') if modality=='text' else ('siglip_vision_model','vit')
            if value.model_type not in allowed:raise ValueError('Unsupported cached architecture: '+value.model_type)
            configs[modality]=value
        actual=copy.deepcopy(base);g=cfg['geometry']
        actual['model'].update(embed_dim=g['dim'],num_classes=g['classes'],
            subprototypes_per_class=g['prototypes'],metric_rank=g['rank'])
        # No CPU/CUDA parameter storage and no change to training RNG.
        with torch.random.fork_rng(devices=[]),torch.device('meta'):
            options={'add_pooling_layer':False} if configs['text'].model_type=='roberta' else {}
            text=AutoModel.from_config(configs['text'],torch_dtype=torch.float32,trust_remote_code=False,**options)
            vision=AutoModel.from_config(configs['vision'],torch_dtype=torch.float32,trust_remote_code=False)
            encoders=DualEncoders(actual,text,vision)
            for arm,variant in plan['arms'].items():
                model=RecipientClassifier(cfg,actual,variant,encoders=encoders)
                if any(p.device.type!='meta' for p in model.parameters()):raise ValueError('Architecture estimate allocated real parameter storage')
                details[arm]=model_storage_layout(model)
        return {'status':'estimated_from_cached_meta_shapes','measured_checkpoint_sizes':False,
            'bundle_bytes':max(r['bundle_bytes'] for r in details.values()),
            'stage_bytes':{stage:max(r['stage_bytes'][stage] for r in details.values()) for stage in ('base','evidence','joint')},
            'per_arm':details,'pretrained_weights_loaded':False,'optimizer_steps':0,'data_samples':0}
    except (OSError,ValueError,RuntimeError,TypeError,KeyError,ImportError) as error:
        return {'status':'architecture_estimate_unavailable','reason':type(error).__name__+': '+str(error),
            'pretrained_weights_loaded':False,'optimizer_steps':0,'data_samples':0}
