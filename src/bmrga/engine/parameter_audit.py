"""Measured parameter budgets and byte-level checks for frozen backbones."""
from __future__ import annotations

import hashlib
import logging

import torch
import yaml

from ..utils.io import dump_yaml
from ..utils.runtime import progress


def parameter_counts(model):
    """Count actual modules, with projections separate from pretrained towers."""
    def count(module, trainable=False):
        return 0 if module is None else sum(p.numel() for p in module.parameters()
                                            if not trainable or p.requires_grad)
    encoders=getattr(model,'encoders',None)
    towers=[getattr(encoders,key,None) for key in ('text','vision')]
    projections=[getattr(encoders,key,None) for key in ('text_proj','vision_proj')]
    head=getattr(model,'geometry',None)
    result={'parameters_total':count(model),'parameters_trainable':count(model,True),
            'parameters_encoders':sum(count(value) for value in towers),
            'parameters_encoders_trainable':sum(count(value,True) for value in towers),
            'parameters_projections':sum(count(value) for value in projections),
            'parameters_projections_trainable':sum(count(value,True) for value in projections),
            'parameters_head':count(head),'parameters_head_trainable':count(head,True)}
    result['parameters_geometry']=count(head) if getattr(model,'fusion_mode','bmrga')=='bmrga' else 0
    if getattr(model,'discriminative',False):
        result['parameters_active_role_trainable']=result['parameters_trainable']
        scheduled=(count(head.heads.correctness) if head.has_car and head.stage in ('evidence','joint') else 0)
        result['parameters_correctness_scheduled']=scheduled
        result['parameters_trainable']+=scheduled
        result['parameters_head_trainable']+=scheduled
    return result


def _state_digest(module,cfg,name):
    digest=hashlib.sha256()
    # Include persistent buffers: requires_grad alone cannot prove immutability.
    for key,tensor in progress(sorted(module.state_dict().items()),cfg,
                               desc=f'Fingerprint frozen {name}',unit='tensor'):
        digest.update(f'{key}:{tensor.dtype}:{tuple(tensor.shape)}'.encode('utf8'))
        raw=tensor.detach().reshape(-1).contiguous().cpu().view(torch.uint8)
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


class FrozenEncoderAudit:
    """Guard an epoch against changed frozen weights or accidental unfreezing."""
    def __init__(self,model,cfg,path):
        self.model,self.cfg,self.path=model,cfg,path
        self.modules={}
        encoders=getattr(model,'encoders',None)
        for name in ('text','vision'):
            module=getattr(encoders,name,None)
            stage_frozen=(getattr(model,'discriminative',False) and model.geometry.stage=='evidence')
            if (cfg['model'][f'freeze_{name}'] or stage_frozen) and module is not None:
                if any(value.requires_grad for value in module.parameters()):
                    raise ValueError(f'Frozen {name} encoder contains trainable parameters')
                self.modules[name]=module
        self.names=[name for name,value in model.named_parameters() if value.requires_grad]
        self.counts=parameter_counts(model)
        self.initial={name:_state_digest(module,cfg,name) for name,module in self.modules.items()}
        if path.exists():
            previous=yaml.safe_load(path.read_text(encoding='utf8'))
            expected={'trainable_parameter_names':self.names,'parameter_counts':self.counts,
                      'frozen_initial_sha256':self.initial}
            if not isinstance(previous,dict) or any(previous.get(key)!=value for key,value in expected.items()):
                raise ValueError('Resumed trainability or frozen backbone state differs from retained audit')
        logging.info('Measured trainable parameters=%d; frozen backbones=%s',
                     self.counts['parameters_trainable'],','.join(self.modules) or 'none')

    def verify(self,epoch):
        if self.names!=[name for name,value in self.model.named_parameters() if value.requires_grad]:
            raise RuntimeError('Trainable parameter set changed during training')
        observed={name:_state_digest(module,self.cfg,name) for name,module in self.modules.items()}
        if observed!=self.initial:
            raise RuntimeError('A frozen encoder changed during training')
        document={'format_version':1,'status':'verified','verified_through_epoch':epoch,
                  'trainable_parameter_names':self.names,'parameter_counts':self.counts,
                  'frozen_initial_sha256':self.initial,'frozen_verified_sha256':observed}
        dump_yaml(self.path,document)
        return document
