"""Role-owned losses and a detached clean-view teacher of the same example."""
from __future__ import annotations

from contextlib import contextmanager
import torch
from torch.nn import functional as F
from bmrga.engine.checkpoint import capture_rng, restore_rng


@contextmanager
def unchanged_eval(model):
    flags=[(module,module.training) for module in model.modules()]
    rng=capture_rng()
    try:
        model.eval()
        yield
    finally:
        for module,mode in flags:module.training=mode
        restore_rng(rng)


def teacher_targets(model, batch):
    if model.legacy or model.stage=='base':return None
    clean={name:batch.get('clean_'+name,batch[name]) for name in ('input_ids','attention_mask','pixel_values')}
    with unchanged_eval(model),torch.no_grad():
        encoded=model.encode_modalities(**clean)
        with torch.autocast(device_type=encoded['text'].device.type,enabled=False):
            coefficients=model.geometry.coefficients(encoded['text'].float(),encoded['vision'].float())
            temperature=model.cfg['evidence']['teacher_temperature']
            target=[(item['a0']*model.geometry.temperature/temperature).reshape(
                len(batch['labels']),model.classes,model.k).softmax(-1) for item in coefficients]
    return torch.stack(target,1).detach()


def main_numerator(output, labels, teacher, cfg, weights=None, *, legacy_cfg=None):
    if output['legacy']:
        from bmrga.engine.discriminative_loss import discriminative_numerator
        return discriminative_numerator(output,labels,legacy_cfg,weights)
    if labels.ndim!=1 or labels.dtype!=torch.long or output['logits'].shape!=(len(labels),cfg['geometry']['classes']):
        raise ValueError('Invalid supervised classifier contract')
    stage=output['training_stage'];eta=cfg['training']['loss']
    def ce(scores):return F.cross_entropy(scores,labels,weight=weights,reduction='none')
    base=ce(output['base_logits'])
    modality=sum(ce(output['base_modality_logits'][:,m])*output['present'][:,m] for m in range(2))
    if stage=='base':value=base+eta['modality']*modality
    else:
        if teacher is None or teacher.requires_grad:raise ValueError('Detached clean teacher required')
        local_class=sum(ce(output['evidence']['calibrated_class_logits'][:,m]) for m in range(2))
        conditional=[]
        for m,local in enumerate(output['local']):
            index=labels[:,None,None].expand(-1,1,cfg['geometry']['prototypes'])
            predicted=local['anchor_logits'].div(cfg['evidence']['anchor_temperature']).log_softmax(-1).gather(1,index).squeeze(1)
            target=teacher[:,m].gather(1,index).squeeze(1)
            loss=-(target*predicted).sum(-1)
            if weights is not None:loss=loss*weights[labels]
            conditional.append(loss)
        supervised=eta['local_class']*local_class+eta['anchor']*sum(conditional)
        if stage=='evidence':value=supervised
        else:
            final=ce(output['logits'])
            value=final+eta['base']*base+eta['modality']*modality+supervised
            if eta['nonharm']:value=value+eta['nonharm']*F.relu(final-base.detach())
    numerator=value.sum()
    if not torch.isfinite(numerator):raise FloatingPointError('Nonfinite v2 outer loss')
    return numerator


def sample_denominator(labels, weights):
    return labels.new_tensor(len(labels),dtype=torch.float32) if weights is None else weights[labels].sum()
