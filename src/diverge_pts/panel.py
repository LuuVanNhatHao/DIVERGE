"""One canonical encoder pass, exact common inputs and non-mutating cached heads."""
from __future__ import annotations
import copy
import math
import torch
from diverge_v2.canonical import capture,parity
from diverge_v2.provenance import digest,sealed,write_immutable


def versions(model):
    return {name:(id(v),v._version) for name,v in list(model.named_parameters())+list(model.named_buffers())}


def identities(rows):
    if not rows or {r.get('role') for r in rows}!={'development'}:raise ValueError('PTS-0 only accepts original development-role inputs')
    keys=[(r['id'],r['view']) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicated PTS panel identity/view')
    if any(r.get('view') not in ['clean','stress'] or not r.get('input_sha256') for r in rows):raise ValueError('Unbound input or unsupported panel view')
    return sorted([{'id':r['id'],'view':r['view'],'role':r['role'],'input_sha256':r['input_sha256'],'target':int(r['target'])} for r in rows],key=lambda r:(r['id'],r['view']))


def lock_panel(rows,dest,binding,spec):
    per_id={};targets={}
    for r in rows:
        per_id.setdefault(r['id'],set()).add(r['view'])
        targets.setdefault(r['id'],set()).add(int(r['target']))
    if not per_id or any(v!=set(spec['views']) for v in per_id.values()):raise ValueError('Every panel ID needs all declared views')
    if any(len(v)!=1 for v in targets.values()):raise ValueError('A stress view changed its source label')
    manifest=sealed({'kind':'pts0_fixed_development_panel','registration_sha256':binding['sha256'],
        'panel_seed':spec['panel_seed'],'panel_epoch':spec['panel_epoch'],'views':spec['views'],
        'members':identities(rows),'labels_used_for_panel_selection':False,'official_split':'train',
        'role':'development','independent_validation_claimed':False})
    write_immutable(dest/'panel_manifest.json',manifest);return manifest


def encode_canonical(model,loader,base,device,threshold):
    """Capture native outputs through canonical model.forward, caching encoder tuples.

    The hook observes the existing encoder outputs; it changes no numerical
    forward. It is always removed, including on failure. Native cached-head
    predictions must subsequently pass canonical parity on the same panel.
    """
    dataset=getattr(loader,'dataset',None)
    if getattr(dataset,'split',None)!='train' or getattr(dataset,'role',None)!='development':
        raise ValueError('PTS loader must be the original official-train development role')
    cache={'text':[],'vision':[]}
    def observed(module,args,output):
        if not isinstance(output,(tuple,list)) or len(output)!=2:raise ValueError('Expected canonical paired encoder tuple')
        for name,value in zip(['text','vision'],output):cache[name].append(value.detach().cpu())
    hook=model.encoders.register_forward_hook(observed)
    try:native=capture(model,loader,base,device,adapt=True,role='development',threshold=threshold)
    finally:hook.remove()
    if len(native)>model.cfg['diagnostics']['max_cached_samples']:raise ValueError('PTS canonical cache exceeds declared bound')
    encoded={k:torch.cat(v).to(device) for k,v in cache.items()}
    if any(len(v)!=len(native) for v in encoded.values()):raise ValueError('Encoder hook/cache coverage mismatch')
    identities(native)
    return encoded,native


def prediction_rows(rows,output,threshold,policy):
    if not torch.isfinite(output['logits']).all() or not torch.isfinite(output['base_logits']).all():raise FloatingPointError('Nonfinite PTS readout')
    # Match canonical.capture: softmax on saved FP32 CPU logits, avoiding a
    # CPU/GPU softmax difference at a decision boundary.
    logits=output['logits'].detach().float().cpu();probability=logits.softmax(-1)
    base_logits=output['base_logits'].detach().float().cpu();bp=base_logits.softmax(-1);result=[]
    for i,r in enumerate(rows):
        item={k:r[k] for k in ['id','view','role','target','input_sha256']}
        item.update(condition=policy,threshold=float(threshold),prediction=int(probability[i,1]>=threshold))
        for c in range(logits.shape[-1]):item.update({f'prob_{c}':float(probability[i,c]),f'logit_{c}':float(logits[i,c]),
            f'base_prob_{c}':float(bp[i,c]),f'base_logit_{c}':float(base_logits[i,c])})
        result.append(item)
    return result


def native_parity(expected,actual,cfg,precision):
    result=parity(expected,actual,cfg['phase_b']['parity'],precision=precision)
    if result['status']!='passed':raise ValueError('PTS cached head differs from canonical native capture: '+str(result))
    return result


def frozen_forward(model,encoded,base,policy,controls):
    from diverge_refinement.development import forward
    from diverge_v2.canonical import classify
    from diverge_v2.loss import unchanged_eval
    if policy['kind']=='metric_gate':
        with unchanged_eval(model),torch.no_grad():return classify(model,encoded,base,adapt=True)
    return forward(model,encoded,base,policy,controls)
