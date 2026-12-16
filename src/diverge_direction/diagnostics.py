"""Absolute recipient interventions; no fitting or additional training."""
from __future__ import annotations
import torch
from diverge_v2.canonical import classify
from diverge_v2.diagnostics import _records,transitions
from diverge_v2.metrics import score_records
from diverge_v2.loss import unchanged_eval
from diverge_v2.provenance import write_csv
import numpy as np


def factorial(model,encoded,rows,base,threshold,path):
    results=[]
    with unchanged_eval(model),torch.no_grad():
        baseline=classify(model,encoded,base,adapt=False)
        base_records=_records(rows,baseline['logits'],threshold,'base')
        truth=np.asarray([r['target'] for r in base_records])
        original=np.asarray([r['prediction'] for r in base_records])
        for recipient in ('both','vision','text'):
            output=classify(model,encoded,base,adapt=True,recipient_override=recipient)
            records=_records(rows,output['logits'],threshold,recipient)
            metric,pred,_=score_records(records,base['data']['labels'],threshold)
            results.append({'trained_recipient':model.variant['recipient'],'inference_recipient':recipient,
                'trained_direction':model.variant['direction'],'threshold':threshold,
                'train_inference_mismatch':recipient!=model.variant['recipient'],
                'independently_retrained':False,**metric,**transitions(original,pred,truth)})
    write_csv(path,results)
    return results


def restricted_spectrum(model,encoded,rows,base,tolerance,path):
    from diverge_v2.geometry import task_hessian
    result=[]
    with unchanged_eval(model),torch.no_grad():
        output=classify(model,encoded,base,adapt=True)
        for modality in range(2):
            hessian=task_hessian(output['problem'],output['delta'],modality)
            free=(output['problem']['upper'][:,modality]>output['problem']['lower'][:,modality]).to(hessian.dtype)
            restricted=hessian*free[:,:,None]*free[:,None,:]
            eigen=torch.linalg.eigvalsh(restricted.double())
            maximum=eigen.abs().amax(-1).clamp_min(torch.finfo(eigen.dtype).eps)
            ranks=(eigen>tolerance*maximum[:,None]).sum(-1)
            for i,row in enumerate(rows):
                result.append({'id':row['id'],'modality':('text','vision')[modality],
                    'free_coordinates':int(free[i].sum()),'restricted_task_rank':int(ranks[i]),
                    'minimum_eigenvalue':float(eigen[i].min()),'maximum_eigenvalue':float(eigen[i].max()),
                    'includes_proximal_or_coupling':False,'interpretation':'capacity diagnostic; not proof of classification utility'})
    write_csv(path,result)
    return result


class AttentionDropLoader:
    """Fixed label-blind 20% attention dropout; source text and labels unchanged."""
    def __init__(self,loader): self.loader=loader
    def __len__(self): return len(self.loader)
    def __iter__(self):
        for original in self.loader:
            batch=dict(original);mask=original['attention_mask'].clone()
            for i,identity in enumerate(original['id']):
                import hashlib
                phase=int(hashlib.sha256(str(identity).encode()).hexdigest()[:8],16)%5
                positions=torch.arange(mask.shape[1],device=mask.device)
                valid=positions[mask[i].bool()]
                if len(valid)>2:
                    drop=(positions%5==phase)&mask[i].bool()
                    drop[valid[0]]=False;drop[valid[-1]]=False
                    mask[i,drop]=0
            batch['attention_mask']=mask
            yield batch


def stress_evaluate(model,dataset,cfg,base,seed,device,threshold,split,path):
    from diverge_v2.data import role_loader
    from diverge_v2.canonical import capture
    result=[]
    for condition,view,text_drop in [('vision_shift','stress',False),('text_shift','clean',True),('both_shift','stress',True)]:
        loader=role_loader(dataset,cfg,base,seed,0,views=[view])
        if text_drop:loader=AttentionDropLoader(loader)
        records=capture(model,loader,base,device,adapt=True,role='diagnostic:'+split+':'+condition,threshold=threshold)
        for row in records:row.update(split=split,condition=condition,ground_truth_changed=False)
        metric,_,_=score_records(records,base['data']['labels'],threshold)
        write_csv(path/(condition+'_predictions.csv'),records)
        result.append({'condition':condition,'split':split,'threshold':threshold,**metric,
            'test_fitting':False,'text_shift':'fixed_hash_phased_attention_dropout_20pct' if text_drop else 'identity',
            'image_shift':view,'severity_selected_on_test':False,'training_run_added':False})
    write_csv(path/'summary.csv',result)
    return result
