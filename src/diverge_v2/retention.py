"""Confined checkpoint retirement after verified raw evidence and dependencies."""
from __future__ import annotations

from pathlib import Path
from .provenance import (read_sealed,sealed,write_json,verify_files,regular_path,file_hash)


def retire(run_root,item,cfg,*,require_test):
    if 'phase_b' in cfg:
        from .phase_b_retention import retire as retire_bundle
        return retire_bundle(run_root,item,cfg,require_test=require_test)
    root=Path(run_root).resolve();complete=read_sealed(root/'completion.json')
    if complete['binding']['run_id']!=item['run_id']:raise ValueError('Retirement run identity mismatch')
    verify_files(root,complete['files'])
    diagnostics=read_sealed(root/'diagnostics/manifest.json')
    if diagnostics['checkpoint_sha256']!=complete['checkpoint_sha256']:raise ValueError('Required diagnostics used another checkpoint')
    pending=[]
    if require_test and not (root/'evaluation/manifest.json').exists():pending.append('explicit_official_evaluation')
    if (root/'evaluation/manifest.json').exists():
        evaluation=read_sealed(root/'evaluation/manifest.json');verify_files(root/'evaluation',evaluation['files'])
        if evaluation['training_sha256']!=complete['sha256']:raise ValueError('Evaluation does not cover retired model')
    if item['variant']['kind'] in ('direct_logit','metric_gate') and not (root/'matching/matching.json').exists():
        pending.append('post_training_development_control_matching')
    keep_best=item['arm'] in cfg['retention']['keep_best_arms'] or bool(pending)
    planned=[]
    for path in sorted(root.rglob('*.pt')):
        regular_path(path,root)
        relative=path.relative_to(root).as_posix()
        if relative=='best.pt' and keep_best:continue
        if path.name not in ('best.pt','last.pt'):raise ValueError('Unknown checkpoint requires explicit retention review: '+relative)
        if path.name=='best.pt':
            stage=read_sealed(path.parent/'stage_completion.json')
            if file_hash(path)!=stage['checkpoint_sha256']:raise ValueError('Stage checkpoint bytes changed before retirement')
        planned.append({'path':relative,'sha256':file_hash(path),'bytes':path.stat().st_size})
    previous=read_sealed(root/'retention.json') if (root/'retention.json').exists() else None
    retired={r['path']:r for r in (previous['retired'] if previous else [])}
    receipt=sealed({'mechanism':'diverge_v2','completion_sha256':complete['sha256'],
        'policy_enabled':cfg['retention']['enabled'],'best_retained':keep_best,'pending_dependencies':pending,
        'retired':list({**retired,**{r['path']:r for r in planned}}.values()),
        'state':'prepared' if cfg['retention']['enabled'] else 'policy_disabled','no_v1_artifacts_touched':True})
    if not cfg['retention']['enabled']:return receipt
    # Durable receipt is written before unlink, making interrupted retirement auditable.
    write_json(root/'retention.json',receipt)
    for entry in planned:
        path=regular_path(root/entry['path'],root)
        if file_hash(path)!=entry['sha256']:raise ValueError('Checkpoint changed during retirement')
        path.unlink()
        print(f'V2 checkpoint retired: {item["run_id"]}/{entry["path"]} | bytes={entry["bytes"]}',flush=True)
    receipt=sealed({**{k:v for k,v in receipt.items() if k!='sha256'},'state':'complete'})
    write_json(root/'retention.json',receipt);return receipt
