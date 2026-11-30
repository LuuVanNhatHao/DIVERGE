"""Dependency-aware retirement of byte-verified, completed DIVERGE runs.

No weights are loaded and no directory is recursively deleted. A sealed intent
precedes every unlink, making interrupted cleanup repeatable without retraining.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import stat

import yaml

from ..engine.curriculum import config_digest,stage_configuration
from ..engine.checkpoint import source_identity
from ..utils.config import path_of,read_config,output_dir
from ..utils.diverge_config import seeds_for_variant
from ..utils.io import dump_yaml
from ..utils.runtime import progress
from ..reporting.diverge_loading import load_run,verify_inventory
from .retention import RECEIPT,_digest,_file,_hash,_required_paths,_run_directory,_write_receipt

TARGETS=('best.pt','last.pt','stages/base/best.pt','stages/base/last.pt',
         'stages/evidence/best.pt','stages/evidence/last.pt','stages/evidence/car_handoff.pt')


def registered_cleanup(cfg):
    """Read the original sealed plan; never register a new training source."""
    root=path_of(cfg['experiments']['diverge']['output_dir'])
    document=yaml.safe_load(_file(root,'plan.yaml').read_text(encoding='utf8'))
    protocol=yaml.safe_load(_file(root,'protocol.yaml').read_text(encoding='utf8'))
    unsigned={key:value for key,value in protocol.items() if key!='sha256'}
    seal=hashlib.sha256(json.dumps(unsigned,sort_keys=True,allow_nan=False).encode()).hexdigest()
    if seal!=protocol['sha256'] or document['protocol_sha256']!=seal or document['source_sha256']!=protocol['fingerprints']['source_sha256']:
        raise ValueError('Cleanup plan differs from its original sealed protocol')
    original=protocol['fingerprints']['configuration']
    if original['data']!=cfg['data']:raise ValueError('Cleanup dataset protocol differs from the registered suite')
    manager=CheckpointRetirement(cfg,document['runs'],document['source_sha256'])
    declared=original['experiments']['diverge']
    for item in manager.plan:
        expected=[f'{name}__seed_{item["seed"]}' for name in declared['variants'][item['training_variant']]['depends_on']]
        if item['dependencies']!=expected:raise ValueError('Cleanup dependency inventory was altered')
    return manager.sweep()


def _target(run,name):
    if name not in TARGETS:raise ValueError('Unregistered DIVERGE checkpoint deletion target')
    path=run/name
    if not path.resolve().is_relative_to(run):raise ValueError('Checkpoint path escapes its run')
    for parent in (path,*path.parents):
        if parent.exists() or parent.is_symlink():
            if parent.is_symlink() or getattr(parent.lstat(),'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400):
                raise ValueError('Checkpoint cleanup refuses symlink/junction components')
        if parent==run:break
    if path.exists() and not path.is_file():raise ValueError('Checkpoint target is not a regular file')
    return path


def verify_retirement(run,cfg):
    """Verify a DIVERGE receipt, including kept weights and immutable outputs."""
    run=_run_directory(run,cfg);path=run/RECEIPT
    if not path.exists() and not path.is_symlink():return None
    receipt=json.loads(_file(run,RECEIPT).read_text(encoding='utf8'))
    unsigned=dict(receipt);seal=unsigned.pop('receipt_sha256',None)
    if (seal!=_digest(unsigned) or receipt.get('format_version')!=3 or
            receipt.get('status') not in ('deleting','complete') or receipt.get('run_dir')!=str(run) or
            receipt.get('config_sha256')!=config_digest(cfg)):
        raise ValueError('Invalid DIVERGE retirement receipt/configuration')
    inventory=receipt['checkpoints'];delete=receipt['delete_targets']
    if (not inventory or set(inventory)-set(TARGETS) or not isinstance(delete,list) or
            len(set(delete))!=len(delete) or not set(delete).issubset(inventory)):
        raise ValueError('Invalid DIVERGE retirement checkpoint inventory')
    if set(inventory)-set(delete) not in (set(),{'best.pt'}):raise ValueError('Only the selected best checkpoint may be retained')
    verify_inventory(run,receipt['retained_files'],{})
    for name,checksum in receipt.get('consumed_dependencies',{}).items():
        if Path(name).name!=name or any(char in name for char in '/\\:'):
            raise ValueError('Invalid consumed dependency identity')
        if _hash(_file(run.parent,Path(name)/'result_completion.yaml'),cfg)['sha256']!=checksum:
            raise ValueError('Consumed dependency completion receipt changed')
    for name,expected in inventory.items():
        path=_target(run,name)
        if path.exists():
            if _hash(path,cfg,checkpoint=True)!=expected:raise ValueError('Checkpoint changed after retirement was registered')
            if receipt['status']=='complete' and name in delete:raise ValueError('Retired checkpoint unexpectedly reappeared')
        elif name not in delete:raise FileNotFoundError('Required retained best checkpoint is missing')
    return receipt


class CheckpointRetirement:
    def __init__(self,cfg,plan,source):
        self.cfg,self.plan,self.source=cfg,plan,source
        self.root=path_of(cfg['experiments']['diverge']['output_dir'])
        self.items={item['run_id']:item for item in plan}
        if len(self.items)!=len(plan):raise ValueError('Duplicate retention run IDs')
        suite=cfg['experiments']['diverge']
        expected={f'{variant}__seed_{seed}':(variant,seed) for variant in suite['variants']
                  for seed in seeds_for_variant(cfg,variant)}
        if set(self.items)!=set(expected):raise ValueError('Retention plan must include every registered variant/seed')
        if any((item['training_variant'],item['seed'])!=expected[name] for name,item in self.items.items()):
            raise ValueError('Retention run ID differs from its registered variant/seed')
        self.completed={};self.reclaimed_bytes=0
        if any(dep not in self.items for item in plan for dep in item['dependencies']):raise ValueError('Unknown retention dependency')

    def _configuration(self,item):
        name=item['run_id']
        if Path(name).name!=name or any(char in name for char in '/\\:') or name in ('.','..'):
            raise ValueError('Unsafe registered run ID')
        run=self.root/'runs'/name
        config_path=self.root/'configs'/(name+'.yaml')
        if not run.resolve().is_relative_to(self.root) or config_path.is_symlink():raise ValueError('Retention run/config escapes suite')
        cfg=read_config(config_path);run=_run_directory(run,cfg)
        if run!=(self.root/'runs'/name).absolute() or config_digest(cfg)!=item['config_sha256']:
            raise ValueError('Retention configuration differs from the registered plan')
        return run,cfg

    def _verify(self,item):
        run,cfg=self._configuration(item)
        evidence=load_run(run,item,cfg,{})
        if evidence is None:raise ValueError('Cannot retire an incomplete run')
        if evidence['identity'].get('checkpoint_kind')!='best':raise ValueError('Cleanup requires validation-selected best-checkpoint evidence')
        if evidence['identity']['source_sha256']!=self.source:raise ValueError('Retention source differs from registered source')
        previous=verify_retirement(run,cfg)
        files={}
        receipt_path=_file(run,'result_completion.yaml')
        completion=yaml.safe_load(receipt_path.read_text(encoding='utf8'))
        required=_required_paths(cfg)
        if cfg['evaluation']['discriminative']['enabled']:
            settings=cfg['evaluation']['discriminative']
            required+=[Path(settings['validation_output_subdir'])/name for name in ('manifest.yaml','reference.yaml')]
            required+=[Path(cfg['evaluation']['output_subdir'])/settings['settings']['output_subdir']/'manifest.yaml']
            if set(evidence['diagnostics'])!=set(cfg['data']['test_splits']):raise ValueError('Required test diagnostics are incomplete')
        if cfg['diverge']['correctness']['enabled']:
            required.append(Path(cfg['diverge']['correctness']['output_subdir'])/'estimators.yaml')
        for name in {*completion['files'],'result_completion.yaml',*(part.as_posix() for part in required)}:
            files[name]=_hash(_file(run,name),cfg)['sha256']
        for split,records in evidence['predictions'].items():
            from ..reporting.diverge_metrics import binary_scores
            scores=binary_scores(records)
            path=_file(run,Path(cfg['evaluation']['output_subdir'])/f'confusion_matrix_{split}.csv')
            import csv
            with path.open(encoding='utf8',newline='') as handle:rows=list(csv.DictReader(handle))
            if [row['target'] for row in rows]!=['0','1'] or any(
                    int(rows[i][f'pred_{j}'])!=scores[name] for i,j,name in ((0,0,'tn'),(0,1,'fp'),(1,0,'fn'),(1,1,'tp'))):
                raise ValueError('Retirement confusion matrix differs from saved predictions')
        stages={}
        for stage in ('base','evidence','joint'):
            effective=stage_configuration(cfg,stage,stages.get('base' if stage=='evidence' else 'evidence'))
            directory=output_dir(effective).resolve()
            record=yaml.safe_load(_file(run,directory.relative_to(run)/'stage_completion.yaml').read_text(encoding='utf8'))
            if (record.get('status')!='complete' or record.get('stage')!=stage or
                    record.get('source_sha256')!=self.source or record.get('config_sha256')!=config_digest(effective) or
                    Path(record['checkpoint']).absolute()!=directory/'best.pt'):
                raise ValueError('Stage handoff/selection metadata is incomplete or inconsistent')
            if stage!='base' and record.get('initialization_sha256')!=stages['base' if stage=='evidence' else 'evidence']['checkpoint_sha256']:
                raise ValueError('Stage handoff did not consume the selected parent')
            stages[stage]=record
        if stages['joint']['checkpoint_sha256']!=completion['checkpoint_sha256']:raise ValueError('Selected stage/test checkpoint differs')
        inventory=copy.deepcopy(previous['checkpoints']) if previous else {};signatures={}
        for name in TARGETS:
            path=_target(run,name)
            if path.exists():
                signature=_signature(path)
                actual=_hash(path,cfg,checkpoint=True)
                if _signature(path)!=signature:raise ValueError('Checkpoint changed during verification')
                if name in inventory and inventory[name]!=actual:raise ValueError('Checkpoint differs from retirement inventory')
                inventory[name]=actual;signatures[name]=signature
            elif name.endswith('best.pt') and (previous is None or name not in previous['delete_targets']):
                raise FileNotFoundError('Missing selected checkpoint without authorized retirement')
        for stage,record in stages.items():
            name='best.pt' if stage=='joint' else f'stages/{stage}/best.pt'
            if inventory[name]['sha256']!=record['checkpoint_sha256']:raise ValueError('Stage checkpoint hash differs')
        if stages['evidence'].get('car_handoff'):
            handoff=stages['evidence']['car_handoff'];name='stages/evidence/car_handoff.pt'
            if Path(handoff['path']).absolute()!=run/name or name not in inventory or inventory[name]['sha256']!=handoff['sha256']:
                raise ValueError('CAR handoff differs from its consumed artifact')
        return {'run':run,'cfg':cfg,'stages':stages,'inventory':inventory,'files':files,'previous':previous,'signatures':signatures}

    def _retire(self,name,proof=None):
        item=self.items[name];proof=self._verify(item) if proof is None else proof;run,cfg=proof['run'],proof['cfg']
        reasons=[]
        if item['training_variant'] in self.cfg['experiments']['diverge']['retention']['keep_best_variants']:
            reasons.append('configured_future_checkpoint_diagnostics')
        reasons += ['pending_dependency:'+other['run_id'] for other in self.plan
                    if name in other['dependencies'] and other['run_id'] not in self.completed]
        keep=bool(reasons);previous=proof['previous']
        if keep and not _target(run,'best.pt').exists():raise FileNotFoundError('A required checkpoint was previously retired; select a new training plan')
        targets=[part for part in proof['inventory'] if part!='best.pt' or not keep]
        policy={'mode':'dependency_aware','keep_best':keep,'dependencies':reasons}
        if previous and previous['status']=='complete' and previous['delete_targets']==targets and previous['retention_policy']==policy:return 0
        receipt={'format_version':3,'status':'deleting','run_dir':str(run),'config_sha256':config_digest(cfg),
            'training_source_sha256':self.source,'cleanup_source_sha256':source_identity(),
            'checkpoint_sha256':proof['stages']['joint']['checkpoint_sha256'],'retained_files':proof['files'],
            'checkpoints':proof['inventory'],'delete_targets':targets,'retention_policy':policy,
            'consumed_dependencies':{other['run_id']:self.completed[other['run_id']] for other in self.plan
                if name in other['dependencies'] and other['run_id'] in self.completed},
            'previous_receipt_sha256':previous['receipt_sha256'] if previous else None,
            'decisions':previous.get('decisions',[])+[{'receipt_sha256':previous['receipt_sha256'],
                'retention_policy':previous['retention_policy'],'status':previous['status']}] if previous else []}
        _write_receipt(run,receipt)
        for stage,child in (('base','evidence'),('evidence','joint')):
            record=proof['stages'][stage]
            dump_yaml(run/'stages'/stage/'stage_completion.yaml',{**record,'retired_after_stage':child,
                'child_checkpoint_sha256':proof['stages'][child]['checkpoint_sha256']})
        if not keep:dump_yaml(run/'stage_completion.yaml',{**proof['stages']['joint'],'retired_after_stage':'verified_test_serialization'})
        freed=0
        for part in progress(targets,cfg,desc=f'Retire checkpoints: {name}',unit='file'):
            path=_target(run,part)
            if path.exists():
                # Hash once before registration; guard inode/size/mtime again
                # before unlink rather than rereading multi-GB unused weights.
                if _signature(path)!=proof['signatures'].get(part):raise ValueError('Checkpoint changed before deletion')
                path.unlink();freed+=proof['inventory'][part]['size_bytes']
        receipt.update(status='complete',deleted_bytes=sum(proof['inventory'][part]['size_bytes'] for part in targets))
        _write_receipt(run,receipt);self.reclaimed_bytes+=freed
        print(f'Checkpoint cleanup: {name} | reclaimed {freed:,} bytes | keep best={keep}; CSV/diagnostics/provenance preserved',flush=True)
        return freed

    def sweep(self):
        """Validate all existing completion evidence before deleting any weights."""
        proofs={}
        for item in progress(self.plan,self.cfg,desc='Verify completed runs for checkpoint cleanup',unit='run'):
            if (self.root/'runs'/item['run_id']/'result_completion.yaml').exists():
                proof=self._verify(item);proofs[item['run_id']]=proof
                self.completed[item['run_id']]=proof['files']['result_completion.yaml']
        for name in self.completed:self._retire(name,proofs[name])
        return {'completed_runs':len(self.completed),'reclaimed_bytes':self.reclaimed_bytes}

    def after_run(self,item):
        proof=self._verify(item);self.completed[item['run_id']]=proof['files']['result_completion.yaml']
        for name in [item['run_id'],*item['dependencies']]:
            if name in self.completed:self._retire(name,proof if name==item['run_id'] else None)


def _signature(path):
    value=path.stat()
    return value.st_ino,value.st_size,value.st_mtime_ns
