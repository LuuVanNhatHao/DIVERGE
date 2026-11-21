"""Sealed evidence inventory required before a research checkpoint can retire."""
from __future__ import annotations
import hashlib
import json
import csv
import math
from collections import Counter
from pathlib import Path

from ..utils.io import dump_yaml
from .research_settings import ARTIFACTS, research_settings


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf8')).hexdigest()


def file_digest(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Research artifact must be a regular non-symlink file: {path}')
    checksum = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            checksum.update(chunk)
    return {'sha256': checksum.hexdigest(), 'size_bytes': path.stat().st_size}


def finish_research(destination, cfg, identity, fingerprints, *, reference=None):
    settings = research_settings(cfg)
    root = Path(destination)/settings['output_subdir']
    files = {name: file_digest(root/name) for name in ARTIFACTS}
    manifest = {'format_version': 1, 'status': 'complete', 'identity': identity,
                'config_sha256': digest(cfg), 'settings_sha256': digest(settings),
                'test_fingerprints': fingerprints, 'relation_reference': reference,
                'files': files, 'deferred_csv_analysis': ['fixed_reference_subgroups', 'seed_statistics']}
    manifest['definition_sha256'] = digest(manifest)
    dump_yaml(root/'research_manifest.yaml', manifest)
    verify_research(destination,cfg,identity,fingerprints)
    return manifest


def _rows(path):
    with path.open(encoding='utf-8-sig',newline='') as handle:
        reader=csv.DictReader(handle); rows=list(reader)
    if not rows or not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames):
        raise ValueError(f'Research CSV is empty or malformed: {path.name}')
    return rows


def _validate_coverage(destination,root,cfg,identity,fingerprints):
    settings=research_settings(cfg); mode=cfg['model']['geometry_mode']
    geometric=cfg['model'].get('fusion_mode','bmrga')=='bmrga'
    mechanism=geometric and settings['mechanism']['enabled'] and mode in settings['mechanism']['modes']
    solver=geometric and settings['solver']['enabled'] and mode in settings['solver']['modes']
    interventions=set(settings['mechanism']['interventions']) if mechanism else set()
    solvers={f'solver_{n}' for n in settings['solver']['steps']} if solver else set()
    if solver and settings['solver']['reference']['enabled']:solvers.add('solver_reference')
    corruptions={f'{item["kind"]}:{float(item["severity"]):g}' for item in settings['robustness']['conditions'] if item['severity']>0} if settings['robustness']['enabled'] else set()
    expected={'full'}|interventions|solvers|corruptions
    tables={name:_rows(root/name) for name in ARTIFACTS}
    for name,rows in tables.items():
        for row in rows:
            if any(row.get(key)!=str(value) for key,value in identity.items()):
                raise ValueError(f'Research CSV identity differs: {name}')
    predictions=tables['per_sample_predictions.csv']
    counts=Counter((row.get('split'),row.get('condition')) for row in predictions)
    wanted={(split,condition):fingerprints[split]['samples'] for split in cfg['data']['test_splits'] for condition in expected}
    if counts!=wanted:
        raise ValueError('Research predictions lack exact configured condition/split coverage')
    classes=cfg['model']['num_classes']
    for split in cfg['data']['test_splits']:
        original={row['id']:row for row in _rows(destination/f'predictions_{split}.csv')}
        for condition in expected:
            selected=[row for row in predictions if row['split']==split and row['condition']==condition]
            if len({row['id'] for row in selected})!=len(selected) or {row['id'] for row in selected}!=set(original):
                raise ValueError('Research condition changed original test sample identities')
            for row in selected:
                source=original[row['id']]
                if row['target']!=source['target'] or row['group_pair_sha256']!=source['group_pair_sha256']:
                    raise ValueError('Research condition changed original labels/input hashes')
                probabilities=[float(row[f'prob_{c}']) for c in range(classes)]
                if any(not math.isfinite(x) or not 0<=x<=1 for x in probabilities) or not math.isclose(sum(probabilities),1.,abs_tol=1e-5):
                    raise ValueError('Research probabilities are invalid')
                predicted=int(probabilities[1]>=identity['threshold']) if classes==2 else max(range(classes),key=probabilities.__getitem__)
                if predicted!=int(row['prediction']):raise ValueError('Research prediction differs from the fixed decision rule')
                if condition=='full' and any(row[f'prob_{c}']!=source[f'prob_{c}'] for c in range(classes)):
                    raise ValueError('Research full predictions differ from normal test predictions')
                if condition=='shuffled_relation' and (row['relation_donor_id'] not in original or row['relation_donor_id']==row['id']):
                    raise ValueError('Shuffled relation donor is absent or self-matched')
    def conditions(filename,names):
        rows=tables[filename]
        if not names:
            if len(rows)!=1 or rows[0].get('status')!='not_applicable_to_configured_model_or_stage':
                raise ValueError(f'{filename} must explicitly report its inapplicability')
        elif Counter((r.get('split'),r.get('condition')) for r in rows)!=Counter({(s,n):1 for s in cfg['data']['test_splits'] for n in names}):
            raise ValueError(f'{filename} lacks configured analysis coverage')
    conditions('adaptation_effectiveness.csv',({'full'}|interventions|solvers) if geometric else set())
    conditions('solver_sweep.csv',solvers)
    conditions('profiling.csv',solvers-{'solver_reference'} if solver and settings['solver']['profile']['enabled'] else set())
    for filename,names in (
            ('geometry_diagnostics.csv',({'full'}|interventions|solvers) if geometric else set()),
            ('modality_diagnostics.csv',{'full'} if geometric else set())):
        records=tables[filename]
        if not names:
            if len(records)!=1 or records[0].get('status')!='not_applicable_to_configured_model_or_stage':
                raise ValueError(f'{filename} must report its inapplicability')
            continue
        # Modality rows describe only the unadapted clean geometry.
        coverage=Counter((r.get('split'),r.get('condition','full')) for r in records)
        if coverage!=Counter({(split,name):fingerprints[split]['samples'] for split in cfg['data']['test_splits'] for name in names}):
            raise ValueError(f'{filename} lacks complete sample diagnostics')
        for split,name in coverage:
            selected=[r for r in records if r['split']==split and r.get('condition','full')==name]
            if len({r['id'] for r in selected})!=len(selected):raise ValueError(f'{filename} repeats a sample')
    robust={'clean'}
    if settings['robustness']['enabled']:
        items=settings['robustness']['conditions']
        robust|={f'{item["kind"]}:{float(item["severity"]):g}' for item in items}
        robust|={f'{kind}:auc' for kind in {x['kind'] for x in items} if sum(x['kind']==kind for x in items)>=2}
    conditions('robustness_summary.csv',robust)


def verify_research(destination, cfg, identity, fingerprints):
    """Verify independently from the evaluator; never accept mere file existence."""
    import yaml
    settings = research_settings(cfg)
    if settings is None:
        return None
    destination = Path(destination)
    root = destination/settings['output_subdir']
    if root.is_symlink() or not root.resolve().is_relative_to(destination.resolve()):
        raise ValueError('Research directory escaped its evaluation destination')
    path = root/'research_manifest.yaml'
    file_digest(path)
    manifest = yaml.safe_load(path.read_text(encoding='utf8'))
    if not isinstance(manifest, dict):
        raise ValueError('Research manifest must be a mapping')
    unsigned = dict(manifest); seal = unsigned.pop('definition_sha256', None)
    if (seal != digest(unsigned) or manifest.get('format_version') != 1 or manifest.get('status') != 'complete'
            or manifest.get('identity') != identity or manifest.get('config_sha256') != digest(cfg)
            or manifest.get('settings_sha256') != digest(settings)
            or manifest.get('test_fingerprints') != fingerprints or set(manifest.get('files', {})) != set(ARTIFACTS)):
        raise ValueError('Research manifest/provenance is incomplete or differs from this evaluation')
    for name, expected in manifest['files'].items():
        if file_digest(root/name) != expected:
            raise ValueError(f'Research artifact checksum changed: {name}')
    _validate_coverage(destination,root,cfg,identity,fingerprints)
    return manifest
