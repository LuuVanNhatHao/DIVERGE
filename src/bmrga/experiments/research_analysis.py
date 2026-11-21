"""Offline, test-only evidence analysis with distinct seed/group estimands."""
from __future__ import annotations
import csv
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import yaml

from ..utils.config import path_of
from ..utils.io import write_csv,dump_yaml
from ..engine.metrics import report_and_metrics
from .seed_statistics import write_seed_statistics,compare_split_mean_predictions
from .significance import load_predictions,write_comparison
from tqdm.auto import tqdm


def validate_analysis_settings(settings):
    """Preflight the declared analysis before any expensive benchmark work."""
    from .seed_statistics import seed_contrasts
    fields={'summary_csv','runs_dir','evaluation_subdir','output_dir','log_file','statistics','bootstrap','curves'}
    if not isinstance(settings,dict) or set(settings)!=fields:
        raise ValueError(f'Analysis requires exactly {sorted(fields)}')
    seed_contrasts([],settings['statistics'])
    for key in ('evaluation_subdir','log_file'):
        name=settings[key]
        if not isinstance(name,str) or not name or Path(name).name!=name or name in ('.','..') or '/' in name or '\\' in name:
            raise ValueError(f'Analysis {key} must be a confined filename/directory name')
    bootstrap,curves=settings['bootstrap'],settings['curves']
    for section in (bootstrap,curves):
        if not isinstance(section,dict) or type(section.get('enabled')) is not bool:
            raise ValueError('Analysis stages need boolean enabled')
    if bootstrap['enabled']:
        if type(bootstrap['iterations']) is not int or not 100<=bootstrap['iterations']<=100000:
            raise ValueError('Bootstrap iterations must lie within [100,100000]')
        if type(bootstrap['seed']) is not int or not 0<=bootstrap['seed']<2**32:
            raise ValueError('Bootstrap seed must be uint32')
        if type(bootstrap['confidence']) not in (int,float) or not 0<bootstrap['confidence']<1:
            raise ValueError('Bootstrap confidence must lie within (0,1)')
        for key in ('splits','seeds','comparisons'):
            if not isinstance(bootstrap[key],list) or not bootstrap[key]:
                raise ValueError(f'Bootstrap {key} must be nonempty')
        if len(set(bootstrap['splits']))!=len(bootstrap['splits']) or len(set(bootstrap['seeds']))!=len(bootstrap['seeds']):
            raise ValueError('Bootstrap splits/seeds must be distinct')
        if any(type(seed) is not int or not 0<=seed<2**32 for seed in bootstrap['seeds']):
            raise ValueError('Bootstrap seeds must be uint32')
        if any(not isinstance(item,dict) or set(item)!={'reference','control'} or
               any(not isinstance(value,str) or not value for value in item.values()) or
               item['reference']==item['control'] for item in bootstrap['comparisons']):
            raise ValueError('Bootstrap comparisons must declare distinct reference/control names')
        if not isinstance(bootstrap['group_column'],str) or not bootstrap['group_column']:
            raise ValueError('Bootstrap requires an explicit grouping column')
    if curves['enabled']:
        if type(curves['bins']) is not int or curves['bins']<1 or type(curves['threshold_steps']) is not int or curves['threshold_steps']<2:
            raise ValueError('Calibration bins and threshold steps must be positive explicit integers')
        if not 0<=curves['threshold_min']<curves['threshold_max']<=1:
            raise ValueError('Diagnostic threshold grid must lie within [0,1]')
        if type(curves['classification_digits']) is not int or curves['classification_digits']<0:
            raise ValueError('Classification digits must be a nonnegative integer')


def analyze_research(config_path, *, settings_override=None):
    config_file=path_of(str(config_path))
    settings=yaml.safe_load(config_file.read_text(encoding='utf8')) if settings_override is None else settings_override
    if isinstance(settings,dict) and 'experiments' in settings:
        from .benchmark import analysis_settings
        settings=analysis_settings(settings)
    validate_analysis_settings(settings)
    source=path_of(settings['summary_csv']);runs=path_of(settings['runs_dir'])
    with source.open(encoding='utf-8-sig',newline='') as handle:rows=list(csv.DictReader(handle))
    if not rows:raise ValueError('Analysis requires completed test summaries')
    bootstrap=settings['bootstrap'];curves=settings['curves']
    for section in (bootstrap,curves):
        if type(section.get('enabled')) is not bool:raise ValueError('Analysis stages need boolean enabled')
    subdir=settings['evaluation_subdir']
    if not isinstance(subdir,str) or Path(subdir).name!=subdir or subdir in ('','.','..'):
        raise ValueError('evaluation_subdir must be a safe directory name')
    for row in rows:
        name=row['run_name']
        if Path(name).name!=name or '/' in name or '\\' in name:raise ValueError('Unsafe run identity in summary')
    grouped={}
    for row in rows:grouped.setdefault((row['variant'],int(row['seed'])),[]).append(row)
    paths={key:[runs/row['run_name']/subdir/f'predictions_{row["split"]}.csv' for row in values] for key,values in grouped.items()}
    prediction_sources={}
    if bootstrap['enabled'] or curves['enabled']:
        needed=set(paths) if curves['enabled'] else {(item[key],seed) for item in bootstrap['comparisons'] for key in ('reference','control') for seed in bootstrap['seeds']}
        for key in needed:
            if key not in paths or any(not p.is_file() for p in paths[key]):
                raise FileNotFoundError(f'Required per-sample predictions unavailable for {key}; summaries cannot fabricate them')
            for path in paths[key]:
                prediction_sources[str(path.resolve())]=hashlib.sha256(path.read_bytes()).hexdigest()
    output=path_of(settings['output_dir'])
    if output.is_symlink():raise ValueError('Analysis destination cannot be a symlink')
    output.mkdir(parents=True,exist_ok=False)
    log=Path(settings['log_file'])
    if log.name!=str(log) or str(log) in ('','.','..'):raise ValueError('Analysis log_file must be a filename')
    handler=logging.FileHandler(output/log,encoding='utf8');logging.getLogger().addHandler(handler)
    manifest={'format_version':1,'status':'running','config':settings,
              'config_sha256':hashlib.sha256(config_file.read_bytes()).hexdigest(),
              'summary_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
              'prediction_sources':prediction_sources,
              'threshold_selection':'none; diagnostic curves never replace saved validation thresholds'}
    dump_yaml(output/'analysis_manifest.yaml',manifest)
    try:
        write_seed_statistics(rows,output,settings['statistics'])
        comparisons=[]
        if bootstrap['enabled']:
            tasks=[(item,seed) for item in bootstrap['comparisons'] for seed in bootstrap['seeds']]
            for item,seed in tqdm(tasks,desc='Paired split-mean group bootstrap',unit='comparison'):
                left,right=(item['reference'],seed),(item['control'],seed)
                split_names=bootstrap['splits']
                lp=[path for path in paths[left] if path.stem.removeprefix('predictions_') in split_names]
                rp=[path for path in paths[right] if path.stem.removeprefix('predictions_') in split_names]
                result=compare_split_mean_predictions(lp,rp,split_names=split_names,
                    group_column=bootstrap['group_column'],iterations=bootstrap['iterations'],
                    rng_seed=bootstrap['seed'],confidence=bootstrap['confidence'])
                target=output/f'{left[0]}__vs__{right[0]}__seed_{seed}'
                write_comparison(result,target)
                comparisons.append({'reference':left[0],'control':right[0],'seed':seed,'report_dir':str(target),
                    'groups':result['groups'],'samples':result['samples'],'estimand':'equal_weight_split_mean'})
            write_csv(output/'sample_comparisons.csv',comparisons)
        if curves['enabled']:
            bins=curves['bins'];steps=curves['threshold_steps']
            if type(bins) is not int or bins<1 or type(steps) is not int or steps<2:
                raise ValueError('Calibration bins and threshold steps must be positive explicit integers')
            lo,hi=curves['threshold_min'],curves['threshold_max']
            if not 0<=lo<hi<=1:raise ValueError('Diagnostic threshold grid must lie within [0,1]')
            calibration=[];thresholds=[]
            for key,files in tqdm(paths.items(),desc='Export diagnostic calibration/threshold curves',unit='run'):
                data=load_predictions(files);mapping=data['identity']['label_mapping'];classes=len(mapping)
                labels=[mapping[str(i)] for i in range(classes)]
                by_split={}
                for path in files:
                    with path.open(encoding='utf-8-sig',newline='') as handle:
                        for row in csv.DictReader(handle):
                            by_split.setdefault(row['split'],[]).append({'target':int(row['target']),
                                'probabilities':[float(row[f'prob_{c}']) for c in range(classes)]})
                for split,values in by_split.items():
                    true=np.asarray([r['target'] for r in values],dtype=np.int64)
                    probabilities=np.asarray([r['probabilities'] for r in values])
                    confidence=probabilities.max(1);correct=probabilities.argmax(1)==true
                    for index in range(bins):
                        lower,upper=index/bins,(index+1)/bins
                        selected=(confidence>=lower)&((confidence<=upper) if index==bins-1 else (confidence<upper))
                        count=int(selected.sum())
                        calibration.append({'variant':key[0],'seed':key[1],'split':split,'bin_lower':lower,'bin_upper':upper,
                            'support':count,'mean_confidence':float(confidence[selected].mean()) if count else None,
                            'accuracy':float(correct[selected].mean()) if count else None,'decision_rule':'argmax_calibration'})
                    if classes==2:
                        for threshold in np.linspace(lo,hi,steps):
                            _,_,metrics,_=report_and_metrics(true,probabilities,labels,float(threshold),curves['classification_digits'])
                            thresholds.append({'variant':key[0],'seed':key[1],'split':split,'threshold':float(threshold),
                                'accuracy':metrics['accuracy'],'macro_f1':metrics['macro_f1'],
                                'usage':'diagnostic_only; never used to select checkpoint or threshold'})
            write_csv(output/'reliability_curve.csv',calibration)
            if thresholds:write_csv(output/'threshold_sensitivity.csv',thresholds)
        if any(hashlib.sha256(Path(path).read_bytes()).hexdigest()!=checksum
               for path,checksum in prediction_sources.items()) or hashlib.sha256(source.read_bytes()).hexdigest()!=manifest['summary_sha256']:
            raise RuntimeError('Analysis input evidence changed during processing')
        manifest.update(status='complete',seed_rows=len(rows),sample_comparisons=len(comparisons))
        manifest['files']={path.relative_to(output).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(output.rglob('*')) if path.is_file() and path.name not in ('analysis_manifest.yaml',settings['log_file'])}
        dump_yaml(output/'analysis_manifest.yaml',manifest)
        return manifest
    except Exception as exc:
        manifest.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        dump_yaml(output/'analysis_manifest.yaml',manifest)
        raise
    finally:
        logging.getLogger().removeHandler(handler);handler.close()
