"""One dataset YAML drives the same training/evidence pipeline for every task."""
from __future__ import annotations
import copy
import hashlib
from pathlib import Path

import yaml

from ..utils.config import read_config,path_of
from .controller import run_experiment_config


def analysis_settings(cfg,*,suite_dir=None,output_dir=None,primary_controls=None):
    experiment=cfg['experiments']; settings=copy.deepcopy(experiment['analysis'])
    settings.pop('enabled')
    suite=path_of(suite_dir or experiment['suite_dir'])
    statistics=copy.deepcopy(experiment['research']['statistics'])
    if primary_controls is not None:statistics['primary_controls']=list(primary_controls)
    settings.update(summary_csv=str(suite/'summary.csv'),runs_dir=str(suite/'runs'),
        evaluation_subdir=cfg['evaluation']['output_subdir'],statistics=statistics)
    if output_dir is not None:settings['output_dir']=output_dir
    settings['bootstrap']['comparisons']=[{'reference':statistics['reference'],'control':name} for name in statistics['primary_controls']]
    settings['bootstrap']['seeds']=list(experiment['seeds'])
    return settings


def _analysis(config_path,settings):
    from .research_analysis import analyze_research
    output=path_of(settings['output_dir']); marker=output/'analysis_manifest.yaml'
    if output.exists():
        if not marker.is_file():raise FileExistsError('Analysis destination is incomplete; select a fresh analysis output_dir')
        saved=yaml.safe_load(marker.read_text(encoding='utf8'))
        expected=hashlib.sha256(path_of(settings['summary_csv']).read_bytes()).hexdigest()
        if saved.get('status')!='complete' or saved.get('config')!=settings or saved.get('summary_sha256')!=expected:
            raise FileExistsError('Existing analysis belongs to different/incomplete evidence; select a fresh output_dir')
        inventory=saved.get('files')
        required=set()
        if settings['statistics']['enabled']:required.update(('seed_statistics.csv','seed_statistics.json'))
        if settings['bootstrap']['enabled']:required.add('sample_comparisons.csv')
        if settings['curves']['enabled']:required.add('reliability_curve.csv')
        if not isinstance(inventory,dict) or not inventory or not required.issubset(inventory):
            raise ValueError('Previously completed analysis lacks its required artifact inventory')
        sources=saved.get('prediction_sources')
        if not isinstance(sources,dict) or ((settings['bootstrap']['enabled'] or settings['curves']['enabled']) and not sources):
            raise ValueError('Previously completed analysis lacks prediction source identities')
        for source,checksum in sources.items():
            path=Path(source)
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=checksum:
                raise ValueError('Previously completed analysis prediction source changed')
        for relative,checksum in inventory.items():
            path=output/relative
            if (path.is_symlink() or not path.resolve().is_relative_to(output.resolve()) or not path.is_file()
                    or hashlib.sha256(path.read_bytes()).hexdigest()!=checksum):
                raise ValueError('Previously completed analysis artifact changed')
        print(f'Reusing complete analysis: {output}',flush=True)
        return saved
    return analyze_research(config_path,settings_override=settings)


def _study_settings(primary,experiment,study):
    settings=copy.deepcopy(primary);settings['suite_dir']=study['suite_dir']
    settings['preset']=study['preset']
    if study['preset']=='custom':
        settings['variants']=copy.deepcopy(study['variants'])
        settings['multiseed_variants']=[name for name in experiment['multiseed_variants'] if name in study['variants']]
    elif study['preset']=='sensitivity':
        settings.pop('variants');settings['multiseed_variants']=['full']
        settings.update(sensitivity_grid=study['sensitivity_grid'],sensitivity_interactions=study['sensitivity_interactions'])
    else:raise ValueError('Study preset must be custom or sensitivity')
    settings['base_overrides'].update(copy.deepcopy(study['base_overrides']))
    return settings


def _preflight(cfg,primary):
    from .design import apply_base_overrides
    from .suite import variants
    from .policy import variant_seed_selection
    from .seed_statistics import seed_contrasts
    from .research_analysis import validate_analysis_settings
    from ..engine.research_settings import validate_research_settings
    experiment=cfg['experiments'];destinations=[];scheduled=[('primary',primary)]
    if not isinstance(experiment['studies'],dict):raise ValueError('Studies must be a mapping')
    for name,study in experiment['studies'].items():
        if not isinstance(study,dict) or type(study.get('enabled')) is not bool:
            raise ValueError('Study enabled must be boolean')
        if study['enabled']:
            if type(study.get('analysis_enabled')) is not bool:raise ValueError('Study analysis_enabled must be boolean')
            scheduled.append((name,_study_settings(primary,experiment,study)))
    for name,settings in scheduled:
        base=apply_base_overrides(cfg,settings['base_overrides'])
        validate_research_settings(base['evaluation']['research'])
        seed_contrasts([],base['evaluation']['research']['statistics'])
        choices=variants(base,settings['preset'],custom_variants=settings.get('variants'),
            sensitivity_grid=settings.get('sensitivity_grid'),sensitivity_interactions=settings.get('sensitivity_interactions'))
        variant_seed_selection([key for key,_ in choices],settings['seeds'],settings['single_seed'],settings['multiseed_variants'])
        destinations.append(path_of(settings['suite_dir']).resolve())
        analysis_enabled=experiment['analysis']['enabled'] if name=='primary' else experiment['studies'][name]['analysis_enabled']
        if analysis_enabled:
            target=None if name=='primary' else experiment['studies'][name]['analysis_output_dir']
            analysis=analysis_settings(cfg,suite_dir=settings['suite_dir'],output_dir=target,
                primary_controls=base['evaluation']['research']['statistics']['primary_controls'])
            validate_analysis_settings(analysis);destinations.append(path_of(analysis['output_dir']).resolve())
    if any(left==right or left.is_relative_to(right) or right.is_relative_to(left)
           for index,left in enumerate(destinations) for right in destinations[index+1:]):
        raise ValueError('Enabled suite/analysis destinations must be disjoint')
    threshold=cfg['training']['threshold']
    if cfg['model']['num_classes']==2 and experiment['research']['mechanism']['enabled']:
        if not 0<threshold['min']<=threshold['max']<1:
            raise ValueError('Research decision margins require binary validation thresholds strictly within (0,1)')


def run_benchmark(config_path):
    cfg=read_config(str(config_path)); experiment=cfg.get('experiments')
    if isinstance(experiment,dict) and 'diverge' in experiment:
        from .diverge import run_suite
        return run_suite(cfg)
    if isinstance(experiment,dict) and 'roadmap' in experiment:
        from .roadmap import run_roadmap
        return run_roadmap(cfg)
    if isinstance(experiment,dict) and 'scientific' in experiment:
        from .scientific import run_scientific
        return run_scientific(config_path)
    required={'enabled','action','suite_dir','preset','seeds','single_seed','multiseed_variants',
              'cleanup_checkpoints','continue_on_error','restart_incomplete_after_code_update',
              'variants','studies','research','analysis'}
    if not isinstance(experiment,dict) or set(experiment)!=required or experiment['enabled'] is not True:
        raise ValueError(f'Benchmark experiments require exactly {sorted(required)} with enabled=true')
    research=experiment['research']
    from ..engine.research_settings import validate_research_settings
    validate_research_settings(research)
    if type(experiment['analysis'].get('enabled')) is not bool:raise ValueError('Analysis enabled must be boolean')
    fields=('action','suite_dir','preset','seeds','single_seed','multiseed_variants',
            'cleanup_checkpoints','continue_on_error','restart_incomplete_after_code_update','variants')
    primary={key:copy.deepcopy(experiment[key]) for key in fields}
    primary.update(base_config=str(config_path),base_overrides={'evaluation.research':research,
        'evaluation.profile':research['solver']['profile']})
    _preflight(cfg,primary)
    print(f'BENCHMARK {cfg["data"]["dataset"]}: common encoders/geometry/training/evidence workflow',flush=True)
    report=run_experiment_config(config_path,settings_override=primary)
    results={'primary':report,'studies':{}}
    if experiment['action']=='execute' and experiment['analysis']['enabled']:
        if not all(row['status']=='complete' for row in report['runs']):
            raise RuntimeError('Benchmark has incomplete runs; statistical analysis is not final')
        results['analysis']=_analysis(config_path,analysis_settings(cfg))
    for name,study in experiment['studies'].items():
        if type(study.get('enabled')) is not bool:raise ValueError('Study enabled must be boolean')
        if not study['enabled']:continue
        settings=_study_settings(primary,experiment,study)
        print(f'BENCHMARK study: {name}',flush=True)
        measured=run_experiment_config(config_path,settings_override=settings)
        results['studies'][name]=measured
        if experiment['action']=='execute' and study['analysis_enabled']:
            controls=study['base_overrides'].get('evaluation.research.statistics.primary_controls',research['statistics']['primary_controls'])
            results['studies'][name]['analysis']=_analysis(config_path,analysis_settings(cfg,
                suite_dir=study['suite_dir'],output_dir=study['analysis_output_dir'],primary_controls=controls))
    complete=sum(row['status']=='complete' for row in report['runs'])
    print(f'Benchmark primary results: {complete}/{len(report["runs"])} complete',flush=True)
    return results


def run_research_family(config_path, family):
    """Run one registered scientific family with exactly one dataset YAML."""
    cfg=read_config(str(config_path))
    if 'diverge' in cfg.get('experiments',{}):
        from ..reporting.diverge import export_tables
        print(f'DIVERGE {family}: exporting checkpoint-bound measurements already captured during evaluation',flush=True)
        return export_tables(cfg)
    if 'roadmap' in cfg.get('experiments',{}):
        from ..reporting.discriminative import export_discriminative_tables
        print(f'Discriminative {family} measurements are captured during evaluation; exporting existing evidence only',flush=True)
        return export_discriminative_tables(cfg)
    from .scientific import run_family
    return run_family(config_path,family)
