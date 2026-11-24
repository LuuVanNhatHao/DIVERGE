"""Registered scientific families over the existing immutable experiment ledger.

Planning constructs only tiny classification heads. Post-checkpoint families
never fall back to training; missing evidence stays explicitly unexecuted.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import yaml

from ..utils.config import path_of, read_config
from ..utils.io import dump_yaml
from .protocol import capacity_match, lock_protocol, scientific_contract, validate_protocol_settings
from .suite import _digest, create_plan, execute_plan, load_plan, summarize_plan


FAMILIES=('main','mechanism','frozen','alternative','interventions','solver',
          'sensitivity','robustness','statistics','confirmatory')
ACTIONS=('plan','validate','dry_run','execute','resume','summarize')
POST_FAMILIES=('interventions','solver','robustness')


def _immutable_yaml(path,value):
    path=Path(path)
    if path.is_symlink():raise ValueError('Scientific artifacts cannot be symlinks')
    if path.exists():
        if not path.is_file() or yaml.safe_load(path.read_text(encoding='utf8'))!=value:
            raise FileExistsError(f'Immutable scientific configuration changed: {path}')
        return path
    path.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive creation protects an existing historical definition.
    with path.open('x',encoding='utf8',newline='\n') as handle:
        yaml.safe_dump(value,handle,sort_keys=False,allow_unicode=True)
    return path


def _context(config_path):
    cfg=read_config(str(config_path));experiment=cfg['experiments'];settings=experiment['scientific']
    if settings['action'] not in ACTIONS:raise ValueError(f'Scientific action must be one of {ACTIONS}')
    protocol=validate_protocol_settings(settings['protocol'])
    if settings.get('phase','matched') not in ('pilot','matched'):
        raise ValueError('Scientific phase must be pilot or matched')
    if settings.get('pilot_seed',42)!=42:
        raise ValueError('The prespecified pilot and generator comparison use seed 42')
    if cfg['model']['embed_dim']!=256:raise ValueError('Registered shared projection dimension must be 256')
    if set(settings['regimes'])!={'fine_tuned','frozen','alternative'}:
        raise ValueError('All three encoder regimes must be explicitly registered')
    if set(settings['families'])!=set(FAMILIES):raise ValueError('Scientific family registry is incomplete')
    for name,family in settings['families'].items():
        if type(family['enabled']) is not bool:raise ValueError(f'{name}.enabled must be boolean')
        if family['regime'] not in settings['regimes']:raise ValueError(f'{name} has an unknown encoder regime')
        if (not isinstance(family['variants'],list) or not family['variants'] or
                len(set(family['variants']))!=len(family['variants'])):
            raise ValueError(f'{name} requires distinct explicit architecture names')
    if settings['capacity_match'] is not True:raise ValueError('Scientific MLP matching must use actual module counts')
    variants=copy.deepcopy(experiment['variants']);capacity=capacity_match(cfg)
    variants['capacity_matched_mlp']={'model.fusion_mode':'concat_mlp',
        'model.fusion_hidden_dim':capacity['matched_hidden_dim']}
    if not set(protocol['primary_controls']).issubset(variants):raise ValueError('Primary contrast family is not executable')
    for name,family in settings['families'].items():
        if set(family['variants'])-set(variants):raise ValueError(f'{name} declares unknown architectures')
    from .design import custom_design
    custom_design(cfg,variants)
    from ..engine.research_settings import validate_research_settings
    validate_research_settings(experiment['research'])
    if not cfg['training']['checkpoint']['save_best'] or not cfg['training']['checkpoint']['save_last']:
        raise ValueError('Scientific training must save best.pt and last.pt before completed-result retention')
    if experiment['cleanup_checkpoints']:
        from .retention import scientific_retention_plan
        scientific_retention_plan(cfg,settings,variants,'fine_tuned')
    if not cfg['evaluation']['test_only_best_checkpoint']:raise ValueError('Scientific tests require the selected best checkpoint')
    for key in ('design_file','registration_file','training_data_lock_file','test_data_lock_file','data_lock_file'):
        if not isinstance(settings[key],str) or not settings[key]:raise ValueError(f'Scientific {key} must be configured')
    return cfg,settings,variants,capacity


def _base(cfg,settings,regime):
    result=copy.deepcopy(cfg);result.pop('experiments');result.pop('prediction_comparison',None)
    result.pop('paper_reporting',None)
    declared=settings['regimes'][regime]
    result['model'].update(copy.deepcopy(declared['model_overrides']))
    result['project'].update(scientific_framework=True,encoder_regime=regime,mechanism_version='reliability_anchor_drift',
        initial_seed_roster=settings['protocol']['initial_seeds'],
        confirmatory_seed_roster=settings['protocol']['confirmatory_seeds'])
    research=copy.deepcopy(cfg['experiments']['research'])
    for name in ('mechanism','solver','robustness'):research[name]['enabled']=False
    research['reporting']=copy.deepcopy(settings['reporting'])
    research['robustness']['reference_suite']=str(path_of(settings['root_dir'])/regime/'main')
    result['evaluation']['research']=research
    result['training']['verify_frozen_encoders']=True
    result['training']['data_lock_file']=settings['training_data_lock_file'].format(regime=regime)
    result['evaluation']['data_lock_file']=settings['test_data_lock_file'].format(regime=regime)
    result['project']['data_lock_file']=settings['data_lock_file'].format(regime=regime)
    scientific_contract(result)
    return result


def _prepare_base(cfg,settings,variants,regime):
    declared=copy.deepcopy(settings);declared.pop('action')
    declared.pop('phase',None)
    for family in declared['families'].values():family.pop('enabled')
    design={'format_version':1,'scientific_settings':declared,'variants':variants,
        'historical_results_imported_as_new_measurements':False}
    design['definition_sha256']=_digest(design)
    _immutable_yaml(path_of(settings['design_file']),design)
    base=_base(cfg,settings,regime)
    registration=lock_protocol(settings['registration_file'].format(regime=regime),base,settings['protocol'])
    base['project']['protocol_sha256']=registration['definition_sha256']
    destination=path_of(settings['root_dir'])/'bases'/f'{regime}.yaml'
    _immutable_yaml(destination,base)
    return destination,base,registration


def _suite_settings(config_path,cfg,settings,variants,family,regime):
    names=settings['families'][family]['variants']
    definitions=copy.deepcopy(variants)
    if 'full' not in definitions:raise ValueError('Every retrained comparison requires Full as paired reference')
    seeds=list(settings['protocol']['initial_seeds'])
    multiseed=list(cfg['experiments']['multiseed_variants'])
    if family=='confirmatory':
        seeds+=settings['protocol']['confirmatory_seeds']
        # Keep the immutable original registry. Only registered primary contrasts
        # receive the additional seeds; previous other-seed results remain intact.
        definitions=copy.deepcopy(variants)
        multiseed=list(dict.fromkeys(['full',*names]))
    options={'action':'execute' if settings['action'] in ('execute','resume') else 'configure',
        'base_config':str(config_path),'suite_dir':str(path_of(settings['root_dir'])/regime/'main'),
        'preset':'custom','seeds':seeds,'single_seed':settings['single_seed'],
        'multiseed_variants':multiseed,'cleanup_checkpoints':cfg['experiments']['cleanup_checkpoints']
            and settings['action'] in ('execute','resume'),
        'continue_on_error':cfg['experiments']['continue_on_error'],
        'restart_incomplete_after_code_update':cfg['experiments']['restart_incomplete_after_code_update'],
        'variants':definitions}
    if family=='confirmatory':
        from .policy import variant_seed_selection
        initial=variant_seed_selection(list(variants),settings['protocol']['initial_seeds'],
            settings['single_seed'],cfg['experiments']['multiseed_variants'])
        options['variant_seeds']={name:initial[name]+
            (list(settings['protocol']['confirmatory_seeds']) if name in multiseed else []) for name in variants}
    if options['cleanup_checkpoints']:
        from .retention import scientific_retention_plan
        options['retention']=scientific_retention_plan(cfg,settings,variants,regime)
    return options


def _check_completed_source(entry,evaluation_subdir):
    """New scientific namespaces cannot mix completed runs from different code."""
    run=Path(entry['run_dir']);marker=run/evaluation_subdir/'evaluation_manifest.yaml'
    if not marker.is_file():return
    result=yaml.safe_load(marker.read_text(encoding='utf8'))
    if not isinstance(result,dict) or result.get('status')!='complete':return
    path=run/'environment_versions.yaml'
    if path.is_symlink() or not path.is_file():raise ValueError('Completed scientific run lacks source identity')
    saved=yaml.safe_load(path.read_text(encoding='utf8'))
    from ..engine.evaluation_recovery import compatible_evaluation_source
    proof=compatible_evaluation_source(saved.get('source_sha256')) if isinstance(saved,dict) else None
    if proof is None:
        raise ValueError('Completed scientific runs use different source code; preserve them and select a fresh scientific root_dir')
    if proof['kind']=='approved_evaluation_patch':
        print(f'Preserving completed scientific evidence from training source {proof["training_source_sha256"]}; '
              f'approved evaluation source {proof["evaluation_source_sha256"]}',flush=True)


def _run_records(suite,plan,report,evaluation_subdir):
    statuses={row['run_id']:row['status'] for row in report['runs']}
    return [{'run_id':entry['id'],'variant':entry['variant'],'seed':entry['seed'],
        'overrides':copy.deepcopy(entry['overrides']),
        'config':str(suite/entry['config']),'run_dir':entry['run_dir'],
        'evaluation_dir':str(Path(entry['run_dir'])/evaluation_subdir),
        'status':statuses[entry['id']]} for entry in plan['runs'] if entry['id'] in statuses]


def _training_family(config_path,cfg,settings,variants,family):
    from .controller import run_experiment_config
    regime=settings['families'][family]['regime']
    base_path,base,registration=_prepare_base(cfg,settings,variants,regime)
    options=_suite_settings(base_path,cfg,settings,variants,family,regime)
    execute=settings['action'] in ('execute','resume')
    # Every family referring to this namespace materializes exactly the same
    # immutable architecture/seed registry. Selection affects execution only.
    if execute:options['action']='configure'
    if settings['action']=='summarize':options['action']='summarize'
    # Keep the immutable available catalog independent of execution budget. Old
    # plans/config bytes survive a narrower multi-seed policy unchanged.
    if settings['action']!='summarize' and not (Path(options['suite_dir'])/'plan.json').exists():
        create_plan(base_path,options['suite_dir'],preset='custom',
            seeds=settings['protocol']['initial_seeds'],custom_variants=variants,
            variant_seeds={name:list(settings['protocol']['initial_seeds']) for name in variants},
            recover_incomplete=True)
    report=run_experiment_config(base_path,settings_override=options)
    suite,plan=load_plan(options['suite_dir'])
    if execute:
        names=set(settings['families'][family]['variants'])
        cohort=settings['protocol']['confirmatory_seeds'] if family=='confirmatory' else settings['protocol']['initial_seeds']
        if family!='confirmatory' and settings.get('phase','matched')=='pilot':cohort=[settings.get('pilot_seed',42)]
        active={row['run_id'] for row in report['runs']}
        selected=[entry['id'] for entry in plan['runs'] if entry['id'] in active
            and entry['variant'] in names and entry['seed'] in cohort]
        print(f'Scientific execution budget: {family} | selected={len(selected)} | '
              f'active policy={len(active)} | available catalog={len(plan["runs"])}',flush=True)
        for entry in plan['runs']:
            if entry['id'] in selected:_check_completed_source(entry,base['evaluation']['output_subdir'])
        execute_plan(suite,only=selected,continue_on_error=cfg['experiments']['continue_on_error'],
            restart_incomplete_after_code_update=cfg['experiments']['restart_incomplete_after_code_update'])
        report=summarize_plan(suite)
    records=_run_records(suite,plan,report,base['evaluation']['output_subdir'])
    selected=set(settings['families'][family]['variants'])
    seeds=(settings['protocol']['confirmatory_seeds'] if family=='confirmatory' else settings['protocol']['initial_seeds'])
    records=[row for row in records if row['variant'] in selected and row['seed'] in seeds]
    requested_seeds=([settings.get('pilot_seed',42)] if family!='confirmatory' and settings.get('phase','matched')=='pilot' else seeds)
    requested=[row for row in records if row['seed'] in requested_seeds]
    return {'status':'complete' if records and all(row['status']=='complete' for row in records) else 'partial' if any(row['status']=='complete' for row in records) else 'unexecuted',
        'regime':regime,'suite_dir':str(suite),'protocol_sha256':registration['definition_sha256'],
        'execution_phase':settings.get('phase','matched'),'requested_seed_ids':requested_seeds,
        'execution_status':'complete' if requested and all(row['status']=='complete' for row in requested) else 'unexecuted',
        'runs':records}


def sensitivity_choices(base,settings):
    """Map each conceptual OFAT factor to active, possibly coupled coefficients."""
    from .suite import variants as suite_variants
    mapping=settings['sensitivity_mapping'];grid=settings['sensitivity_grid']
    if len(grid)!=11 or set(grid)!=set(mapping):raise ValueError('Sensitivity requires all eleven explicit conceptual grids')
    definitions={'full':{}}
    for conceptual,values in grid.items():
        if not isinstance(values,list) or not values or len(set(values))!=len(values):
            raise ValueError('Sensitivity grids must contain distinct numeric values')
        target=mapping[conceptual]
        scales={target:1.} if isinstance(target,str) else target
        if not isinstance(scales,dict) or not scales:raise ValueError('Sensitivity mapping requires paths or coefficient scales')
        for value in values:
            tag=str(value).replace('.','p').replace('-','m')
            definitions[f'{conceptual}_{tag}']={key:value*scale if scale!=1 else value for key,scale in scales.items()}
    return suite_variants(base,'custom',custom_variants=definitions)


def _sensitivity_family(cfg,settings,variants):
    regime=settings['families']['sensitivity']['regime']
    base_path,base,registration=_prepare_base(cfg,settings,variants,regime)
    choices=sensitivity_choices(base,settings)
    definitions=dict(choices)
    names=[name for name,_ in choices if name!='full']
    suite=path_of(settings['root_dir'])/regime/'sensitivity'
    if not (suite/'plan.json').exists():
        if settings['action']=='summarize':raise FileNotFoundError('Sensitivity plan has not been registered')
        create_plan(base_path,suite,preset='custom',seeds=[settings['single_seed']],only=names,
            custom_variants=definitions)
    suite,plan=load_plan(suite)
    if plan.get('declared_design',{}).get('variants')!=definitions:
        raise ValueError('Registered sensitivity grid differs from the requested experiment')
    if settings['action'] in ('execute','resume'):
        for entry in plan['runs']:_check_completed_source(entry,base['evaluation']['output_subdir'])
        execute_plan(suite,continue_on_error=cfg['experiments']['continue_on_error'],
            restart_incomplete_after_code_update=cfg['experiments']['restart_incomplete_after_code_update'])
    report=summarize_plan(suite)
    return {'status':'complete' if all(row['status']=='complete' for row in report['runs']) else 'unexecuted',
        'regime':regime,'suite_dir':str(suite),'protocol_sha256':registration['definition_sha256'],
        'shared_reference':str(path_of(settings['root_dir'])/regime/'main'/'runs'/f'full__seed_{settings["single_seed"]}'),
        'default_retrained':False,'conceptual_to_active_yaml':settings['sensitivity_mapping'],
        'runs':_run_records(suite,plan,report,base['evaluation']['output_subdir'])}


def _post_family(cfg,settings,family):
    regime=settings['families'][family]['regime'];suite=path_of(settings['root_dir'])/regime/'main'
    spec=settings['families'][family]
    if not (suite/'plan.json').is_file():
        return {'status':'blocked_missing_plan','regime':regime,'suite_dir':str(suite),'runs':[]}
    suite,plan=load_plan(suite);records=[]
    seeds=spec.get('seeds',settings['protocol']['initial_seeds'])
    if settings.get('phase','matched')=='pilot':seeds=[seed for seed in seeds if seed==settings.get('pilot_seed',42)]
    expected={(variant,seed) for variant in spec['variants'] for seed in seeds}
    for entry in plan['runs']:
        if entry['variant'] not in spec['variants'] or entry['seed'] not in seeds:continue
        if settings['action'] in ('execute','resume'):_check_completed_source(entry,cfg['evaluation']['output_subdir'])
        candidate=read_config(str(suite/entry['config']))
        candidate['evaluation']['output_subdir']=spec['evaluation_subdir']
        research=copy.deepcopy(cfg['experiments']['research'])
        for stage in ('mechanism','solver','robustness'):
            research[stage]['enabled']=stage=={'interventions':'mechanism','solver':'solver','robustness':'robustness'}[family]
        research['reporting']=copy.deepcopy(settings['reporting'])
        research['robustness']['reference_suite']=str(suite)
        candidate['evaluation']['research']=research
        run=Path(entry['run_dir']);destination=run/spec['evaluation_subdir']
        config=path_of(settings['root_dir'])/'post_configs'/family/f'{entry["id"]}.yaml'
        _immutable_yaml(config,candidate)
        record={'run_id':entry['id'],'variant':entry['variant'],'seed':entry['seed'],
            'overrides':copy.deepcopy(entry['overrides']),
            'config':str(config),'run_dir':str(run),'evaluation_dir':str(destination),'status':'unexecuted'}
        marker=destination/'evaluation_manifest.yaml'
        if marker.is_file():
            manifest=yaml.safe_load(marker.read_text(encoding='utf8'))
            if not isinstance(manifest,dict) or manifest.get('status')!='complete':
                record['status']='failed_incomplete_artifacts'
                if settings['action']=='resume':
                    if destination.is_symlink() or not destination.resolve().is_relative_to(run.resolve()):
                        raise ValueError('Incomplete post-family destination escaped its run')
                    index=1
                    while (run/f'{destination.name}.failed_{index}').exists():index+=1
                    preserved=run/f'{destination.name}.failed_{index}'
                    print(f'Preserve failed scientific evaluation: {destination} -> {preserved}',flush=True)
                    destination.rename(preserved)
                    if not (run/'best.pt').is_file():record['status']='blocked_missing_checkpoint'
                    else:
                        from ..engine.runner import evaluate
                        evaluate(candidate);record['status']='complete'
                    record['preserved_failed_artifacts']=str(preserved)
            else:
                saved=yaml.safe_load((destination/'evaluation_config.yaml').read_text(encoding='utf8'))
                if saved!=candidate:raise ValueError('Existing post-family evaluation configuration differs')
                checkpoint=run/'best.pt'
                if not checkpoint.is_file():raise FileNotFoundError('Post-family completed evidence requires retained best.pt')
                with checkpoint.open('rb') as handle:
                    digest=hashlib.sha256()
                    for block in iter(lambda:handle.read(cfg['evaluation']['hash_chunk_bytes']),b''):digest.update(block)
                    checksum=digest.hexdigest()
                if checksum!=manifest['identity']['checkpoint_sha256']:raise ValueError('Post-family checkpoint changed')
                from ..engine.research_artifacts import verify_research
                verify_research(destination,candidate,manifest['identity'],manifest['test_fingerprints'])
                if settings['action'] in ('execute','resume'):
                    from .suite import _verify_live_evaluation
                    _verify_live_evaluation(candidate,{'config':candidate,'manifest':manifest})
                record['status']='complete'
        elif destination.exists():
            record['status']='failed_incomplete_artifacts'
            if settings['action']=='resume':
                if destination.is_symlink() or not destination.resolve().is_relative_to(run.resolve()):
                    raise ValueError('Incomplete evaluation destination escaped its run')
                index=1
                while (run/f'{destination.name}.failed_{index}').exists():index+=1
                preserved=run/f'{destination.name}.failed_{index}'
                print(f'Preserve incomplete scientific evaluation: {destination} -> {preserved}',flush=True)
                destination.rename(preserved)
                if not (run/'best.pt').is_file():record['status']='blocked_missing_checkpoint'
                else:
                    from ..engine.runner import evaluate
                    evaluate(candidate);record['status']='complete'
                record['preserved_failed_artifacts']=str(preserved)
        elif not (run/'best.pt').is_file():record['status']='blocked_missing_checkpoint'
        elif settings['action'] in ('execute','resume'):
            from ..engine.runner import evaluate
            evaluate(candidate);record['status']='complete'
        records.append(record)
    available={(row['variant'],row['seed']) for row in records}
    for variant,seed in sorted(expected-available):
        records.append({'run_id':f'{variant}__seed_{seed}','variant':variant,'seed':seed,
            'status':'blocked_missing_registered_run','run_dir':'','evaluation_dir':'','config':''})
    complete=available==expected and all(row['status']=='complete' for row in records)
    return {'status':'complete' if complete else 'unexecuted','regime':regime,'suite_dir':str(suite),
        'execution_phase':settings.get('phase','matched'),'requested_seed_ids':seeds,'runs':records}


def _manifest(cfg,settings,updates):
    root=path_of(settings['root_dir']);path=root/'scientific_family_manifest.yaml'
    previous=yaml.safe_load(path.read_text(encoding='utf8')) if path.is_file() else None
    if previous is not None:
        unsigned=dict(previous);seal=unsigned.pop('definition_sha256',None)
        if seal!=_digest(unsigned) or previous['dataset']!=cfg['data']['dataset']:
            raise ValueError('Scientific family progress manifest changed')
    families=copy.deepcopy(previous['families']) if previous else {
        name:{'status':'unexecuted','regime':spec['regime'],'runs':[]} for name,spec in settings['families'].items()}
    families.update(updates)
    value={'format_version':1,'dataset':cfg['data']['dataset'],'families':families,
        'registered_initial_seeds':settings['protocol']['initial_seeds'],
        'registered_confirmatory_seeds':settings['protocol']['confirmatory_seeds'],
        'prior_test_exposure':settings['protocol']['test_exposure'],
        'independent_confirmatory_set':settings['protocol']['independent_confirmatory_set'],
        'additional_seeds_are_independent_data':False}
    value['definition_sha256']=_digest(value)
    dump_yaml(path,value)
    return value


def run_family(config_path,family):
    cfg,settings,variants,capacity=_context(config_path)
    if family not in FAMILIES:raise ValueError(f'Unknown scientific family {family!r}')
    print(f'SCIENTIFIC {cfg["data"]["dataset"]} | {family} | action={settings["action"]}',flush=True)
    if settings['action']=='validate':return {'status':'validated','family':family,'capacity':capacity}
    try:
        if family in POST_FAMILIES:result=_post_family(cfg,settings,family)
        elif family=='sensitivity':result=_sensitivity_family(cfg,settings,variants)
        elif family=='statistics':
            if settings['action'] in ('plan','dry_run'):
                result={'status':'planned','regime':'fine_tuned','runs':[]}
            elif 'paper_reporting' in cfg:
                # Canonical suites and the standalone paper command consume the
                # same normalized evidence. Keep report hashes out of its own
                # input family manifest to avoid self-referential provenance.
                _manifest(cfg,settings,{})
                from ..reporting import load_evidence
                from ..reporting.export import export_paper_tables
                report=export_paper_tables(load_evidence(cfg),cfg['paper_reporting'])
                result={'status':'complete' if report['consistency_status']=='passed' else 'partial',
                    'regime':'fine_tuned','runs':[],
                    'paper_output_dir':str(path_of(cfg['paper_reporting']['output_dir'])),
                    'consistency_status':report['consistency_status']}
            else:
                # Archived framework configurations retain their original
                # derived table schema; they are never relabelled as new runs.
                manifest=_manifest(cfg,settings,{})
                from .research_results import write_scientific_family_tables
                report=write_scientific_family_tables(path_of(settings['root_dir']),cfg,manifest)
                result={'status':report.get('status','partial'),'regime':'fine_tuned','runs':[],
                    'scientific_tables':report}
        else:result=_training_family(config_path,cfg,settings,variants,family)
    except Exception as exc:
        manifest=_manifest(cfg,settings,{})
        failed=copy.deepcopy(manifest['families'][family])
        failed.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        _manifest(cfg,settings,{family:failed})
        print(f'Scientific family {family} FAILED: {exc}',flush=True)
        raise
    _manifest(cfg,settings,{family:result})
    return result


def run_scientific(config_path):
    cfg,settings,variants,capacity=_context(config_path)
    selected=[name for name in FAMILIES if settings['families'][name]['enabled']]
    if settings['action']=='validate':
        return {'status':'validated','families':selected,'capacity':capacity}
    result={}
    for family in selected:
        if family=='statistics':continue
        result[family]=run_family(config_path,family)
    if 'statistics' in selected:result['statistics']=run_family(config_path,'statistics')
    for family,record in result.items():
        print(f'Scientific family {family}: {record["status"]}',flush=True)
    return {'capacity':capacity,'families':result,'manifest':_manifest(cfg,settings,{})}
