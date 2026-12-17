"""Separate provenance: completed recipient-study source and artifacts stay frozen."""
from __future__ import annotations
import json
from pathlib import Path
from diverge_v2.provenance import ROOT, digest, file_hash, read_sealed, sealed, write_json, write_immutable, verify_files


def load(path):
    import yaml
    path = Path(path); path = path if path.is_absolute() else ROOT/path
    spec = yaml.safe_load(path.read_text(encoding='utf-8'))
    expected = {'schema_version','source_study','source_report_sha256','output_root','sweep_seeds','solver_steps'}
    if set(spec) != expected or spec['schema_version'] != 1:
        raise ValueError('Unknown/incomplete refinement specification')
    if spec['sweep_seeds'] != [7,13,42,44,46] or spec['solver_steps'] != [10,20,100]:
        raise ValueError('Registered refinement uses five paired seeds and solver budgets 10/20/100')
    from diverge_direction.protocol import load as old_load
    study,cfg,base = old_load(spec['source_study'])
    from diverge_v2.provenance import root_of
    origin = root_of(cfg).resolve(); destination = (ROOT/spec['output_root']).resolve()
    if not destination.is_relative_to((ROOT/'outputs').resolve()):raise ValueError('Investigation outputs must stay in project outputs')
    if destination == origin or destination.is_relative_to(origin) or origin.is_relative_to(destination):
        raise ValueError('Refinement must use a separate output namespace')
    return spec,study,cfg,base,origin,destination


def source_identity(spec):
    paths = [*ROOT.glob('src/diverge_refinement/*.py'),ROOT/'tools/diverge_refine.py',
             ROOT/'config/diverge_refinement.yaml',*ROOT.glob('config/diverge_refinement_jobs/*.yaml')]
    return {p.relative_to(ROOT).as_posix():file_hash(p) for p in sorted(paths)}


def context(path, *, remote=True):
    spec,study,cfg,base,origin,destination = load(path)
    from diverge_direction.protocol import registered,remote_only
    if remote: remote_only()
    plan = registered(study,cfg,base)
    pointer = json.loads((origin/'reports/latest.json').read_text(encoding='utf-8'))
    report_path = (origin/pointer['path']).resolve()
    if not report_path.is_relative_to(origin/'reports'): raise ValueError('Report pointer escapes original reports')
    index = read_sealed(report_path)
    if index['sha256'] != spec['source_report_sha256'] or index['plan_sha256'] != plan['sha256']:
        raise ValueError('Refinement is bound to another completed report/plan')
    binding = {'kind':'recipient_development_refinement_v1','source_report_sha256':index['sha256'],
               'source_plan_sha256':plan['sha256'],'specification_sha256':digest(spec),
               'execution_source':source_identity(spec),'official_test_inference_authorized':False,
               'new_optimizer_steps':0,'new_training_runs':0}
    write_immutable(destination/'investigation.json',sealed(binding))
    return spec,study,cfg,base,origin,destination,plan,index,report_path.parent


def policies(steps):
    rows = []
    for objective in ('anchor','affine_class'):
        for target in ('learned','uniform'):
            transfers = ('none','fixed','directed') if objective=='anchor' and target=='learned' else ('none',)
            for transfer in transfers:
                for count in steps:
                    rows.append({'policy_id':f'{objective}_{target}_{transfer}_s{count}', 'kind':'geometry',
                                 'objective':objective,'target':target,'transfer':transfer,'solver_steps':count,
                                 'eligible_recipe':True})
    rows += [{'policy_id':name,'kind':name,'eligible_recipe':False} for name in ('base','bias_only','scalar_margin')]
    return rows


def require_development(rows):
    if not rows or {r.get('role') for r in rows} != {'development'}:
        raise ValueError('Recipe selection/threshold fitting accepts development-role evidence only')
    if len({(r['id'],r['view']) for r in rows}) != len(rows): raise ValueError('Duplicated development identity/view')


def rank_candidates(rows, roster):
    """Paired development clean/stress means; no OOD scores or hypothesis tests."""
    import statistics
    grouped = {}
    for row in rows:
        if row.get('role') != 'development' or row.get('official_test_used') is not False:
            raise ValueError('Non-development evidence cannot rank recipes')
        key=(row['policy_id'],int(row['seed']))
        if key in grouped: raise ValueError('Duplicated policy/seed evidence')
        grouped[key]=row
    ranked=[]
    for policy in sorted({key[0] for key in grouped}):
        items=[grouped[policy,s] for s in roster if (policy,s) in grouped]
        if len(items)!=len(roster): raise ValueError('Recipe requires all five paired seeds')
        scores=[r['mean_macro_f1'] for r in items]
        ranked.append({'policy_id':policy,'mean_macro_f1':statistics.mean(scores),
            'worst_view_macro_f1':statistics.mean(r['worst_view_macro_f1'] for r in items),
            'sample_sd':statistics.stdev(scores),'solver_steps':items[0].get('solver_steps',0),
            'eligible_recipe':items[0]['eligible_recipe'],'role':'development','official_test_used':False})
    ranked.sort(key=lambda r:(-r['mean_macro_f1'],-r['worst_view_macro_f1'],r['solver_steps'],r['policy_id']))
    return ranked


def receipt(path, payload):
    result=sealed(payload); write_immutable(path,result); return result


def read_result(destination, name):
    record=read_sealed(destination/name/'receipt.json')
    verify_files(destination/name,record['files'])
    investigation=read_sealed(destination/'investigation.json')
    if record['investigation_sha256']!=investigation['sha256']:raise ValueError('Result belongs to another investigation')
    return record
