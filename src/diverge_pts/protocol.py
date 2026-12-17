"""Source-bound, additive PTS-0 registry and evidence receipts."""
from __future__ import annotations
import json
from pathlib import Path
from diverge_v2.provenance import ROOT,root_of,read_sealed,sealed,digest,file_hash,write_immutable,verify_files

SEEDS=[7,13,42,44,46]


def policies():
    rows=[{'policy_id':'base','kind':'base'},
          {'policy_id':'D8_native','kind':'geometry','objective':'anchor','transfer':'directed','solver_steps':10},
          {'policy_id':'anchor_none_10','kind':'geometry','objective':'anchor','transfer':'none','solver_steps':10},
          {'policy_id':'anchor_fixed_10','kind':'geometry','objective':'anchor','transfer':'fixed','solver_steps':10},
          {'policy_id':'anchor_none_20','kind':'geometry','objective':'anchor','transfer':'none','solver_steps':20},
          {'policy_id':'affine_none_20','kind':'geometry','objective':'affine_class','transfer':'none','solver_steps':20},
          {'policy_id':'bias_only','kind':'bias_only'}, {'policy_id':'scalar_margin','kind':'scalar_margin'}]
    return [{**r,'target':'learned','recipient':'vision','coupling':'none'} for r in rows]


def load(path):
    import yaml
    p=Path(path);p=p if p.is_absolute() else ROOT/p
    spec=yaml.safe_load(p.read_text(encoding='utf-8'))
    expected={'schema_version','source_study','source_report_sha256','mrv_root','mrv_investigation_sha256',
              'mrv_development_sha256','output_root','seeds','panel_seed','panel_epoch','views','include_metric_controls'}
    if not isinstance(spec,dict) or set(spec)!=expected or spec['schema_version']!=1:raise ValueError('Explicit complete PTS-0 specification required')
    if (spec['seeds']!=SEEDS or spec['panel_seed']!=2026 or spec['panel_epoch']!=0 or spec['views']!=['clean','stress']
        or spec['include_metric_controls'] is not True):raise ValueError('Use the registered PTS-0 roster, fixed panel and strong controls')
    from diverge_direction.protocol import load as direction_load
    study,cfg,base=direction_load(spec['source_study'])
    origin=root_of(cfg).resolve();mrv=(ROOT/spec['mrv_root']).resolve();dest=(ROOT/spec['output_root']).resolve()
    if not dest.is_relative_to((ROOT/'outputs').resolve()):raise ValueError('PTS output must stay within project outputs')
    for old in [origin,mrv]:
        if dest==old or dest.is_relative_to(old) or old.is_relative_to(dest):raise ValueError('PTS cannot write into historical namespaces')
    return spec,study,cfg,base,origin,mrv,dest


def source_identity():
    paths=[*ROOT.glob('src/diverge_pts/*.py'),ROOT/'tools/diverge_pts.py',ROOT/'config/diverge_pts0.yaml',
           *ROOT.glob('config/diverge_pts_jobs/*.yaml')]
    return {p.relative_to(ROOT).as_posix():file_hash(p) for p in sorted(paths)}


def context(path):
    spec,study,cfg,base,origin,mrv,dest=load(path)
    from diverge_direction.protocol import registered,remote_only
    remote_only();plan=registered(study,cfg,base)
    pointer=json.loads((origin/'reports/latest.json').read_text(encoding='utf-8'))
    report_path=(origin/pointer['path']).resolve()
    if not report_path.is_relative_to(origin/'reports'):raise ValueError('Original report pointer escapes reports')
    index=read_sealed(report_path)
    if index['sha256']!=spec['source_report_sha256'] or index['plan_sha256']!=plan['sha256']:raise ValueError('Original report/plan differs')
    inv=read_sealed(mrv/'investigation.json')
    if inv['sha256']!=spec['mrv_investigation_sha256'] or inv['source_report_sha256']!=index['sha256']:
        raise ValueError('PTS must bind the completed MRV investigation')
    from diverge_refinement.protocol import source_identity as mrv_source
    if inv['execution_source']!=mrv_source({}):raise ValueError('Historical MRV implementation changed')
    mrv_report=json.loads((mrv/'report/summary.json').read_text(encoding='utf-8'));receipts={}
    for name in ['audit','numerics','development','matching']:
        row=read_sealed(mrv/name/'receipt.json');verify_files(mrv/name,row['files'])
        if row['investigation_sha256']!=inv['sha256'] or row['sha256']!=mrv_report['stage_receipts'][name]:raise ValueError('MRV stage binding differs')
        receipts[name]=row
    if receipts['development']['sha256']!=spec['mrv_development_sha256']:raise ValueError('Another MRV development sweep')
    if receipts['audit']['status']!='passed' or receipts['numerics']['status']!='passed':raise ValueError('Original MRV artifact/rank audit is not passed')
    if receipts['development']['official_test_used'] is not False or receipts['matching']['acceptance_criteria_weakened'] is not False:
        raise ValueError('MRV selection or scientific-criteria scope differs')
    roles=read_sealed(origin/'data_roles.json')
    binding=sealed({'kind':'pts0_common_panel_registration','specification':spec,'execution_source':source_identity(),
        'source_plan_sha256':plan['sha256'],'source_report_sha256':index['sha256'],
        'roles_sha256':roles['sha256'],'roles_file_sha256':file_hash(origin/'data_roles.json'),
        'source_grouping_status':roles['source_grouping_status'],
        'mrv_receipts':{k:v['sha256'] for k,v in receipts.items()},'new_training_authorized':False,
        'phase_c_authorized':False,'architecture_freeze_authorized':False,'official_test_inference_authorized':False,
        'primary_threshold':'source D8 threshold per seed, fixed across readouts/models/views',
        'secondary_thresholds':['fixed_05','per_policy_development_refit','source_model_for_metric_controls'],
        'snapshot_comparison_scope':'inventory only; no stage weights reconstructed from logs'})
    write_immutable(dest/'pts0_registration.json',binding)
    return spec,study,cfg,base,origin,mrv,dest,plan,index,receipts,binding


def save_receipt(folder,binding,payload):
    record=sealed({'registration_sha256':binding['sha256'],**payload,
        'files':{p.relative_to(folder).as_posix():file_hash(p) for p in folder.rglob('*') if p.is_file() and p.name!='receipt.json'}})
    write_immutable(folder/'receipt.json',record);return record


def read_receipt(folder,binding):
    r=read_sealed(folder/'receipt.json')
    if r['registration_sha256']!=binding['sha256']:raise ValueError('PTS receipt belongs to another source/spec')
    verify_files(folder,r['files']);return r
