"""Immutable registry and explicit consents for the 45-run recipient study."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys

from diverge_v2.config import load as load_model
from diverge_v2.model import principal_variant
from diverge_v2.provenance import (ROOT, root_of, sealed, digest, read_sealed, write_json,
    write_immutable, file_hash, config_identity, source_manifest, bound_source, verify_files)

SEEDS = [7, 13, 42, 44, 46]
ORDER = ['D0','D1','D2','D3','D6','D7','D8','D4','D5']
CONTRASTS = [[a,b] for a,b in [('D1','D0'),('D1','D2'),('D1','D3'),('D1','D4'),
    ('D1','D5'),('D1','D6'),('D1','D7'),('D1','D8'),('D8','D7'),('D8','D5'),('D7','D6')]]


def load(study_file):
    import yaml
    path = Path(study_file)
    if not path.is_absolute(): path = ROOT/path
    study = yaml.safe_load(path.read_text(encoding='utf-8'))
    if set(study) != {'schema_version','model_config','cohort','primary_candidate','seeds'}:
        raise ValueError('Unknown/incomplete direction study fields')
    if study['schema_version'] != 1 or study['cohort'] != 'recipient_geometry_45_v1' or study['seeds'] != SEEDS:
        raise ValueError('The registered study is exactly nine arms and five paired seeds')
    if study['primary_candidate'] != 'D8': raise ValueError('D8 is the prospectively declared clean candidate')
    cfg,base = load_model(study['model_config'])
    if cfg['protocol_id'] != 'recipient_geometry_45_v1' or base['data']['dataset'] != 'mirage_news':
        raise ValueError('Separate Mirage-news direction namespace required')
    if not cfg['phase_b']['retention']['delete_resume_states']:
        raise ValueError('This study requires approved completed-checkpoint compaction')
    if cfg['dynamic']['policy'] != 'fixed': raise ValueError('Do not confound this study with dynamic budgets')
    return study,cfg,base


def extension_source(study):
    parent = source_manifest()
    files = [*ROOT.glob('src/diverge_direction/*.py'),ROOT/'tools/diverge_direction.py',
             ROOT/'config/diverge_direction_45_study.yaml', ROOT/study['model_config'],
             *ROOT.glob('config/diverge_direction_jobs/*.yaml')]
    inventory = {p.relative_to(ROOT).as_posix():file_hash(p) for p in sorted(set(files))}
    return sealed({'kind':'direction_source_closure','files':inventory,
        'parent_training_sha256':parent['training_sha256'],
        'parent_evaluation_sha256':parent['evaluation_sha256'],
        'parent_reporter_sha256':parent['reporter_sha256']})


def arms(cfg):
    a7 = {**principal_variant(cfg),'coupling':'conditional',
          'coupling_maximum':cfg['geometry']['screening_coupling'],'recipient':'both','direction':'both'}
    result = {
        'D0':a7,
        'D1':{**a7,'recipient':'vision'},
        'D2':{**a7,'recipient':'text'},
        'D3':{**a7,'direction':'text_to_vision'},
        'D4':{**a7,'kind':'metric_gate'},
        'D5':{**a7,'kind':'metric_gate','recipient':'vision'},
        # A recipient-matched class-only objective, NOT the old both-side A2.
        'D6':{**a7,'recipient':'vision','objective':'affine_class','transfer':'none',
              'coupling':'none','coupling_maximum':0.},
        'D7':{**a7,'recipient':'vision','transfer':'none','coupling':'none','coupling_maximum':0.},
        'D8':{**a7,'recipient':'vision','coupling':'none','coupling_maximum':0.},
    }
    assert len({digest(v) for v in result.values()}) == 9
    return result


def plan(study,cfg,base,*,frozen=False):
    variants = arms(cfg)
    lock = read_sealed(root_of(cfg)/'selection_lock.json') if frozen else None
    source = extension_source(study)
    if lock is not None:
        if lock['extension_source_sha256'] != source['sha256'] or lock['config_sha256'] != config_identity(cfg,base):
            raise ValueError('Frozen direction source/config changed; use the original release or a new protocol')
    runs = [{'arm':arm,'seed':seed,'run_id':f'{arm}__seed_{seed}','phase':'core',
             'variant':copy.deepcopy(variants[arm]),'numerical_recipe_sha256':digest(variants[arm])}
            for arm in ORDER for seed in SEEDS]
    return sealed({'mechanism':'diverge_v2','cohort':study['cohort'],'phase':'core',
        'arms':variants,'aliases':{},'seed_roster':SEEDS,'runs':runs,'unique_runs':45,
        'config_sha256':config_identity(cfg,base),'numerical_sha256':bound_source(cfg)['numerical_sha256'],
        'extension_source_sha256':source['sha256'],'source':source,
        'selection_lock_sha256':lock['sha256'] if lock else None,
        'training_budget':cfg['training'],'role_policy':cfg['roles'],
        'primary_candidate':'D8','contrasts':CONTRASTS,
        'comparison_families':{'primary':[f'{a}-{b}' for a,b in CONTRASTS],
                               'matched_controls':['D1-D5','D8-D5']},
        'reuse_historical_training':False,'test_status':'exploratory_previously_inspected_benchmarks',
        'stress_protocol':{'text':'fixed label-blind hash-phased attention dropout, 20%, retaining first/last valid tokens',
            'vision':'existing declared stress brightness/blur, no changed labels',
            'conditions':['clean','vision_shift','text_shift','both_shift'],'test_fitting':False},
        'claim_limits':['Fixed recipient policy, not learned sample-wise recipient selection',
            'Transfer versus none does not isolate learned utility conditioning',
            'No automatic superiority or architectural freeze from artifact completeness']})


def request(study,cfg,base,kind,scope):
    value = sealed({'kind':'direction_'+kind,'config_sha256':config_identity(cfg,base),
        'training_sha256':bound_source(cfg)['numerical_sha256'],
        'extension_source_sha256':extension_source(study)['sha256'],'scope':scope,
        'automatic_approval':False,'official_test_opened':False})
    path = root_of(cfg)/'approval_requests'/f'{kind}_{value["sha256"]}.json'
    write_immutable(path,value)
    write_json(root_of(cfg)/'approval_requests'/('latest_'+kind+'.json'),{'path':str(path.relative_to(root_of(cfg)))})
    return {'request_file':str(path),'request':value}


def prepare(study,cfg,base):
    draft = plan(study,cfg,base)
    write_json(root_of(cfg)/'proposed_registry.json',draft)
    return request(study,cfg,base,'training',{'draft_plan_sha256':draft['sha256'],
        'run_ids':[r['run_id'] for r in draft['runs']],'retention':cfg['phase_b']['retention'],
        'fresh_training':True,'official_test_authorized':False,'contrasts':CONTRASTS,
        'D6_definition':'recipient-matched affine-class, no transfer, no coupling; distinct from historical exact A2'})


def approve(study,cfg,base,kind,*,accept,researcher,rationale):
    if accept is not True or not isinstance(researcher,str) or not researcher.strip() or not isinstance(rationale,str) or not rationale.strip():
        raise ValueError('Researcher must explicitly set accept:true, researcher and rationale in a copied approval YAML')
    pointer = json.loads((root_of(cfg)/'approval_requests'/('latest_'+kind+'.json')).read_text(encoding='utf-8'))
    req = read_sealed(root_of(cfg)/pointer['path'])
    if (req['kind'] != 'direction_'+kind or req['extension_source_sha256'] != extension_source(study)['sha256'] or
        req['config_sha256'] != config_identity(cfg,base)):
        raise ValueError('Approval request belongs to another source/config')
    consent = sealed({'kind':'direction_researcher_approval','request':req,
        'response':{'approved':True,'researcher':researcher.strip(),'rationale':rationale.strip()}})
    # The original, fully checked compactor accepts this explicitly approved retention scope.
    prefix = 'selection' if kind == 'training' else 'evaluation'
    write_immutable(root_of(cfg)/'approvals'/(prefix+'_'+consent['sha256']+'.json'),consent)
    write_immutable(root_of(cfg)/'approvals'/(kind+'.json'),consent)
    return {'approval_sha256':consent['sha256'],'official_test_opened':False}


def freeze(study,cfg,base):
    consent = read_sealed(root_of(cfg)/'approvals/training.json')
    draft = plan(study,cfg,base)
    if consent['request']['scope']['draft_plan_sha256'] != draft['sha256']:
        raise ValueError('Training approval does not match the exact nine-arm proposal')
    lock = sealed({'kind':'direction_45_recipe_lock','approval_sha256':consent['sha256'],
        'config_sha256':config_identity(cfg,base),'numerical_sha256':draft['numerical_sha256'],
        'extension_source_sha256':draft['extension_source_sha256'],'draft_plan_sha256':draft['sha256'],
        'candidate':'D8','recipe_settings':cfg,'independent_confirmation':False})
    write_immutable(root_of(cfg)/'selection_lock.json',lock)
    registered = plan(study,cfg,base,frozen=True)
    write_immutable(root_of(cfg)/'core/plan.json',registered)
    write_immutable(root_of(cfg)/'direction_source.json',extension_source(study))
    return registered


def registered(study,cfg,base):
    current = plan(study,cfg,base,frozen=True)
    saved = read_sealed(root_of(cfg)/'core/plan.json')
    if saved != current: raise ValueError('Registered direction plan changed')
    consent = read_sealed(root_of(cfg)/'approvals/training.json')
    if not consent['response']['approved'] or consent['request']['extension_source_sha256'] != current['extension_source_sha256']:
        raise ValueError('Current-source training consent unavailable')
    return saved


def remote_only():
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Full experiment actions are researcher-executed on Vast/Linux; use bounded local tests here')


def qualify_run(root,plan,item,*,measured=True):
    root = Path(root)
    receipt = read_sealed(root/'completion.json')
    from diverge_v2.checkpoint import verified_completion
    verified_completion(root,receipt['binding'])
    binding = receipt['binding']
    expected = {'plan_sha256':plan['sha256'],'run_id':item['run_id'],
        'variant_sha256':item['numerical_recipe_sha256'],'config_sha256':plan['config_sha256'],
        'numerical_sha256':plan['numerical_sha256'],'phase':'core','seed':item['seed']}
    if any(binding.get(k) != v for k,v in expected.items()): raise ValueError('Direction completion binding differs')
    if measured and receipt['evidence_status'] != 'measured': raise ValueError('Smoke cannot qualify remote evidence')
    if measured:
        roles = read_sealed(root.parent.parent/'data_roles.json')
        if binding['roles_sha256'] != roles['sha256']: raise ValueError('Changed training roles')
        initial=read_sealed(root/'direction_initialization.json')
        if initial['plan_sha256']!=plan['sha256'] or initial['seed']!=item['seed']:
            raise ValueError('Initial-state provenance differs')
        reference=root.parent/f'D0__seed_{item["seed"]}'/'direction_initialization.json'
        original=read_sealed(reference)
        if initial['shared_initial_state_sha256']!=original['shared_initial_state_sha256']:
            raise ValueError('Shared model initialization is not paired with D0 at the same seed')
        if item['variant']['transfer']=='directed' and not receipt['qualified_transfer']:
            raise ValueError('Directed-transfer calibration is unqualified; registered recipe fell back')
    for name in ('prediction_parity.json','diagnostic_prediction_parity.json'):
        record = read_sealed(root/name)
        if record['status'] != 'passed' or record.get('decision_disagreements') != 0:
            raise ValueError('Canonical reload/diagnostic parity failed')
    meta = read_sealed(root/'evaluation_bundle.json')
    from diverge_v2.phase_b_retention import available_bundle
    if meta['binding'] != binding or file_hash(available_bundle(root)) != meta['bundle_file_sha256']:
        raise ValueError('Inference bundle identity/integrity differs')
    if measured and item['variant']['kind']=='metric_gate':
        for target in ('D8','D1'):
            folder = 'matching' if target=='D8' else 'matching_D1'
            match = read_sealed(root/folder/'matching.json')
            ref = root.parent/f'{target}__seed_{item["seed"]}'
            complete = read_sealed(ref/'completion.json')
            verify_files(ref,complete['files'])
            reference = json.loads((ref/'diagnostics/development_reference.json').read_text(encoding='utf-8'))
            if match['completion_sha256'] != receipt['sha256'] or match['reference_sha256'] != digest(reference):
                raise ValueError('Stale or wrong-seed control matching')
            if any(complete['binding'][k] != binding[k] for k in ('roles_sha256','plan_sha256','seed','numerical_sha256')):
                raise ValueError('Matching reference identity differs')
    return receipt


def require_evaluation(cfg,plan,item):
    from diverge_v2.phase_b import require_evaluation as require_base
    record = require_base(cfg,plan,item)
    if record.get('extension_source_sha256') != plan['extension_source_sha256']:
        raise ValueError('Direction evaluation extension source is not authorized')
    return record
