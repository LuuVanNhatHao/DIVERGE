"""Measured discriminative research tables; historical tables stay separate."""
from __future__ import annotations
import csv
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import yaml

from ..utils.config import path_of
from ..utils.io import dump_yaml,write_csv
from ..utils.runtime import progress
from .export import _write_docx,_write_tex


def export_discriminative_tables(cfg):
    from ..experiments.roadmap import run_roadmap
    selected=copy.deepcopy(cfg)
    selected['experiments']['roadmap']['phase']='summarize'
    status=run_roadmap(selected)
    options=cfg['experiments']['roadmap']['reporting']
    root=path_of(cfg['experiments']['roadmap']['output_dir'])
    destination=root/options['output_subdir'];destination.mkdir(exist_ok=True)
    tables={};inputs={}
    def collect(title,paths,columns):
        rows=[]
        for path in paths:
            if path.is_file():
                inputs[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
                with path.open(encoding='utf8',newline='') as handle:rows.extend(csv.DictReader(handle))
        if rows:tables[title]=(rows,columns)
    collect('Main comparisons',[root/'aggregate.csv'],['variant','split','metric','seed_count','mean','sample_sd'])
    collect('Paired seed comparisons',[root/'paired_seed_statistics.csv'],
            ['control','scope','metric','paired_seeds','delta_reference_minus_control','ci_lower','ci_upper','p_holm','status'])
    for title,name,columns in (
        ('Within checkpoint utility','utility.csv',['variant','seed','split','condition','macro_f1','wrong_to_correct','correct_to_wrong','diagnostic_only']),
        ('Correctness estimation','correctness.csv',['variant','seed','split','modality','samples','car_auroc','entropy_auroc','car_brier','entropy_brier','auroc_status']),
        ('Surrogate solver reference','solver_reference.csv',['variant','seed','split','id','pgd_objective','objective','objective_gap','projected_residual','converged'])):
        subdir=cfg['evaluation']['discriminative']['settings']['output_subdir']
        paths=sorted((root/'runs').glob(f'*/{cfg["evaluation"]["output_subdir"]}/{subdir}/*/{name}'))
        collect(title,paths,columns)
    collect('Raw modality robustness',sorted((root/'runs').glob(
        f'*/{cfg["evaluation"]["output_subdir"]}/{cfg["evaluation"]["discriminative"]["settings"]["output_subdir"]}/*/robustness.csv')),
        ['variant','seed','split','condition','accuracy','macro_f1','positive_recall'])
    presentations={};precision=options['table_precision']
    for title,(rows,columns) in progress(tables.items(),cfg,desc='Render measured academic tables',unit='table'):
        display=[]
        for row in rows:
            display.append([('N/A' if row.get(key) in (None,'') else
                f'{float(row[key]):.{precision}g}' if key in ('mean','sample_sd','macro_f1','car_auroc','entropy_auroc','car_brier','entropy_brier',
                    'delta_reference_minus_control','ci_lower','ci_upper','p_holm','pgd_objective','objective','objective_gap','projected_residual') else str(row[key])) for key in columns])
        presentations[title]=(columns,display)
    provenance={'status':status['status'],'mechanism_version':'discriminative_utility','source_files':inputs,
        'rendering':options,
        'score_units':'proportions; differences are proportions, multiply by 100 for percentage points',
        'tables':list(tables),'historical_reference':cfg['experiments']['roadmap']['historical_reference'],
        'excluded':'Historical alignment results and oracle validation diagnostics are not production test measurements'}
    digest=hashlib.sha256(json.dumps(provenance,sort_keys=True,allow_nan=False).encode()).hexdigest()
    target=destination/digest
    if target.exists():
        marker=yaml.safe_load((target/'provenance.yaml').read_text(encoding='utf8'))
        if marker['evidence']!=provenance:raise ValueError('Paper export provenance differs')
        for name,checksum in marker['files'].items():
            if hashlib.sha256((target/name).read_bytes()).hexdigest()!=checksum:raise ValueError('Paper artifact changed')
        return {'output_dir':str(target),'status':status}
    if not tables:
        dump_yaml(destination/'status.yaml',{**provenance,'reason':'No completed test runs; oracle and validation gates remain in roadmap_diagnostics'})
        return {'output_dir':str(destination),'status':status}
    with TemporaryDirectory(prefix='.render_',dir=destination) as temporary:
        stage=Path(temporary)
        for title,(rows,_) in tables.items():write_csv(stage/(title.lower().replace(' ','_')+'.csv'),rows)
        _write_docx(stage/'tables.docx',{}, {'score_scale':1},presentations=presentations)
        _write_tex(stage/'tables.tex',{}, {'score_scale':1},presentations=presentations)
        files={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in stage.iterdir()}
        dump_yaml(stage/'provenance.yaml',{'evidence':provenance,'files':files})
        stage.rename(target)
    dump_yaml(destination/'latest.yaml',{'revision':digest,'status':status['status'],'output_dir':str(target)})
    print(f'Measured academic tables: {target}; status={status["status"]}',flush=True)
    return {'output_dir':str(target),'status':status}
