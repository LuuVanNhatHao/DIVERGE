"""Atomic, attributable CSV/LaTeX/OOXML exports of normalized paper tables."""
from __future__ import annotations

from dataclasses import asdict,is_dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

from tqdm.auto import tqdm

from ..utils.config import path_of
from .tables import TABLE_IDS,TITLES,build_tables
from .validation import validate_bundle,validate_tables


FILENAMES={table:('Table_0'+table[1]+'.csv' if table.startswith('T') else 'Table_'+table+'.csv') for table in TABLE_IDS}
_W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
ET.register_namespace('w',_W)


def _plain(value):
    if is_dataclass(value):return _plain(asdict(value))
    if isinstance(value,Path):return str(value)
    if isinstance(value,dict):return {str(key):_plain(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [_plain(item) for item in value]
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('Nonfinite report values cannot be serialized')
    if value is None or isinstance(value,(str,int,float,bool)):return value
    if hasattr(value,'item'):return _plain(value.item())
    raise TypeError(f'Unsupported provenance value: {type(value).__name__}')


def _json(value):return json.dumps(_plain(value),sort_keys=True,ensure_ascii=False,allow_nan=False)
def _digest(value):return hashlib.sha256(_json(value).encode('utf8')).hexdigest()
def _file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _evidence_sha(bundle):
    digest=hashlib.sha256()
    # Serialize one bounded split record at a time, rather than duplicating the
    # complete per-sample evidence bundle in a second monolithic JSON string.
    for record in bundle.records:
        data=_json(record).encode('utf8');digest.update(len(data).to_bytes(8,'big'));digest.update(data)
    for value in (bundle.dataset_statistics,bundle.sources,bundle.statuses,bundle.published):
        data=_json(value).encode('utf8');digest.update(len(data).to_bytes(8,'big'));digest.update(data)
    return digest.hexdigest()


def _write_json(path,value):
    Path(path).write_bytes((json.dumps(_plain(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf8'))


def _write_csv(path,rows):
    fields=list(dict.fromkeys(key for row in rows for key in row))
    if not fields:raise ValueError('A report table requires real fields or an explicit incomplete status')
    with Path(path).open('w',encoding='utf8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({key:_json(value) if isinstance(value,(dict,list,tuple)) else value for key,value in row.items()})


def _score(value,settings,*,scale=True):
    if value in (None,''):return 'N/A'
    number=float(value)
    if not math.isfinite(number):raise ValueError('Nonfinite rendered measurement')
    factor=float(settings['score_scale']) if scale else 1.
    if not scale and 0<abs(number*factor)<10.**(-settings['table_precision']):
        return f'{number*factor:.{settings["table_precision"]}e}'
    return f'{number*factor:.{settings["table_precision"]}f}'


def _mean_sd(row,metric,settings,*,scale=True):
    mean=row.get(metric+'_mean');sd=row.get(metric+'_sd')
    if mean is None:return 'N/A'
    result=_score(mean,settings,scale=scale)
    if sd is not None:return result+' ± '+_score(sd,settings,scale=scale)
    if row.get('evidence_type')=='published':return result
    return result+' (SD N/A)'


def _label(row,key,default='N/A'):
    value=row.get(key)
    return default if value in (None,'') else str(value)


def _parameter(row,name,settings):
    """A fixed measured parameter budget has no artificial '+/- zero' label."""
    mean=row.get(name+'_mean');sd=row.get(name+'_sd')
    if mean in (None,''):return 'N/A'
    value=float(mean)
    text=f'{int(value):,}' if value.is_integer() else _score(value,settings,scale=False)
    if sd not in (None,'') and float(sd)!=0:
        text+=' ± '+_score(sd,settings,scale=False)
    return text


def _presentation(table,rows,settings):
    """Choose readable academic columns; CSV retains every numeric/provenance field."""
    def metric(name,scale=True):return lambda row:_mean_sd(row,name,settings,scale=scale)
    def parameters(name):return lambda row:_parameter(row,name,settings)
    def number(name,scale=False):return lambda row:_score(row.get(name),settings,scale=scale)
    if table=='T1':
        columns=[('Dataset','dataset'),('Split','split'),('Original N','original_count'),('Retained N','retained_count'),('Class 0','class_0_support'),('Class 1','class_1_support'),('Status','status')]
    elif table=='T2':columns=[('Method','display_name'),('Regime','encoder_regime'),('Split','scope'),('Accuracy',metric('accuracy')),('Fake F1',metric('positive_f1')),('Seeds','completed_seeds'),('Evidence','evidence_type')]
    elif table=='T3':columns=[('Method','display_name'),('Regime','encoder_regime'),('Accuracy',metric('accuracy')),('Macro F1',metric('macro_f1')),('Reliable F1',metric('class_0_f1_score')),('Unreliable F1',metric('class_1_f1_score')),('ROC-AUC',metric('roc_auc')),('Seeds','completed_seeds')]
    elif table=='T4':columns=[('Dataset','dataset'),('Method','display_name'),('Regime','encoder_regime'),('Scope','scope'),('Total parameters',parameters('parameters_total')),('Trainable parameters',parameters('parameters_trainable')),('Head parameters',parameters('parameters_head')),('Accuracy',metric('accuracy')),('Macro F1',metric('macro_f1')),('Seeds','completed_seeds')]
    elif table=='T5':columns=[('Dataset','dataset'),('Method','display_name'),('Scope','scope'),('Geometry','geometric_mode'),('Reliability','reliability_enabled'),('Preservation','preservation_mode'),('Macro F1',metric('macro_f1')),('Seeds','completed_seeds')]
    elif table=='T6':columns=[('Dataset','dataset'),('Method','display_name'),('Scope','scope'),('Base accuracy',metric('base_accuracy')),('Adapted accuracy',metric('adapted_accuracy')),('Base MF1',metric('base_macro_f1')),('Adapted MF1',metric('adapted_macro_f1')),('Delta MF1 (pp)',metric('delta_macro_f1_pp',False)),('W-to-C (%)',metric('beneficial_rate',False)),('C-to-W (%)',metric('harmful_rate',False)),('Net (pp)',metric('net_gain',False))]
    elif table=='T7':columns=[('Dataset','dataset'),('Scope','scope'),('Intervention','intervention'),('Macro F1',metric('adapted_macro_f1')),('Delta Full (pp)',metric('delta_macro_f1_vs_full_pp',False)),('Delta logits',metric('delta_logits',False)),('Seeds','completed_seeds')]
    elif table=='T8':columns=[('Method','display_name'),('Regime','encoder_regime'),('Seed','seed'),('DALL-E MF1',lambda r:_score(r.get('DALL_E_MF1'),settings)),('SDXL MF1',lambda r:_score(r.get('SDXL_MF1'),settings)),('DALL-E Fake Recall',lambda r:_score(r.get('DALL_E_fake_recall'),settings)),('SDXL Fake Recall',lambda r:_score(r.get('SDXL_fake_recall'),settings)),('Worst MF1',lambda r:_score(r.get('worst_generator_mf1'),settings)),('Gap (pp)',lambda r:_score(r.get('generator_gap_pp'),settings,scale=False))]
    elif table=='S1':
        unit=' (pp)' if settings['score_scale']==100 else ''
        columns=[('Dataset','dataset'),('Regime','encoder_regime'),('Full minus','control'),('Paired seeds','paired_seeds'),('Delta'+unit,number('delta_reference_minus_control',True)),('SD difference'+unit,number('delta_sample_sd',True)),('CI low'+unit,number('ci_lower',True)),('CI high'+unit,number('ci_upper',True)),('dz',number('effect_size_dz')),('p',number('p_paired_t')),('Holm p',number('p_holm')),('Wins','reference_wins'),('Status','status')]
    elif table=='S2':columns=[('Dataset','dataset'),('Scope','scope'),('Steps','solver_budget'),('Macro F1',metric('macro_f1')),('Initial J',metric('initial_objective',False)),('Final J',metric('final_objective',False)),('Reduction',metric('objective_reduction',False)),('Rel. gap',metric('relative_optimality_gap',False)),('Residual',metric('mean_projected_residual',False)),('Max residual',metric('max_projected_residual',False)),('Feasibility',metric('feasibility_violation',False)),('ms/sample',metric('latency_ms_per_sample',False)),('VRAM GiB',metric('peak_vram_gib',False))]
    elif table=='S3':columns=[('Dataset','dataset'),('Configuration','display_name'),('Regime','encoder_regime'),('Scope','scope'),('Seed','seed'),('Accuracy',metric('accuracy')),('Macro F1',metric('macro_f1')),('Net (pp)',metric('net_gain',False)),('Kind','evaluation_kind')]
    else:
        rows=[row for row in rows if row.get('aggregation')!='reliability_stratum_single_checkpoint']
        columns=[('Dataset','dataset'),('Method','display_name'),('Scope','scope'),('Text displacement',metric('text_displacement',False)),('Vision displacement',metric('vision_displacement',False)),('Base text margin',metric('base_margin_t',False)),('Adapted text margin',metric('adapted_margin_t',False)),('Base vision margin',metric('base_margin_v',False)),('Adapted vision margin',metric('adapted_margin_v',False)),('Soft violation',metric('preservation_violation',False)),('Hard infeasibility',metric('constraint_violation',False)),('Argmax changes (%)',metric('argmax_changes_pct',False)),('Status','status')]
    if not any(label=='Status' for label,_ in columns):columns.append(('Status','status'))
    values=[]
    for row in rows:
        values.append([function(row) if callable(function) else _label(row,function) for _,function in columns])
    return [label for label,_ in columns],values


def _tex(value):
    if isinstance(value,dict) and 'text' in value:
        text=_tex(value['text'])
        return r'\textbf{'+text+'}' if value.get('bold') else r'\underline{'+text+'}' if value.get('underline') else text
    mapping={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#',
        '_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','±':r'\(\pm\)',
        '∞':r'\(\infty\)','‡':r'\(\ddagger\)'}
    return ''.join(mapping.get(char,char) for char in str(value))


def _write_tex(path,tables,settings,*,presentations=None):
    units='percentages' if settings['score_scale']==100 else 'proportions'
    lines=[r'\documentclass{article}',r'\usepackage[utf8]{inputenc}',r'\usepackage{booktabs,longtable,geometry}',
        r'\geometry{a4paper,landscape,margin=12mm}',r'\setlength{\tabcolsep}{2pt}',r'\begin{document}',
        r'\small Scores are '+units+'; SD is the sample SD across matched training seeds. N/A is unavailable, not zero.',
        r'Published references retain their original protocol and have no invented seed uncertainty.']
    for table in TABLE_IDS if presentations is None else presentations:
        headings,rows=(_presentation(table,tables[table],settings) if presentations is None else presentations[table])
        widths=[f'p{{{.88/len(headings):.4f}\\linewidth}}' for _ in headings]
        title=table+' — '+TITLES[table] if presentations is None else table
        lines.extend([r'\begin{longtable}{'+''.join(widths)+'}',r'\caption{'+_tex(title)+r'}\\',
            r'\toprule',' & '.join(_tex(value) for value in headings)+r' \\',r'\midrule',r'\endfirsthead',
            r'\toprule',' & '.join(_tex(value) for value in headings)+r' \\',r'\midrule',r'\endhead',r'\bottomrule',r'\endfoot'])
        lines.extend(' & '.join(_tex(value) for value in row)+r' \\' for row in rows)
        lines.append(r'\end{longtable}')
        if table=='S4':lines.append(r'Reliability-stratified adaptation rows and their supports are retained in \texttt{Table\_S4.csv}.')
    lines.append(r'\end{document}')
    Path(path).write_bytes(('\n'.join(lines)+'\n').encode('utf8'))


def _element(parent,name,**attrs):
    return ET.SubElement(parent,'{'+_W+'}'+name,{'{'+_W+'}'+key:str(value) for key,value in attrs.items()})


def _paragraph(parent,text,*,bold=False):
    style=text if isinstance(text,dict) and 'text' in text else {}
    if style:text=style['text']
    paragraph=_element(parent,'p');run=_element(paragraph,'r')
    properties=_element(run,'rPr');_element(properties,'rFonts',ascii='Times New Roman',hAnsi='Times New Roman');_element(properties,'sz',val=16)
    if bold or style.get('bold'):_element(properties,'b')
    if style.get('underline'):_element(properties,'u',val='single')
    node=_element(run,'t');node.text=str(text)
    return paragraph


def _write_docx(path,tables,settings,*,presentations=None):
    document=ET.Element('{'+_W+'}document');body=_element(document,'body')
    _paragraph(body,settings.get('method_display_name','BMRGA-Net')+' research tables',bold=True)
    units='percentages' if settings['score_scale']==100 else 'proportions'
    _paragraph(body,'Mean ± sample SD across matched training seeds. Scores are '+units+'; N/A is unavailable. Published rows retain their original protocols.')
    for table in TABLE_IDS if presentations is None else presentations:
        _paragraph(body,table+' — '+TITLES[table] if presentations is None else table,bold=True)
        headings,rows=(_presentation(table,tables[table],settings) if presentations is None else presentations[table])
        block=_element(body,'tbl');props=_element(block,'tblPr');_element(props,'tblW',w=15478,type='dxa')
        _element(props,'tblLayout',type='fixed')
        borders=_element(props,'tblBorders')
        for side in ('top','bottom'):_element(borders,side,val='single',sz=12,color='000000')
        for side in ('left','right','insideH','insideV'):_element(borders,side,val='nil')
        grid=_element(block,'tblGrid');width=15478//len(headings)
        for _ in headings:_element(grid,'gridCol',w=width)
        for index,row in enumerate([headings,*rows]):
            line=_element(block,'tr')
            if index==0:_element(_element(line,'trPr'),'tblHeader')
            for value in row:
                cell=_element(line,'tc');cell_props=_element(cell,'tcPr')
                _element(cell_props,'tcW',w=width,type='dxa')
                if index==0:_element(_element(cell_props,'tcBorders'),'bottom',val='single',sz=6,color='000000')
                _paragraph(cell,value,bold=index==0)
        _paragraph(body,'')
        if table=='S4':_paragraph(body,'Reliability-stratified adaptation rows and their supports are retained in Table_S4.csv.')
    section=_element(body,'sectPr');_element(section,'pgSz',w=16838,h=11906,orient='landscape');_element(section,'pgMar',top=680,right=680,bottom=680,left=680,header=360,footer=360,gutter=0)
    types=b'''<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'''
    rels=b'''<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'''
    with ZipFile(path,'w',compression=ZIP_DEFLATED) as archive:
        for name,data in (('[Content_Types].xml',types),('_rels/.rels',rels),
                ('word/document.xml',ET.tostring(document,encoding='utf-8',xml_declaration=True))):
            entry=ZipInfo(name,date_time=(1980,1,1,0,0,0));entry.compress_type=ZIP_DEFLATED
            entry.create_system=3;entry.external_attr=0o600<<16
            archive.writestr(entry,data)


def _previous(root):
    marker=root/'provenance.json'
    if not marker.exists():
        if any(root.iterdir()):raise FileExistsError('Existing paper output has no attributable provenance; choose a fresh output_dir')
        return None
    if marker.is_symlink():raise ValueError('Paper provenance cannot be a symlink')
    previous=json.loads(marker.read_text(encoding='utf8'));unsigned=dict(previous);seal=unsigned.pop('provenance_sha256',None)
    if seal!=_digest(unsigned) or previous.get('format_version')!=1 or previous.get('artifact_status')!='complete':
        raise ValueError('Existing paper provenance changed or is incomplete')
    for name,checksum in previous['files'].items():
        path=root/name
        if Path(name).name!=name or path.is_symlink() or not path.is_file() or _file_sha(path)!=checksum:
            raise ValueError('Existing owned paper artifacts changed')
    return previous


def _archive(root,previous):
    target=root/'revisions'/previous['evidence_sha256']
    if target.is_symlink() or any(parent.is_symlink() for parent in target.parents if parent!=root.parent):
        raise ValueError('Paper revision path cannot traverse a symlink')
    if not target.resolve().is_relative_to(root.resolve()):raise ValueError('Paper revision escaped output_dir')
    target.mkdir(parents=True,exist_ok=True)
    for name in (*previous['files'],'provenance.json'):
        source=root/name;destination=target/name
        if destination.exists():
            if destination.is_symlink() or _file_sha(destination)!=_file_sha(source):raise ValueError('Immutable paper revision differs')
        else:shutil.copyfile(source,destination)


_PUBLICATION='.paper-publication.json'


def _publication_names(files):
    allowed=set(FILENAMES.values())|{'tables.tex','tables.docx','consistency_report.json','provenance.json'}
    if not isinstance(files,dict) or not files or set(files)-allowed:
        raise ValueError('Paper publication intent contains unknown artifact names')
    if any(not isinstance(value,str) or len(value)!=64 or any(char not in '0123456789abcdef' for char in value) for value in files.values()):
        raise ValueError('Paper publication intent contains invalid checksums')


def _recover_publication(root):
    """Finish a committed publication or roll an interrupted one back safely.

    Only known owned filenames with their old/new recorded checksums are ever
    restored or removed. The original model and dataset artifacts are outside
    this transaction. A second interruption can repeat this operation.
    """
    marker=root/_PUBLICATION
    if not marker.exists():return
    if marker.is_symlink():raise ValueError('Paper publication intent cannot be a symlink')
    intent=json.loads(marker.read_text(encoding='utf8'));unsigned=dict(intent);seal=unsigned.pop('intent_sha256',None)
    if seal!=_digest(unsigned) or intent.get('format_version')!=1:
        raise ValueError('Paper publication intent changed')
    new=intent['new_files'];old=intent['old_files'];_publication_names(new)
    if not isinstance(old,dict):raise ValueError('Invalid previous paper-publication inventory')
    if old:_publication_names(old)
    for name in set(new)|set(old):
        path=root/name
        if path.is_symlink() or path.exists() and _file_sha(path) not in (new.get(name),old.get(name)):
            raise ValueError('Interrupted paper publication contains changed artifacts')
    if all((root/name).is_file() and _file_sha(root/name)==checksum for name,checksum in new.items()):
        marker.unlink();return
    if old:
        previous_id=intent.get('previous_evidence_sha256')
        if not isinstance(previous_id,str) or len(previous_id)!=64 or any(char not in '0123456789abcdef' for char in previous_id):
            raise ValueError('Invalid preserved paper-evidence identity')
        revision=root/'revisions'/intent['previous_evidence_sha256']
        if revision.is_symlink() or not revision.resolve().is_relative_to(root.resolve()):
            raise ValueError('Interrupted publication revision escaped output_dir')
        previous=_previous(revision)
        if previous is None or previous['evidence_sha256']!=intent['previous_evidence_sha256']:
            raise ValueError('Interrupted publication lacks its preserved report')
        for name,checksum in old.items():
            if _file_sha(revision/name)!=checksum:raise ValueError('Preserved report changed during recovery')
            shutil.copyfile(revision/name,root/name)
    for name in set(new)-set(old):
        path=root/name
        if path.exists():path.unlink()
    marker.unlink()
    print('Recovered interrupted paper publication; preserved prior evidence',flush=True)


def _publish(root,stage,previous):
    if previous is not None:_archive(root,previous)
    files={path.name:_file_sha(path) for path in stage.iterdir()}
    old=({**previous['files'],'provenance.json':_file_sha(root/'provenance.json')} if previous else {})
    intent={'format_version':1,'new_files':files,'old_files':old,
        'previous_evidence_sha256':previous['evidence_sha256'] if previous else None}
    intent['intent_sha256']=_digest(intent)
    # The staged intent is atomically made durable before any owned replacement.
    temporary=stage/_PUBLICATION;_write_json(temporary,intent);temporary.replace(root/_PUBLICATION)
    for path in sorted(stage.iterdir(),key=lambda path:path.name=='provenance.json'):
        path.replace(root/path.name)
    (root/_PUBLICATION).unlink()


def export_paper_tables(bundle,settings):
    """Publish twelve tables and a sealed provenance/consistency inventory.

    Refreshing a derived report is explicit and preserves prior owned artifacts.
    The function never alters model results, checkpoint files or dataset inputs.
    """
    required={'output_dir','table_precision','score_scale','refresh_derived','require_complete',
              'consistency_rtol','consistency_atol'}
    if not required.issubset(settings):raise ValueError('paper_reporting lacks explicit export settings')
    if type(settings['table_precision']) is not int or not 0<=settings['table_precision']<=10:
        raise ValueError('table_precision must be an integer from 0 to 10')
    if type(settings['score_scale']) is bool or settings['score_scale'] not in (1,100):raise ValueError('score_scale must be 1 or 100')
    for name in ('refresh_derived','require_complete'):
        if type(settings[name]) is not bool:raise ValueError(name+' must be boolean')
    if not isinstance(settings['output_dir'],str) or not settings['output_dir'].strip():
        raise ValueError('Paper output_dir must be an explicit path')
    declared=Path(settings['output_dir']).expanduser()
    if declared.is_symlink() or any(parent.is_symlink() for parent in declared.parents):
        raise ValueError('Paper output cannot traverse a symlink')
    root=path_of(settings['output_dir'])
    root.mkdir(parents=True,exist_ok=True)
    lock=root/'.reporting.lock'
    with lock.open('x',encoding='utf8') as handle:handle.write('exclusive paper-table export\n')
    try:
        _recover_publication(root)
        # The lock is a live coordination file rather than a paper artifact.
        marker=root/'provenance.json'
        previous=_previous(root) if marker.exists() else None
        if previous is None and any(path!=lock for path in root.iterdir()):
            raise FileExistsError('Existing paper output contains unowned files')
        design={key:value for key,value in settings.items() if key not in ('output_dir','refresh_derived','require_complete')}
        design_sha=_digest(design);evidence_sha=_evidence_sha(bundle)
        if previous is not None:
            if previous['design_sha256']!=design_sha:raise FileExistsError('Paper design changed; choose a fresh output_dir')
            if previous['evidence_sha256']==evidence_sha:
                if settings['require_complete'] and previous['consistency_status']!='passed':
                    raise ValueError('Paper tables require complete measured evidence')
                return {**previous,'reused':True}
            if not settings['refresh_derived']:raise FileExistsError('Paper evidence changed; enable refresh_derived or choose a fresh output_dir')
        print('Validate normalized evidence and build twelve paper tables',flush=True)
        source_report=validate_bundle(bundle,rtol=settings['consistency_rtol'],atol=settings['consistency_atol'])
        if source_report['status']=='failed':raise ValueError('Normalized experimental evidence failed consistency validation')
        tables=build_tables(bundle,settings)
        print('Check cross-table consistency at full precision',flush=True)
        report=validate_tables(tables,bundle,rtol=settings['consistency_rtol'],atol=settings['consistency_atol'])
        report['source_validation']=source_report
        if report['status']=='failed':raise ValueError('Paper tables failed cross-table consistency validation')
        if settings['require_complete'] and report['status']!='passed':raise ValueError('Paper tables require complete measured evidence')
        with TemporaryDirectory(prefix='.paper-stage-',dir=root) as temporary:
            stage=Path(temporary)
            for table in tqdm(TABLE_IDS,desc='Serialize paper tables',unit='table'):_write_csv(stage/FILENAMES[table],tables[table])
            print('Render academic LaTeX and DOCX tables',flush=True)
            _write_tex(stage/'tables.tex',tables,settings);_write_docx(stage/'tables.docx',tables,settings)
            _write_json(stage/'consistency_report.json',report)
            files={path.name:_file_sha(path) for path in stage.iterdir()}
            provenance={'format_version':1,'artifact_status':'complete','consistency_status':report['status'],
                'design_sha256':design_sha,'evidence_sha256':evidence_sha,'settings':design,
                'sources':bundle.sources,'experiment_statuses':bundle.statuses,
                'published_references':bundle.published,'files':files,
                'record_count':len(bundle.records),'table_rows':{name:len(rows) for name,rows in tables.items()},
                'experiments':[{'key':_plain(record.key),**{name:record.provenance.get(name) for name in
                    ('source_id','source_sha256','config_sha256','decision_threshold','threshold_source',
                     'data_protocol','evaluation_id','checkpoint_epoch')}} for record in bundle.records],
                'development_objectives_imported':False,'prior_reports_preserved':previous is not None}
            provenance['provenance_sha256']=_digest(provenance)
            _write_json(stage/'provenance.json',provenance)
            _publish(root,stage,previous)
        print(f'Paper tables complete: {root}; consistency={report["status"]}',flush=True)
        return provenance
    finally:
        lock.unlink()
