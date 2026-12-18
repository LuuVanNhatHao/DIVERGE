"""Selective raw Mirage restoration; existing MM-Health data is never extracted."""
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat
from tempfile import NamedTemporaryFile
import zipfile
from tools.diverge_core.common import ROOT, read_yaml
from .protocol import remote_only


def extract_mirage(archive,root=ROOT):
    root=Path(root).resolve(); intended=(root/'data/Mirage-news').resolve(); plan=[]
    with zipfile.ZipFile(archive) as bundle:
        seen=set()
        for member in bundle.infolist():
            name=member.filename.replace('\\','/'); parts=PurePosixPath(name).parts; mode=member.external_attr>>16
            if (name.startswith('/') or PureWindowsPath(name).drive or '..' in parts or stat.S_ISLNK(mode)
                    or stat.S_IFMT(mode) not in (0,stat.S_IFREG,stat.S_IFDIR)):
                raise ValueError('Unsafe data archive path: '+name)
            if tuple(parts[:2])!=('data','Mirage-news'): continue
            target=(root.joinpath(*parts)).resolve()
            if not target.is_relative_to(intended) or any(p.is_symlink() for p in (root.joinpath(*parts),*root.joinpath(*parts).parents)):
                raise ValueError('Mirage extraction escaped its configured dataset directory')
            if str(target) in seen: raise ValueError('Duplicate Mirage archive destination')
            seen.add(str(target)); plan.append((member,target))
        if not plan: raise ValueError('Original archive contains no data/Mirage-news entries')
        restored=reused=0
        from tqdm.auto import tqdm
        for member,target in tqdm(plan,desc='Restore Mirage only',unit='file'):
            if member.is_dir(): target.mkdir(parents=True,exist_ok=True); continue
            if target.exists():
                if not target.is_file() or target.stat().st_size!=member.file_size: raise FileExistsError('Existing Mirage data differs: '+str(target))
                with target.open('rb') as existing,bundle.open(member) as source:
                    while True:
                        block=source.read(4*1024**2)
                        if block!=existing.read(len(block)): raise FileExistsError('Existing Mirage bytes differ: '+str(target))
                        if not block: break
                reused+=1; continue
            target.parent.mkdir(parents=True,exist_ok=True); temporary=None
            try:
                with NamedTemporaryFile(dir=target.parent,suffix='.restoring',delete=False) as stream,bundle.open(member) as source:
                    temporary=Path(stream.name)
                    for block in iter(lambda:source.read(4*1024**2),b''): stream.write(block)
                target.hardlink_to(temporary); restored+=1
            finally:
                if temporary is not None: temporary.unlink(missing_ok=True)
    return {'restored_files':restored,'identical_files_reused':reused,'MM_Health_extracted':False,'existing_files_overwritten':False}


def restore():
    remote_only(); spec=read_yaml(ROOT/'config/data_download.yaml')['download']; archive=ROOT/spec['archive_path']
    if not archive.is_file():
        import gdown
        result=gdown.download(id=spec['google_drive_file_id'],output=str(archive),quiet=False,resume=True)
        if not result or not archive.is_file(): raise RuntimeError('Restore the original data.zip on Vast before preparing Mirage')
    if not zipfile.is_zipfile(archive): raise ValueError('data.zip is incomplete; preserve it and resume the download')
    return {'archive':str(archive),**extract_mirage(archive)}
