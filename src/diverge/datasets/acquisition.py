"""Explicit raw-bundle acquisition, independent of preprocessing and training."""
from __future__ import annotations

import importlib
import os
from pathlib import Path, PureWindowsPath
import re
import stat
from tempfile import NamedTemporaryFile
import zipfile

from tqdm.auto import tqdm


ROOT=Path(__file__).resolve().parents[3]


def bundle_settings(cfg):
    settings=cfg.get('download')
    fields={'google_drive_file_id','archive_path','extraction_root','allowed_roots',
            'chunk_bytes','resume','progress'}
    if not isinstance(settings,dict) or set(settings)!=fields:
        raise ValueError('Download YAML requires exactly: '+', '.join(sorted(fields)))
    identifier=settings['google_drive_file_id']
    if not isinstance(identifier,str) or not re.fullmatch(r'[A-Za-z0-9_-]+',identifier):
        raise ValueError('download.google_drive_file_id must be a Google Drive file ID')
    if type(settings['chunk_bytes']) is not int or settings['chunk_bytes']<1:
        raise ValueError('download.chunk_bytes must be a positive integer')
    if any(type(settings[key]) is not bool for key in ('resume','progress')):
        raise ValueError('Download resume/progress settings must be boolean')
    return settings


def download_archive(settings, *, repo_root=ROOT):
    repo_root = Path(repo_root).resolve()
    archive = (repo_root/settings['archive_path']).resolve()
    if not archive.is_relative_to(repo_root):
        raise ValueError('Download archive must remain under the repository root')
    if not archive.exists():
        print(f'Downloading raw-data bundle to {archive}', flush=True)
        try:
            downloader = importlib.import_module('gdown')
        except ImportError as exc:
            raise RuntimeError('Install gdown from requirements.txt before downloading data.') from exc
        archive.parent.mkdir(parents=True, exist_ok=True)
        result = downloader.download(id=settings['google_drive_file_id'], output=str(archive),
            quiet=not settings['progress'], resume=settings['resume'])
        if not result or not archive.is_file():
            raise RuntimeError('Google Drive download did not produce the configured archive')
    else:
        print(f'Reusing existing archive: {archive}', flush=True)
    if not zipfile.is_zipfile(archive):
        raise ValueError(f'Archive is not a complete ZIP: {archive}')
    return archive


def acquire_bundle(cfg,*,repo_root=ROOT):
    settings=bundle_settings(cfg)
    repo_root=Path(repo_root).resolve()
    def configured_path(value):
        if not isinstance(value,str) or not value.strip():raise ValueError('Download paths must be nonempty strings')
        path=(repo_root/value).resolve()
        if not path.is_relative_to(repo_root):raise ValueError('Download paths must remain under the repository root')
        return path
    configured_path(settings['archive_path'])
    destination=configured_path(settings['extraction_root'])
    roots=settings['allowed_roots']
    if (not isinstance(roots,list) or not roots or
            any(not isinstance(value,str) or not value.strip() for value in roots)):
        raise ValueError('download.allowed_roots must contain nonempty paths')
    allowed=[configured_path(str(Path(settings['extraction_root'])/root)) for root in roots]
    if any(path==destination or not path.is_relative_to(destination) for path in allowed):
        raise ValueError('Allowed archive roots must be strict children of extraction_root')
    archive=download_archive(settings,repo_root=repo_root)
    def progress(values,description):
        print(description,flush=True)
        return tqdm(values,desc=description,unit='file',disable=not settings['progress'])
    chunk=settings['chunk_bytes'];extracted=reused=0
    with zipfile.ZipFile(archive) as bundle:
        planned={}
        for member in progress(bundle.infolist(),'Validate raw archive paths'):
            name=member.filename.replace('\\','/');parts=Path(name).parts
            mode=member.external_attr>>16
            if (name.startswith('/') or PureWindowsPath(name).drive or '..' in parts
                    or stat.S_ISLNK(mode) or stat.S_IFMT(mode) not in (0,stat.S_IFREG,stat.S_IFDIR)):
                raise ValueError(f'Unsafe ZIP member: {member.filename}')
            lexical=destination/name;target=lexical.resolve()
            if (target==archive or not any(target.is_relative_to(root) for root in allowed)
                    or any(path.is_symlink() for path in (lexical,*lexical.parents))):
                raise ValueError(f'ZIP member escapes configured data roots: {member.filename}')
            key=os.path.normcase(str(target))
            if key in planned:raise ValueError(f'Duplicate ZIP destination: {member.filename}')
            planned[key]=(member,target)
        if not planned:raise ValueError('The data archive is empty')
        for member,target in progress(planned.values(),'Check archive collisions'):
            for parent in target.parents:
                entry=planned.get(os.path.normcase(str(parent)))
                if parent.is_file() or entry is not None and not entry[0].is_dir():
                    raise ValueError(f'Archive file collides with a directory: {target}')
            if target.exists():
                if member.is_dir() and target.is_dir():continue
                if member.is_dir() or not target.is_file() or target.stat().st_size!=member.file_size:
                    raise FileExistsError(f'Refusing to overwrite existing data: {target}')
                with bundle.open(member) as source,target.open('rb') as existing:
                    while True:
                        block=source.read(chunk)
                        if block!=existing.read(len(block)):
                            raise FileExistsError(f'Existing data differs from archive: {target}')
                        if not block:break
        for member,target in progress(planned.values(),'Extract raw-data bundle'):
            if member.is_dir():target.mkdir(parents=True,exist_ok=True);continue
            if target.exists():reused+=1;continue
            target.parent.mkdir(parents=True,exist_ok=True);temporary=None
            try:
                with bundle.open(member) as source,NamedTemporaryFile(dir=target.parent,suffix='.extracting',delete=False) as output:
                    temporary=Path(output.name)
                    for block in iter(lambda:source.read(chunk),b''):output.write(block)
                # Atomic no-overwrite publication, including concurrent changes.
                target.hardlink_to(temporary);extracted+=1
            finally:
                if temporary is not None:temporary.unlink(missing_ok=True)
    print(f'Raw data ready: {destination}; extracted={extracted}, identical existing files={reused}',flush=True)
    return {'archive':str(archive),'extraction_root':str(destination),'extracted':extracted,'reused':reused}
