"""Startup checks for the current Vast/Python environment; never installs packages."""
from __future__ import annotations

import importlib
import importlib.metadata
import logging
import copy
import hashlib

import torch

from packaging.requirements import Requirement

from .config import path_of
from .runtime import progress,resolve_device,resolve_precision,validate_hardware


IMPORT_NAMES={'scikit-learn':'sklearn','pillow':'PIL','pyyaml':'yaml',
              'protobuf':'google.protobuf'}

_PREFLIGHT_CACHE={}


def clear_preflight_cache() -> None:
    """Explicitly invalidate successful in-process checks, e.g. in isolation tests."""
    _PREFLIGHT_CACHE.clear()


def _preflight_key(cfg):
    path=path_of(cfg['environment']['requirements_file'])
    if not path.is_file():
        return None  # The normal verifier reports the missing configured file.
    stat=path.stat()
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    device=resolve_device(cfg)
    index=(device.index if device.index is not None else torch.cuda.current_device()) if device.type=='cuda' else None
    settings=cfg['environment']
    return (str(path),stat.st_mtime_ns,digest,str(torch.__version__),str(torch.version.cuda),
            str(device),index,resolve_precision(cfg['training']['precision'],device),
            settings['check_imports'],settings.get('require_cuda',False),
            settings.get('probe_on_start',True),settings['cuda_probe_size'],
            cfg.get('model',{}).get('text_tokenizer_use_fast',False))


def verify_tokenizer_dependencies(cfg: dict) -> list[str]:
    """Exercise generated protobuf code used by DeBERTa's fast conversion.

    Importing sentencepiece or google.protobuf alone does not load the generated
    schema. Its runtime guard can therefore fail despite valid package versions.
    This probe uses only installed modules and a tiny in-memory message.
    """
    if not cfg['environment']['check_imports']:
        return []

    def sentencepiece_schema():
        return importlib.import_module('sentencepiece.sentencepiece_model_pb2')

    def converter_schema():
        converter=importlib.import_module('transformers.convert_slow_tokenizer')
        return converter.import_protobuf()

    probes=[('SentencePiece generated protobuf',sentencepiece_schema)]
    if cfg.get('model',{}).get('text_tokenizer_use_fast',False):
        probes.append(('Transformers fast-tokenizer converter',converter_schema))
    problems=[]
    for name,load_schema in progress(probes,cfg,desc='Verify tokenizer dependencies',unit='probe'):
        try:
            schema=load_schema()
            if schema.DESCRIPTOR.name!='sentencepiece_model.proto':
                raise ValueError(f'Unexpected SentencePiece schema: {schema.DESCRIPTOR.name!r}')
            message=schema.ModelProto()
            message.trainer_spec.vocab_size=1
            message.pieces.add(piece='bmrga',score=0.0)
            serialized=message.SerializeToString(deterministic=True)
            restored=schema.ModelProto()
            restored.ParseFromString(serialized)
            if (restored.trainer_spec.vocab_size!=1 or len(restored.pieces)!=1
                    or restored.pieces[0].piece!='bmrga'
                    or restored.SerializeToString(deterministic=True)!=serialized):
                raise ValueError('SentencePiece protobuf message failed serialization roundtrip')
        except Exception as exc:
            # This narrow third-party boundary also captures protobuf VersionError,
            # which inherits Exception directly and has no API on older runtimes.
            # Preserve its concrete diagnostics and fail preflight; never fall back.
            message=f'{name} failed: {type(exc).__name__}: {exc}'
            logging.error(message);problems.append(message)
            break  # The converter depends on the same generated schema.
        logging.info('%s: generated schema import and message roundtrip passed',name)
    return problems


def verify_requirements(cfg: dict) -> list[str]:
    """Inspect every declared package, preserving all concrete failures."""
    filename=path_of(cfg['environment']['requirements_file'])
    if not filename.is_file():
        raise FileNotFoundError(f'Missing configured dependency requirements: {filename}')
    requirements=[]
    for number,line in enumerate(filename.read_text(encoding='utf8').splitlines(),1):
        stripped=line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        try:
            requirement=Requirement(stripped)
        except ValueError as exc:
            raise ValueError(f'Invalid dependency specification at {filename}:{number}: {stripped}') from exc
        if requirement.marker is None or requirement.marker.evaluate():
            requirements.append(requirement)
    problems=[]
    logging.info('Checking packages in the existing Python environment against %s; no installation is performed',filename)
    for requirement in progress(requirements,cfg,desc='Verify requirement versions',unit='package'):
        try:
            version=importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError:
            message=f'{requirement.name}: missing (requires {requirement.specifier})'
            logging.error(message);problems.append(message)
            continue
        if version not in requirement.specifier:
            message=f'{requirement.name}: installed {version}, requires {requirement.specifier}'
            logging.error(message);problems.append(message)
        else:
            logging.info('%s: %s satisfies %s',requirement.name,version,requirement.specifier)
        if cfg['environment']['check_imports']:
            module_name=IMPORT_NAMES.get(requirement.name.lower(),requirement.name.replace('-','_'))
            try:
                importlib.import_module(module_name)
            except (ImportError,OSError,RuntimeError) as exc:
                message=f'{requirement.name}: import {module_name} failed: {type(exc).__name__}: {exc}'
                logging.error(message);problems.append(message)
    if cfg['environment']['check_imports']:
        try:
            transformers=importlib.import_module('transformers')
            for name in ('AutoModel','AutoTokenizer','AutoImageProcessor'):
                getattr(transformers,name)
                logging.info('Transformers API symbol available: %s',name)
        except (ImportError,AttributeError,OSError,RuntimeError) as exc:
            message=f'Transformers Auto API import failed: {type(exc).__name__}: {exc}'
            logging.error(message);problems.append(message)
        problems.extend(verify_tokenizer_dependencies(cfg))
    else:
        logging.info('Import probes disabled in YAML; installed package versions are still checked')
    return problems


def inspect_environment(cfg: dict, *, probe: bool=True) -> dict:
    """Aggregate package and selected-device problems in one diagnostic."""
    problems=[]
    hardware=None
    try:
        problems.extend(verify_requirements(cfg))
    except (ValueError,OSError) as exc:
        message=f'Dependency verification failed: {type(exc).__name__}: {exc}'
        logging.error(message);problems.append(message)
    try:
        device=resolve_device(cfg)
        if cfg['environment'].get('require_cuda',False) and device.type!='cuda':
            raise RuntimeError('CUDA is required for this run, but the current PyTorch/driver cannot select it. Use the CUDA-enabled PyTorch already provided by the Vast image, or install a compatible CUDA wheel in the current Python environment.')
        if probe:
            hardware=validate_hardware(cfg,device)
        else:
            hardware={'device':str(device),'encoder_precision':resolve_precision(cfg['training']['precision'],device),
                      'geometry_precision':'fp32','cuda_probe':'not_run'}
            logging.info('Startup CUDA kernel probe disabled; selected device=%s, encoder precision=%s',device,hardware['encoder_precision'])
        logging.info('Hardware check result: %s',hardware)
    except (ValueError,RuntimeError,OSError) as exc:
        message=f'Hardware verification failed: {type(exc).__name__}: {exc}'
        logging.error(message);problems.append(message)
    return {'problems':problems,'hardware':hardware}


def preflight(cfg: dict) -> dict:
    """Run automatically before model/data loading; check_env remains optional."""
    if not cfg['environment'].get('check_on_start',True):
        logging.warning('Startup dependency/hardware preflight explicitly disabled in YAML; no compatibility certification is made')
        return {'checked':False,'problems':[],'hardware':None}
    # Successful checks can be shared by prepare/train/evaluate in one process.
    # Requirements content and resolved hardware/precision form the cache key;
    # failed checks never populate it, and package installation is never done here.
    try:
        key=_preflight_key(cfg)
    except (ValueError,RuntimeError,OSError) as exc:
        logging.debug('Startup cache unavailable (%s); running full package/hardware diagnosis',exc)
        key=None
    if key is not None and key in _PREFLIGHT_CACHE:
        logging.info('Reusing successful startup checks for unchanged packages/device/precision in this process')
        return {'checked':True,'cached':True,**copy.deepcopy(_PREFLIGHT_CACHE[key])}
    result=inspect_environment(cfg,probe=cfg['environment'].get('probe_on_start',True))
    if result['problems']:
        details='\n'.join(f'  - {problem}' for problem in result['problems'])
        raise RuntimeError('Startup checks failed before dataset/model loading:\n'+details+
            '\nFix the listed packages or CUDA wheel in the existing Vast Python environment. '
            'A virtual environment is not required; nothing was installed or replaced automatically.')
    logging.info('Automatic startup checks passed in the existing Python environment')
    if key is not None:
        _PREFLIGHT_CACHE[key]=copy.deepcopy(result)
    return {'checked':True,'cached':False,**result}
