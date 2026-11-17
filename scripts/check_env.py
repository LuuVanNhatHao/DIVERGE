"""Usage: python scripts/check_env.py config/mirage_news.yaml; never downloads models."""
from __future__ import annotations

import importlib
import importlib.metadata
import logging
import sys
from pathlib import Path

from packaging.requirements import Requirement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bmrga.utils.config import read_config, num_workers, path_of
from bmrga.utils.runtime import init_runtime, progress, validate_hardware


IMPORT_NAMES = {'scikit-learn': 'sklearn', 'pillow': 'PIL', 'pyyaml': 'yaml',
                'protobuf': 'google.protobuf'}


def verify_requirements(cfg: dict) -> list[str]:
    """Check every declared specifier and optional imports, retaining all failures."""
    filename = path_of(cfg['environment']['requirements_file'])
    if not filename.is_file():
        raise FileNotFoundError(f'Missing configured dependency requirements: {filename}')
    requirements = []
    for line_number, line in enumerate(filename.read_text(encoding='utf8').splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        try:
            requirement = Requirement(stripped)
        except ValueError as exc:
            raise ValueError(f'Invalid dependency specification at {filename}:{line_number}: {stripped}') from exc
        if requirement.marker is None or requirement.marker.evaluate():
            requirements.append(requirement)
    problems = []
    logging.info('Checking installed versions against %s; no installation is performed', filename)
    for requirement in progress(requirements, cfg, desc='Verify requirement versions', unit='package'):
        try:
            version = importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError:
            message = f'{requirement.name}: missing (requires {requirement.specifier})'
            logging.error(message)
            problems.append(message)
            continue
        if version not in requirement.specifier:
            message = f'{requirement.name}: installed {version}, requires {requirement.specifier}'
            logging.error(message)
            problems.append(message)
        else:
            logging.info('%s: %s satisfies %s', requirement.name, version, requirement.specifier)
        if cfg['environment']['check_imports']:
            module_name = IMPORT_NAMES.get(requirement.name.lower(), requirement.name.replace('-', '_'))
            try:
                importlib.import_module(module_name)
            except (ImportError, OSError, RuntimeError) as exc:
                message = f'{requirement.name}: import {module_name} failed: {type(exc).__name__}: {exc}'
                logging.error(message)
                problems.append(message)
    if cfg['environment']['check_imports']:
        try:
            transformers = importlib.import_module('transformers')
            for name in ('AutoModel', 'AutoTokenizer', 'AutoImageProcessor'):
                getattr(transformers, name)
                logging.info('Transformers API symbol available: %s', name)
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            message = f'Transformers Auto API import failed: {type(exc).__name__}: {exc}'
            logging.error(message)
            problems.append(message)
    else:
        logging.info('Import probes disabled in YAML; only installed version metadata was checked')
    return problems


def main(config_path: str) -> int:
    cfg = read_config(config_path)
    problems = []
    try:
        init_runtime(cfg, 'ENVIRONMENT_CHECK')
    except (ValueError, RuntimeError, OSError) as exc:
        message = f'Runtime initialization failed: {type(exc).__name__}: {exc}'
        logging.error(message)
        problems.append(message)
    try:
        problems.extend(verify_requirements(cfg))
    except (ValueError, OSError) as exc:
        message = f'Dependency verification failed: {type(exc).__name__}: {exc}'
        logging.error(message)
        problems.append(message)
    # GPU checks still run when package versions fail, so one diagnostic exposes both.
    try:
        hardware = validate_hardware(cfg)
        logging.info('Hardware check result: %s', hardware)
    except (ValueError, RuntimeError, OSError) as exc:
        message = f'Hardware verification failed: {type(exc).__name__}: {exc}'
        logging.error(message)
        problems.append(message)
    logging.info('Configured DataLoader workers=%d | raw directory=%s', num_workers(cfg), path_of(cfg['data']['raw_dir']))
    logging.info('Configured pretrained IDs: text=%s | vision=%s; no model or processor was downloaded/loaded',
                 cfg['model']['text_id'], cfg['model']['vision_id'])
    if problems:
        logging.error('Environment check FAILED with %d problem(s). No deployment readiness is claimed.', len(problems))
        for problem in problems:
            logging.error('  %s', problem)
        return 1
    logging.info('Dependency/import and minimal hardware checks passed. Pretrained encoder execution, full GPU capacity and benchmark performance remain separate validation steps.')
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python scripts/check_env.py config/<dataset>.yaml')
    raise SystemExit(main(sys.argv[1]))
