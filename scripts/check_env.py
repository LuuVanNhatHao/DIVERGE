"""Usage: python scripts/check_env.py config/mirage_news.yaml; never downloads models."""
from __future__ import annotations

import importlib
import importlib.metadata
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bmrga.utils.config import read_config, num_workers, path_of
from bmrga.utils.runtime import init_runtime


# Compatibility reexports preserve callers of the former script helpers.
from bmrga.utils.environment import IMPORT_NAMES,verify_requirements,inspect_environment


def main(config_path: str) -> int:
    cfg = read_config(config_path)
    problems = []
    try:
        init_runtime(cfg, 'ENVIRONMENT_CHECK')
    except (ValueError, RuntimeError, OSError) as exc:
        message = f'Runtime initialization failed: {type(exc).__name__}: {exc}'
        logging.error(message)
        problems.append(message)
    result=inspect_environment(cfg,probe=True)
    problems.extend(result['problems'])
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
