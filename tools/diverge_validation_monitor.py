"""Read-only sklearn reports from completed saved best development snapshots."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]


class PendingSnapshot(ValueError):
    """A snapshot may still be between CSV and selection-metadata writes."""


def stamp(folder):
    return tuple((folder/name).stat().st_mtime_ns for name in
        ('selected_development.json', 'development_predictions.csv')) + tuple(
            (folder/name).stat().st_size for name in ('selected_development.json', 'development_predictions.csv'))


def render(folder, labels, digits=4):
    """Use stored thresholds and validate coherence before printing any report."""
    import numpy as np
    from bmrga.engine.metrics import report_and_metrics
    folder = Path(folder); before = stamp(folder)
    meta_bytes = (folder/'selected_development.json').read_bytes()
    csv_bytes = (folder/'development_predictions.csv').read_bytes()
    if stamp(folder) != before: raise PendingSnapshot('Snapshot is being updated')
    try:
        meta = json.loads(meta_bytes)
        rows = list(csv.DictReader(io.StringIO(csv_bytes.decode('utf-8-sig'), newline='')))
        threshold = float(meta['threshold']); epoch = int(meta['epoch'])
        if not rows or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise PendingSnapshot('Empty/incomplete development snapshot')
        if {r['role'] for r in rows} != {'development'} or {r['view'] for r in rows} != {'clean', 'stress'}:
            raise PendingSnapshot('Expected paired clean/stress development selection records')
        if any(not math.isclose(float(r['threshold']), threshold, rel_tol=0, abs_tol=1e-12) for r in rows):
            raise PendingSnapshot('CSV and selected threshold differ during update')
        tables = []; identities = {}; scores = []
        for view in ('clean', 'stress'):
            selected = [r for r in rows if r['view'] == view]
            expected = meta['score']['views'][view]
            if len(selected) != expected['samples']:
                raise PendingSnapshot('CSV sample count differs from selected-epoch metadata')
            ids = {r['id']: int(r['target']) for r in selected}
            if len(ids) != len(selected): raise PendingSnapshot('Duplicate sample ID within view')
            identities[view] = ids
            truth = np.asarray([int(r['target']) for r in selected], dtype=np.int64)
            probabilities = np.asarray([[float(r['prob_0']), float(r['prob_1'])] for r in selected])
            predicted, report, metrics, _ = report_and_metrics(truth, probabilities, labels, threshold, digits)
            if predicted.tolist() != [int(r['prediction']) for r in selected]:
                raise PendingSnapshot('Saved predictions differ from their saved threshold')
            if (metrics['samples'] != expected['samples']
                    or not math.isclose(metrics['macro_f1'], expected['macro_f1'], rel_tol=0, abs_tol=1e-12)):
                raise PendingSnapshot('CSV and selected-epoch metrics are not yet coherent')
            scores.append(metrics['macro_f1'])
            tables.append(f'=== {view} | samples={len(selected)} | threshold={threshold:.8f} ===\n{report}')
        if identities['clean'] != identities['stress']:
            raise PendingSnapshot('Clean/stress views must refer to the same sample IDs and targets')
        if not math.isclose(sum(scores)/2, meta['score']['mean_macro_f1'], rel_tol=0, abs_tol=1e-12):
            raise PendingSnapshot('Selected mean macro-F1 differs from saved views')
    except (KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError, csv.Error) as error:
        raise PendingSnapshot('Snapshot write is incomplete: '+str(error)) from error
    if stamp(folder) != before or (folder/'selected_development.json').read_bytes() != meta_bytes:
        raise PendingSnapshot('Snapshot changed while its report was being generated')
    run = folder.parent.parent.name; stage = folder.name
    title = f'[{run} | {stage} | selected epoch={epoch}] development selection (held-out train)'
    signature = hashlib.sha256(meta_bytes+b'\0'+csv_bytes).hexdigest()
    return title+'\n'+'\n'.join(tables), signature


def poll(root, registration, seen, waiting, *, digits=4, emit=print):
    count = 0; root = Path(root)
    for item in registration['runs']:
        for stage in ('base', 'evidence', 'joint'):
            folder = root/'runs'/item['run_id']/'stages'/stage
            try:
                current = stamp(folder)
                if seen.get(str(folder), (None,))[0] == current: continue
                report, signature = render(folder, registration['reference']['data']['labels'], digits)
                if seen.get(str(folder), (None, None))[1] != signature:
                    emit(report); count += 1
                seen[str(folder)] = (current, signature); waiting.pop(str(folder), None)
            except FileNotFoundError:
                continue
            except (PendingSnapshot, ValueError, OverflowError) as error:
                # Read-only observer: retry after the trainer finishes publishing
                # the CSV/metadata pair. Never report partial or stale predictions.
                message = str(error)
                if waiting.get(str(folder)) != message:
                    emit(f'Waiting for a coherent saved snapshot: {item["run_id"]}/{stage}: {message}')
                    waiting[str(folder)] = message
    return count


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    from tools.diverge_core.common import project_path, read_yaml, read_sealed
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    job = read_yaml(project_path(parser.parse_args(argv).yaml_file))
    if (set(job) != {'action', 'specification', 'poll_seconds', 'digits'} or job['action'] not in ('watch', 'snapshot')
            or type(job['digits']) is not int or not 0 <= job['digits'] <= 8
            or isinstance(job['poll_seconds'], bool) or not isinstance(job['poll_seconds'], (int, float))
            or not math.isfinite(job['poll_seconds']) or not 1 <= job['poll_seconds'] <= 60):
        raise ValueError('Use an explicit read-only validation monitor YAML')
    if platform.system() != 'Linux': raise RuntimeError('Observe actual training on Vast; local tests use synthetic rows only')
    spec = read_yaml(project_path(job['specification'])); root = project_path(spec['output_root'])/spec['protocol_id']
    intended = (ROOT/'outputs/experiments/mm_health/diverge_v2').resolve()
    if root.resolve() == intended or not root.resolve().is_relative_to(intended): raise ValueError('Expected a registered MM-Health cohort')
    registration = read_sealed(root/'registration.json')
    if registration['specification'] != spec: raise ValueError('Monitor specification differs from the frozen registration')
    print('Read-only sklearn monitor | reports each saved best snapshot | clean/stress separately\n'
          'Development selection uses held-out train. Official validation is evaluated later.\n'
          'No inference, fitting, GPU use or training-state writes. Ctrl+C stops this monitor only.', flush=True)
    seen, waiting = {}, {}
    try:
        while True:
            count = poll(root, registration, seen, waiting, digits=job['digits'], emit=lambda value: print(value, flush=True))
            if job['action'] == 'snapshot':
                if not count: print('No coherent saved best predictions are available yet.', flush=True)
                return 0
            time.sleep(job['poll_seconds'])
    except KeyboardInterrupt:
        print('\nValidation monitor stopped; training continues in its own terminal.', flush=True)
        return 0


if __name__ == '__main__': raise SystemExit(main())
