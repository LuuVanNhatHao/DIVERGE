"""Display completed epoch validation reports from the study history."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def study_runs(config):
    from diverge import protocol
    from diverge.records import project_path, read_yaml, regular_path

    path = regular_path(project_path(config), ROOT)
    settings = read_yaml(path)
    if 'external' in settings:
        from diverge import external

        spec, _, base = external.load(path)
        dataset = base['data']['dataset']
        return [(dataset, protocol.root(spec)/dataset/'runs', base['data']['labels'])]
    spec = protocol.load(path)
    return [(dataset, protocol.root(spec)/dataset/'runs',
             protocol.model_context(spec, dataset)[1]['data']['labels']) for dataset in spec['datasets']]


def new_epochs(runs, seen):
    from diverge.records import regular_path

    updates = []
    for dataset, directory, labels in runs:
        for history in directory.glob('*/stages/*/history.json'):
            stamp, last_epoch = seen.get(history, (None, 0))
            try:
                stat = history.stat()
                current = (stat.st_mtime_ns, stat.st_size)
                if stamp == current:
                    continue
                records = json.loads(regular_path(history, directory).read_text(encoding='utf-8'))
            except FileNotFoundError:
                continue
            for entry in records:
                if entry['epoch'] > last_epoch:
                    updates.append((stat.st_mtime_ns, history, entry['epoch'], dataset, labels, entry))
            last_epoch = max([last_epoch, *(entry['epoch'] for entry in records)])
            seen[history] = (current, last_epoch)
    return sorted(updates, key=lambda item: item[:3])


def format_report(dataset, history, labels, entry):
    metrics = entry['views']['clean']
    title = (f'{dataset} | {history.parents[2].name} | {history.parent.name} epoch {entry["epoch"]} '
             f'| validation clean | threshold={entry["threshold"]:.4f}')
    width = max(map(len, [*labels, 'weighted avg']))
    lines = [title, f'{"":>{width}}  {"precision":>9}  {"recall":>9}  {"f1-score":>9}  {"support":>7}']
    for label in labels:
        lines.append(f'{label:>{width}}  {metrics[label+"_precision"]:>9.4f}  '
                     f'{metrics[label+"_recall"]:>9.4f}  {metrics[label+"_f1_score"]:>9.4f}  '
                     f'{metrics[label+"_support"]:>7.0f}')
    samples = metrics['samples']
    lines.append(f'{"accuracy":>{width}}  {"":>9}  {"":>9}  {metrics["accuracy"]:>9.4f}  {samples:>7}')
    for prefix in ('macro', 'weighted'):
        lines.append(f'{prefix+" avg":>{width}}  {metrics[prefix+"_precision"]:>9.4f}  '
                     f'{metrics[prefix+"_recall"]:>9.4f}  {metrics[prefix+"_f1"]:>9.4f}  {samples:>7}')
    if 'stress' in entry['views']:
        lines.append(f'Stress Macro-F1 {entry["views"]["stress"]["macro_f1"]:.4f} '
                     f'| Selection Macro-F1 {entry["mean_macro_f1"]:.4f}')
    return '\n'.join(lines)


def show(updates):
    for _, history, _, dataset, labels, entry in updates:
        print(format_report(dataset, history, labels, entry), end='\n\n', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file', help='DIVERGE study or external benchmark YAML')
    parser.add_argument('--once', action='store_true', help='Show the latest recorded epoch and exit')
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT/'src'))
    runs = study_runs(args.yaml_file)
    seen = {}
    try:
        updates = new_epochs(runs, seen)
        if updates:
            show(updates[-1:])
        else:
            print('No completed validation epochs recorded yet.', flush=True)
        if not args.once:
            print('Watching validation history. Press Ctrl+C to end the monitor.', flush=True)
            while True:
                time.sleep(5)
                show(new_epochs(runs, seen))
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
