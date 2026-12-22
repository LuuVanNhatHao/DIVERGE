"""Score an existing MAMI cohort with the organizers' Task A answers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
import sys


ROOT = Path(__file__).resolve().parents[1]
REQUEST = 'official_test_request.json'
APPROVAL = 'official_test_approval.json'
TEMPLATE = 'approve_official_test.yaml'
EXPORT = 'official_test_export.json'
ACTION = 'approve_mami_official_test'


def registered_cohort(spec, cfg, base):
    from diverge import external, protocol
    from diverge.datasets import mami

    reg = external._registered(spec, cfg, base)
    external._approval(spec, reg, 'training')
    original = external._request(spec, reg, 'access')
    mirror = {'file': mami.MIRROR, 'source': 'pinned_community_mirror', 'sha256': mami.MIRROR_SHA256}
    if original['test_answers'] != mirror:
        raise ValueError('Use the standard MAMI evaluation for a cohort registered with the organizer answer key')
    return protocol.root(spec), reg, original


def answer_request(reg, original, base):
    from diverge.datasets import mami
    from diverge.records import file_hash, sealed

    source = mami.raw_root(base)
    path = source/mami.ANSWER_KEY
    if not path.is_file():
        raise FileNotFoundError(f'Place the organizers\' ref/truth.txt at {path} to score the locked MAMI models')
    return sealed({'registration_sha256': reg['sha256'], 'original_access_request_sha256': original['sha256'],
        'test_answers': mami.gold_artifact(source), 'evaluation_tool_sha256': file_hash(Path(__file__)),
        'test_fitting': False})


def prepare(spec, cfg, base):
    from diverge import external
    from diverge.artifacts import write_approval_yaml
    from diverge.records import write_immutable

    root, reg, original = registered_cohort(spec, cfg, base)
    request = answer_request(reg, original, base)
    if not (root/REQUEST).exists():
        for seed in spec['seeds']:
            folder = external._cohort(spec, seed)
            if any((folder/name).exists() for name in ('test_access.json', 'receipt.json', 'predictions')):
                raise ValueError('Existing MAMI test inference requires its original evaluation record')
    write_immutable(root/REQUEST, request)
    job = write_approval_yaml(root/TEMPLATE, action=ACTION, specification=spec['profile'],
        request_sha256=request['sha256'],
        rationale='Approve the organizer Task A answers for scoring the locked MAMI checkpoints and thresholds.')
    return {'models': reg['final_models'], 'request_sha256': request['sha256'], 'approval_yaml': job,
            'test_answers': request['test_answers'], 'official_test_inference_dispatched': False}


def current_request(root, reg, original, base):
    from diverge.records import read_sealed

    request = read_sealed(root/REQUEST)
    if request != answer_request(reg, original, base):
        raise ValueError('The reviewed MAMI answer key or evaluation source changed')
    return request


def approve(spec, cfg, base, job):
    from diverge.artifacts import approval_details
    from diverge.records import sealed, write_immutable

    root, reg, original = registered_cohort(spec, cfg, base)
    request = current_request(root, reg, original, base)
    details = approval_details(job, 'request_sha256', request['sha256'])
    approval = sealed({'registration_sha256': reg['sha256'], 'request_sha256': request['sha256'],
                       'approved': True, **details})
    write_immutable(root/APPROVAL, approval)
    return {'approval_sha256': approval['sha256'], 'official_test_inference_dispatched': False}


def approved_cohort(spec, cfg, base):
    from diverge.records import read_sealed

    root, reg, original = registered_cohort(spec, cfg, base)
    request = current_request(root, reg, original, base)
    approval = read_sealed(root/APPROVAL)
    if (approval['registration_sha256'] != reg['sha256'] or approval['request_sha256'] != request['sha256']
            or approval['approved'] is not True):
        raise ValueError('Approve the current MAMI organizer answer request before running evaluation')
    return root, reg, original, request, approval


def evaluate(spec, cfg, base):
    from diverge import data, external, training
    from diverge.datasets import mami
    from diverge.datasets.loader import ImageTextDataset
    from diverge.encoders import load_processors
    from diverge.execution import progress
    from diverge.records import read_sealed
    from diverge.runtime import import_deberta

    root, reg, original, request, approval = approved_cohort(spec, cfg, base)
    locks = original['seed_locks']
    for seed in spec['seeds']:
        if external._seed_lock(spec, reg, cfg, base, seed, allow_retired=True) != locks[str(seed)]:
            raise ValueError(f'MAMI seed {seed} differs from the original checkpoint and threshold lock')
    pending = [seed for seed in spec['seeds'] if not (external._cohort(spec, seed)/'receipt.json').is_file()]
    if pending:
        rows, signatures = external._source_inventory(cfg, base)
        membership = read_sealed(root/'membership.json')
        if signatures != membership['records'] or external._inputs(base) != reg['annotations']:
            raise ValueError('MAMI image or transcription membership changed after training')
        test = mami.test_labels(mami.raw_root(base), rows['test'], request['test_answers'])
        import_deberta()
        tokenizer, processor = load_processors(base)
        role = ImageTextDataset.from_reviewed_rows(base, 'test', test, tokenizer, processor)
        test_signatures = [row for row in signatures if row['split'] == 'test']
        role.group_by_id = data.exact_groups(test_signatures)
        role.registered_image_hashes = {row['id']: row['image_sha256'] for row in test_signatures}
        for seed in progress(pending, base, desc='MAMI official test', unit='seed'):
            external._evaluate_seed(spec, reg, cfg, base, seed, role, locks[str(seed)], approval)
    result, rows, receipts = verified_scores(spec, reg, original, request, approval)
    if (root/EXPORT).exists():
        result = verified_archive(root, result)
    else:
        result = export_report(spec, root, reg, request, result, rows, receipts)
    for seed, proof in zip(spec['seeds'], receipts, strict=True):
        training.retire_seed(spec, reg, external.DATASET, cfg, base, seed, proof)
    return result


def verified_scores(spec, reg, original, request, approval):
    from diverge import external
    from diverge.artifacts import receipt
    from diverge.datasets import mami
    from diverge.records import read_sealed

    expected = {(arm, name) for arm, names in external.READOUTS.items() for name in names}
    scores, receipts = [], []
    for seed in spec['seeds']:
        folder = external._cohort(spec, seed)
        lock = original['seed_locks'][str(seed)]
        proof = receipt(folder, reg)
        access = read_sealed(folder/'test_access.json')
        if (proof['locked_seed'] != lock or proof['approval_sha256'] != approval['sha256']
                or proof['test_fitting'] is not False or proof['all_seed_jobs_complete'] is not True
                or proof['results_only_export_verified'] is not True
                or access['registration_sha256'] != reg['sha256'] or access['locked_seed'] != lock
                or access['approval_sha256'] != approval['sha256'] or access['test_fitting'] is not False
                or len(proof['scores']) != len(expected)
                or {(row['arm'], row['readout']) for row in proof['scores']} != expected
                or any(row['seed'] != seed or row['samples'] != mami.COUNTS['test'] for row in proof['scores'])):
            raise ValueError(f'MAMI seed {seed} is missing approved official-test coverage')
        scores.extend(proof['scores'])
        receipts.append(proof)
    unqualified = sum(lock['unqualified_references_preserved'] for lock in original['seed_locks'].values())
    return {'official_test_models': reg['final_models'], 'test_samples_per_model': mami.COUNTS['test'],
            'test_answer_source': request['test_answers'], 'evaluation_request_sha256': request['sha256'],
            'test_fitting': False, 'unqualified_references_preserved': unqualified,
            'REMOTE_EXECUTION_COMPLETE': True, 'REMOTE_EXPERIMENT_VERIFIED': unqualified == 0}, scores, receipts


def export_report(spec, root, reg, request, verification, rows, receipts):
    from diverge import external
    from diverge.artifacts import write_results_zip
    from diverge.core.provenance import write_csv
    from diverge.metrics import formatted_percent
    from diverge.records import file_hash, sealed, write_immutable

    by_key = {(row['seed'], row['arm'], row['readout']): row for row in rows}
    comparisons = [(arm, name) for arm, names in external.READOUTS.items() for name in names]
    native, pairs = [], []
    measures = ('macro_f1', 'roc_auc', 'accuracy')
    for arm, readout in comparisons:
        group = [by_key[seed, arm, readout] for seed in spec['seeds']]
        native.append({'arm': arm, 'readout': readout,
            **{metric+'_'+stat: fn(row[metric] for row in group) for metric in measures
               for stat, fn in (('mean', mean), ('sd', stdev))}})
        if (arm, readout) != ('PR', 'native'):
            deltas = [by_key[seed, 'PR', 'native']['macro_f1']-by_key[seed, arm, readout]['macro_f1']
                      for seed in spec['seeds']]
            pairs.append({'comparison': f'PR/native minus {arm}/{readout}', 'paired_seeds': spec['seeds'],
                'macro_f1_mean_delta': mean(deltas), 'macro_f1_delta_sd': stdev(deltas),
                'per_seed_delta': deltas, 'scope': 'descriptive_external_comparison'})
    target = root/'report'
    write_csv(target/'metrics.csv', rows)
    write_csv(target/'summary.csv', native)
    write_csv(target/'paired_macro_f1.csv', pairs)
    lines = ['# MAMI Task A', '', f'Official test results across {len(spec["seeds"])} paired seeds.', '',
             '| Arm | Readout | Macro-F1 | AUROC | Accuracy |', '| --- | --- | ---: | ---: | ---: |']
    for row in native:
        values = [formatted_percent(row[metric+'_mean'])+' ± '+formatted_percent(row[metric+'_sd']) for metric in measures]
        lines.append('| '+' | '.join([row['arm'], row['readout'], *values])+' |')
    (target/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    summary = sealed({'registration_sha256': reg['sha256'], 'scope': spec['scope'],
                      'scores': native, 'paired': pairs, **verification})
    write_immutable(target/'summary.json', summary)
    files = [target/name for name in ('metrics.csv', 'summary.csv', 'paired_macro_f1.csv', 'report.md', 'summary.json')]
    files += [root/name for name in ('registration.json', 'access_request.json', 'training_approval.json',
                                    'membership.json', 'train_roles.json', REQUEST, APPROVAL)]
    if (root/'access_approval.json').is_file():
        files.append(root/'access_approval.json')
    for seed, proof in zip(spec['seeds'], receipts, strict=True):
        folder = external._cohort(spec, seed)
        files.append(folder/'receipt.json')
        files.extend(folder/name for name in proof['files'] if name != 'results_only.zip')
    archive = root/'exports/mami_task_a_results_only.zip'
    write_results_zip(archive, {path: path.relative_to(root).as_posix() for path in files}, root)
    proof = sealed({'report_sha256': summary['sha256'], 'request_sha256': request['sha256'],
                    'archive': archive.relative_to(root).as_posix(), 'zip_sha256': file_hash(archive)})
    write_immutable(root/EXPORT, proof)
    return verified_archive(root, verification)


def verified_archive(root, verification):
    from diverge.records import file_hash, read_sealed, regular_path

    proof = read_sealed(root/EXPORT)
    summary = read_sealed(root/'report'/'summary.json')
    archive = regular_path(root/proof['archive'], root)
    if (proof['request_sha256'] != verification['evaluation_request_sha256']
            or summary['sha256'] != proof['report_sha256'] or file_hash(archive) != proof['zip_sha256']):
        raise ValueError('The MAMI results archive differs from its verified export')
    return {**verification, 'results_zip': str(archive), 'zip_sha256': proof['zip_sha256'],
            'report_sha256': proof['report_sha256'], 'checkpoints_included': False}


def verify(spec, cfg, base):
    root, reg, original, request, approval = approved_cohort(spec, cfg, base)
    result, _, _ = verified_scores(spec, reg, original, request, approval)
    return verified_archive(root, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('yaml_file', help='MAMI profile or generated official-test approval YAML')
    parser.add_argument('action', nargs='?', choices=('prepare', 'evaluate', 'verify'))
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT/'src'))

    from diverge import external, protocol
    from diverge.records import project_path, read_yaml, regular_path, writer_lock
    from diverge.runtime import remote_only

    remote_only()
    if args.action:
        path = args.yaml_file
    else:
        job = read_yaml(regular_path(project_path(args.yaml_file), ROOT))
        path = job.get('specification')
        if job.get('action') != ACTION or not isinstance(path, str) or not path.strip():
            parser.error('Use the generated official-test approval YAML or specify an action')
    values = external.load(path)
    with writer_lock(protocol.root(values[0])):
        if args.action:
            dispatch = {'prepare': prepare, 'evaluate': evaluate, 'verify': verify}
            result = dispatch[args.action](*values)
        else:
            result = approve(*values, job)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
