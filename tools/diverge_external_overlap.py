"""Summarize existing membership findings; never change the dataset or audit gate."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

from tools.diverge_core.common import (file_hash, project_path, read_sealed,
    read_yaml, regular_path, sealed, write_immutable, writer_lock)

SPLITS = {'train', 'validation', 'test'}
SPLIT_ORDER = {'train': 0, 'validation': 1, 'test': 2}
FINDING_COLUMNS = {'kind', 'left_split', 'left_id', 'right_split', 'right_id', 'labels_used'}
PAIR_COLUMNS = ['left_split', 'left_id', 'right_split', 'right_id', 'finding_kinds',
    'same_normalized_text', 'same_decoded_image', 'matching_source_fields', 'classification']


def analyze(root, maximum_examples=8):
    """Read sealed, label-free inventories and findings, without decoding any image."""
    if type(maximum_examples) is not int or not 1 <= maximum_examples <= 8:
        raise ValueError('Use 1-8 compact examples')
    root = Path(root)
    paths = {name: regular_path(root/'membership'/name, root)
        for name in ('audit.json', 'inputs.json', 'overlap.csv')}
    audit, inventory = read_sealed(paths['audit.json']), read_sealed(paths['inputs.json'])
    hashes = {name: file_hash(path) for name, path in paths.items()}
    if (audit.get('kind') != 'mm_health_external_membership_audit'
            or audit['input_records_file_sha256'] != hashes['inputs.json']
            or inventory['roles_sha256'] != audit['roles_sha256']
            or audit['labels_used'] is not False or audit['test_inference_executed'] is not False):
        raise ValueError('Original sealed label-blind audit/inventory binding is required')
    rows = inventory['records']; by_id = {}
    for row in rows:
        key = row['split'], row['id']
        if key in by_id or key[0] not in SPLITS or not isinstance(key[1], str) or not key[1]:
            raise ValueError('Audit inventory requires unique nonempty split/ID keys')
        if any(k in row for k in ('label', 'source_label', 'text', 'normalized_text')):
            raise ValueError('Diagnosis uses the saved label-free digest inventory only')
        by_id[key] = row
    if dict(Counter(r['split'] for r in rows)) != audit['split_counts']:
        raise ValueError('Audit split counts differ from its bound input inventory')
    by_kind = Counter(); by_split = Counter(); pairs = defaultdict(set); findings = 0
    with paths['overlap.csv'].open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != FINDING_COLUMNS:
            if audit['material_overlap_count'] != 0 or list(reader) != [{'status': 'no_overlap_in_declared_checks'}]:
                raise ValueError('Unexpected overlap.csv schema or empty-audit sentinel')
        else:
            for row in reader:
                if set(row) != FINDING_COLUMNS or row['labels_used'].lower() != 'false':
                    raise ValueError('Findings must retain label-blind provenance')
                left, right = (row['left_split'], row['left_id']), (row['right_split'], row['right_id'])
                if left not in by_id or right not in by_id or left[0] == right[0]:
                    raise ValueError('Finding IDs/splits differ from the bound inventory')
                kind = row['kind']
                if kind not in ('text_sha256', 'image_sha256', 'bounded_near_duplicate') and not kind.startswith('source:'):
                    raise ValueError('Unrecognized membership finding kind: '+kind)
                if kind != 'bounded_near_duplicate':
                    if not by_id[left].get(kind) or by_id[left].get(kind) != by_id[right].get(kind):
                        raise ValueError('Exact finding witness differs from the bound inventory')
                pair = tuple(sorted((left, right), key=lambda key: (SPLIT_ORDER[key[0]], key[1])))
                pairs[pair].add(kind); by_kind[kind] += 1
                by_split[' / '.join(key[0] for key in pair)] += 1; findings += 1
    if type(audit['material_overlap_count']) is not int or findings != audit['material_overlap_count']:
        raise ValueError('Finding count differs from the saved audit')
    affected = defaultdict(set); categories = Counter(); pair_splits = Counter(); kinds_per_pair = Counter()
    table = []
    for (left, right), kinds in sorted(pairs.items()):
        a, b = by_id[left], by_id[right]
        text = bool(a.get('text_sha256')) and a.get('text_sha256') == b.get('text_sha256')
        image = bool(a.get('image_sha256')) and a.get('image_sha256') == b.get('image_sha256')
        source = sorted(k for k in a if k.startswith('source:') and a.get(k) and a[k] == b.get(k))
        if text and image: category = 'same_normalized_text_and_decoded_image'
        elif text: category = 'same_normalized_text_only'
        elif image: category = 'same_decoded_image_only'
        elif source: category = 'source_id_only'
        elif 'bounded_near_duplicate' in kinds: category = 'bounded_near_duplicate_only'
        else: raise ValueError('Unexplained finding pair')
        table.append({'left_split': left[0], 'left_id': left[1], 'right_split': right[0], 'right_id': right[1],
            'finding_kinds': sorted(kinds), 'same_normalized_text': text, 'same_decoded_image': image,
            'matching_source_fields': source, 'classification': category})
        affected[left[0]].add(left[1]); affected[right[0]].add(right[1]); categories[category] += 1
        pair_splits[' / '.join((left[0], right[0]))] += 1; kinds_per_pair[len(kinds)] += 1
    # A compact, diverse sample of categories/split pairs; never choose by label or outcome.
    examples = []; seen = set()
    for row in table:
        group = row['classification'], row['left_split'], row['right_split']
        if group not in seen and len(examples) < maximum_examples: examples.append(row); seen.add(group)
    for row in table:
        if len(examples) >= maximum_examples: break
        if row not in examples: examples.append(row)
    report = sealed({'kind': 'mm_health_membership_overlap_diagnosis', 'audit_sha256': audit['sha256'],
        'audit_status': audit['status'], 'input_files_sha256': hashes, 'diagnostic_source_sha256': file_hash(Path(__file__)),
        'finding_rows': findings, 'unique_sample_pairs': len(table), 'findings_by_kind': dict(sorted(by_kind.items())),
        'finding_rows_by_split_pair': dict(sorted(by_split.items())),
        'unique_pairs_by_split_pair': dict(sorted(pair_splits.items())),
        'unique_pairs_by_classification': dict(sorted(categories.items())),
        'distinct_finding_kinds_per_pair': {str(k): v for k, v in sorted(kinds_per_pair.items())},
        'affected_unique_samples_by_split': {s: len(affected[s]) for s in sorted(SPLITS)},
        'cross_role_group_count': audit['cross_role_group_count'], 'source_ids_missing': audit['source_ids_missing'],
        'near_duplicate_candidate_rows_truncated': audit['near_duplicate_candidate_rows_truncated'],
        'validation_test_additional_near_candidate_rows_truncated': audit['validation_test_additional_near_candidate_rows_truncated'],
        'examples': examples, 'labels_used': False, 'test_inference_executed': False,
        'near_similarity_recomputed': False, 'dataset_modified': False, 'audit_gate_modified': False,
        'training_authorized_by_this_report': False, 'diagnosis_does_not_resolve_overlap': True,
        'interpretation': [
            'Finding rows are not distinct samples; multiple checks can identify the same pair.',
            'Text equality uses the saved casefold/whitespace-normalized text digest.',
            'Image equality uses the saved decoded RGB pixel/size digest.',
            'Shared image or text alone does not establish an identical multimodal pair.',
            'Candidate coverage remains bounded. Missing coverage is not evidence of absence.',
            'All original gate failures remain mandatory for reviewed resolution.']})
    return report, table


def export(root, maximum_examples=8):
    report, pairs = analyze(root, maximum_examples)
    folder = Path(root)/'membership_review'/report['sha256']
    write_immutable(folder/'summary.json', report)
    # Derived metadata only. Scientific inputs and original gate receipts are never rewritten.
    buffer = io.StringIO(newline=''); writer = csv.DictWriter(buffer, fieldnames=PAIR_COLUMNS)
    writer.writeheader()
    for row in pairs:
        writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v for k, v in row.items()})
    path = regular_path(folder/'pairs.csv', folder, exists=False)
    path.write_bytes(buffer.getvalue().encode('utf-8'))
    return {**report, 'summary_file': str(folder/'summary.json'), 'pairs_file': str(path)}


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('yaml_file')
    job = read_yaml(project_path(parser.parse_args(argv).yaml_file))
    if set(job) != {'action', 'specification', 'maximum_examples'} or job['action'] != 'diagnose_existing_audit':
        raise ValueError('Use the explicit existing-audit diagnosis YAML')
    if platform.system() != 'Linux': raise RuntimeError('Run real audit diagnosis on Vast; local tests use six metadata records')
    spec = read_yaml(project_path(job['specification']))
    root = project_path(spec['output_root'])/spec['protocol_id']
    intended = (ROOT/'outputs/experiments/mm_health/diverge_v2').resolve()
    if root.resolve() == intended or not root.resolve().is_relative_to(intended):
        raise ValueError('Diagnosis must use a separate existing MM-Health cohort namespace')
    with writer_lock(root): result = export(root, job['maximum_examples'])
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
