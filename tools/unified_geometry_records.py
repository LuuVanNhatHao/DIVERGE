"""Canonical same-checkpoint records for the E1 and E3 geometry reports."""

from collections import defaultdict
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from diverge import dose, metrics, panels, rank_geometry, rank_reporting
from diverge.core.canonical import parity
from diverge.model import primary_policies
from diverge.records import digest


RANKS = ('G0', 'G1', 'G2')
GEOMETRY = ('base', 'full', 'rank1', 'affine')
OVERALL = ('full', 'affine', 'scalar', 'gate', 'fixed', 'none')
READOUTS = (*GEOMETRY, 'scalar', 'gate', 'fixed', 'none')
SCORES = ('prob_1', 'logit_0', 'logit_1', 'centered_logit_delta_l2')
IDENTITY = ('role', 'view', 'id', 'group_id', 'target', 'input_sha256')


def policies(steps):
    principal = primary_policies()
    return {'base': {'readout': 'base'}, 'full': {**principal['pr'], 'steps': steps},
            'rank1': {**principal['pr'], 'steps': steps, 'constraint': 'initial_principal_eigenvector'},
            'affine': {**principal['affine'], 'steps': steps},
            'scalar': principal['scalar'], 'gate': principal['gate'],
            'fixed': {**principal['fixed'], 'steps': steps},
            'none': {**principal['pr'], 'transfer': 'none', 'steps': steps}}


def write_records(path, rows, unit, reg, *, expected_role=None, expected_count=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from diverge.records import regular_path

    validate_records(rows, unit, reg, expected_role=expected_role, expected_count=expected_count)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    regular_path(path, path.parent, exists=False)
    if path.exists():
        if pq.read_table(path).to_pylist() != rows:
            raise ValueError('Canonical prediction export is immutable for this checkpoint and protocol')
        return
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
        pq.write_table(pa.Table.from_pylist(rows), temporary, compression='zstd')
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class SharedReadouts:
    """Compute each native policy once and expose explicit validation-only amplitudes."""

    def __init__(self, panel, model, runtime, device, heads, *, steps, tolerance, numerical, panel_seed, threshold=.5):
        self.model, self.panel, self.runtime, self.device, self.heads = model, panel, runtime, device, heads
        self.policies = policies(steps)
        self.geometry, self.cases = rank_geometry.readouts(panel, model, runtime, device, steps=steps,
            tolerance=tolerance, box_tolerance=model.cfg['reference']['box_tolerance'],
            numerical=numerical, panel_seed=panel_seed, replay_native=True)
        self.rows = self.geometry.rows
        self.cache = {(name, 1.): self.geometry.render(name) for name in GEOMETRY}
        for name in OVERALL:
            if name not in GEOMETRY:
                self.cache[name, 1.], _ = panels.predict(panel, model, runtime, device, self.policies[name],
                    head=heads.get(self.policies[name]['readout']))
        for name, values in self.cache.items():
            self._check_inputs(values, name)
        native = self.geometry.render('native_replay')
        decisions = lambda rows: [{**r, 'threshold': threshold, 'prediction': int(r['prob_1'] >= threshold)} for r in rows]
        check = parity(decisions(native), decisions(self.cache['full', 1.]),
                       model.cfg['checks']['parity'], precision=runtime['training']['precision'])
        if check['status'] != 'passed':
            raise ValueError('The unified Full readout differs from the native PR checkpoint')
        self.native_parity = check

    def transfer_cases(self, amount, panel_seed):
        from diverge.core.loss import unchanged_eval
        from diverge.core.reference import numpy_problem
        from diverge.model import evaluate_encoded

        selected = set(sorted(range(len(self.rows)), key=lambda i: digest([panel_seed,self.rows[i]['id']]))[:amount])
        cases = []
        with unchanged_eval(self.model), torch.no_grad():
            for start, stop, encoded in self.panel.batches(self.runtime['training']['eval_batch_size'], self.device):
                if not selected.intersection(range(start,stop)):
                    continue
                for name in ('fixed','none'):
                    output = evaluate_encoded(self.model, encoded, self.policies[name])
                    for index in range(start,stop):
                        if index in selected:
                            local = index-start
                            cases.append((self.rows[index]['id'],name,numpy_problem(output['problem'],local),
                                          output['delta'][local].double().cpu().numpy()))
        return cases

    def _check_inputs(self, values, name):
        for row, base, identity in zip(values, self.cache['base', 1.], self.rows, strict=True):
            if (any(row[key] != identity[key] for key in IDENTITY)
                    or any(row[key] != base[key] for key in ('base_prob_1', 'base_logit_0', 'base_logit_1'))):
                raise ValueError(f'Readout {name} changed the common input or Base predictions')

    def indices(self, group):
        return list(range(len(self.rows))) if group == 'all' else [
            i for i, row in enumerate(self.rows) if row['rank_group'] == group]

    def render(self, name, alpha=1., indices=None):
        if name not in READOUTS or type(alpha) not in (int, float) or not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError('Unknown shared policy or invalid amplitude')
        key = name, float(alpha)
        if key not in self.cache:
            if name in GEOMETRY:
                self.cache[key] = self.geometry.render(name, alpha)
            else:
                settings = {**self.policies[name], 'alpha': alpha}
                self.cache[key], _ = panels.predict(self.panel, self.model, self.runtime, self.device, settings,
                                                   head=self.heads.get(settings['readout']))
            self._check_inputs(self.cache[key], key)
        values = self.cache[key]
        return values if indices is None else [values[i] for i in indices]


def comparisons():
    return [('overall', 'all', name) for name in ('affine', 'scalar', 'gate')] + [
        ('rank', group, name) for group in RANKS[1:] for name in ('rank1', 'affine')]


def fit_points(shared, labels, threshold, settings):
    if not shared.rows or any(row['role'] != 'policy_selection' for row in shared.rows):
        raise ValueError('Dose fitting requires the registered policy_selection role')
    points = []
    for scope, group, control in comparisons():
        indices = shared.indices(group)
        if len({shared.rows[i]['target'] for i in indices}) != 2:
            point = {'qualified': False, 'reason': 'insufficient_class_support_on_selection'}
        else:
            point = dose.search_operating_pair({'name': 'full'}, {'name': control},
                lambda policy: shared.render(policy['name'], policy['alpha'], indices),
                settings, labels, threshold)
        points.append({'scope': scope, 'rank_group': group, 'control': control, **point})
    return points


def encode_records(shared, unit, reg, *, points, stage):
    rows, config = [], shared.policies

    def append(name, alpha, indices, mode, pair='native', group='all'):
        for index, value in zip(indices, shared.render(name, alpha, indices), strict=True):
            identity = shared.rows[index]
            threshold = unit['threshold']
            item = {**{key: identity[key] for key in IDENTITY}, 'dataset': unit['dataset'], 'seed': unit['seed'],
                'domain': identity['role'], 'checkpoint_sha256': unit['checkpoint_sha256'],
                'bundle_file_sha256': unit['bundle_file_sha256'], 'threshold': threshold,
                'registration_sha256': reg['sha256'], 'stage': stage, 'mode': mode, 'pair': pair,
                'operating_group': group, 'readout': name, 'alpha': alpha,
                'readout_config_sha256': digest({**config[name], 'alpha': alpha}),
                'readout_config_json': json.dumps({**config[name], 'alpha': alpha}, sort_keys=True),
                'rank': identity['rank'], 'rank_group': identity['rank_group'],
                'rank_cutoff': identity['rank_cutoff'], 'effective_rank': identity['effective_rank'],
                'lambda2_over_lambda1': identity['lambda2_over_lambda1'],
                'solver_budget': reg['solver_steps'] if name in ('full', 'rank1', 'affine', 'fixed', 'none') else 0,
                **{key: value[key] for key in SCORES},
                **{key: value[key] for key in ('base_prob_1', 'base_logit_0', 'base_logit_1')}}
            item.update(prob_0=1.-item['prob_1'], base_prob_0=1.-item['base_prob_1'],
                        prediction=int(item['prob_1'] >= threshold), base_prediction=int(item['base_prob_1'] >= threshold))
            rows.append(item)
    for name in READOUTS:
        append(name, 1., range(len(shared.rows)), 'native')
    for point in points:
        alphas = [(point.get(side) or {}).get('alpha') for side in ('left_policy', 'right_policy')]
        if alphas == [None, None] and not point['qualified']:
            continue
        if any(type(a) not in (int, float) or not 0 < a <= 1 for a in alphas):
            raise ValueError('Fitted matched-dose amplitudes are missing or invalid')
        group, control = point['rank_group'], point['control']
        pair = f'{point["scope"]}:{group}:{control}'
        indices = shared.indices(group)
        for name, alpha in zip(('full', control), alphas, strict=True):
            append(name, alpha, indices, 'matched', pair, group)
    return rows


def validate_records(rows, unit, reg, *, expected_role=None, expected_count=None):
    if not rows:
        raise ValueError('Empty canonical prediction export')
    seen, native, by_sample = set(), {}, defaultdict(list)
    config = policies(reg['solver_steps'])
    for row in rows:
        name = row['readout']
        if (name not in config or row['dataset'] != unit['dataset'] or row['seed'] != unit['seed']
                or row['threshold'] != unit['threshold'] or row['checkpoint_sha256'] != unit['checkpoint_sha256']
                or row['bundle_file_sha256'] != unit['bundle_file_sha256']
                or row['registration_sha256'] != reg['sha256'] or row['target'] not in (0, 1)
                or not row['input_sha256'] or not row['group_id']
                or row['view'] != 'clean' or row['domain'] != row['role']
                or row['rank_group'] != RANKS[min(row['rank'], 2)] or row['rank'] < 0
                or type(row['rank']) is not int or row['mode'] not in ('native', 'matched')
                or expected_role is not None and row['role'] != expected_role):
            raise ValueError('Canonical checkpoint, threshold, sample identity, domain or rank differs')
        numbers = [row[key] for key in (*SCORES, 'base_prob_1', 'base_logit_0', 'base_logit_1',
                                        'rank_cutoff', 'effective_rank', 'lambda2_over_lambda1', 'alpha')]
        if (not all(math.isfinite(float(v)) for v in numbers) or not 0 <= row['prob_1'] <= 1
                or not 0 <= row['base_prob_1'] <= 1 or row['centered_logit_delta_l2'] < 0
                or not 0 <= row['alpha'] <= 1 or row['prediction'] != int(row['prob_1'] >= unit['threshold'])
                or row['base_prediction'] != int(row['base_prob_1'] >= unit['threshold'])
                or json.loads(row['readout_config_json']) != {**config[name], 'alpha': row['alpha']}
                or row['readout_config_sha256'] != digest(json.loads(row['readout_config_json']))
                or row['solver_budget'] != (reg['solver_steps'] if name in ('full','rank1','affine','fixed','none') else 0)):
            raise ValueError('Canonical metric definition, scores, decisions or policy configuration differs')
        margin = row['logit_1']-row['logit_0']
        base_margin = row['base_logit_1']-row['base_logit_0']
        logistic = lambda x: 1./(1.+math.exp(-x)) if x >= 0 else math.exp(x)/(1.+math.exp(x))
        dose = abs(margin-base_margin)/math.sqrt(2.)
        if (not math.isclose(row['prob_1'],logistic(margin),abs_tol=2e-7,rel_tol=2e-6)
                or not math.isclose(row['base_prob_1'],logistic(base_margin),abs_tol=2e-7,rel_tol=2e-6)
                or not math.isclose(row['centered_logit_delta_l2'],dose,abs_tol=2e-6,rel_tol=2e-5)):
            raise ValueError('Canonical probabilities or output dose differ from the exported logits')
        key = row['role'], row['view'], row['id']
        record = (*key, row['mode'], row['pair'], row['readout'])
        if record in seen:
            raise ValueError('Duplicate canonical sample/readout')
        seen.add(record)
        if row['mode'] == 'native':
            if row['alpha'] != 1. or row['pair'] != 'native' or row['operating_group'] != 'all':
                raise ValueError('Native predictions require the unchanged registered amplitudes')
            native[(*key, name)] = row
        by_sample[key].append(row)
    for key, values in by_sample.items():
        if any((*key, name) not in native for name in READOUTS):
            raise ValueError('Shared readouts have incomplete sample coverage')
        base = native[(*key, 'base')]
        for row in values:
            fields = (*IDENTITY, 'rank', 'rank_group', 'rank_cutoff',
                      'base_prob_1', 'base_logit_0', 'base_logit_1', 'base_prediction')
            if any(row[key] != base[key] for key in fields):
                raise ValueError('Readouts disagree on initial rank, inputs or shared Base predictions')
        if any(base[key] != base['base_'+key] for key in ('prob_1', 'logit_0', 'logit_1')):
            raise ValueError('Base readout differs from the common Base score')
    if expected_count is not None and len(by_sample) != expected_count:
        raise ValueError('Canonical sample membership differs from the registered domain count')
    return native


def select(rows, name, *, mode='native', pair='native', group='all'):
    return [r for r in rows if r['mode'] == mode and r['pair'] == pair and r['readout'] == name
            and (group == 'all' or r['rank_group'] == group)]


def matched_observation(rows, point, labels, threshold, settings):
    group, control = point['rank_group'], point['control']
    pair = f'{point["scope"]}:{group}:{control}'
    reference = select(rows, 'base', group=group)
    full, other = [select(rows, name, mode='matched', pair=pair, group=group) for name in ('full', control)]
    if not reference or len(full) != len(reference) or len(other) != len(reference):
        return {'qualified': False, 'reason': 'no_locked_operating_point_or_empty_stratum'}
    left, right = [metrics.summarize(part, labels, threshold, settings['quantiles']) for part in (full, other)]
    support = dose.common_support(left, right, settings)
    preservation = all(item['preservation'] is not None and item['preservation'] >= settings['primary_preservation']
                       for item in (left, right))
    coverage = {r['target'] for r in reference} == {0, 1} and left['base_wrong'] > 0
    qualified = support['qualified'] and preservation and coverage
    return {'qualified': bool(qualified), 'reason': 'qualified' if qualified else 'dose_preservation_or_coverage_failed',
            'support': support, 'preservation_qualified': preservation, 'coverage_qualified': coverage,
            'full': left, 'control': right}
