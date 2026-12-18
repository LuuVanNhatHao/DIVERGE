"""Saved-output verification and distinct seed/sample estimands."""
import numpy as np
from diverge_closure.metrics import metric
from diverge_v2.metrics import transitions


def keyed(rows):
    result = {(r['id'], r['view'], r['role']): r for r in rows}
    if not result or len(result) != len(rows): raise ValueError('Unique nonempty external observation keys required')
    return result


def check(rows, cfg, *, role, threshold):
    keyed(rows); tolerance = cfg['phase_b']['parity']
    for row in rows:
        if (row['role'] != role or row['view'] not in ('clean', 'stress') or not row.get('input_sha256')
                or not row.get('group_id') or int(row['target']) not in (0, 1)):
            raise ValueError('Saved external role/view/input/group/target differs')
        for prefix in ('', 'base_'):
            logits = np.asarray([float(row[prefix+'logit_'+str(c)]) for c in (0, 1)])
            probability = np.asarray([float(row[prefix+'prob_'+str(c)]) for c in (0, 1)])
            expected = np.exp(logits-logits.max()); expected /= expected.sum()
            if (not np.isfinite(logits).all() or not np.isfinite(probability).all()
                    or (probability < 0).any() or (probability > 1).any()
                    or not np.allclose(probability, expected, atol=tolerance['fp32_atol'], rtol=tolerance['fp32_rtol'])):
                raise ValueError('External raw probability/logit integrity failure')
        if float(row['threshold']) != threshold or int(row['prediction']) != int(float(row['prob_1']) >= threshold):
            raise ValueError('Saved external frozen threshold/decision differs')


def measure(rows, reference, settings, *, item, condition, role):
    a, b = keyed(rows), keyed(reference)
    if a.keys() != b.keys(): raise ValueError('External PR/control observation coverage differs')
    for key, row in a.items():
        other = b[key]
        if (int(row['target']) != int(other['target']) or row['input_sha256'] != other['input_sha256']
                or row['group_id'] != other['group_id']): raise ValueError('External PR/control actual input/target/group differs')
    output = []
    for mode, threshold in settings.items():
        for view in ('clean', 'stress', 'mean_views'):
            current = [r for r in rows if view == 'mean_views' or r['view'] == view]
            if not current: raise ValueError('Every declared external view is required')
            values = metric(current, threshold)
            if view == 'mean_views':
                parts = [r for r in output if r['threshold_mode'] == mode]
                for key in ('macro_f1', 'accuracy', 'nll', 'brier_binary', 'auroc', 'ece_top_label_fixed_bins'):
                    values[key] = float(np.mean([r[key] for r in parts]))
            truth = [int(r['target']) for r in current]
            pred = [float(r['prob_1']) >= threshold for r in current]
            base = [float(r['base_prob_1']) >= threshold for r in current]
            output.append({'run_id': item['run_id'], 'arm': item['arm'], 'seed': item['seed'],
                'role': role, 'condition': condition, 'view': view, 'threshold_mode': mode, **values,
                **{'own_base_'+k: v for k, v in transitions(base, pred, truth).items()},
                'official_test_scored': role == 'test', 'official_test_used_for_fitting': False})
    return output
