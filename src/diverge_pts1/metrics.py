"""Descriptive metrics at locked thresholds; common J0 error sets stay fixed."""
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from diverge_v2.metrics import transitions


def keyed(rows):
    output = {(r['id'], r['view'], r['role']): r for r in rows}
    if not output or len(output) != len(rows):
        raise ValueError('Unique nonempty observation keys required')
    return output


def check_predictions(rows, threshold, cfg):
    """Original FP32 logit/probability tolerances, on either authorized pilot role."""
    keyed(rows)
    if {r['role'] for r in rows} not in ({'development'}, {'validation_audit'}):
        raise ValueError('Raw verification only accepts selection or audit pilot outputs')
    tolerance = cfg['phase_b']['parity']
    for row in rows:
        if not row.get('input_sha256') or row['view'] not in ('clean', 'stress') or int(row['target']) not in (0, 1):
            raise ValueError('Unbound input, unsupported view or invalid class')
        for prefix in ['', 'base_']:
            probability = np.array([float(row[prefix+'prob_'+str(i)]) for i in range(2)])
            logits = np.array([float(row[prefix+'logit_'+str(i)]) for i in range(2)])
            if (not np.isfinite(probability).all() or not np.isfinite(logits).all()
                    or (probability < 0).any() or (probability > 1).any()):
                raise ValueError('Nonfinite/invalid saved pilot outputs')
            exponentials = np.exp(logits-logits.max())
            if not np.allclose(exponentials/exponentials.sum(), probability,
                               atol=tolerance['fp32_atol'], rtol=tolerance['fp32_rtol']):
                raise ValueError('Saved probabilities do not match logits within original FP32 tolerances')
        if float(row['threshold']) != threshold or int(row['prediction']) != int(float(row['prob_1']) >= threshold):
            raise ValueError('Saved pilot threshold/decision differs')


def measure(rows, reference, thresholds, *, seed, arm, policy, role, views):
    left, ref = keyed(rows), keyed(reference)
    if left.keys() != ref.keys():
        raise ValueError('Common J0 reference coverage differs')
    for key, row in left.items():
        if row['input_sha256'] != ref[key]['input_sha256'] or int(row['target']) != int(ref[key]['target']):
            raise ValueError('Actual transformed input or target differs from J0')
    records = []
    for mode, threshold in thresholds.items():
        for view in [*views, 'mean_views']:
            selected = [r for r in rows if view == 'mean_views' or r['view'] == view]
            if view == 'mean_views':
                parts = [r for r in records if r['threshold_mode'] == mode]
                # Mean over views, rather than pooled MF1.
                metrics = {k: float(np.mean([r[k] for r in parts])) for k in
                           ['macro_f1', 'accuracy', 'nll', 'brier_binary', 'auroc']}
            else:
                y = np.array([int(r['target']) for r in selected]); p = np.array([float(r['prob_1']) for r in selected])
                predictions = p >= threshold
                metrics = {'macro_f1': float(f1_score(y, predictions, labels=[0, 1], average='macro', zero_division=0)),
                    'accuracy': float(np.mean(y == predictions)),
                    'nll': float(-np.log(np.maximum([float(r['prob_'+str(int(r['target']))]) for r in selected], 1e-12)).mean()),
                    'brier_binary': float(np.mean((p-y)**2)), 'auroc': float(roc_auc_score(y, p))}
            truth = [int(r['target']) for r in selected]
            pred = [float(r['prob_1']) >= threshold for r in selected]
            own = [float(r['base_prob_1']) >= threshold for r in selected]
            common = [float(ref[(r['id'], r['view'], role)]['base_prob_1']) >= thresholds['J0_shared'] for r in selected]
            own_changes = transitions(own, pred, truth); shared_changes = transitions(common, pred, truth)
            records.append({'arm': arm, 'seed': seed, 'policy': policy, 'role': role,
                'threshold_mode': mode, 'threshold': threshold, 'view': view, 'observations': len(selected), **metrics,
                **{'own_base_'+k: v for k, v in own_changes.items()},
                **{'common_J0_base_'+k: v for k, v in shared_changes.items()},
                'official_test_used': False, 'pilot_only': True})
    return records
