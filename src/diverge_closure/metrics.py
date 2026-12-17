"""Fixed-bin calibration diagnostics and paired-seed descriptive statistics."""
import itertools
import math
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def calibration(rows, *, probability_prefix='prob_', bins=15):
    y = np.array([int(r['target']) for r in rows])
    p = np.array([[float(r[probability_prefix+str(i)]) for i in range(2)] for r in rows])
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError('Calibration diagnostics require valid saved probabilities')
    confidence = p.max(1); correct = p.argmax(1) == y
    index = np.minimum((confidence*bins).astype(int), bins-1)
    reliability = []; ece = 0.
    for b in range(bins):
        chosen = index == b; count = int(chosen.sum())
        accuracy = float(correct[chosen].mean()) if count else None
        conf = float(confidence[chosen].mean()) if count else None
        if count: ece += count/len(y)*abs(accuracy-conf)
        reliability.append({'bin': b, 'lower': b/bins, 'upper': (b+1)/bins,
            'observations': count, 'accuracy': accuracy, 'confidence': conf})
    return {'nll': float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean()),
        'brier_binary': float(np.mean((p[:, 1]-y)**2)), 'auroc': float(roc_auc_score(y, p[:, 1])),
        'ece_top_label_fixed_bins': float(ece), 'bins': bins,
        'probability_refit_executed': False}, reliability


def metric(rows, threshold):
    y = [int(r['target']) for r in rows]; pred = [float(r['prob_1']) >= threshold for r in rows]
    values, _ = calibration(rows)
    return {**values, 'macro_f1': float(f1_score(y, pred, labels=[0, 1], average='macro', zero_division=0)),
            'accuracy': float(np.mean(np.array(y) == np.array(pred))), 'threshold': float(threshold), 'observations': len(rows)}


def paired_test(differences):
    x = np.asarray(differences, dtype=float)
    if len(x) != 5 or not np.isfinite(x).all(): raise ValueError('All five paired seeds required')
    observed = abs(float(x.mean()))
    null = [abs(float((x*np.asarray(signs)).mean())) for signs in itertools.product([-1, 1], repeat=len(x))]
    return {'mean_difference': float(x.mean()), 'sample_sd_difference': float(x.std(ddof=1)),
        'two_sided_exact_p': sum(v >= observed-1e-15 for v in null)/len(null),
        'minimum_attainable_two_sided_p': 2/len(null), 'seed_replicates': len(x),
        'exploratory': True, 'independent_confirmation': False}


def holm(values):
    order = sorted(range(len(values)), key=lambda i: values[i]); result = [0.]*len(values); last = 0.
    for rank, i in enumerate(order):
        last = max(last, min(1., (len(values)-rank)*values[i])); result[i] = last
    return result
