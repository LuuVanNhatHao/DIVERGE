"""Original FP64 reference and derivative criteria on fresh native problems."""
import numpy as np
from bmrga.utils.runtime import progress
from diverge_v2.reference import numpy_problem, solve_reference, value_gradient
from diverge_v2.phase_b_verification import independent_derivatives
from diverge_v2.provenance import digest, write_csv, write_json


def check(output, rows, cfg, base, folder):
    folder.mkdir(parents=True, exist_ok=True)
    ordered = sorted(range(len(rows)), key=lambda i: digest([rows[i]['id'], rows[i]['view']]))
    chosen = ordered[:cfg['diagnostics']['reference_samples']]
    records = []; arrays = {}
    for i in progress(chosen, base, desc='PTS-1 native FP64 references', unit='problem'):
        p = numpy_problem(output['problem'], i)
        fitted = solve_reference(p, cfg['reference'])
        derivatives = independent_derivatives(p, fitted['delta'], cfg['phase_b']['verification'])
        delta = output['delta'][i].detach().cpu().numpy()
        native = value_gradient(p, delta.ravel())[0]
        for key, value in p.items():
            arrays[f'sample_{i}__{key}'] = np.asarray(value)
        arrays[f'sample_{i}__native_delta'] = delta
        records.append({'sample_index': i, 'id': rows[i]['id'], 'view': rows[i]['view'],
            **{k: v for k, v in fitted.items() if k != 'delta'}, **derivatives,
            'native_objective_recomputed_fp64': native, 'signed_native_reference_gap': native-fitted['objective'],
            'default_unrolled_solver_is_approximate': True})
    np.savez_compressed(folder/'frozen_problems.npz', **arrays)
    write_csv(folder/'references.csv', records)
    summary = {'cases': len(records), 'qualified_references': sum(r['qualified'] for r in records),
        'derivative_failures': sum(not r['derivatives_qualified'] for r in records),
        'status': 'passed' if all(r['qualified'] and r['derivatives_qualified'] for r in records) else 'unqualified_cases_preserved',
        'criteria': cfg['reference'], 'derivative_criteria': cfg['phase_b']['verification'],
        'acceptance_criteria_weakened': False}
    write_json(folder/'summary.json', summary)
    return summary
