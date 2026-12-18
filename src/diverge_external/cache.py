"""Bounded per-chunk caches; the complete panel is processed without truncation."""
from pathlib import Path
import torch
from diverge_v2.canonical import capture, classify, parity
from diverge_v2.matching import budgets
from tools.diverge_core.common import regular_path
from .model import rescaled


def tree_to(value, device):
    if isinstance(value, torch.Tensor): return value.detach().to(device)
    if isinstance(value, dict): return {k: tree_to(v, device) for k, v in value.items()}
    if isinstance(value, list): return [tree_to(v, device) for v in value]
    if isinstance(value, tuple): return tuple(tree_to(v, device) for v in value)
    return value


class PanelCache:
    def __init__(self, folder, cfg, device):
        self.folder = Path(folder)/'cache'; self.folder.mkdir(parents=True, exist_ok=True)
        self.cfg, self.device = cfg, device; self.files = []; self.resident = None; self.resident_path = None

    def clear(self):
        self.resident = self.resident_path = None
        for path in self.folder.glob('*.pt'): regular_path(path, self.folder).unlink()
        self.files = []

    def capture(self, model, loader, runtime, *, role, threshold):
        self.clear(); parts = {'text': [], 'vision': []}; count = 0; starts = 0
        def flush():
            nonlocal count, starts
            if not count: return
            encoded = {k: torch.cat(v).to(self.device) for k, v in parts.items()}
            with torch.no_grad(): output = classify(model, encoded, runtime, adapt=True)
            if output['legacy']:
                compact = {k: output[k] for k in ('logits', 'base_logits', 'legacy', 'solver_state',
                    'weights_t', 'weights_v', 'base_weights_t', 'base_weights_v')}
            else:
                compact = {k: output[k] for k in ('logits', 'base_logits', 'legacy', 'problem',
                    'coefficients', 'delta', 'present', 'solver', 'control_raw_delta')}
            path = self.folder/f'frozen_{len(self.files):06d}.pt'
            torch.save({'start': starts, 'count': count, 'output': tree_to(compact, 'cpu')}, path)
            self.files.append(path); starts += count; count = 0
            for values in parts.values(): values.clear()
        def hook(module, args, output):
            nonlocal count
            n = len(output[0]); limit = self.cfg['diagnostics']['max_cached_samples']
            if n > limit: raise ValueError('Evaluation batch exceeds the bounded cache; resolve a smaller batch')
            if count+n > limit: flush()
            for name, tensor in zip(('text', 'vision'), output): parts[name].append(tensor.detach().float().cpu())
            count += n
        token = model.encoders.register_forward_hook(hook)
        try:
            rows = capture(model, loader, runtime, self.device, adapt=True, role=role, threshold=threshold)
            flush()
        finally: token.remove()
        if starts != len(rows): raise ValueError('Bounded cache observation coverage differs')
        # Compare each cached native head with its exact canonical input batch.
        from diverge_pts.panel import prediction_rows
        for start, n, output in self.outputs():
            actual = prediction_rows(rows[start:start+n], output, threshold, 'native')
            proof = parity(rows[start:start+n], actual, self.cfg['phase_b']['parity'], precision=runtime['training']['precision'])
            if proof['status'] != 'passed': raise ValueError('Bounded cached/native parity failed')
        return rows

    def outputs(self):
        for path in self.files:
            if path != self.resident_path:
                self.resident = tree_to(torch.load(regular_path(path, self.folder), map_location='cpu', weights_only=False), self.device)
                self.resident_path = path
            value = self.resident
            yield value['start'], value['count'], value['output']

    def rows(self, model, canonical, threshold, scales, *, condition):
        from diverge_pts.panel import prediction_rows
        result = []
        for start, count, output in self.outputs():
            with torch.no_grad(): scaled = rescaled(model, output, scales)
            result.extend(prediction_rows(canonical[start:start+count], scaled, threshold, condition))
        return result

    def distribution(self, model, scales):
        import numpy as np
        from diverge_v2.diagnostics import displacement
        values = {}
        for _, _, native in self.outputs():
            with torch.no_grad(): measured = displacement(rescaled(model, native, scales))
            for key, value in measured.items():
                if value is not None: values.setdefault(key, []).append(value.detach().cpu().numpy())
        result = {}
        for key, parts in values.items():
            data = np.concatenate(parts)
            result[key] = {'mean': np.atleast_1d(data.mean(0)).tolist(),
                'quantiles': np.quantile(data, [0., .25, .5, .75, 1.], axis=0).tolist()}
        return result

    def problem_samples(self, rows, maximum):
        from tools.diverge_core.common import digest
        chosen = sorted(range(len(rows)), key=lambda i: digest([rows[i]['id'], rows[i]['view']]))[:maximum]
        selected = []
        for start, count, output in self.outputs():
            for index in chosen:
                if not start <= index < start+count: continue
                i = index-start
                problem = output['solver_state']['problem'] if output['legacy'] else output['problem']
                sample = {k: v[i].detach().double().cpu().numpy() if isinstance(v, torch.Tensor) else v
                          for k, v in problem.items()}
                native = output['solver_state']['weights'][i] if output['legacy'] else output['delta'][i]
                selected.append({'index': index, 'row': rows[index], 'problem': sample,
                    'native': native.detach().double().cpu().numpy(), 'legacy': output['legacy']})
        return sorted(selected, key=lambda r: chosen.index(r['index']))

    def solver_diagnostics(self, model, canonical, scales, condition):
        import numpy as np
        storage = {}
        for start, count, native in self.outputs():
            with torch.no_grad(): output = rescaled(model, native, scales)
            if output['legacy']:
                state = output['solver_state']; residual = state['projected_residual']; weights = state['weights']
                problem = state['problem']; gradient = state['gradient'].norm(dim=-1)
            else:
                state = output['solver']; residual = state['residual']; weights = output['delta']
                problem = output['problem']; gradient = state['gradient_norm']
            violation = torch.maximum(torch.relu(problem['lower']-weights), torch.relu(weights-problem['upper'])).flatten(1).amax(-1)
            arrays = {'objective': state['objective'], 'projected_residual': residual,
                'gradient_norm': gradient, 'box_violation': violation}
            for offset, row in enumerate(canonical[start:start+count]):
                values = storage.setdefault(row['view'], {k: [] for k in arrays})
                for key, tensor in arrays.items(): values[key].append(float(tensor[offset].detach().cpu()))
        records = []
        for view, values in storage.items():
            record = {'condition': condition, 'view': view, 'observations': len(values['objective']),
                'iterative_native_kind': model.variant['kind'] in ('geometry', 'legacy_independent'),
                'posthoc_amplitude_applied': condition == 'matched',
                'residual_does_not_imply_convergence_for_fixed_ten_steps': True,
                'inner_objective_explains_score_head': model.variant['kind'] not in ('scalar', 'direct_logit', 'evidence_only')}
            for key, array in values.items():
                record[key+'_mean'] = float(np.mean(array)); record[key+'_max'] = float(np.max(array))
                record[key+'_quantiles'] = np.quantile(array, [0., .25, .5, .75, 1.]).tolist()
            records.append(record)
        return records
