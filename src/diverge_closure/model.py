"""Unchanged native models; explicit post-training amplitude matching only."""
import torch
from diverge_pts1.model import PilotModel
from diverge_v2.geometry import project, objective_gradient, projected_residual


def rescaled(model, native, scales):
    scale = native['logits'].new_tensor(scales).reshape(-1)
    if not torch.isfinite(scale).all() or (scale < 0).any():
        raise ValueError('Matching scales must be finite and nonnegative')
    if model.variant['kind'] == 'scalar':
        if len(scale) not in (1, 2) or len(scale) == 2 and not torch.equal(scale[0], scale[1]):
            raise ValueError('Scalar matching has one global centered-logit scale')
        correction = native['logits']-native['base_logits']
        return {**native, 'logits': native['base_logits']+scale[0]*correction,
                'matching_scope': 'centered_logit_magnitude_only', 'posthoc_amplitude_scaling': True}
    if len(scale) != 2:
        raise ValueError('Geometry matching requires two modality scales')
    raw = native['control_raw_delta'] if model.variant['kind'] == 'metric_gate' else native['delta']
    delta = project(raw*scale[None, :, None], native['problem'])
    logits = (torch.stack(model.geometry.readout(native['coefficients'], delta), 1)
              *native['present'][..., None]).sum(1)
    objective, gradient, terms = objective_gradient(native['problem'], delta)
    solver = {**native['solver'], 'objective': objective,
        'residual': projected_residual(native['problem'], delta, model.cfg['solver']['residual_eta']),
        'gradient_norm': gradient.flatten(1).norm(dim=-1), **terms}
    return {**native, 'delta': delta, 'weights': native['problem']['base']+delta,
            'logits': logits, 'solver': solver, 'posthoc_amplitude_scaling': True,
            'matching_scope': 'weight_anchor_and_centered_logit_mean_magnitudes'}


class ClosureModel(PilotModel):
    def classify_embeddings(self, encoded, *, control_scale=None, **options):
        # Explicit ones prevent double scaling in the legacy metric-gate branch.
        native = super().classify_embeddings(encoded, control_scale=[1., 1.], **options)
        scale = self.posthoc_control_scale if control_scale is None else native['logits'].new_tensor(control_scale)
        if bool(torch.all(scale == 1)):
            return native
        return rescaled(self, native, scale)
