"""Native J1/recipient kernels, adding explicit direct-score amplitude parity."""
import torch
from diverge_pts1.model import PilotModel
from diverge_closure.model import rescaled as geometry_rescaled


def rescaled(model, native, scales):
    scale = torch.as_tensor(scales, device=native['logits'].device, dtype=native['logits'].dtype).reshape(-1)
    if not torch.isfinite(scale).all() or (scale < 0).any(): raise ValueError('Finite nonnegative scales required')
    if model.variant['kind'] in ('scalar', 'direct_logit'):
        if len(scale) not in (1, 2) or len(scale) == 2 and not torch.equal(scale[0], scale[1]):
            raise ValueError('Score correction has one centered-logit amplitude')
        return {**native, 'logits': native['base_logits']+scale[0]*(native['logits']-native['base_logits']),
            'matching_scope': 'centered_logit_mean_only', 'posthoc_amplitude_scaling': True}
    if model.variant['kind'] not in ('geometry', 'metric_gate'):
        if not bool(torch.all(scale == 1)): raise ValueError('No posthoc magnitude matching for this reference kind')
        return native
    return geometry_rescaled(model, native, scale.detach().cpu().tolist())


class ExternalModel(PilotModel):
    def classify_embeddings(self, encoded, *, control_scale=None, **options):
        native = super().classify_embeddings(encoded, control_scale=[1., 1.], **options)
        scale = self.posthoc_control_scale if control_scale is None else control_scale
        if bool(torch.all(torch.as_tensor(scale) == 1)): return native
        return rescaled(self, native, scale)
