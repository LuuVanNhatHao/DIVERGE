"""Reuse D8 algebra; J2 freezes the complete input-to-embedding mapping."""
from diverge_direction.model import RecipientModel
from diverge_v2.canonical import state_hash


class PilotModel(RecipientModel):
    def __init__(self, cfg, base, variant, *, frozen_representation=False, encoders=None):
        self.frozen_representation = frozen_representation
        super().__init__(cfg, base, variant, encoders=encoders)

    def configure_stage(self, stage):
        super().configure_stage(stage)
        if self.frozen_representation and stage == 'joint':
            self.encoders.requires_grad_(False)
            self.encoders.eval()
        return self

    def train(self, mode=True):
        super().train(mode)
        if self.frozen_representation and getattr(self, 'stage', None) == 'joint':
            self.encoders.eval()
        return self


def representation_hash(model):
    # Includes the two projectors and all persistent encoder buffers.
    return state_hash(model.encoders.state_dict())


def assert_frozen(model, expected):
    if any(p.requires_grad for p in model.encoders.parameters()):
        raise ValueError('J2 encoder/projector parameters became trainable')
    if any(m.training for m in model.encoders.modules()):
        raise ValueError('J2 encoder/projector dropout or running buffers became active')
    if representation_hash(model) != expected:
        raise ValueError('J2 input-to-embedding parameters or buffers changed')
