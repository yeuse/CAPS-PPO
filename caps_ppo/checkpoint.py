"""Strict tensor-only checkpoints. No optimizers, routes or rollout data."""
from pathlib import Path
import torch
from .models import EventPolicy, CausalEventPolicy, RepairedNormalPolicy


def read_state(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError('Expected a nonempty, plain tensor state_dict')
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError('Checkpoint may contain only named model tensors')
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError('Nonfinite or unexpected tensor')
    return state


def load_policy(path, device='cpu'):
    state = read_state(path)
    if any(k.startswith('normal_repair.') for k in state):
        model = RepairedNormalPolicy()
    elif any(k.startswith('pre_event.') for k in state):
        model = CausalEventPolicy()
    else:
        model = EventPolicy(114)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def save_policy(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone().contiguous()
             for k, v in model.state_dict().items()}
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)
