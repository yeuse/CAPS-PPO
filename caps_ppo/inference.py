"""Mask-aware action selection; the environment supplies physical screening."""
import numpy as np
import torch


def action_to_notch(action):
    if not isinstance(action, (int, np.integer)) or not 0 <= action < 181:
        raise ValueError('Action must be an integer from 0 to 180')
    return (int(action) - 90) / 10.0


def validate_inputs(observation, mask):
    observation = np.asarray(observation, dtype=np.float32)
    mask = np.asarray(mask)
    if observation.shape != (114,) or not np.isfinite(observation).all():
        raise ValueError('Expected 114 finite, normalized observation values')
    if mask.shape != (181,) or not np.isin(mask, [0, 1]).all():
        raise ValueError('Expected a binary mask of length 181')
    mask = mask.astype(bool)
    if not mask.any():
        raise ValueError('No admissible action; the simulator must terminate this task')
    return observation, mask


@torch.no_grad()
def choose_action(model, observation, mask, deterministic=True):
    observation, mask = validate_inputs(observation, mask)
    device = next(model.parameters()).device
    obs = torch.as_tensor(observation, device=device).unsqueeze(0)
    masks = torch.as_tensor(mask, device=device).unsqueeze(0)
    dist, value = model.distribution(obs, masks)
    action = dist.logits.argmax(-1) if deterministic else dist.sample()
    return int(action.item()), float(dist.log_prob(action).item()), float(value.item())
