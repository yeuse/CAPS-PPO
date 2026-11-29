"""Tensor-compatible CAPS-PPO policy; no route data or filesystem dependencies.

The anonymous route slot used by the normal repair is retained for checkpoint
compatibility. It carries no station name or geography. See docs/interface.md.
"""
from typing import Optional, Tuple
import torch
from torch import nn
from torch.distributions import Categorical

class MLPActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int = 181, hidden_sizes=(256, 256)):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for hidden in hidden_sizes:
            layers += [nn.Linear(in_dim, hidden), nn.Tanh()]
            in_dim = hidden
        self.encoder = nn.Sequential(*layers)
        self.actor = nn.Linear(in_dim, action_dim)
        self.critic = nn.Linear(in_dim, 1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(obs)
        return self.actor(latent), self.critic(latent).squeeze(-1)

    def distribution(
        self, obs: torch.Tensor, action_mask: Optional[torch.Tensor] = None
    ) -> Tuple[Categorical, torch.Tensor]:
        logits, value = self(obs)
        if action_mask is not None:
            if action_mask.dtype != torch.bool:
                action_mask = action_mask.bool()
            if not torch.all(action_mask.any(dim=-1)):
                raise ValueError("every observation must have at least one valid action")
            logits = logits.masked_fill(~action_mask, torch.finfo(logits.dtype).min)
        return Categorical(logits=logits), value

class ConditionResidualPolicy(MLPActorCritic):
    def __init__(self,obs_dim=108):
        super().__init__(obs_dim)
        self.base=MLPActorCritic(obs_dim)
        self.train_base_actor=False
        for p in self.base.parameters():p.requires_grad_(False)
        torch.nn.init.zeros_(self.actor.weight);torch.nn.init.zeros_(self.actor.bias)

    def initialize(self,state):
        self.base.load_state_dict(state)
        self.encoder.load_state_dict({k[len('encoder.'):]:v for k,v in state.items() if k.startswith('encoder.')})
        self.critic.load_state_dict({k[len('critic.'):]:v for k,v in state.items() if k.startswith('critic.')})

    def forward(self,obs):
        latent=self.encoder(obs)
        with torch.set_grad_enabled(self.train_base_actor and torch.is_grad_enabled()):base_logits,_=self.base(obs)
        gate=(obs[...,8].abs()+(obs[...,9]+.5).abs()).clamp(max=1.)
        return base_logits+gate.unsqueeze(-1)*self.actor(latent),self.critic(latent).squeeze(-1)

    def enable_base_actor_training(self):
        """Opt-in nominal refinement; inference/state format is unchanged."""
        self.train_base_actor=True
        for p in self.base.actor.parameters():p.requires_grad_(True)

class EventPolicy(ConditionResidualPolicy):
    def inputs(self,obs):return obs

class CausalEventPolicy(EventPolicy):
    """Frozen pre-notice policy and trainable post-notice PPO; no future input."""
    def __init__(self,source=None):
        super().__init__(114)
        if source is not None:self.load_state_dict(source)
        self.pre_event=EventPolicy(114)
        if source is not None:self.pre_event.load_state_dict(source)
        for p in self.pre_event.parameters():p.requires_grad_(False)

    def forward(self,obs):
        known=obs[..., -9]>.5
        if bool(known.all()):return super().forward(obs)
        with torch.no_grad():bl,bv=self.pre_event(obs)
        if not bool(known.any()):return bl,bv
        al,av=super().forward(obs)
        return torch.where(known.unsqueeze(-1),al,bl),torch.where(known,av,bv)

class RepairedNormalPolicy(CausalEventPolicy):
    """Repair route index 1 before notice using its existing route indicator."""
    def __init__(self):
        super().__init__()
        self.normal_repair = EventPolicy(114)

    def forward(self, obs):
        logits, value = super().forward(obs)
        active = (obs[..., 101] > .5) & (obs[..., -9] <= .5)
        if not bool(active.any()):
            return logits, value
        repair_logits, repair_value = self.normal_repair(obs)
        return (torch.where(active.unsqueeze(-1), repair_logits, logits),
                torch.where(active, repair_value, value))
