"""Boundary between public training code and a user's private simulator."""
from dataclasses import dataclass
from typing import Protocol
import numpy as np


@dataclass
class Demonstration:
    task_id: str
    observations: np.ndarray
    actions: np.ndarray
    masks: np.ndarray
    terminal_region: np.ndarray
    sample_weights: np.ndarray
    initial_policy_feasible: bool = False

    def validate(self):
        n = len(self.actions)
        if n == 0 or self.observations.shape != (n, 114) or self.masks.shape != (n, 181):
            raise ValueError('Invalid demonstration shapes')
        if not np.isfinite(self.observations).all():
            raise ValueError('Nonfinite demonstration observations')
        if self.actions.dtype.kind not in 'iu' or not ((self.actions >= 0) & (self.actions < 181)).all():
            raise ValueError('Demonstrated actions must be integer indexes')
        if not np.isin(self.masks, [0, 1]).all() or not self.masks[np.arange(n), self.actions].all():
            raise ValueError('Demonstrated action must be permitted by its recorded mask')
        if not (self.masks.sum(-1) > 1).all():
            raise ValueError('Filter forced-action samples out of imitation data')
        if self.terminal_region.shape != (n,) or not np.isin(self.terminal_region, [0, 1]).all():
            raise ValueError('Invalid terminal-region indicators')
        if self.sample_weights.shape != (n,) or not np.isfinite(self.sample_weights).all():
            raise ValueError('Invalid sampling weights')
        if (self.sample_weights < 0).any() or self.sample_weights.sum() <= 0:
            raise ValueError('Sampling weights must have positive sum')


class Environment(Protocol):
    def action_mask(self) -> np.ndarray: ...
    def step(self, action: int):
        """Return (obs, ignored_reward, terminated, truncated, info).

        info must contain progress_km, traction_energy_kwh and task_success.
        A physical infeasibility must terminate the episode. Both terminated
        and truncated are treated as terminal failures unless task_success is true.
        """
        ...


class Provider(Protocol):
    def demonstrations(self) -> list[Demonstration]: ...
    def reset_training(self, rng, curriculum: bool):
        """Return (env, obs). Event stage starts after notification.

        With curriculum enabled, sample a verified intermediate state with
        probability 0.5; otherwise sample a permitted notification fixture.
        Provider owns private state snapshots and the physical simulator.
        """
        ...
    def evaluate(self, model) -> list[dict]:
        """Fixed development tasks, zero inserted delay for model selection.

        Rows: task_id (unique str), passed (bool), energy_kwh, lateness_s.
        For successful cases energy and lateness must be finite/nonnegative.
        The same IDs must be returned every time. Never use a test set here.
        """
        ...
