"""Generated numerical fixtures for software tests, NOT a train simulator.

No route geometry, station names, operational records or private trajectories.
Passing this test says nothing about physical safety or research performance.
"""
import numpy as np
from .interfaces import Demonstration
from .inference import choose_action


class SyntheticEnvironment:
    def __init__(self, task=0, event=True):
        self.task = task
        self.event = event
        self.t = 0

    def observation(self):
        x = np.zeros(114, dtype=np.float32)
        x[0] = .25
        x[2], x[3] = self.t / 8, 1 - self.t / 8
        x[8], x[9] = .1, -.2
        x[100 + self.task] = 1
        x[105] = float(self.event)
        return x

    def action_mask(self):
        mask = np.zeros(181, dtype=bool)
        mask[88:93] = True
        return mask

    def step(self, action):
        if not self.action_mask()[action]:
            raise ValueError('Masked action selected')
        self.t += 1
        info = {'progress_km': .01, 'traction_energy_kwh': abs(action - (88 + 4 * self.task)) * .01,
                'task_success': self.t >= 8}
        return self.observation(), 0., self.t >= 8, False, info


class SyntheticProvider:
    def __init__(self, event=True): self.event = event

    def demonstrations(self):
        demos = []
        for task in range(2):
            env = SyntheticEnvironment(task, self.event)
            x, masks = [], []
            for _ in range(8):
                x.append(env.observation()); masks.append(env.action_mask())
                env.step(88 + 4 * task)
            demos.append(Demonstration(f'synthetic-{task}', np.array(x), np.full(8, 88 + 4 * task, dtype=np.int64),
                np.array(masks), np.zeros(8, dtype=bool), np.ones(8), True))
        return demos

    def reset_training(self, rng, curriculum):
        env = SyntheticEnvironment(int(rng.integers(2)), self.event)
        if curriculum and rng.random() < .5: env.t = int(rng.integers(4))
        return env, env.observation()

    def evaluate(self, model):
        rows = []
        for task in range(2):
            env = SyntheticEnvironment(task, self.event); total = 0.
            for _ in range(8):
                action = choose_action(model, env.observation(), env.action_mask())[0]
                _, _, _, _, info = env.step(action); total += info['traction_energy_kwh']
            rows.append({'task_id': f'synthetic-{task}', 'passed': True, 'energy_kwh': total, 'lateness_s': 0.})
        return rows


def build_provider(config):
    return SyntheticProvider(bool(config.get('event', True)))
