"""Rollout storage and finite-horizon advantage estimation."""
import numpy as np
import torch

class RolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.obs, self.actions, self.logprobs = [], [], []
        self.rewards, self.dones, self.values, self.masks = [], [], [], []

    def add(self, obs, action, logprob, reward, done, value, mask):
        self.obs.append(np.asarray(obs, dtype=np.float32).copy())
        self.actions.append(int(action))
        self.logprobs.append(float(logprob))
        self.rewards.append(float(reward))
        self.dones.append(float(done))
        self.values.append(float(value))
        self.masks.append(np.asarray(mask, dtype=bool).copy())

    def tensors(self, device):
        return (
            torch.as_tensor(np.asarray(self.obs), dtype=torch.float32, device=device),
            torch.as_tensor(self.actions, dtype=torch.long, device=device),
            torch.as_tensor(self.logprobs, dtype=torch.float32, device=device),
            torch.as_tensor(self.rewards, dtype=torch.float32, device=device),
            torch.as_tensor(self.dones, dtype=torch.float32, device=device),
            torch.as_tensor(self.values, dtype=torch.float32, device=device),
            torch.as_tensor(np.asarray(self.masks), dtype=torch.bool, device=device),
        )

def finite_horizon_gae(rewards,dones,values,last_value,gamma=1.,lam=.96):
    advantage=torch.zeros_like(rewards);gae=torch.zeros((),device=rewards.device);nxt=torch.as_tensor(last_value,device=rewards.device)
    for t in reversed(range(len(rewards))):
        live=1-dones[t];delta=rewards[t]+gamma*nxt*live-values[t]
        gae=delta+gamma*lam*live*gae;advantage[t]=gae;nxt=values[t]
    return advantage,advantage+values
