"""Portable BC and feasibility-first PPO refinement.

The event-stage loss and selection rules follow the contributing training
stage. Private route loading, teacher search and fixture creation are adapter
responsibilities. This is not the complete historical checkpoint lineage.
"""
import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .buffer import RolloutBuffer, finite_horizon_gae
from .checkpoint import save_policy
from .inference import choose_action, validate_inputs


@dataclass
class TrainingConfig:
    seed: int = 9321
    bc_steps: int = 1200
    bc_learning_rate: float = 1e-4
    bc_evaluation_interval: int = 100
    ppo_updates: int = 64
    ppo_learning_rate: float = 1e-5
    rollout_steps: int = 512
    evaluation_interval: int = 16
    minibatch_size: int = 256
    epochs: int = 2
    curriculum: bool = True


def selection_metrics(rows):
    if not rows or len({r['task_id'] for r in rows}) != len(rows):
        raise ValueError('Evaluation needs a nonempty fixed set of unique tasks')
    if any(type(r['passed']) is not bool or not isinstance(r['task_id'], str) for r in rows):
        raise ValueError('task_id must be str and passed must be bool')
    good = [r for r in rows if r['passed']]
    for r in good:
        if not all(np.isfinite(r[k]) and r[k] >= 0 for k in ('energy_kwh', 'lateness_s')):
            raise ValueError('Successful evaluations need finite nonnegative metrics')
    passed = {r['task_id'] for r in good}
    return passed, (-len(passed), sum(r['lateness_s'] for r in good),
                    sum(r['energy_kwh'] for r in good))


def accepts(candidate, incumbent, required):
    if {r['task_id'] for r in candidate} != {r['task_id'] for r in incumbent}:
        raise ValueError('Development task identities changed')
    new, score = selection_metrics(candidate)
    old, previous = selection_metrics(incumbent)
    return required <= new and old <= new and score < previous


def configure_training(model):
    model.train()
    model.enable_base_actor_training()
    # Do not modify the inherited pre-notification or normal repair branches.
    for name in ('pre_event', 'normal_repair'):
        if hasattr(model, name):
            for p in getattr(model, name).parameters():
                p.requires_grad_(False)


def ppo_update(model, optimizer, buffer, last_value, blocks, rng, cfg):
    device = next(model.parameters()).device
    obs, actions, oldlog, rewards, dones, values, masks = buffer.tensors(device)
    adv, returns = finite_horizon_gae(rewards, dones, values, last_value, 1., .995)
    active = masks.sum(-1) > 1
    if active.any():
        adv = (adv - adv[active].mean()) / (adv[active].std(unbiased=False) + 1e-8)
    metrics = []
    for _ in range(cfg.epochs):
        for ix in torch.randperm(len(obs), device=device).split(cfg.minibatch_size):
            dist, _ = model.distribution(obs[ix], masks[ix])
            decision = active[ix]
            logp = dist.log_prob(actions[ix])
            ratio = (logp - oldlog[ix]).exp()
            actor = (-torch.minimum(ratio * adv[ix], ratio.clamp(.92, 1.08) * adv[ix])[decision].mean()
                     if decision.any() else logp.sum() * 0)
            entropy = dist.entropy()[decision].mean() if decision.any() else actor * 0
            value = model.critic(model.encoder(obs[ix]).detach()).squeeze(-1)
            value_loss = .5 * (value - returns[ix]).square().mean()
            teacher = actor * 0
            if blocks:
                x, y, m, terminal, weights = blocks[int(rng.integers(len(blocks)))]
                ids = torch.as_tensor(rng.choice(len(y), cfg.minibatch_size, p=weights), device=device)
                logits, _ = model(x[ids])
                ce = F.cross_entropy(logits.masked_fill(~m[ids], -1e9), y[ids], reduction='none')
                teacher = (ce * torch.where(terminal[ids], .2, .1)).mean()
            loss = actor + .5 * value_loss - .002 * entropy + teacher
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
            metrics.append([float(actor.detach()), float(value_loss.detach()), float(teacher.detach())])
    buffer.clear()
    return dict(zip(('actor_loss', 'value_loss', 'teacher_loss'), np.mean(metrics, axis=0).tolist()))


def train(model, provider, output, cfg, event_stage=True):
    if min(cfg.bc_steps, cfg.ppo_updates) < 0 or min(cfg.bc_evaluation_interval, cfg.evaluation_interval,
            cfg.rollout_steps, cfg.minibatch_size, cfg.epochs) <= 0:
        raise ValueError('Invalid training budget')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    configure_training(model)
    device = next(model.parameters()).device
    frozen = {k: v.detach().clone() for k, v in model.state_dict().items()
              if k.startswith(('pre_event.', 'normal_repair.'))}
    demos = provider.demonstrations()
    if cfg.bc_steps and not demos:
        raise ValueError('BC requested, but the provider supplied no demonstrations')
    if len({d.task_id for d in demos}) != len(demos):
        raise ValueError('One demonstration block per task is required')
    blocks = []
    for d in demos:
        d.validate()
        if event_stage and not (d.observations[:, 105] > .5).all():
            raise ValueError('Event demonstrations must start after notification')
        blocks.append((torch.as_tensor(d.observations, dtype=torch.float32, device=device),
            torch.as_tensor(d.actions, dtype=torch.long, device=device),
            torch.as_tensor(d.masks, dtype=torch.bool, device=device),
            torch.as_tensor(d.terminal_region, dtype=torch.bool, device=device),
            d.sample_weights / d.sample_weights.sum()))
    priorities = np.array([1. if d.initial_policy_feasible else 3. for d in demos])
    def evaluate():
        model.eval()
        with torch.no_grad(): rows = provider.evaluate(model)
        model.train()
        selection_metrics(rows)
        return rows
    best = evaluate()
    required, _ = selection_metrics(best)
    if not {d.task_id for d in demos} <= {r['task_id'] for r in best}:
        raise ValueError('Demonstrations must refer to the fixed development tasks')
    best_state = copy.deepcopy(model.state_dict())
    selected = 'initial'
    history = []
    save_policy(model, output / 'selected.pt')
    (output / 'config.json').write_text(json.dumps(asdict(cfg), indent=2), encoding='utf-8')
    def optimizer(lr):
        return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    opt = optimizer(cfg.bc_learning_rate)
    def select(label):
        nonlocal best, best_state, selected
        candidate = evaluate()
        passed, _ = selection_metrics(candidate)
        if cfg.curriculum:
            for j, d in enumerate(demos):
                if d.task_id in required - passed:
                    priorities[j] = min(24., max(6., 2 * priorities[j]))
        accepted = accepts(candidate, best, required)
        if accepted:
            best, best_state, selected = candidate, copy.deepcopy(model.state_dict()), label
            save_policy(model, output / 'selected.pt')
        history.append({'label': label, 'accepted': accepted, 'passed': len(passed)})
        (output / 'selection.json').write_text(json.dumps({'selected': selected, 'history': history}, indent=2), encoding='utf-8')
        return accepted
    for step in range(1, cfg.bc_steps + 1):
        bi = int(rng.choice(len(blocks), p=priorities / priorities.sum()))
        x, y, m, terminal, weights = blocks[bi]
        ids = torch.as_tensor(rng.choice(len(y), 512, p=weights), device=device)
        logits, _ = model(x[ids])
        ce = F.cross_entropy(logits.masked_fill(~m[ids], -1e9), y[ids], reduction='none')
        loss = .5 * ce.mean() + .5 * ce.topk(128).values.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .5)
        opt.step()
        if step % cfg.bc_evaluation_interval == 0 or step == cfg.bc_steps:
            select(f'bc_{step:04d}')
    model.load_state_dict(best_state)
    opt = optimizer(cfg.ppo_learning_rate)
    env, obs = provider.reset_training(rng, cfg.curriculum)
    buffer = RolloutBuffer()
    with (output / 'training.jsonl').open('w', encoding='utf-8') as log:
        for update in range(1, cfg.ppo_updates + 1):
            for _ in range(cfg.rollout_steps):
                obs, mask = validate_inputs(obs, env.action_mask())
                if event_stage and obs[105] <= .5:
                    raise ValueError('Event refinement must sample post-notification states')
                action, lp, value = choose_action(model, obs, mask, deterministic=False)
                nxt, _, term, trunc, info = env.step(action)
                done = bool(term or trunc)
                progress, energy = float(info['progress_km']), float(info['traction_energy_kwh'])
                if not np.isfinite([progress, energy]).all() or energy < 0:
                    raise ValueError('Invalid physical reward increments')
                reward = 10 * progress - energy / 200 - .002
                if done: reward += 100. if info['task_success'] else -100.
                buffer.add(obs, action, lp, reward, done, value, mask)
                obs = nxt
                if done: env, obs = provider.reset_training(rng, cfg.curriculum)
            with torch.no_grad():
                _, v = model(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
            metrics = ppo_update(model, opt, buffer, 0. if done else float(v.item()), blocks, rng, cfg)
            log.write(json.dumps({'update': update, **metrics}) + '\n'); log.flush()
            if update % cfg.evaluation_interval == 0 or update == cfg.ppo_updates:
                if not select(f'ppo_{update:04d}'):
                    model.load_state_dict(best_state)
                    opt = optimizer(cfg.ppo_learning_rate)
                env, obs = provider.reset_training(rng, cfg.curriculum)
    model.load_state_dict(best_state)
    if not all(torch.equal(v, model.state_dict()[k]) for k, v in frozen.items()):
        raise AssertionError('Frozen policy branch changed')
    save_policy(model, output / 'selected.pt')
    result = {'selected': selected, 'passed': len(selection_metrics(best)[0]), 'tasks': len(best),
              'frozen_branches_unchanged': True, 'scope': 'Adapter-defined development tasks; no independent-test claim'}
    (output / 'completed.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result
