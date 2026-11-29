"""Commands for inference verification, synthetic smoke tests and training."""
import argparse
import importlib
import json
from pathlib import Path
import torch
from .checkpoint import load_policy
from .models import EventPolicy, CausalEventPolicy
from .inference import choose_action, action_to_notch
from .training import TrainingConfig, train
from .synthetic import SyntheticProvider, SyntheticEnvironment


def initialize(stage, checkpoint, device):
    model = load_policy(checkpoint, device) if checkpoint else EventPolicy(114).to(device)
    if stage == 'event' and not hasattr(model, 'pre_event'):
        model = CausalEventPolicy(model.state_dict()).to(device)
    if stage == 'normal' and hasattr(model, 'pre_event'):
        raise ValueError('Use a normal-policy checkpoint or random initialization for normal training')
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    verify = sub.add_parser('verify', help='Load weights and run a generated masked observation')
    verify.add_argument('--checkpoint', type=Path, default=Path('weights/caps_ppo.pt'))
    smoke = sub.add_parser('smoke', help='Synthetic BC/PPO plumbing check; no physical simulation')
    smoke.add_argument('--output', type=Path, required=True)
    smoke.add_argument('--device', default='cpu')
    tr = sub.add_parser('train', help='Train with a user-supplied private simulator adapter')
    tr.add_argument('--adapter', required=True, help='Importable module:factory(config)')
    tr.add_argument('--adapter-config', type=Path, required=True)
    tr.add_argument('--stage', choices=['normal', 'event'], default='event')
    tr.add_argument('--checkpoint', type=Path)
    tr.add_argument('--output', type=Path, required=True)
    tr.add_argument('--device', default='cpu')
    tr.add_argument('--threads', type=int, default=2)
    tr.add_argument('--seed', type=int, default=9321)
    tr.add_argument('--bc-steps', type=int, default=1200)
    tr.add_argument('--ppo-updates', type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(getattr(args, 'threads', 2))
    if args.command == 'verify':
        model = load_policy(args.checkpoint)
        env = SyntheticEnvironment()
        action, _, value = choose_action(model, env.observation(), env.action_mask())
        print(json.dumps({'loaded': True, 'action': action, 'notch': action_to_notch(action),
                          'value': value, 'input': 'generated numerical fixture; not physical evidence'}))
        return
    if args.command == 'smoke':
        torch.manual_seed(7)
        model = initialize('event', None, args.device)
        cfg = TrainingConfig(seed=7, bc_steps=2, ppo_updates=2, rollout_steps=16,
            bc_evaluation_interval=1, evaluation_interval=1, minibatch_size=8)
        print(json.dumps(train(model, SyntheticProvider(), args.output, cfg)))
        return
    module, sep, function = args.adapter.partition(':')
    if not sep: raise ValueError('Adapter must have module:factory form')
    config = json.loads(args.adapter_config.read_text(encoding='utf-8'))
    provider = getattr(importlib.import_module(module), function)(config)
    torch.manual_seed(args.seed)
    model = initialize(args.stage, args.checkpoint, args.device)
    cfg = TrainingConfig(seed=args.seed, bc_steps=args.bc_steps, ppo_updates=args.ppo_updates)
    print(json.dumps(train(model, provider, args.output, cfg, event_stage=args.stage == 'event')))


if __name__ == '__main__': main()
