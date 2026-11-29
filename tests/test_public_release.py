import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from caps_ppo.checkpoint import load_policy, read_state, save_policy
from caps_ppo.models import CausalEventPolicy, EventPolicy
from caps_ppo.inference import choose_action, action_to_notch
from caps_ppo.buffer import RolloutBuffer, finite_horizon_gae
from caps_ppo.synthetic import SyntheticProvider, SyntheticEnvironment
from caps_ppo.training import accepts, TrainingConfig, train

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = load_policy(ROOT / 'weights/caps_ppo.pt')

    def test_checkpoint_tensors_only(self):
        state = read_state(ROOT / 'weights/caps_ppo.pt')
        self.assertEqual(len(state), 48)
        self.assertEqual(sum(v.numel() for v in state.values()), 852036)

    def test_mask_and_notch(self):
        env = SyntheticEnvironment();mask = np.zeros(181, dtype=bool);mask[90] = True
        self.assertEqual(choose_action(self.model, env.observation(), mask)[0], 90)
        self.assertEqual(action_to_notch(0), -9.)
        self.assertEqual(action_to_notch(180), 9.)
        with self.assertRaises(ValueError): choose_action(self.model, env.observation(), np.zeros(181))

    def test_causal_switch_and_repair(self):
        # Verify the actual notification gate and anonymous normal-repair slot.
        x = torch.zeros(3, 114);x[:, 8] = .2;x[:, 9] = -.1
        x[0, 100] = 1.;x[1, 101] = 1.;x[2, 101] = 1.;x[2, 105] = 1.
        with torch.no_grad():
            got, _ = self.model(x)
            pre, _ = self.model.pre_event(x[0:1])
            repair, _ = self.model.normal_repair(x[1:2])
            event, _ = EventPolicy.forward(self.model, x[2:3])
        torch.testing.assert_close(got[0:1], pre)
        torch.testing.assert_close(got[1:2], repair)
        torch.testing.assert_close(got[2:3], event)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'model.pt';save_policy(self.model, path)
            other = load_policy(path)
            for k, v in self.model.state_dict().items(): self.assertTrue(torch.equal(v, other.state_dict()[k]))

    def test_gae_episode_boundaries(self):
        a, r = finite_horizon_gae(torch.tensor([1.,2.,3.]), torch.tensor([0.,1.,0.]),
                                 torch.zeros(3), 4., 1., 1.)
        torch.testing.assert_close(a, torch.tensor([3.,2.,7.]))
        torch.testing.assert_close(r, a)

    def test_rollout_snapshots_mutable_environment_arrays(self):
        obs = np.zeros(114, dtype=np.float32)
        mask = np.ones(181, dtype=bool)
        buffer = RolloutBuffer()
        buffer.add(obs, 90, 0., 0., False, 0., mask)
        obs[:] = 1.; mask[:] = False
        stored = buffer.tensors('cpu')
        self.assertTrue(torch.all(stored[0] == 0))
        self.assertTrue(stored[-1].all())

    def test_selection_preserves_task_identity(self):
        old = [dict(task_id='a',passed=True,energy_kwh=2.,lateness_s=0.),
               dict(task_id='b',passed=False,energy_kwh=0.,lateness_s=0.)]
        loss = [dict(task_id='a',passed=False,energy_kwh=0.,lateness_s=0.),
                dict(task_id='b',passed=True,energy_kwh=.1,lateness_s=0.)]
        self.assertFalse(accepts(loss, old, {'a'}))
        better = [dict(old[0],energy_kwh=1.),old[1]]
        self.assertTrue(accepts(better, old, {'a'}))
        with self.assertRaises(ValueError): accepts(better[:1],old,{'a'})

    def test_bc_ppo_keeps_frozen_branch(self):
        torch.manual_seed(5);model = CausalEventPolicy(EventPolicy(114).state_dict())
        before = {k:v.clone() for k,v in model.pre_event.state_dict().items()}
        cfg = TrainingConfig(seed=5,bc_steps=2,ppo_updates=1,rollout_steps=8,
                minibatch_size=4,bc_evaluation_interval=1,evaluation_interval=1)
        with tempfile.TemporaryDirectory() as d:
            result = train(model,SyntheticProvider(),Path(d)/'run',cfg)
            self.assertTrue(result['frozen_branches_unchanged'])
            load_policy(Path(d)/'run/selected.pt')
        for k,v in before.items(): self.assertTrue(torch.equal(v,model.pre_event.state_dict()[k]))


if __name__ == '__main__': unittest.main()
