import unittest
from collections import Counter

import numpy as np
import torch
from transfer.dagger import sample_batch
from transfer.finetune import Calibration, Trainer, Recipe, objective, sample
from transfer.train_demo import ContractModel, make_bank, tensors


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.cal = Calibration(-torch.ones(20), torch.ones(20), -torch.ones(18), torch.ones(18))

    def test_roundtrip(self):
        issued = torch.rand(2, 20)
        commands = torch.rand(2, 40, 20)
        actions = self.cal.encode(commands, issued)
        self.assertEqual(actions.shape, (2, 40, 32))
        torch.testing.assert_close(self.cal.decode(actions, issued), commands)
        torch.testing.assert_close(actions[:, :, 7], commands[:, :, 7])
        self.assertEqual(actions[:, :, 20:].count_nonzero(), 0)

    def test_boundary_and_padding(self):
        v = torch.zeros(1, 40, 32)
        noisy = v.clone()
        noisy[:, :, [7, 15]] = .12
        target = v.clone()
        target[:, :, 20:] = 100
        def losses():
            return objective(v, target, noisy, torch.tensor([.5]), torch.zeros(1, 20), self.cal)
        self.assertEqual(losses()[0].item(), 0.)
        noisy[:, 16:, 0] = 2.
        self.assertEqual(losses()[1].item(), 0.)
        noisy[:, 15, 0] = 2.
        self.assertGreater(losses()[1].item(), 0.)

    def test_update(self):
        batch = sample_batch(*make_bank(), np.random.default_rng(0))
        self.assertEqual(Counter(w.stream for w in batch), dict(N=7, D=2, DYN=1, post=6))
        model = ContractModel()
        model.paligemma_with_expert.paligemma = torch.nn.Linear(3, 2)
        tr = Trainer(model, self.cal, Recipe(steps=1, warmup=1, peak=.001))
        self.assertFalse(model.paligemma_with_expert.paligemma.weight.requires_grad)
        log = tr.update(*tensors(batch))
        self.assertGreater(log["grad_norm"], 0.)
        self.assertFalse(torch.equal(tr.start["action_out_proj.weight"], model.action_out_proj.weight))
        self.assertFalse(model.action_out_proj._forward_hooks)

    def test_sample(self):
        model = ContractModel()
        model.sample_actions = lambda device, obs, noise, num_steps: noise
        command = sample(model, None, torch.zeros(2, 20), self.cal, tau=0.)
        torch.testing.assert_close(command, torch.zeros_like(command))
        self.assertTrue(model.training)
