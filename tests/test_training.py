import unittest
import tempfile
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from transfer.dagger import sample_batch
from transfer.finetune import Calibration, Trainer, Recipe, objective, sample
from transfer.train_demo import ContractModel, make_bank, tensors, FIXTURE_MIX, fit_fixture_calibration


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
        bank, families = make_bank()
        with self.assertRaises(ValueError):
            sample_batch(bank, families, np.random.default_rng(0))
        batch = sample_batch(bank, families, np.random.default_rng(0), FIXTURE_MIX)
        self.assertEqual(Counter(w.stream for w in batch), dict(N=7, D=2, heavy=1, post=6))
        model = ContractModel()
        model.paligemma_with_expert.paligemma = torch.nn.Linear(3, 2)
        tr = Trainer(model, self.cal, Recipe(steps=1, warmup=1, peak=.001))
        frozen = model.paligemma_with_expert.paligemma
        branches = (model.paligemma_with_expert.gemma_expert, model.action_in_proj,
                    model.action_out_proj, model.time_mlp_in, model.time_mlp_out)
        expected = {p for branch in branches for p in branch.parameters()}
        self.assertEqual(expected, {p for p in model.parameters() if p.requires_grad})
        self.assertEqual(expected, {p for g in tr.opt.param_groups for p in g["params"]})
        self.assertTrue(all(not p.requires_grad for p in frozen.parameters()))
        log = tr.update(*tensors(batch))
        self.assertTrue(all(p.grad is not None for p in expected))
        self.assertTrue(all(p.grad is None for p in frozen.parameters()))
        self.assertGreater(log["grad_norm"], 0.)
        self.assertFalse(torch.equal(tr.start["action_out_proj.weight"], model.action_out_proj.weight))
        self.assertFalse(model.action_out_proj._forward_hooks)

    def test_temporal_signal_and_reload(self):
        model = ContractModel()
        obs = torch.zeros(1, 18)
        issued = torch.zeros(1, 20)
        cal = fit_fixture_calibration(make_bank()[0])
        out = sample(model, obs, issued, cal, tau=0.)
        self.assertFalse(torch.allclose(out[:, 0], out[:, -1]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "expert.pt"
            Trainer(model, cal).save_expert(path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            other = ContractModel()
            other.load_state_dict(saved["expert"])
            recovered = sample(other, obs, issued, Calibration(**saved["calibration"]), tau=0.)
            torch.testing.assert_close(out, recovered)

    def test_sample(self):
        model = ContractModel()
        model.sample_actions = lambda device, obs, noise, num_steps: noise
        command = sample(model, None, torch.zeros(2, 20), self.cal, tau=0.)
        torch.testing.assert_close(command, torch.zeros_like(command))
        self.assertTrue(model.training)
