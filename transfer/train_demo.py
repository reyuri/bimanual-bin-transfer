"""CPU contract test on real fixture corrections with a tiny state-only network."""
import argparse
import numpy as np
import torch
from torch import nn

from .dagger import collect, solve, sample_batch
from .demo import straight_policy
from .finetune import Calibration, Recipe, Trainer
from .scene import Scene


class ContractModel(nn.Module):
    """A small API-compatible test double. No pretrained weights or image encoder."""
    pi05 = True

    def __init__(self):
        super().__init__()
        self.paligemma_with_expert = nn.Module()
        self.paligemma_with_expert.paligemma = nn.Identity()
        self.paligemma_with_expert.gemma_expert = nn.Sequential(
            nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())
        self.action_in_proj = nn.Linear(32, 64)
        self.action_out_proj = nn.Linear(64, 32)
        self.time_mlp_in = nn.Linear(15, 64)
        self.time_mlp_out = nn.Linear(64, 64)

    def forward(self, observation, actions, noise, time):
        noisy = torch.lerp(actions, noise, time[:, None, None])
        cond = torch.cat([observation, time[:, None]], dim=-1)
        h = self.time_mlp_out(torch.tanh(self.time_mlp_in(cond)))
        h = self.action_in_proj(noisy) + h[:, None, :]
        v = self.action_out_proj(self.paligemma_with_expert.gemma_expert(h))
        return (v - (noise-actions)).square()


def make_bank():
    # N/D/DYN here are sampler slots only. The fixture varies mass and rim, not motion.
    families = {"nominal", "offset", "heavy", "correction"}
    bank = []
    for name, stream, mass, rim in [("nominal", "N", 2, .125), ("offset", "D", 5, .145),
                                    ("heavy", "DYN", 10, .125)]:
        bank.extend(solve(Scene(mass, rim), name, families, stream))
    bank.extend(collect(Scene(), "correction", families, straight_policy))
    return bank, families


def tensors(batch):
    # Map four slide channels into a synthetic 20-channel layout to test plumbing.
    # Fixture lengths have no physical equivalence to robot joint angles.
    def expand(arr):
        out = torch.zeros((*arr.shape[:-1], 20))
        out[..., [0, 1, 8, 9]] = torch.tensor(arr, dtype=torch.float32)
        out[..., [7, 15]] = .12
        return out
    obs = torch.tensor(np.stack([w.state for w in batch]), dtype=torch.float32)
    return obs, expand(np.stack([w.commands for w in batch])), expand(np.stack([w.issued for w in batch]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", help="Optional path for the tiny model expert (.pt)")
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(1)
    bank, families = make_bank()
    rng = np.random.default_rng(7)
    cal = Calibration(-torch.ones(20), torch.ones(20), -torch.ones(18), torch.ones(18))
    trainer = Trainer(ContractModel(), cal, Recipe(steps=80, peak=.003, floor=.0005,
                                                warmup=5, ema=.95))
    for i in range(trainer.cfg.steps):
        batch = sample_batch(bank, families, rng)
        log = trainer.update(*tensors(batch))
        if i == 0 or (i+1) % 20 == 0:
            print("step {step:02d}   loss {loss:.5f}   barrier {boundary:.5f}".format(**log))
    if args.save:
        trainer.save_expert(args.save)


if __name__ == "__main__":
    main()
