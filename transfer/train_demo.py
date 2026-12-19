"""CPU contract test on real fixture corrections with a tiny state-only network."""
import argparse
import numpy as np
import torch
from torch import nn

from .dagger import collect, solve, sample_batch, fixture_reference
from .demo import straight_policy
from .finetune import Calibration, Recipe, Trainer, sample
from .scene import Scene

FIXTURE_MIX = (("N", 7), ("D", 2), ("heavy", 1), ("post", 6))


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
        self.time_mlp_in = nn.Linear(19, 64)
        self.time_mlp_out = nn.Linear(64, 64)

    def velocity(self, observation, noisy, time):
        cond = torch.cat([observation, time[:, None]], dim=-1)
        h = self.time_mlp_out(torch.tanh(self.time_mlp_in(cond)))
        # A shared MLP without a position signal cannot order the H40 predictions.
        pos = torch.linspace(0, 1, 40, device=noisy.device)[:, None]
        freq = torch.arange(1, 33, device=noisy.device) * .25
        phase = torch.cat([(pos*freq).sin(), (pos*freq).cos()], dim=-1)
        h = self.action_in_proj(noisy) + h[:, None, :] + phase
        v = self.action_out_proj(self.paligemma_with_expert.gemma_expert(h))
        return v

    def forward(self, observation, actions, noise, time):
        noisy = torch.lerp(actions, noise, time[:, None, None])
        v = self.velocity(observation, noisy, time)
        return (v - (noise-actions)).square()

    def sample_actions(self, device, observation, noise, num_steps):
        x = noise
        for i in range(num_steps):
            time = torch.full((len(x),), 1-i/num_steps, device=device)
            x = x - self.velocity(observation, x, time)/num_steps
        return x


def make_bank():
    # All fixture conditions are static. Reserve the DYN label for moving targets.
    families = {"nominal", "offset", "heavy", "correction"}
    bank = []
    for name, stream, mass, rim in [("nominal", "N", 2, .125), ("offset", "D", 5, .145),
                                    ("heavy", "heavy", 10, .125)]:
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
    obs = torch.tensor(np.stack([np.r_[w.state, w.issued] for w in batch]), dtype=torch.float32)
    obs[:, 13] /= 10.  # payload in units of 10 kg
    return obs, expand(np.stack([w.commands for w in batch])), expand(np.stack([w.issued for w in batch]))


@torch.no_grad()
def probe(model, cal, batch):
    """One held-out trajectory. MAE is for the four movable sliders only."""
    obs, commands, issued = tensors(batch)
    predicted = sample(model, obs, issued, cal, generator=torch.Generator().manual_seed(31))
    channels = [0, 1, 8, 9]
    def mae(output):
        return 1000*(output-commands)[:, :16, channels].abs().mean().item()
    return mae(predicted), mae(issued[:, None, :])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", help="Optional path for the tiny model expert (.pt)")
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(1)
    bank, families = make_bank()
    rng = np.random.default_rng(7)
    cal = fit_fixture_calibration(bank)
    trainer = Trainer(ContractModel(), cal, Recipe(steps=600, peak=.003, floor=.0001,
                                                warmup=20, ema=.95))
    held_out = fixture_reference(Scene(7., .135), "probe")
    before, hold = probe(trainer.model, cal, held_out)
    for i in range(trainer.cfg.steps):
        batch = sample_batch(bank, families, rng, FIXTURE_MIX)
        log = trainer.update(*tensors(batch))
        if i == 0 or (i+1) % 100 == 0:
            print("step {step:02d}   loss {loss:.5f}   barrier {boundary:.5f}".format(**log))
    after, _ = probe(trainer.model, cal, held_out)
    print(f"7 kg fixture, 16-step MAE (mm): init={before:.2f} trained={after:.2f} hold={hold:.2f}")
    if args.save:
        trainer.save_expert(args.save)


def fit_fixture_calibration(windows):
    """Use training quantiles only. Constant padding has no physical range."""
    _, commands, issued = tensors(windows)
    residual = (commands-issued[:, None]).flatten(0, 1)
    low, high = torch.quantile(residual, torch.tensor([.01, .99]), dim=0)
    constant = high-low < 1e-5
    low[constant], high[constant] = -.001, .001
    low[[7, 15]], high[[7, 15]] = .119, .121
    return Calibration(low, high, -torch.ones(18), torch.ones(18))


if __name__ == "__main__":
    main()
