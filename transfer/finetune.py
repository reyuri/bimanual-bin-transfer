"""Action-expert tuning for an eager OpenPI PI0Pytorch configured with pi05=True."""
from dataclasses import asdict, dataclass
import math

import torch
from torch.nn import functional as F

J = [i for i in range(20) if i not in (7, 15)]
G = [7, 15]
MARGINS = [.005]*6 + [.015, .005, .002] + [.005]*4 + [.015, .022, .002, .022, .022]


@dataclass
class Calibration:
    q01: torch.Tensor       # [20], quantiles of residuals and absolute grippers
    q99: torch.Tensor       # [20]
    lower: torch.Tensor     # [18], absolute joint limits
    upper: torch.Tensor     # [18]

    def __post_init__(self):
        if any(v.dtype != torch.float32 or not torch.isfinite(v).all()
               for v in (self.q01, self.q99, self.lower, self.upper)):
            raise ValueError("Calibration requires finite float32 vectors")
        if [v.shape for v in (self.q01, self.q99, self.lower, self.upper)] != [
                (20,), (20,), (18,), (18,)]:
            raise ValueError("Expected calibration vectors of length 20/20/18/18")
        if not (torch.all(self.q99 > self.q01) and torch.all(self.upper > self.lower)):
            raise ValueError("Invalid calibration spans")

    def encode(self, commands, issued):
        if commands.shape[1:] != (40, 20) or issued.shape != (len(commands), 20):
            raise ValueError("Expected absolute commands [B,40,20] and previous command [B,20]")
        residual = commands.float().clone()
        residual[:, :, J] -= issued[:, None, J]
        normalized = 2 * (residual-self.q01) / (self.q99-self.q01) - 1
        return F.pad(normalized, (0, 12))

    def weights(self):
        scale2 = ((self.q99-self.q01)/2).square()
        joints = scale2[J].clamp_min(.35 * scale2[J].mean())
        joints[14:18] *= 1.50
        joints[[4, 5, 6, 11, 12, 13]] *= 1.15
        grip = scale2[G]
        return joints / joints.sum(), 1.22 * grip / grip.sum()

    def decode(self, actions, issued):
        out = self.q01 + (actions[..., :20] + 1.) * .5 * (self.q99-self.q01)
        out[:, :, J] += issued[:, None, J]
        return out


@torch.no_grad()
def sample(model, observation, issued, calibration, generator=None, tau=.6):
    """OpenPI inference. Absolute commands still require execution-time review."""
    noise = tau * torch.randn((len(issued), 40, 32), device=issued.device, generator=generator)
    was_training = model.training
    try:
        model.eval()
        actions = model.sample_actions(issued.device, observation, noise=noise, num_steps=10)
    finally:
        model.train(was_training)
    return calibration.decode(actions, issued)


def objective(velocity, target, noisy, time, issued, cal):
    """Group-weighted flow loss and early-window soft barriers, in float32."""
    sq = (velocity.float() - target.float()).square()
    tw = sq.new_ones(40)
    tw[:5], tw[5:16] = 4., 1.8
    tw /= tw.mean()
    jw, gw = cal.weights()
    joint_loss = ((sq[:, :, J] @ jw) * tw).mean(1)
    grip = ((sq[:, :, G] @ gw) * tw).mean(1)
    # Robustify the per-example gripper loss above the calibrated threshold.
    grip_loss = torch.where(grip <= .35, grip, 2*(.35*grip.clamp_min(1e-12)).sqrt() - .35)
    flow = (joint_loss + grip_loss).mean()

    x0 = noisy[:, :16, :20] - time[:, None, None] * velocity[:, :16, :20].float()
    raw = cal.q01 + .5 * (x0+1) * (cal.q99-cal.q01)
    absolute = raw[:, :, J] + issued[:, None, J]
    margin = raw.new_tensor(MARGINS)
    high = F.relu(absolute - cal.upper + margin)
    low = F.relu(cal.lower + margin - absolute)
    weight = (1-time[:, None]).clamp(.05, 1.)
    tail = raw.new_ones(16)
    tail[10:] = 1.5
    joints = ((high.square()+low.square()).sum(-1) * weight * tail).mean()
    gripper = (F.relu(.088 - raw[:, :, G]).square().sum(-1) * weight).mean()
    return flow, joints + gripper


def expert_parameters(model):
    if not getattr(model, "pi05", False):
        raise ValueError("A pi05=True model is required")
    model.requires_grad_(False)
    for branch in (model.paligemma_with_expert.gemma_expert, model.action_in_proj,
                   model.action_out_proj, model.time_mlp_in, model.time_mlp_out):
        branch.requires_grad_(True)
    model.paligemma_with_expert.paligemma.requires_grad_(False)
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def velocity_from_openpi(model, observation, actions, noise, time):
    """Capture the signed prediction before OpenPI reduces it to squared errors."""
    outputs = []
    handle = model.action_out_proj.register_forward_hook(
        lambda module, inputs, output: outputs.append(output))
    try:
        model(observation, actions, noise=noise, time=time)
    finally:
        handle.remove()
    if len(outputs) != 1 or outputs[0].shape != actions.shape or not outputs[0].requires_grad:
        raise RuntimeError("Expected one differentiable output projection in eager mode")
    return outputs[0]


@dataclass
class Recipe:
    steps: int = 4000
    peak: float = 3e-6
    floor: float = 2.5e-7
    warmup: int = 150
    ema: float = .9985
    anchor: float = .01
    bound: float = 2.

    def lr(self, step):
        if step <= self.warmup:
            return self.peak * step / self.warmup
        progress = (step-self.warmup) / max(1, self.steps-self.warmup)
        return self.floor + .5*(self.peak-self.floor)*(1+math.cos(math.pi*progress))


class Trainer:
    """Train only expert-side parameters. All tensors must be on the model device."""
    def __init__(self, model, calibration, recipe=None):
        self.cfg = recipe or Recipe()
        self.model = model.train()
        self.cal = calibration
        self.params = expert_parameters(model)
        self.opt = torch.optim.AdamW(self.params.values(), lr=self.cfg.peak)
        self.start = {k: p.detach().clone() for k, p in self.params.items()}
        self.ema = {k: p.clone() for k, p in self.start.items()}
        self.step = 0

    def update(self, observation, commands, issued, noise=None, time=None):
        cfg = self.cfg
        if self.step >= cfg.steps:
            raise ValueError("Training budget exhausted")
        actions = self.cal.encode(commands, issued)
        if time is None:
            time = torch.rand(len(actions), device=actions.device).pow(1/1.5)*.999 + .001
        if noise is None:
            noise = torch.randn_like(actions)
        noisy = torch.lerp(actions, noise, time[:, None, None])
        self.opt.zero_grad(set_to_none=True)
        pred = velocity_from_openpi(self.model, observation, actions, noise, time)
        flow, barrier = objective(pred, noise-actions, noisy, time, issued, self.cal)
        loss = flow + cfg.bound * barrier
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite objective")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(self.params.values()), .8, error_if_nonfinite=True)
        self.step += 1
        lr = cfg.lr(self.step)
        for group in self.opt.param_groups:
            group["lr"] = lr
        self.opt.step()
        pull = min(5e-4, cfg.anchor * lr / (.5*(cfg.peak+cfg.floor)) / cfg.steps)
        with torch.no_grad():
            for name, p in self.params.items():
                p.lerp_(self.start[name], pull)
                self.ema[name].lerp_(p.detach(), 1-cfg.ema)
        return dict(step=self.step, loss=loss.item(), flow=flow.item(),
                    boundary=barrier.item(), grad_norm=norm.item(), lr=lr)

    def save_expert(self, path):
        torch.save({"step": self.step, "ema": self.ema, "recipe": asdict(self.cfg),
                    "calibration": asdict(self.cal),
                    "expert": {k: p.detach() for k, p in self.params.items()}}, path)
