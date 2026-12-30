"""SuperMimic training of the e26 walking task.

The same three phases per iteration as go2_supermimic/supermimic/train.py: one simulated step with the current policy plus
exploration noise, a few updates of the world model, and one update of the policy through imagined rollouts. The policy is
the network of e26: 53 inputs without normalization, hidden layers of 512, 256 and 128 units, ELU.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from go2_supermimic.supermimic.world_model import mlp
from go2_supermimic.velocity import state as st
from go2_supermimic.velocity.export import export_policy, write_deploy_cfg
from go2_supermimic.velocity.imagine import CRITIC_DIM, ImagineCfg, Imagination
from go2_supermimic.velocity.world_model import WalkingWorldModel

OBSERVATION_DIM = 53


@dataclass(kw_only=True)
class TrainCfg:
  num_envs: int = 4096
  iterations: int = 10_000
  warmup_iterations: int = 300
  """Iterations that only fit the world model, before the policy starts to change."""
  actor_ramp_iterations: int = 1000
  """The learning rate of the policy rises from zero over this many iterations."""
  # Data
  buffer_len: int = 500
  """Simulated steps kept for each robot."""
  action_noise: float = 0.1
  explore_frac: float = 0.25
  """Share of the robots with larger, slowly changing action noise, so the world model sees more than the policy does."""
  explore_noise: float = 0.3
  explore_theta: float = 2.0
  # World model
  wm_hidden: tuple[int, ...] = (1024, 1024, 1024)
  wm_window: int = 8
  wm_batch: int = 2048
  wm_updates: int = 4
  wm_prioritized_frac: float = 0.25
  """Share of each batch drawn from windows with many landings, lift-offs or a fall."""
  # Policy and critic
  actor_hidden: tuple[int, ...] = (512, 256, 128)
  critic_hidden: tuple[int, ...] = (512, 256, 128)
  horizon: int = 32
  imag_batch: int = 8192
  critic_gradient: float = 1.0
  """Share of the slope of the critic that reaches the policy. With 0 the policy learns from the imagined rewards only."""
  critic_epochs: int = 5
  critic_minibatches: int = 4
  # Optimization
  lr: float = 2e-4
  wm_lr_scale: float = 2.5
  """Learning rate of the world model relative to lr. It has to keep up with the changing policy."""
  actor_lr_scale: float = 0.2
  """Learning rate of the policy relative to lr."""
  lr_final_frac: float = 0.03
  lr_decay_iterations: int = 10_000
  grad_clip: float = 1.0
  grad_clip_elem: float = 0.1
  collapse_falls: float = 0.003
  """If more than this share of the robots falls per step twice in a row, after the robots walked with fewer falls, the
  last checkpoint is loaded again and the learning rates are halved."""
  walking_swing_height: float = 0.015
  """The robots count as walking once their feet swing this high [m]. A robot that only stands hardly falls either."""
  symmetry: bool = True
  """Mirror half of every batch left to right."""
  compile: bool = True
  # Run
  device: str = "cuda:0"
  seed: int = 42
  log_interval: int = 20
  save_interval: int = 500
  run_name: str = "e26"
  log_root: str = "logs/supermimic"
  resume: str = ""
  """Checkpoint to continue from, with its iteration count and learning rate schedule."""


class ReplayBuffer:
  """The last steps of every robot. A slot holds the values before the action and the events after it. The next state is
  in the following slot, unless ``cut`` marks a reset or a push in between."""

  SIZES = {
    "s": st.STATE_DIM, "m": st.MEMORY_DIM, "a": 12, "a_prev": 12, "command": 3, "phase": 4, "events": st.EVENT_DIM,
    "xi": st.CONTEXT_DIM,
  }

  def __init__(self, num_envs: int, length: int, device: str):
    self.n, self.length, self.device = num_envs, length, device
    self.data = {
      name: torch.zeros(num_envs, length, size, device=device, dtype=torch.float16 if name == "xi" else torch.float32)
      for name, size in self.SIZES.items()
    }
    self.cut = torch.zeros(num_envs, length, device=device)
    self.next, self.size = 0, 0

  def add(self, cut: torch.Tensor, **values: torch.Tensor) -> None:
    for name, value in values.items():
      self.data[name][:, self.next] = value.to(self.data[name].dtype)
    self.cut[:, self.next] = cut.float()
    self.next = (self.next + 1) % self.length
    self.size = min(self.size + 1, self.length)

  def _slot(self, index: torch.Tensor) -> torch.Tensor:
    return (self.next - self.size + index) % self.length

  def windows(self, batch: int, k: int) -> dict[str, torch.Tensor]:
    env = torch.randint(0, self.n, (batch, 1), device=self.device)
    start = torch.randint(0, self.size - k, (batch, 1), device=self.device)
    slots = self._slot(start + torch.arange(k + 1, device=self.device))
    out = {
      name: value[env, slots if name in ("s", "m") else slots[:, :k]].float() for name, value in self.data.items()
    }
    out["valid"] = torch.cumprod(1.0 - self.cut[env, slots[:, :k]], dim=1)
    return out

  def states(self, batch: int) -> dict[str, torch.Tensor]:
    env = torch.randint(0, self.n, (batch,), device=self.device)
    slot = self._slot(torch.randint(0, self.size, (batch,), device=self.device))
    return {name: self.data[name][env, slot].float() for name in ("s", "m", "a_prev", "command", "phase", "xi")}


def clip_grads(params, norm: float, elem: float = math.inf) -> bool:
  """Clip the gradients. False if they are not finite."""
  params = [p for p in params if p.grad is not None]
  total = nn.utils.clip_grad_norm_(params, norm)
  if elem < math.inf:
    for p in params:
      p.grad.clamp_(-elem, elem)
  return bool(torch.isfinite(total))


MIRROR_NAMES = {"s": "state", "m": "memory", "a": "action", "a_prev": "action", "xi": "context"}


class Trainer:
  def __init__(self, cfg: TrainCfg):
    from mjlab.envs import ManagerBasedRlEnv

    from go2_supermimic.velocity.env_cfg import e26_env_cfg

    self.cfg = cfg
    torch.manual_seed(cfg.seed)
    env_cfg = e26_env_cfg()
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.seed = cfg.seed
    self.env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)
    self.device = self.env.device
    obs, _ = self.env.reset()
    self.obs = obs["actor"]
    assert self.obs.shape[-1] == OBSERVATION_DIM
    # Spread the ends of the episodes, as RSL-RL does.
    self.env.episode_length_buf = torch.randint_like(self.env.episode_length_buf, self.env.max_episode_length)

    self.actor = mlp(OBSERVATION_DIM, cfg.actor_hidden, 12, act=nn.ELU).to(self.device)
    self.critic = mlp(CRITIC_DIM, cfg.critic_hidden, 1, act=nn.ELU).to(self.device)
    self.wm = WalkingWorldModel(cfg.wm_hidden).to(self.device)
    self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr, betas=(0.9, 0.95))
    self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
    self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=cfg.lr)
    self.imagination = Imagination(
      ImagineCfg(horizon=cfg.horizon, critic_gradient=cfg.critic_gradient, compile=cfg.compile)
    )
    self.mirror = st.Mirror(self.device)
    self.buffer = ReplayBuffer(cfg.num_envs, cfg.buffer_len, self.device)
    self.explore = torch.arange(cfg.num_envs, device=self.device) < int(cfg.explore_frac * cfg.num_envs)
    self.slow_noise = torch.zeros(cfg.num_envs, 12, device=self.device)
    self.a_prev = torch.zeros(cfg.num_envs, 12, device=self.device)

    self.iteration, self.lr_scale, self.ramp_start = 0, 1.0, cfg.warmup_iterations
    self.skipped, self.strikes, self.walked_once, self.last_checkpoint = 0, 0, False, None
    self.logs: dict[str, list[torch.Tensor]] = defaultdict(list)
    if cfg.resume:
      self.load(cfg.resume)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    self.log_dir = Path(cfg.log_root) / f"{stamp}_{cfg.run_name}"
    (self.log_dir / "params").mkdir(parents=True)
    with open(self.log_dir / "params" / "train.yaml", "w") as f:
      yaml.safe_dump({k: list(v) if isinstance(v, tuple) else v for k, v in asdict(cfg).items()}, f, sort_keys=False)
    write_deploy_cfg(self.log_dir)
    self.writer = SummaryWriter(str(self.log_dir))

  # Phase 1: simulate.

  @torch.no_grad()
  def collect(self) -> None:
    env, cfg = self.env, self.cfg
    before = {
      "s": st.read_state(env), "m": st.read_memory(env), "xi": st.read_context(env), "a_prev": self.a_prev,
      "command": env.command_manager.get_command("base_velocity").clone(),
      "phase": env.command_manager.get_term("gait").phase.clone(),
    }
    noise = cfg.action_noise * torch.randn_like(self.slow_noise)
    spread = cfg.explore_noise * math.sqrt(2.0 * cfg.explore_theta * env.step_dt)
    self.slow_noise = self.slow_noise * (1.0 - cfg.explore_theta * env.step_dt) + spread * torch.randn_like(noise)
    a = self.actor(self.obs) + torch.where(self.explore.unsqueeze(1), self.slow_noise, noise)
    pushed = st.pushed(env)
    pushed[:] = False
    obs, _, terminated, timed_out, extras = env.step(a)
    done = terminated | timed_out
    cut = done | pushed
    self.buffer.add(cut, a=a, events=env.step_events, **before)
    self.a_prev = torch.where(done.unsqueeze(1), 0.0, a)
    self.slow_noise = torch.where(done.unsqueeze(1), 0.0, self.slow_noise)
    self.obs = obs["actor"]
    self.logs["falls"].append(terminated.float().mean())
    for name, value in extras["log"].items():
      if name.startswith(("Episode_Reward", "Episode_Termination", "Metrics", "Diagnostics")):
        self.logs[name].append(torch.as_tensor(value, dtype=torch.float32, device=self.device))

  # Phase 2: fit the world model.

  def _mirror_half(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not self.cfg.symmetry:
      return batch
    n = batch["s"].shape[0] // 2
    return {
      name: value if name == "valid"
      else torch.cat((self.mirror(MIRROR_NAMES.get(name, name), value[:n]), value[n:]))
      for name, value in batch.items()
    }

  def _wm_batch(self) -> dict[str, torch.Tensor]:
    cfg = self.cfg
    priority = int(cfg.wm_batch * cfg.wm_prioritized_frac)
    uniform = self.buffer.windows(cfg.wm_batch - priority, cfg.wm_window)
    if priority:
      pool = self.buffer.windows(4 * priority, cfg.wm_window)
      contact = pool["m"][..., :4]
      changes = ((contact[:, 1:] - contact[:, :-1]).abs().sum(-1) * pool["valid"]).sum(1)
      score = changes + 4.0 * (pool["valid"][:, -1] < 0.5) + 0.01 * torch.rand_like(changes)
      best = score.topk(priority).indices
      uniform = {name: torch.cat((value, pool[name][best])) for name, value in uniform.items()}
      order = torch.randperm(cfg.wm_batch, device=self.device)
      uniform = {name: value[order] for name, value in uniform.items()}
    return self._mirror_half(uniform)

  def fit_world_model(self) -> None:
    for _ in range(self.cfg.wm_updates):
      loss, errors = self.wm.loss(self._wm_batch())
      self.opt_wm.zero_grad(set_to_none=True)
      loss.backward()
      if clip_grads(self.wm.parameters(), self.cfg.grad_clip):
        self.opt_wm.step()
      else:
        self.skipped += 1
    self.logs["WorldModel/loss"].append(loss.detach())
    for name, value in errors.items():
      self.logs[f"WorldModel/{name}"].append(value)

  # Phase 3: improve the policy in imagination.

  def improve_policy(self) -> None:
    cfg = self.cfg
    seed = self._mirror_half(self.buffer.states(cfg.imag_batch))
    self.wm.requires_grad_(False)
    objective, data = self.imagination.rollout(self.wm, self.actor, self.critic, seed)
    self.opt_actor.zero_grad(set_to_none=True)
    (-objective.mean()).backward()
    if clip_grads(self.actor.parameters(), cfg.grad_clip, cfg.grad_clip_elem) and bool(torch.isfinite(objective).all()):
      self.opt_actor.step()
    else:
      self.skipped += 1
    self.wm.requires_grad_(True)

    data = {name: value.detach() for name, value in data.items()}
    targets = self.imagination.value_targets(self.critic, data).flatten()
    inputs = data["inputs"][:, :-1].flatten(0, 1)
    size = len(targets) // cfg.critic_minibatches
    for _ in range(cfg.critic_epochs):
      order = torch.randperm(len(targets), device=self.device)
      for i in range(cfg.critic_minibatches):
        pick = order[i * size : (i + 1) * size]
        loss = (self.critic(inputs[pick]).squeeze(-1) - targets[pick]).square().mean()
        self.opt_critic.zero_grad(set_to_none=True)
        loss.backward()
        if clip_grads(self.critic.parameters(), cfg.grad_clip):
          self.opt_critic.step()
    self.logs["Imagination/reward_per_s"].append(data["rewards"].mean() / 0.02)
    self.logs["Imagination/survival"].append(data["alive"][:, -1].mean())
    self.logs["Imagination/critic_loss"].append(loss.detach())

  # The loop.

  def _set_learning_rates(self) -> None:
    cfg, it = self.cfg, self.iteration
    progress = min(1.0, it / cfg.lr_decay_iterations)
    decay = cfg.lr_final_frac + (1.0 - cfg.lr_final_frac) * 0.5 * (1.0 + math.cos(math.pi * progress))
    lr = cfg.lr * decay * self.lr_scale
    ramp = min(1.0, max(0.0, (it - self.ramp_start) / max(1, cfg.actor_ramp_iterations)))
    for optimizer, scale in ((self.opt_wm, cfg.wm_lr_scale), (self.opt_critic, 1.0), (self.opt_actor, ramp * cfg.actor_lr_scale)):
      for group in optimizer.param_groups:
        group["lr"] = lr * scale

  def run(self) -> None:
    cfg, started, first = self.cfg, time.time(), self.iteration
    while self.buffer.size <= cfg.wm_window + 1:
      self.collect()
    for self.iteration in range(first + 1, cfg.iterations + 1):
      self._set_learning_rates()
      self.collect()
      self.fit_world_model()
      if self.iteration > cfg.warmup_iterations:
        self.improve_policy()
      if self.iteration % cfg.log_interval == 0:
        self._write_logs((time.time() - started) / (self.iteration - first))
      if (self.iteration % cfg.save_interval == 0 or self.iteration == cfg.iterations) and self.strikes == 0:
        self.save()
    self.writer.close()

  def _write_logs(self, seconds_per_iteration: float) -> None:
    means = {name: float(torch.stack(values).mean()) for name, values in self.logs.items()}
    self.logs.clear()
    falls = means.pop("falls")
    means["Metrics/falls_per_robot_minute"] = falls * 3000.0
    # Same as RSL-RL: the sum over an episode of 20 s.
    means["Train/mean_reward"] = 20.0 * sum(v for k, v in means.items() if k.startswith("Episode_Reward/"))
    means["Perf/seconds_per_iteration"] = seconds_per_iteration
    for name, value in means.items():
      self.writer.add_scalar(name, value, self.iteration)
    show = {
      "reward": "Train/mean_reward", "vx,vy error": "Metrics/base_velocity/error_vel_xy",
      "falls/min": "Metrics/falls_per_robot_minute", "landing m/s": "Diagnostics/landing_speed",
      "impact N": "Diagnostics/impact_force", "swing m": "Diagnostics/swing_height",
      "model loss": "WorldModel/loss", "contact acc": "WorldModel/contact_accuracy",
    }
    left = seconds_per_iteration * (self.cfg.iterations - self.iteration) / 60.0
    line = [f"it {self.iteration}/{self.cfg.iterations}", f"{seconds_per_iteration:.2f} s/it", f"{left:.0f} min left"]
    line += [f"{label} {means[name]:.3g}" for label, name in show.items() if name in means]
    if self.skipped:
      line.append(f"skipped updates {self.skipped}")
    print(" | ".join(line), flush=True)
    self._guard(falls, means.get("Diagnostics/swing_height", 0.0))

  def _guard(self, falls: float, swing_height: float) -> None:
    """A policy that exploits errors of the world model shows up as many real falls."""
    if falls <= self.cfg.collapse_falls:
      self.walked_once, self.strikes = self.walked_once or swing_height > self.cfg.walking_swing_height, 0
      return
    if not self.walked_once or self.last_checkpoint is None:
      return
    self.strikes += 1
    if self.strikes >= 2:
      # The world model stays: it has just learned from the falls that the policy exploited.
      checkpoint = torch.load(self.last_checkpoint, map_location=self.device, weights_only=True)
      self.actor.load_state_dict(checkpoint["actor"])
      self.critic.load_state_dict(checkpoint["critic"])
      self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.lr, betas=(0.9, 0.95))
      self.lr_scale *= 0.5
      self.strikes, self.ramp_start = 0, self.iteration
      print(f"many falls: back to {self.last_checkpoint.name}, learning rates now x{self.lr_scale}", flush=True)

  def save(self) -> None:
    path = self.log_dir / f"model_{self.iteration}.pt"
    torch.save({
      "iteration": self.iteration, "lr_scale": self.lr_scale, "actor_hidden": list(self.cfg.actor_hidden),
      **{name: getattr(self, name).state_dict() for name in
         ("actor", "critic", "wm", "opt_actor", "opt_critic", "opt_wm")},
    }, path)
    export_policy(self.actor, self.log_dir)
    self.last_checkpoint = path
    print(f"saved {path} and exported it", flush=True)

  def load(self, path: str) -> None:
    checkpoint = torch.load(path, map_location=self.device, weights_only=True)
    for name in ("actor", "critic", "wm", "opt_actor", "opt_critic", "opt_wm"):
      getattr(self, name).load_state_dict(checkpoint[name])
    self.iteration, self.lr_scale = checkpoint["iteration"], checkpoint["lr_scale"]
    self.ramp_start = max(self.ramp_start, self.iteration)
    self.last_checkpoint = Path(path)
    print(f"continuing {path} at iteration {self.iteration}", flush=True)


def _parse_bool(text: str) -> bool:
  if text.lower() not in ("true", "false"):
    raise argparse.ArgumentTypeError("expected true or false")
  return text.lower() == "true"


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  for f in fields(TrainCfg):
    flag, default = f"--{f.name.replace('_', '-')}", f.default
    if isinstance(default, bool):
      parser.add_argument(flag, type=_parse_bool, default=default)
    elif isinstance(default, tuple):
      parser.add_argument(flag, type=int, nargs="+", default=list(default))
    else:
      parser.add_argument(flag, type=type(default), default=default)
  values = vars(parser.parse_args())
  Trainer(TrainCfg(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})).run()
