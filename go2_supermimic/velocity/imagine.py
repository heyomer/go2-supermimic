"""Imagined rollouts of the walking robot: the policy acts inside the world model and the 24 rewards of e26 are computed
from the predicted steps with the same code as in the environment, so their gradient reaches the policy."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from go2_supermimic.velocity import gait, rewards
from go2_supermimic.velocity import state as st
from go2_supermimic.velocity.world_model import ACTION_UNIT, scaled_memory, scaled_state

BASE_HALF_SIZE = (0.1881, 0.04675, 0.057)  # collision box of the base [m]
MAX_TILT = 0.8  # [rad]
CRITIC_DIM = st.STATE_DIM + st.MEMORY_DIM + 12 + 3 + 8 + st.CONTEXT_DIM


@dataclass(kw_only=True)
class ImagineCfg:
  horizon: int = 32
  gamma: float = 0.99
  lam: float = 0.95
  tilt_softness: float = 0.05
  """Width of the smooth step that replaces the tilt limit [rad]."""
  base_softness: float = 0.005
  """Width of the smooth step that replaces the contact of the base with the ground [m]."""
  critic_gradient: float = 1.0
  """Share of the slope of the critic that reaches the policy. With 0 the policy learns from the imagined rewards only."""
  compile: bool = True


def fall_probability(s: torch.Tensor, cfg: ImagineCfg) -> torch.Tensor:
  """Smooth version of the two terminations: tilt above 0.8 rad, or base on the ground."""
  up = -s[:, st.GRAVITY]
  tilt = torch.acos(up[:, 2].clamp(-1.0 + 1e-4, 1.0 - 1e-4))
  lowest_corner = s[:, 0] - (up.abs() * s.new_tensor(BASE_HALF_SIZE)).sum(-1)
  upright = 1.0 - torch.sigmoid((tilt - MAX_TILT) / cfg.tilt_softness)
  return 1.0 - upright * (1.0 - torch.sigmoid(-lowest_corner / cfg.base_softness))


def critic_input(s, m, a_prev, command, phase, xi) -> torch.Tensor:
  return torch.cat(
    (scaled_state(s), scaled_memory(m), a_prev.clamp(-10.0, 10.0) / ACTION_UNIT, command, gait.clock(phase), xi), dim=-1
  )


def final_value(critic, s, m, a_prev, command, phase, xi) -> torch.Tensor:
  """Value of the last imagined state for the policy objective.

  The policy gets a gradient from the robot state, the landing speed and the impact force only. The critic is accurate
  (R2 of 0.99), but its slope along the contact flags and the last action is not: the first have no values between 0 and
  1, the second always goes along with the state. In a test, those slopes were larger than the gradient of all rewards
  and made the policy worse, in imagination as well as in the simulator.
  """
  feet = st.split_memory(m)
  m = torch.cat(
    [value if name in ("landing_speed", "impact_force") else value.detach() for name, value in feet.items()], dim=-1
  )
  return critic(critic_input(s, m, a_prev.detach(), command, phase, xi)).squeeze(-1)


class Imagination:
  def __init__(self, cfg: ImagineCfg):
    self.cfg = cfg
    self._step_fn = torch.compile(self._step, dynamic=False) if cfg.compile else self._step

  def _step(self, s, m, a_prev, command, phase, xi, actor, wm):
    value_input = critic_input(s, m, a_prev, command, phase, xi)
    a = actor(st.policy_observation(s, command, a_prev, phase, noise=True))
    p = wm(s, m, a, a_prev, xi)
    r = rewards.total(rewards.compute(st.step_result(p.s, p.m, p.events, xi, a, a_prev, command, phase)))
    return p.s, p.m, a, gait.advance_phase(phase, command), r, fall_probability(p.s, self.cfg), value_input

  def rollout(self, wm, actor, critic, seed: dict[str, torch.Tensor]):
    """Imagine from states of the replay buffer. The command stays the same, a rollout is much shorter than 10 s.
    Returns the differentiable objective and the data for the critic."""
    cfg = self.cfg
    s, m, a_prev, phase = seed["s"], seed["m"], seed["a_prev"], seed["phase"]
    command, xi = seed["command"], seed["xi"]
    alive = torch.ones(s.shape[0], device=s.device)
    total, discount = torch.zeros_like(alive), 1.0
    all_rewards, all_alive, inputs = [], [alive], []
    for _ in range(cfg.horizon):
      s, m, a_prev, phase, r, fall, x = self._step_fn(s, m, a_prev, command, phase, xi, actor, wm)
      total = total + discount * alive * r
      alive = alive * (1.0 - fall)
      discount *= cfg.gamma
      all_rewards.append(r)
      all_alive.append(alive)
      inputs.append(x)
    inputs.append(critic_input(s, m, a_prev, command, phase, xi))
    value = final_value(critic, s, m, a_prev, command, phase, xi)
    value = value.detach() + cfg.critic_gradient * (value - value.detach())
    objective = total + discount * alive * value
    return objective, {
      "rewards": torch.stack(all_rewards, 1), "alive": torch.stack(all_alive, 1), "inputs": torch.stack(inputs, 1),
    }

  @torch.no_grad()
  def value_targets(self, critic, data) -> torch.Tensor:
    """TD(lambda) returns over the imagined steps."""
    cfg, r, alive = self.cfg, data["rewards"], data["alive"]
    v = critic(data["inputs"]).squeeze(-1)
    targets, following = torch.zeros_like(r), v[:, -1]
    for t in reversed(range(r.shape[1])):
      go_on = alive[:, t + 1] / alive[:, t].clamp(min=1e-6)
      following = r[:, t] + cfg.gamma * go_on * ((1.0 - cfg.lam) * v[:, t + 1] + cfg.lam * following)
      targets[:, t] = following
    return targets
