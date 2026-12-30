"""World model of the walking robot.

It predicts the change of the robot state, as in the chase task, and in addition what the contact rewards of e26 need:
whether each foot is on the ground, the speed and the peak force of a landing, joint torques and accelerations, and links
that touch the ground. The bookkeeping of the feet (timers, last step) is not learned, it follows from the predicted
contacts with the rules of contact.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from go2_supermimic.supermimic.world_model import mlp
from go2_supermimic.velocity import gait
from go2_supermimic.velocity import state as st
from go2_supermimic.velocity.contact_rules import IMPACT_WINDOW, MIN_AIR_TIME, NO_STEP

DYNAMICS_DIM = st.STATE_DIM + 24  # change of the state, torques, joint accelerations
LOGITS = (("contact", 4), ("recent_contact", 4), ("tapped", 4), ("links", 14))
LOGIT_DIM = sum(size for _, size in LOGITS)
OUT_DIM = DYNAMICS_DIM + 8 + LOGIT_DIM
LANDING_SPEED_UNIT, IMPACT_FORCE_UNIT = 0.3, 60.0
# When a contact changes within a control step, it changed in the middle of the step on average.
HALF_STEP = 0.5 * gait.STEP_DT


def _legs(hip: float, thigh: float, calf: float) -> tuple[float, ...]:
  return (hip,) * 4 + (thigh,) * 4 + (calf,) * 4


# Typical size of each value while walking, to bring everything to about 1. These are fixed on purpose. Statistics of the
# first data, as in the chase task, are far too small: at the start most robots lie still, and once they move, the
# predictions of the network explode.
STATE_CENTER = (0.34, 0.0, 0.0, -1.0, *(0.0,) * 6, *gait.DEFAULT_JOINT_POS, *(0.0,) * 12)
STATE_SCALE = (0.03, 0.1, 0.1, 0.05, *(0.25,) * 3, *(0.3,) * 3, *_legs(0.1, 0.15, 0.12), *(1.6,) * 12)
# Change of the state in one control step, then torque and joint acceleration.
CHANGE_SCALE = (
  0.002, 0.004, 0.004, 0.001, 0.02, 0.02, 0.03, 0.25, 0.15, 0.1, *_legs(0.02, 0.04, 0.035), *_legs(0.6, 0.9, 1.2)
)
EVENT_SCALE = (*_legs(3.5, 3.8, 5.3), *_legs(30.0, 40.0, 50.0))
FOOT_SCALE = (*(0.02,) * 4, *(0.5,) * 12, *(0.2,) * 4)
ACTION_UNIT = 0.8
# No imagined robot leaves these ranges: height, gravity, velocities, joint angles from the default pose, joint speeds.
STATE_LIMIT = (0.6, *(1.0,) * 3, *(4.0,) * 3, *(12.0,) * 3, *(3.0,) * 12, *(35.0,) * 12)


def scaled_state(s: torch.Tensor) -> torch.Tensor:
  return ((s - s.new_tensor(STATE_CENTER)) / s.new_tensor(STATE_SCALE)).clamp(-10.0, 10.0)


def foot_features(s: torch.Tensor) -> torch.Tensor:
  """Sole heights (4), and velocities of the feet in the base frame (12) and upwards (4)."""
  up = -s[:, st.GRAVITY].unsqueeze(1)
  position = gait.feet_in_base(s[:, st.JOINT_POS])
  velocity = (
    s[:, st.LIN_VEL].unsqueeze(1)
    + torch.linalg.cross(s[:, st.ANG_VEL].unsqueeze(1).expand_as(position), position)
    + gait.feet_velocity_in_base(s[:, st.JOINT_POS], s[:, st.JOINT_VEL])
  )
  height = s[:, st.HEIGHT] + (position * up).sum(-1) - gait.FOOT_RADIUS
  return torch.cat((height, velocity.flatten(1), (velocity * up).sum(-1)), dim=-1)


def memory_features(m: torch.Tensor) -> torch.Tensor:
  """Foot memory in ranges that suit a network."""
  f = st.split_memory(m)
  return torch.cat([
    f["contact"], *(f[name].clamp(max=1.0) for name in st.MEMORY[1:5]), f["landing_speed"], f["impact_force"] * 0.01,
    f["step_age"].clamp(max=1.0), f["tapped"],
  ], dim=-1)


def scaled_memory(m: torch.Tensor) -> torch.Tensor:
  return (memory_features(m) - 0.3) / 0.3


INPUT_DIM = st.STATE_DIM + 20 + st.MEMORY_DIM + 24 + st.CONTEXT_DIM


def robust(error: torch.Tensor) -> torch.Tensor:
  """error squared for small errors and 2 |error| - 1 beyond 1. A fall moves the joints a hundred times more than walking:
  squared, a few falls decided every update of the network and it learned nothing else."""
  return 2.0 * F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")


def straight_through(logit: torch.Tensor) -> torch.Tensor:
  """0 or 1, with the gradient of the probability."""
  p = torch.sigmoid(logit)
  return (p > 0.5).to(p.dtype) + p - p.detach()


@dataclass
class Prediction:
  s: torch.Tensor
  m: torch.Tensor
  events: torch.Tensor
  logits: torch.Tensor
  landing_speed: torch.Tensor  # if a foot lands in this step [m/s]
  impact_force: torch.Tensor  # highest force since the landing, if the foot is in its impact window [N]


def advance_memory(m, contact, tapped, landing_speed, impact_force) -> torch.Tensor:
  """Foot memory one control step later.

  contact and tapped are 0 or 1 and may carry a gradient. The predicted landing speed and force keep theirs, too. The
  timers have none: when a contact changes is a jump, and a gradient through it pointed the wrong way in tests.
  """
  f, dt = st.split_memory(m), gait.STEP_DT
  was_down, is_down = f["contact"] > 0.5, contact > 0.5
  air, stance = f["current_air_time"], f["current_contact_time"]
  # The drop from the spawn height is not a step.
  seen_ground = was_down | (f["last_contact_time"] > 0)
  touched, lifted = is_down & ~was_down, ~is_down & was_down
  landed = touched & seen_ground
  step = landed & (air + HALF_STEP >= MIN_AIR_TIME)
  held_force = torch.where(step, 0.0, f["impact_force"])
  in_window = landed | (was_down & is_down & (stance < IMPACT_WINDOW - 0.25 * HALF_STEP))
  new = {
    "contact": contact,
    "current_air_time": torch.where(is_down, 0.0, torch.where(was_down, HALF_STEP, air + dt)),
    "last_air_time": torch.where(touched, air + HALF_STEP, f["last_air_time"]),
    "current_contact_time": torch.where(is_down, torch.where(was_down, stance + dt, HALF_STEP), 0.0),
    "last_contact_time": torch.where(lifted, stance + HALF_STEP, f["last_contact_time"]),
    "landing_speed": torch.where(
      step, landing_speed, torch.where(landed, torch.maximum(f["landing_speed"], landing_speed), f["landing_speed"])
    ),
    "impact_force": torch.where(in_window, torch.maximum(held_force, impact_force), held_force),
    "step_age": torch.where(step, 0.0, (f["step_age"] + dt).clamp(max=NO_STEP)),
    "tapped": torch.where(step, 0.0, torch.maximum(f["tapped"], tapped)),
  }
  return torch.cat([new[name] for name in st.MEMORY], dim=-1)


class WalkingWorldModel(nn.Module):
  def __init__(self, hidden: tuple[int, ...]):
    super().__init__()
    self.net = mlp(INPUT_DIM, hidden, OUT_DIM)

  def forward(self, s, m, a, a_prev, xi) -> Prediction:
    feet = (foot_features(s) / s.new_tensor(FOOT_SCALE)).clamp(-10.0, 10.0)
    actions = torch.cat((a, a_prev), dim=-1).clamp(-10.0, 10.0) / ACTION_UNIT
    y = self.net(torch.cat((scaled_state(s), feet, scaled_memory(m), actions, xi), dim=-1))
    dynamics = y[:, :DYNAMICS_DIM] * s.new_tensor(CHANGE_SCALE + EVENT_SCALE)
    landing_speed = F.softplus(y[:, DYNAMICS_DIM : DYNAMICS_DIM + 4]) * LANDING_SPEED_UNIT
    impact_force = F.softplus(y[:, DYNAMICS_DIM + 4 : DYNAMICS_DIM + 8]) * IMPACT_FORCE_UNIT
    logits = y[:, DYNAMICS_DIM + 8 :]
    limit = s.new_tensor(STATE_LIMIT)
    center = s.new_tensor((0.0,) * 10 + gait.DEFAULT_JOINT_POS + (0.0,) * 12)
    s_next = torch.clamp(s + dynamics[:, : st.STATE_DIM], center - limit, center + limit)
    gravity = F.normalize(s_next[:, st.GRAVITY], dim=-1)
    s_next = torch.cat((s_next[:, st.HEIGHT], gravity, s_next[:, st.LIN_VEL.start :]), dim=-1)
    contact, recent, tapped, links = straight_through(logits).split([size for _, size in LOGITS], dim=-1)
    m_next = advance_memory(m, contact, tapped, landing_speed, impact_force)
    events = torch.cat((dynamics[:, st.STATE_DIM :], recent, links), dim=-1)
    return Prediction(s_next, m_next, events, logits, landing_speed, impact_force)

  def loss(self, w: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """k-step autoregressive loss. s and m are (B, k + 1, ...), the rest (B, k, ...). valid (B, k) masks everything after
    a reset or a push."""
    k = w["a"].shape[1]
    change, event = w["s"].new_tensor(CHANGE_SCALE), w["s"].new_tensor(EVENT_SCALE)
    s, m = w["s"][:, 0], w["m"][:, 0]
    total, errors = 0.0, {}
    count = w["valid"].sum().clamp(min=1.0)
    for j in range(k):
      valid, target, feet = w["valid"][:, j], w["s"][:, j + 1], st.split_memory(w["m"][:, j + 1])
      events = w["events"][:, j]
      p = self(s, m, w["a"][:, j], w["a_prev"][:, j], w["xi"][:, j])
      state_error = (p.s - target) / change
      event_error = (p.events[:, :24] - events[:, :24]) / event
      labels = torch.cat(
        (feet["contact"], events[:, st.RECENT_CONTACT], feet["tapped"], events[:, st.LINK_CONTACT]), dim=-1
      )
      flags = F.binary_cross_entropy_with_logits(p.logits, labels, reduction="none")
      # A foot that took a step within this control step, and a foot in its impact window.
      stepped = (feet["step_age"] < gait.STEP_DT - 1e-3).float()
      stance = feet["current_contact_time"]
      window = ((stance > 0) & (stance < gait.STEP_DT + IMPACT_WINDOW - 1e-3)).float()
      speed_error = F.smooth_l1_loss(p.landing_speed, feet["landing_speed"], reduction="none", beta=0.1) / 0.1
      force_error = F.smooth_l1_loss(p.impact_force, feet["impact_force"], reduction="none", beta=20.0) / 20.0
      per_window = (
        robust(state_error).mean(-1) + 0.25 * robust(event_error).mean(-1) + 0.5 * flags.mean(-1)
        + 0.25 * (speed_error * stepped).mean(-1) + 0.25 * (force_error * window).mean(-1)
      )
      total = total + (per_window * valid).sum()
      if j == 0:
        with torch.no_grad():
          v = valid.unsqueeze(-1)
          mean = lambda x, mask: (x * mask * v).sum() / (mask * v).sum().clamp(min=1.0)  # noqa: E731
          errors = {
            "velocity_error_mps": mean((p.s - target)[:, st.LIN_VEL].abs(), torch.ones_like(target[:, st.LIN_VEL])),
            "contact_accuracy": mean(((p.logits[:, :4] > 0) == (labels[:, :4] > 0.5)).float(), torch.ones_like(stepped)),
            "landing_speed_error_mps": mean((p.landing_speed - feet["landing_speed"]).abs(), stepped),
            "impact_force_error_N": mean((p.impact_force - feet["impact_force"]).abs(), window),
          }
      s, m = p.s, p.m
    return total / count, errors
