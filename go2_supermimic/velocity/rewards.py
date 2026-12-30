"""The 24 reward terms of e26, with the same formulas, parameters and weights as unitree_rl_lab (branch gait-iits).

One function computes them all from a StepResult. The simulated environment fills it from the simulator and the imagined
rollouts fill it from the world model, so the two cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from go2_supermimic.velocity import gait

WEIGHTS: dict[str, float] = {
  # -- task
  "track_lin_vel_xy": 1.5,
  "track_ang_vel_z": 0.75,
  # -- base
  "base_linear_velocity": -10.0,
  "base_angular_velocity": -0.5,
  "joint_vel": -0.001,
  "joint_acc": -2.5e-7,
  "joint_torques": -2e-4,
  "action_rate": -0.1,
  "dof_pos_limits": -10.0,
  "energy": -2e-5,
  # -- robot
  "flat_orientation_l2": -2.5,
  "joint_pos": -0.7,
  "hip_deviation": -5.0,
  # -- feet
  "feet_air_time": 0.1,
  "air_time_variance": -1.0,
  "feet_slide": -0.1,
  "gait_contact": 1.0,
  "swing_trajectory": 0.5,
  "stand_contact": 0.25,  # counts the feet, so 1.0 with all four on the ground
  "soft_landing": 1.5,
  "soft_impact": 1.5,
  "landing_speed_penalty": -0.5,
  "impact_force_penalty": -0.5,
  # -- other
  "undesired_contacts": -1.0,
}

TRACKING_VARIANCE = 0.25  # std squared of the tracking rewards
STAND_STILL_SCALE = 5.0  # of joint_pos at zero command
AIR_TIME_THRESHOLD = 0.5  # [s]
MAX_INTERVAL = 0.75  # a foot without a step for longer than this earns nothing [s]
LANDING_SPEED_SCALE = 0.4  # landing speed that halves the soft_landing score [m/s]
IMPACT_FORCE_SCALE = 60.0  # peak force of the first 30 ms that halves the soft_impact score [N]
LANDING_SPEED_RANGE = (0.2, 0.8)  # no penalty below, full penalty from there on [m/s]
IMPACT_FORCE_RANGE = (60.0, 200.0)  # [N]
SOFT_LIMIT_FACTOR = 0.9
# Joint limits of the Go2 in policy order [rad]
JOINT_LIMITS = (
  ((-1.0472, 1.0472),) * 4
  + ((-1.5708, 3.4907),) * 2
  + ((-0.5236, 4.5379),) * 2
  + ((-2.7227, -0.83776),) * 4
)


@dataclass
class StepResult:
  """One control step. Joints are in policy order, feet are ordered FL, FR, RL, RR. Contact flags are 0 or 1."""

  command: torch.Tensor  # vx, vy, yaw rate (N, 3)
  phase: torch.Tensor  # clock during the step (N, 4)
  action: torch.Tensor  # raw policy output (N, 12)
  last_action: torch.Tensor
  lin_vel: torch.Tensor  # of the base center of mass, base frame (N, 3)
  ang_vel: torch.Tensor  # base frame (N, 3)
  gravity: torch.Tensor  # unit vector in the base frame (N, 3)
  height: torch.Tensor  # of the base above the ground (N, 1)
  joint_pos: torch.Tensor  # (N, 12)
  joint_vel: torch.Tensor
  joint_acc: torch.Tensor  # during the last physics step
  torque: torch.Tensor  # applied during the last physics step
  com: torch.Tensor  # base center of mass in the base frame (N, 3)
  contact: torch.Tensor  # foot on the ground at the end of the step (N, 4)
  recent_contact: torch.Tensor  # foot on the ground in one of the last three physics steps
  landed: torch.Tensor  # foot touched down during the step
  last_air_time: torch.Tensor  # length of the last finished swing and stance [s]
  last_contact_time: torch.Tensor
  landing_speed: torch.Tensor  # of the last step [m/s]
  impact_force: torch.Tensor  # of the last step [N]
  step_age: torch.Tensor  # time since the last step [s]
  tapped: torch.Tensor  # the foot touched the ground twice in the last step
  undesired_contacts: torch.Tensor  # number of links other than the feet that touch something (N,)


def foot_motion(x: StepResult) -> tuple[torch.Tensor, torch.Tensor]:
  """Height of the soles above the ground and horizontal speed of the feet, both (N, 4)."""
  up = -x.gravity.unsqueeze(1)
  position = gait.feet_in_base(x.joint_pos)
  sole_height = x.height + (position * up).sum(-1) - gait.FOOT_RADIUS
  arm = position - x.com.unsqueeze(1)
  velocity = (
    x.lin_vel.unsqueeze(1)
    + torch.linalg.cross(x.ang_vel.unsqueeze(1).expand_as(arm), arm)
    + gait.feet_velocity_in_base(x.joint_pos, x.joint_vel)
  )
  horizontal = velocity - (velocity * up).sum(-1, keepdim=True) * up
  # The small number keeps the gradient finite for a foot at rest.
  return sole_height, (horizontal.square().sum(-1) + 1e-10).sqrt()


def _norm(x: torch.Tensor) -> torch.Tensor:
  return (x.square().sum(1) + 1e-12).sqrt()


def velocity_tracking(x: StepResult) -> torch.Tensor:
  """1 for perfect tracking, 0 for standing still under a clear command, always 0 for a standing command."""
  speed = torch.linalg.vector_norm(x.command[:, :2], dim=1)
  xy_error = _norm(x.command[:, :2] - x.lin_vel[:, :2])
  yaw_error = (x.command[:, 2] - x.ang_vel[:, 2]).abs()
  tracking = 1.0 - torch.maximum(xy_error / speed.clamp_min(0.2), yaw_error / x.command[:, 2].abs().clamp_min(0.5))
  return tracking.clamp_min(0.0) * gait.moving(x.command)


def _excess(value: torch.Tensor, limits: tuple[float, float], recent: torch.Tensor) -> torch.Tensor:
  low, high = limits
  return (((value - low) / (high - low)).clamp(0.0, 1.0) * recent).mean(dim=1)


def soft_joint_limits(like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  low, high = like.new_tensor(JOINT_LIMITS).unbind(-1)
  middle, half = 0.5 * (low + high), 0.5 * (high - low) * SOFT_LIMIT_FACTOR
  return middle - half, middle + half


def compute(x: StepResult) -> dict[str, torch.Tensor]:
  """Unweighted value of every term, each (N,)."""
  tracking = velocity_tracking(x)
  standing = ~gait.moving(x.command)
  stance = gait.in_stance(x.phase)
  sole_height, foot_speed = foot_motion(x)

  joint_error = x.joint_pos - gait.joint_target(x.phase, x.command)
  # Not the stand threshold of the clock: as in e26, only an exact zero command counts here.
  zero_command = torch.linalg.vector_norm(x.command, dim=1) <= 0.0
  joint_error_norm = _norm(joint_error)

  lift_error = gait.swing_reference(x.phase) - sole_height
  lift_error = torch.where(lift_error < 0.0, 0.2 * lift_error, lift_error)
  lift_score = torch.exp(-torch.square(lift_error / (0.5 * gait.SWING_HEIGHT)))

  recent = (x.step_age <= MAX_INTERVAL).to(x.lin_vel.dtype)
  valid_step = recent * (1.0 - x.tapped)
  low, high = soft_joint_limits(x.joint_pos)
  walking_planar = torch.linalg.vector_norm(x.command[:, :2], dim=1) > 0.1

  return {
    "track_lin_vel_xy": torch.exp(-(x.command[:, :2] - x.lin_vel[:, :2]).square().sum(1) / TRACKING_VARIANCE),
    "track_ang_vel_z": torch.exp(-(x.command[:, 2] - x.ang_vel[:, 2]).square() / TRACKING_VARIANCE),
    "base_linear_velocity": x.lin_vel[:, 2].square(),
    "base_angular_velocity": x.ang_vel[:, :2].square().sum(1),
    "joint_vel": x.joint_vel.square().sum(1),
    "joint_acc": x.joint_acc.square().sum(1),
    "joint_torques": x.torque.square().sum(1),
    "action_rate": (x.action - x.last_action).square().sum(1),
    "dof_pos_limits": ((low - x.joint_pos).clamp_min(0.0) + (x.joint_pos - high).clamp_min(0.0)).sum(1),
    "energy": (x.joint_vel.abs() * x.torque.abs()).sum(1),
    "flat_orientation_l2": x.gravity[:, :2].square().sum(1),
    "joint_pos": torch.where(zero_command, STAND_STILL_SCALE * joint_error_norm, joint_error_norm),
    "hip_deviation": joint_error[:, :4].square().sum(1),
    "feet_air_time": ((x.last_air_time - AIR_TIME_THRESHOLD) * x.landed * x.contact).sum(1) * walking_planar,
    "air_time_variance": torch.var(x.last_air_time.clamp(max=0.5), dim=1)
    + torch.var(x.last_contact_time.clamp(max=0.5), dim=1),
    "feet_slide": (foot_speed * x.recent_contact).sum(1),
    "gait_contact": tracking * torch.where(stance, x.contact, 1.0 - x.contact).mean(1),
    "swing_trajectory": tracking * (lift_score * ~stance * (1.0 - x.contact)).sum(1),
    "stand_contact": x.contact.sum(1) * standing,
    "soft_landing": tracking * (valid_step / (1.0 + (x.landing_speed / LANDING_SPEED_SCALE).square())).mean(1),
    "soft_impact": tracking * (valid_step / (1.0 + (x.impact_force / IMPACT_FORCE_SCALE).pow(4))).mean(1),
    "landing_speed_penalty": _excess(x.landing_speed, LANDING_SPEED_RANGE, recent),
    "impact_force_penalty": _excess(x.impact_force, IMPACT_FORCE_RANGE, recent),
    "undesired_contacts": x.undesired_contacts,
  }


def total(terms: dict[str, torch.Tensor]) -> torch.Tensor:
  """Weighted sum per control step, as the reward manager adds it up."""
  return sum(WEIGHTS[name] * value for name, value in terms.items()) * gait.STEP_DT
