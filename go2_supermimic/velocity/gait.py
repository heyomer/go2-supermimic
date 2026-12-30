"""Go2 kinematics, joint order, trot clock and the joint targets that follow it.

Pure functions of tensors, used by the simulated environment and by the imagined rollouts. Same formulas as gait.py and
gait_ik.py in unitree_rl_lab (branch gait-iits). The clock is adapted from basic-locomotion-isaaclab
(https://github.com/iit-DLSLab/basic-locomotion-isaaclab, BSD-3-Clause, (c) 2025 DLS Lab, Istituto Italiano di
Tecnologia).
"""

from __future__ import annotations

import math

import torch

# Legs and joints in the order of the policy, which is the order of Isaac Lab.
LEGS = ("FL", "FR", "RL", "RR")
JOINT_NAMES = tuple(f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf") for leg in LEGS)
# Same order for the torques and all other joint values.
DEFAULT_JOINT_POS = (0.0,) * 4 + (0.72,) * 4 + (-1.40,) * 4
ACTION_SCALE = 0.25
STEP_DT = 0.02

# Go2 geometry [m]
LINK = 0.213  # thigh and calf length
HIP_OFFSET = 0.0955  # from the hip axis sideways to the leg plane
HIP_X = 0.1934  # hip axis from the base center
HIP_Y = 0.0465
FOOT_RADIUS = 0.022
SIDE = (1.0, -1.0, 1.0, -1.0)
END = (1.0, 1.0, -1.0, -1.0)

# Trot clock
STEP_FREQ = 1.4  # at zero planar speed [Hz]
STEP_FREQ_MAX = 2.4  # at and above SPEED_AT_MAX_FREQ [Hz]
SPEED_AT_MAX_FREQ = 1.0  # [m/s]
DUTY_FACTOR = 0.65
PHASE_OFFSET = (0.0, 0.5, 0.5, 0.0)
STAND_THRESHOLD = 0.1  # commands with a smaller norm (vx, vy, yaw rate) are standing commands
SWING_HEIGHT = 0.04


def moving(command: torch.Tensor) -> torch.Tensor:
  """False for a standing command."""
  return torch.linalg.vector_norm(command, dim=1) >= STAND_THRESHOLD


def frequency(command: torch.Tensor) -> torch.Tensor:
  """Step frequency for a velocity command [Hz]. Shape is (N, 1)."""
  speed = torch.linalg.vector_norm(command[:, :2], dim=1, keepdim=True)
  return STEP_FREQ + (speed / SPEED_AT_MAX_FREQ).clamp(max=1.0) * (STEP_FREQ_MAX - STEP_FREQ)


def advance_phase(phase: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
  """Clock one control step later. It is held at the start of the cycle for a standing command."""
  start = phase.new_tensor(PHASE_OFFSET).expand_as(phase)
  return torch.where(moving(command).unsqueeze(1), (phase + STEP_DT * frequency(command)) % 1.0, start)


def clock(phase: torch.Tensor) -> torch.Tensor:
  """What the policy sees: sin of the four legs, then cos."""
  angle = 2.0 * math.pi * phase
  return torch.cat((torch.sin(angle), torch.cos(angle)), dim=1)


def in_stance(phase: torch.Tensor) -> torch.Tensor:
  return phase < DUTY_FACTOR


def swing_progress(phase: torch.Tensor) -> torch.Tensor:
  """0 at lift-off, 1 at touchdown."""
  return ((phase - DUTY_FACTOR) / (1.0 - DUTY_FACTOR)).clamp(0.0, 1.0)


def swing_reference(phase: torch.Tensor) -> torch.Tensor:
  """Height of the sole along a raised cosine, zero in stance."""
  return 0.5 * SWING_HEIGHT * (1.0 - torch.cos(2.0 * math.pi * swing_progress(phase)))


def by_leg(joints: torch.Tensor) -> torch.Tensor:
  """(N, 12) in policy order to (N, 4 legs, hip thigh calf)."""
  return joints.view(-1, 3, 4).transpose(1, 2)


def leg_fk(q: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
  """Foot position from the hip for (hip, thigh, calf) angles. Shape is (..., 4 legs, 3)."""
  hip, thigh, calf = q.unbind(-1)
  x = -LINK * (torch.sin(thigh) + torch.sin(thigh + calf))
  reach = LINK * (torch.cos(thigh) + torch.cos(thigh + calf))
  y = side * HIP_OFFSET * torch.cos(hip) + reach * torch.sin(hip)
  z = side * HIP_OFFSET * torch.sin(hip) - reach * torch.cos(hip)
  return torch.stack((x, y, z), dim=-1)


def leg_ik(foot: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
  """Inverse of leg_fk with the knee bent backwards. A foot out of reach gives the nearly straight leg."""
  x, y, z = foot.unbind(-1)
  reach = (y.square() + z.square() - HIP_OFFSET**2).clamp_min(1e-6).sqrt()
  hip = torch.atan2(z, y) + torch.atan2(reach, side * HIP_OFFSET)
  cos_calf = (x.square() + reach.square()) / (2.0 * LINK**2) - 1.0
  calf = -torch.acos(cos_calf.clamp(-0.999, 0.999))
  thigh = torch.atan2(-x, reach) - torch.atan2(torch.sin(calf), 1.0 + torch.cos(calf))
  return torch.stack((hip, thigh, calf), dim=-1)


def feet_in_base(joint_pos: torch.Tensor) -> torch.Tensor:
  """Foot positions from the base center, in the base frame. Shape is (N, 4, 3)."""
  side, end = joint_pos.new_tensor(SIDE), joint_pos.new_tensor(END)
  hips = torch.stack((HIP_X * end, HIP_Y * side, torch.zeros_like(side)), dim=-1)
  return hips + leg_fk(by_leg(joint_pos), side)


def feet_velocity_in_base(joint_pos: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
  """Foot velocities that the joints alone cause, in the base frame. Shape is (N, 4, 3)."""
  side = joint_pos.new_tensor(SIDE)
  hip, thigh, calf = by_leg(joint_pos).unbind(-1)
  d_hip, d_thigh, d_calf = by_leg(joint_vel).unbind(-1)
  knee, d_knee = thigh + calf, d_thigh + d_calf
  reach = LINK * (torch.cos(thigh) + torch.cos(knee))
  d_reach = -LINK * (torch.sin(thigh) * d_thigh + torch.sin(knee) * d_knee)
  offset = side * HIP_OFFSET
  x = -LINK * (torch.cos(thigh) * d_thigh + torch.cos(knee) * d_knee)
  y = (reach * torch.cos(hip) - offset * torch.sin(hip)) * d_hip + d_reach * torch.sin(hip)
  z = (reach * torch.sin(hip) + offset * torch.cos(hip)) * d_hip - d_reach * torch.cos(hip)
  return torch.stack((x, y, z), dim=-1)


def joint_target(phase: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
  """Joint angles of the trot in policy order, by inverse kinematics on flat ground.

  In stance each foot moves back with the commanded velocity, including the yaw rate. In swing it returns along the
  raised cosine. The middle of the step is the foot position in the default pose. For a standing command the target is
  the default pose.
  """
  default = phase.new_tensor(DEFAULT_JOINT_POS)
  side, end = phase.new_tensor(SIDE), phase.new_tensor(END)
  middle = leg_fk(by_leg(default.unsqueeze(0))[0], side)
  foot_x, foot_y = HIP_X * end + middle[:, 0], HIP_Y * side + middle[:, 1]
  # Position along the step: 0.5 at touchdown, -0.5 at lift-off.
  along = torch.where(
    in_stance(phase), 0.5 - phase / DUTY_FACTOR, -0.5 * torch.cos(math.pi * swing_progress(phase))
  )
  stance_time = DUTY_FACTOR / frequency(command)
  step_x = (command[:, :1] - command[:, 2:3] * foot_y) * stance_time
  step_y = (command[:, 1:2] + command[:, 2:3] * foot_x) * stance_time
  foot = middle + torch.stack((step_x * along, step_y * along, swing_reference(phase)), dim=-1)
  target = leg_ik(foot, side).transpose(1, 2).flatten(1)
  return torch.where(moving(command).unsqueeze(1), target, default)
