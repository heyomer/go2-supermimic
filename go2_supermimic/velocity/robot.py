"""Go2 with the motor model of e26: the torque-speed curve of Unitree and the joint dynamics that IIT identified on a real
robot with PACE (https://github.com/iit-DLSLab/sim2real-robot-identification), with a lower calf friction."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg, pd_torque
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from go2_supermimic.robot.go2 import get_spec
from go2_supermimic.velocity import gait
from go2_supermimic.velocity.rewards import SOFT_LIMIT_FACTOR

STIFFNESS = 25.0
DAMPING = 1.5
# Each episode delays the joint targets by 0 or 1 physics step (5 ms).
MAX_DELAY_STEPS = 1
ARMATURE = {"hip": 0.017, "thigh": 0.019, "calf": 0.036}  # [kg m^2]
DRY_FRICTION = {"hip": 0.24, "thigh": 0.22, "calf": 0.45}  # [N m]
VISCOUS_FRICTION = {"hip": 0.22, "thigh": 0.24, "calf": 0.20}  # [N m s/rad]


@dataclass(kw_only=True)
class UnitreeActuatorCfg(IdealPdActuatorCfg):
  """PD control with the torque-speed curve of unitree_actuators.py in unitree_rl_lab, values of the Go2."""

  full_torque_speed: float = 13.5
  """X1, highest speed at full torque [rad/s]."""
  no_load_speed: float = 30.0
  """X2 [rad/s]."""
  driving_torque: float = 20.2
  """Y1, limit when torque and speed have the same direction [N m]."""
  braking_torque: float = 23.4
  """Y2, limit when they have opposite directions [N m]."""

  def build(self, entity, target_ids, target_names) -> UnitreeActuator:
    return UnitreeActuator(self, entity, target_ids, target_names)


def torque_limit(
  torque: torch.Tensor, speed: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, y1: torch.Tensor, y2: torch.Tensor
) -> torch.Tensor:
  full = torch.where(speed * torque > 0, y1, y2)
  falling = full * (1.0 - (speed.abs() - x1) / (x2 - x1))
  return torch.where(speed.abs() < x1, full, falling.clamp_min(0.0))


class UnitreeActuator(IdealPdActuator[UnitreeActuatorCfg]):
  param_names = (
    *IdealPdActuator.param_names, "full_torque_speed", "no_load_speed", "driving_torque", "braking_torque"
  )

  @staticmethod
  def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
    torque = pd_torque(params["stiffness"], params["damping"], cmd)
    limit = torque_limit(torque, cmd.vel, params["full_torque_speed"], params["no_load_speed"],
                         params["driving_torque"], params["braking_torque"])
    return torch.clamp(torque, -limit, limit)

  def initialize(self, mj_model, model, data, device) -> None:
    super().initialize(mj_model, model, data, device)
    for name in ("full_torque_speed", "no_load_speed", "driving_torque", "braking_torque"):
      setattr(self, name, torch.full_like(self.stiffness, getattr(self.cfg, name)))


def _motor(joint: str) -> UnitreeActuatorCfg:
  return UnitreeActuatorCfg(
    target_names_expr=(f".*_{joint}_joint",),
    stiffness=STIFFNESS,
    damping=DAMPING,
    effort_limit=23.4,
    armature=ARMATURE[joint],
    frictionloss=DRY_FRICTION[joint],
    viscous_damping=VISCOUS_FRICTION[joint],
    delay_max_lag=MAX_DELAY_STEPS,
    delay_hold_prob=1.0,  # the delay only changes at a reset, see mdp.sample_delay
  )


FOOT_GEOMS = tuple(f"{leg}_foot_collision" for leg in gait.LEGS)
# The links whose contacts are penalized. As in Isaac Lab, the head counts as two links. The calf has two shapes.
LINK_GEOMS = (
  ("head_collision1",), ("head_collision2",),
  *((f"{leg}_hip_collision",) for leg in gait.LEGS),
  *((f"{leg}_thigh_collision",) for leg in gait.LEGS),
  *((f"{leg}_calf_collision1", f"{leg}_calf_collision2") for leg in gait.LEGS),
)
BASE_GEOM = "base_collision"

_foot, _any = "^[FR][LR]_foot_collision$", r".*_collision\d*"


def get_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.4),
      joint_pos={".*_hip_joint": 0.0, ".*_thigh_joint": 0.72, ".*_calf_joint": -1.40},
      joint_vel={".*": 0.0},
    ),
    # The feet slide but do not resist turning on the spot, like a sphere in PhysX. Their own friction counts, because
    # the ground has 1.0 and Isaac Lab multiplies the two. This contact stiffness is the default of MuJoCo. With it, the
    # trained e26 earns about the same soft_impact here (0.40) as in Isaac Lab (0.41); with 0.01 only 0.13.
    collisions=(CollisionCfg(
      geom_names_expr=(_any,), contype=1, conaffinity=1, solref=(0.02, 1), condim={_foot: 3, _any: 3},
      priority={_foot: 1, ".*": 1}, friction={_any: (1.0,)},
    ),),
    spec_fn=get_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=(_motor("hip"), _motor("thigh"), _motor("calf")), soft_joint_pos_limit_factor=SOFT_LIMIT_FACTOR
    ),
  )
