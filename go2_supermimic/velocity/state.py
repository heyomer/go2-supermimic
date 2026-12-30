"""What the learner reads from the simulator and what the world model predicts.

Robot state s (34): base height (1), gravity (3), velocity of the base center of mass (3), angular velocity (3), all in the
base frame, joint positions (12) and joint velocities (12), in policy order.

Foot memory m (36): nine values for each foot (FL, FR, RL, RR) that the rewards need from the past, see MEMORY.

Events e (42), measured at the end of a control step: applied torque (12), joint acceleration (12), foot contact in one of
the last three physics steps (4) and links other than the feet that touch something (14).

Context xi (75): the randomized properties of the robot, scaled to about -1 to 1. The policy never sees them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from go2_supermimic.velocity import gait
from go2_supermimic.velocity.rewards import StepResult

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

HEIGHT, GRAVITY, LIN_VEL, ANG_VEL = slice(0, 1), slice(1, 4), slice(4, 7), slice(7, 10)
JOINT_POS, JOINT_VEL = slice(10, 22), slice(22, 34)
STATE_DIM = 34

MEMORY = (
  "contact", "current_air_time", "last_air_time", "current_contact_time", "last_contact_time", "landing_speed",
  "impact_force", "step_age", "tapped",
)
MEMORY_DIM = 4 * len(MEMORY)

TORQUE, JOINT_ACC, RECENT_CONTACT, LINK_CONTACT = slice(0, 12), slice(12, 24), slice(24, 28), slice(28, 42)
EVENT_DIM = 42

# Names, sizes and value ranges of the context. A value in the middle of its range is stored as 0, the ends as -1 and 1.
CONTEXT = (
  ("foot_friction", 4, (0.3, 1.2)),
  ("base_mass", 1, (-1.0, 3.0)),
  ("base_com", 3, (-0.02, 0.02)),
  ("dry_friction", 12, (0.4, 1.6)),
  ("viscous_friction", 12, (0.4, 1.6)),
  ("armature", 12, (0.8, 1.2)),
  ("stiffness", 12, (0.9, 1.1)),
  ("damping", 12, (0.9, 1.1)),
  ("force", 3, (-5.0, 5.0)),
  ("torque", 3, (-5.0, 5.0)),
  ("delay", 1, (0.0, 1.0)),
)
CONTEXT_RANGE = {name: limits for name, _, limits in CONTEXT}
CONTEXT_DIM = sum(size for _, size, _ in CONTEXT)
BASE_COM = (0.021112, 0.0, -0.005366)  # of the robot model [m]
_COM = slice(5, 8)


def base_com(xi: torch.Tensor) -> torch.Tensor:
  return xi.new_tensor(BASE_COM) + xi[:, _COM] * CONTEXT_RANGE["base_com"][1]


def _cached(env: ManagerBasedRlEnv, name: str, make):
  if not hasattr(env, name):
    setattr(env, name, make())
  return getattr(env, name)


def joint_ids(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Joints of the robot model in policy order."""
  return _cached(env, "_policy_joint_ids", lambda: torch.tensor(
    env.scene["robot"].find_joints(gait.JOINT_NAMES, preserve_order=True)[0], device=env.device))


def pushed(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Robots that were pushed at the end of the last step. The learner clears the flags."""
  return _cached(env, "_pushed", lambda: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))


def base_body(env: ManagerBasedRlEnv) -> int:
  robot = env.scene["robot"]
  return int(robot.indexing.body_ids[robot.find_bodies("base")[0][0]])


def read_state(env: ManagerBasedRlEnv) -> torch.Tensor:
  data, ids = env.scene["robot"].data, joint_ids(env)
  return torch.cat((
    data.root_link_pos_w[:, 2:3] - env.scene.env_origins[:, 2:3], data.projected_gravity_b, data.root_com_lin_vel_b,
    data.root_com_ang_vel_b, data.joint_pos[:, ids], data.joint_vel[:, ids],
  ), dim=-1)


def read_memory(env: ManagerBasedRlEnv) -> torch.Tensor:
  sensor = env.scene["contact_forces"]
  values = {name: getattr(sensor, name).float() for name in MEMORY if name != "contact"}
  values["contact"] = (sensor.current_contact_time > 0).float()
  return torch.cat([values[name] for name in MEMORY], dim=-1)


def read_events(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Call before the simulator state is refreshed for the next observation, as the reward terms do: afterwards the
  acceleration is no longer that of the last physics step."""
  data, ids, sensor = env.scene["robot"].data, joint_ids(env), env.scene["contact_forces"]
  return torch.cat((
    data.qfrc_actuator[:, ids], data.joint_acc[:, ids], sensor.feet_recently_touching.float(),
    sensor.links_touching.float(),
  ), dim=-1)


def _joint_field(env: ManagerBasedRlEnv, field: str) -> torch.Tensor:
  """Per-robot joint values of the MuJoCo model relative to the unrandomized model, in policy order."""
  dofs = env.scene["robot"].indexing.joint_v_adr[joint_ids(env)]
  return getattr(env.sim.model, field)[:, dofs] / env.sim.get_default_field(field)[dofs]


def _gains(env: ManagerBasedRlEnv, name: str) -> torch.Tensor:
  robot = env.scene["robot"]
  out = torch.zeros(env.num_envs, 12, device=env.device)
  for motor in robot.actuators:
    out[:, motor.target_ids] = getattr(motor, name) / getattr(motor, f"default_{name}")
  return out[:, joint_ids(env)]


def read_context(env: ManagerBasedRlEnv) -> torch.Tensor:
  robot, model, body = env.scene["robot"], env.sim.model, base_body(env)
  feet = robot.indexing.geom_ids[robot.find_geoms([f"{leg}_foot_collision" for leg in gait.LEGS], preserve_order=True)[0]]
  values = {
    "foot_friction": model.geom_friction[:, feet, 0],
    "base_mass": (model.body_mass[:, body] - env.sim.get_default_field("body_mass")[body]).unsqueeze(-1),
    "base_com": model.body_ipos[:, body] - env.sim.get_default_field("body_ipos")[body],
    "dry_friction": _joint_field(env, "dof_frictionloss"),
    "viscous_friction": _joint_field(env, "dof_damping"),
    "armature": _joint_field(env, "dof_armature"),
    "stiffness": _gains(env, "stiffness"),
    "damping": _gains(env, "damping"),
    "force": env.base_wrench[:, :3],
    "torque": env.base_wrench[:, 3:],
    "delay": robot.actuators[0]._delay_buffer.current_lags.unsqueeze(-1),
  }
  parts = []
  for name, size, (low, high) in CONTEXT:
    value = values[name].float()
    assert value.shape == (env.num_envs, size), (name, value.shape)
    parts.append((value - 0.5 * (low + high)) / (0.5 * (high - low)))
  return torch.cat(parts, dim=-1)


def split_memory(m: torch.Tensor) -> dict[str, torch.Tensor]:
  return dict(zip(MEMORY, m.split(4, dim=-1), strict=True))


def step_result(s, m, events, xi, action, last_action, command, phase) -> StepResult:
  """Everything the rewards need after a control step. s, m and events are the values at its end."""
  feet = split_memory(m)
  return StepResult(
    command=command, phase=phase, action=action, last_action=last_action, lin_vel=s[:, LIN_VEL], ang_vel=s[:, ANG_VEL],
    gravity=s[:, GRAVITY], height=s[:, HEIGHT], joint_pos=s[:, JOINT_POS], joint_vel=s[:, JOINT_VEL],
    joint_acc=events[:, JOINT_ACC], torque=events[:, TORQUE], com=base_com(xi), contact=feet["contact"],
    recent_contact=events[:, RECENT_CONTACT],
    landed=(feet["current_contact_time"] > 0) & (feet["current_contact_time"] < gait.STEP_DT + 1e-3),
    last_air_time=feet["last_air_time"], last_contact_time=feet["last_contact_time"],
    landing_speed=feet["landing_speed"], impact_force=feet["impact_force"], step_age=feet["step_age"],
    tapped=feet["tapped"], undesired_contacts=events[:, LINK_CONTACT].sum(-1),
  )


def read_step(env: ManagerBasedRlEnv) -> StepResult:
  """The step that the simulator just finished. Also keeps its events for the learner."""
  env.step_events = read_events(env)
  manager, commands = env.action_manager, env.command_manager
  return step_result(
    read_state(env), read_memory(env), env.step_events, read_context(env), manager.action, manager.prev_action,
    commands.get_command("base_velocity"), commands.get_term("gait").phase,
  )


def policy_observation(s, command, last_action, phase, noise: bool) -> torch.Tensor:
  """The 53 inputs of the policy, the same terms, scales and noise as in the environment."""
  terms = [
    (s[:, ANG_VEL], 0.2, 0.2),
    (s[:, GRAVITY], 0.05, 1.0),
    (command, 0.0, 1.0),
    (s[:, JOINT_POS] - s.new_tensor(gait.DEFAULT_JOINT_POS), 0.01, 1.0),
    (s[:, JOINT_VEL], 1.5, 0.05),
    (last_action, 0.0, 1.0),
    (gait.clock(phase), 0.01, 1.0),
  ]
  out = []
  for value, half_width, scale in terms:
    if noise and half_width:
      value = value + (2.0 * torch.rand_like(value) - 1.0) * half_width
    out.append(value.clamp(-100.0, 100.0) * scale)
  return torch.cat(out, dim=-1)


class Mirror:
  """Left-right mirror image: left and right legs swap and lateral quantities change sign, as in symmetry.py of
  unitree_rl_lab."""

  def __init__(self, device: str):
    legs = ([1, 0, 3, 2], [1.0] * 4)
    vector, axial = ([0, 1, 2], [1.0, -1.0, 1.0]), ([0, 1, 2], [-1.0, 1.0, -1.0])
    one, hips = ([0], [1.0]), ([1, 0, 3, 2], [-1.0] * 4)
    joints, scales = [hips, legs, legs], [legs] * 3
    self._layouts = {name: self._join(pieces, device) for name, pieces in {
      "state": [one, vector, vector, axial, *joints, *joints],
      "memory": [legs] * len(MEMORY),
      "events": [*joints, *joints, legs, one, one, legs, legs, legs],
      "context": [legs, one, vector, *scales * 5, vector, axial, one],
      "command": [([0, 1, 2], [1.0, -1.0, -1.0])],
      "phase": [legs],
      "action": joints,
      "observation": [axial, vector, ([0, 1, 2], [1.0, -1.0, -1.0]), *joints, *joints, *joints, legs, legs],
    }.items()}

  @staticmethod
  def _join(pieces, device):
    permutation, sign = [], []
    for piece_permutation, piece_sign in pieces:
      permutation += [len(sign) + i for i in piece_permutation]
      sign += piece_sign
    return torch.tensor(permutation, device=device), torch.tensor(sign, device=device)

  def __call__(self, name: str, value: torch.Tensor) -> torch.Tensor:
    permutation, sign = self._layouts[name]
    return value[..., permutation] * sign
