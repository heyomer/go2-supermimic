"""Commands, observations, randomization, rewards and terminations of the simulated environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_apply

from go2_supermimic.velocity import gait, rewards, state
from go2_supermimic.velocity.robot import MAX_DELAY_STEPS

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

##
# Commands.
##


class VelocityCommand(UniformVelocityCommand):
  """Measures the velocity error at the center of mass of the base, as Isaac Lab does."""

  def _update_metrics(self) -> None:
    data, steps = self.robot.data, self.cfg.resampling_time_range[1] / self._env.step_dt
    error = self.vel_command_b[:, :2] - data.root_com_lin_vel_b[:, :2]
    self.metrics["error_vel_xy"] += error.norm(dim=-1) / steps
    self.metrics["error_vel_yaw"] += (self.vel_command_b[:, 2] - data.root_com_ang_vel_b[:, 2]).abs() / steps


@dataclass(kw_only=True)
class VelocityCommandCfg(UniformVelocityCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> VelocityCommand:
    return VelocityCommand(self, env)


class GaitCommand(CommandTerm):
  """The trot clock. Must be listed after the velocity command that it reads."""

  def __init__(self, cfg: GaitCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._start = torch.tensor(gait.PHASE_OFFSET, device=self.device)
    self.phase = self._start.repeat(self.num_envs, 1)

  @property
  def command(self) -> torch.Tensor:
    return gait.clock(self.phase)

  def _update_metrics(self) -> None:
    pass

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self.phase[env_ids] = self._start

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    velocity = self._env.command_manager.get_command("base_velocity")
    self.phase[ids] = gait.advance_phase(self.phase[ids], velocity[ids])


@dataclass(kw_only=True)
class GaitCommandCfg(CommandTermCfg):
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)  # restarted only on episode reset

  def build(self, env: ManagerBasedRlEnv) -> GaitCommand:
    return GaitCommand(self, env)


##
# Actions.
##


class PolicyJointAction(JointPositionAction):
  """Joint position targets in policy order. mjlab always returns the joints of its motors in the order of the model."""

  def _find_targets(self, cfg):
    return self._entity.find_joints(gait.JOINT_NAMES, preserve_order=True)


@dataclass(kw_only=True)
class PolicyJointActionCfg(JointPositionActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> PolicyJointAction:
    return PolicyJointAction(self, env)


##
# Observations.
##


def base_ang_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.root_com_ang_vel_b


def projected_gravity(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.projected_gravity_b


def joint_pos_rel(env: ManagerBasedRlEnv) -> torch.Tensor:
  data, ids = env.scene["robot"].data, state.joint_ids(env)
  return data.joint_pos[:, ids] - data.default_joint_pos[:, ids]


def joint_vel_rel(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.joint_vel[:, state.joint_ids(env)]


def last_action(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.action_manager.action


def generated_commands(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return env.command_manager.get_command(command_name)


##
# Randomization. Everything that mjlab does not offer in the form that Isaac Lab has.
##


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def add_base_mass(env: ManagerBasedRlEnv, env_ids, mass_range: tuple[float, float]) -> None:
  """Add a mass to the base and scale its inertia with it."""
  ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids.long()
  body = state.base_body(env)
  mass, inertia = (env.sim.get_default_field(name)[body] for name in ("body_mass", "body_inertia"))
  new = mass + torch.empty(len(ids), device=env.device).uniform_(*mass_range)
  env.sim.model.body_mass[ids, body] = new
  env.sim.model.body_inertia[ids, body] = inertia * (new / mass).unsqueeze(-1)


def sample_delay(env: ManagerBasedRlEnv, env_ids) -> None:
  """Delay of the joint targets for the next episode, in physics steps."""
  n = env.num_envs if env_ids is None else len(env_ids)
  lags = torch.randint(0, MAX_DELAY_STEPS + 1, (n,), device=env.device)
  env.scene["robot"].actuators[0].set_lags(lags, env_ids)  # the motors share one delay


class base_wrench:
  """A constant force and torque on the base for a whole episode. They turn with the base, as in Isaac Lab, while MuJoCo
  keeps them in the world frame, so they are written again after every step."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    del cfg
    env.base_wrench = torch.zeros(env.num_envs, 6, device=env.device)

  def __call__(self, env: ManagerBasedRlEnv, env_ids, force_range=None, torque_range=None) -> None:
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    if force_range is not None:
      env.base_wrench[ids, :3] = torch.empty(len(ids), 3, device=env.device).uniform_(*force_range)
      env.base_wrench[ids, 3:] = torch.empty(len(ids), 3, device=env.device).uniform_(*torque_range)
    robot = env.scene["robot"]
    # Straight from qpos, because the orientation of a robot that was just reset is not computed yet.
    quat = robot.data.data.qpos[:, robot.indexing.free_joint_q_adr[3:7]][ids]
    force, torque = (quat_apply(quat, env.base_wrench[ids][:, part]) for part in (slice(0, 3), slice(3, 6)))
    robot.write_external_wrench_to_sim(
      force.unsqueeze(1), torque.unsqueeze(1), env_ids=ids, body_ids=robot.find_bodies("base")[0]
    )


def push(env: ManagerBasedRlEnv, env_ids, velocity: float) -> None:
  """Change the horizontal velocity of the base at once. The world model must not learn from this step."""
  robot = env.scene["robot"]
  vel = robot.data.root_link_vel_w[env_ids].clone()
  vel[:, :2] += torch.empty(len(env_ids), 2, device=env.device).uniform_(-velocity, velocity)
  robot.write_root_link_velocity_to_sim(vel, env_ids=env_ids)
  state.pushed(env)[env_ids] = True


##
# Rewards and terminations.
##


class reward:
  """One term of rewards.compute. The first term of a step computes all of them."""

  _step, _terms = -1, {}

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self._name = cfg.params["name"]

  def __call__(self, env: ManagerBasedRlEnv, name: str) -> torch.Tensor:
    if reward._step != env.common_step_counter or reward._env is not env:
      reward._step, reward._env = env.common_step_counter, env
      reward._terms = rewards.compute(state.read_step(env))
      self._log(env)
    return reward._terms[name]

  @staticmethod
  def _log(env: ManagerBasedRlEnv) -> None:
    sensor = env.scene["contact_forces"]
    recent = sensor.step_age <= rewards.MAX_INTERVAL
    count = recent.sum().clamp_min(1)
    for name, value in (
      ("landing_speed", sensor.landing_speed), ("swing_height", sensor.swing_height),
      ("impact_force", sensor.impact_force), ("tapped_ratio", sensor.tapped),
    ):
      env.extras["log"][f"Diagnostics/{name}"] = (value * recent).sum() / count


def base_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["contact_forces"].base_touching
