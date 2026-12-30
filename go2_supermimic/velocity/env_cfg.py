"""The e26 environment of unitree_rl_lab (branch gait-iits) on mjlab: flat ground, velocity commands and a trot clock."""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from go2_supermimic.velocity import gait, mdp
from go2_supermimic.velocity.contact import contact_sensor_cfg
from go2_supermimic.velocity.rewards import WEIGHTS
from go2_supermimic.velocity.robot import FOOT_GEOMS, get_robot_cfg
from go2_supermimic.velocity.state import CONTEXT_RANGE

TASK = "Go2-Velocity-E26"
COMMAND_RANGES = {"lin_vel_x": (-1.0, 1.0), "lin_vel_y": (-0.4, 0.4), "ang_vel_z": (-1.0, 1.0)}


def _noise(half_width: float) -> Unoise:
  return Unoise(n_min=-half_width, n_max=half_width)


def e26_env_cfg() -> ManagerBasedRlEnvCfg:
  robot, base = SceneEntityCfg("robot"), SceneEntityCfg("robot", body_names=("base",))
  clip = (-100.0, 100.0)
  obs = ObservationTermCfg
  event = EventTermCfg
  scale = lambda name: {"operation": "scale", "ranges": CONTEXT_RANGE[name], "asset_cfg": robot}  # noqa: E731
  return ManagerBasedRlEnvCfg(
    decimation=4,
    episode_length_s=20.0,
    scene=SceneCfg(
      num_envs=4096,
      env_spacing=2.5,
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": get_robot_cfg()},
      sensors=(contact_sensor_cfg(),),
    ),
    sim=SimulationCfg(
      njmax=300,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20, impratio=10, cone="elliptic"),
    ),
    viewer=ViewerConfig(body_name="base", distance=1.5, elevation=-10.0),
    commands={
      # As in the e26 run, the commands have their full range from the start. The velocity curriculum of the branch had
      # nothing left to raise, so it is not here.
      "base_velocity": mdp.VelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,
        rel_heading_envs=0.0,
        ranges=mdp.VelocityCommandCfg.Ranges(**COMMAND_RANGES),
      ),
      # Reads base_velocity, so it must stay below it.
      "gait": mdp.GaitCommandCfg(),
    },
    actions={
      "joint_pos": mdp.PolicyJointActionCfg(
        entity_name="robot",
        actuator_names=gait.JOINT_NAMES,
        scale=gait.ACTION_SCALE,
        use_default_offset=True,
        clip={".*": clip},
      )
    },
    observations={
      "actor": ObservationGroupCfg(
        concatenate_terms=True,
        enable_corruption=True,
        terms={
          "base_ang_vel": obs(func=mdp.base_ang_vel, scale=0.2, clip=clip, noise=_noise(0.2)),
          "projected_gravity": obs(func=mdp.projected_gravity, clip=clip, noise=_noise(0.05)),
          "velocity_commands": obs(func=mdp.generated_commands, clip=clip, params={"command_name": "base_velocity"}),
          "joint_pos_rel": obs(func=mdp.joint_pos_rel, clip=clip, noise=_noise(0.01)),
          "joint_vel_rel": obs(func=mdp.joint_vel_rel, scale=0.05, clip=clip, noise=_noise(1.5)),
          "last_action": obs(func=mdp.last_action, clip=clip),
          "gait_clock": obs(
            func=mdp.generated_commands, clip=clip, params={"command_name": "gait"}, noise=_noise(0.01)
          ),
        },
      )
    },
    events={
      # startup, each robot keeps its values
      "physics_material": event(
        mode="startup",
        func=envs_mdp.dr.geom_friction,
        params={
          "asset_cfg": SceneEntityCfg("robot", geom_names=(".*_collision.*",)),
          "operation": "abs", "axes": [0], "ranges": CONTEXT_RANGE["foot_friction"],
        },
      ),
      "add_base_mass": event(
        mode="startup", func=mdp.add_base_mass, params={"mass_range": CONTEXT_RANGE["base_mass"]}
      ),
      "base_com": event(
        mode="startup",
        func=envs_mdp.dr.body_com_offset,
        params={"asset_cfg": base, "operation": "add", "ranges": CONTEXT_RANGE["base_com"]},
      ),
      "joint_friction": event(mode="startup", func=envs_mdp.dr.joint_friction, params=scale("dry_friction")),
      "joint_viscous_friction": event(mode="startup", func=envs_mdp.dr.joint_damping, params=scale("viscous_friction")),
      "joint_armature": event(mode="startup", func=envs_mdp.dr.joint_armature, params=scale("armature")),
      # reset
      "actuator_gains": event(
        mode="reset",
        func=envs_mdp.dr.pd_gains,
        params={
          "asset_cfg": robot, "operation": "scale",
          "kp_range": CONTEXT_RANGE["stiffness"], "kd_range": CONTEXT_RANGE["damping"],
        },
      ),
      "actuator_delay": event(mode="reset", func=mdp.sample_delay, params={}),
      "reset_base": event(
        mode="reset",
        func=envs_mdp.reset_root_state_uniform,
        params={
          "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
          "velocity_range": {key: (-0.5, 0.5) for key in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
      ),
      "reset_robot_joints": event(
        mode="reset",
        func=envs_mdp.reset_joints_by_offset,
        params={"position_range": (-0.2, 0.2), "velocity_range": (0.0, 0.0)},
      ),
      # Below reset_base, because it needs the new orientation.
      "base_external_force_torque": event(
        mode="reset",
        func=mdp.base_wrench,
        params={"force_range": CONTEXT_RANGE["force"], "torque_range": CONTEXT_RANGE["torque"]},
      ),
      # interval
      "push_robot": event(mode="interval", func=mdp.push, interval_range_s=(5.0, 10.0), params={"velocity": 0.5}),
      # step
      "turn_wrench_with_base": event(mode="step", func=mdp.base_wrench, params={}),
    },
    rewards={
      name: RewardTermCfg(func=mdp.reward, weight=weight, params={"name": name}) for name, weight in WEIGHTS.items()
    },
    terminations={
      "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
      "base_contact": TerminationTermCfg(func=mdp.base_contact),
      "bad_orientation": TerminationTermCfg(func=envs_mdp.bad_orientation, params={"limit_angle": 0.8}),
    },
  )


assert math.isclose(gait.STEP_DT, 4 * 0.005)
register_mjlab_task(
  task_id=TASK,
  env_cfg=e26_env_cfg(),
  play_env_cfg=e26_env_cfg(),
  rl_cfg=RslRlOnPolicyRunnerCfg(),  # unused: training is SuperMimic (scripts/train_velocity.py)
)
