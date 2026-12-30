"""Write a trained policy in the format of unitree_rl_lab, so its C++ controller (branch gait-iits) and the MuJoCo test run
it like e26: exported/policy.onnx, exported/policy.pt and params/deploy.yaml. Needs no simulator."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import yaml
from torch import nn

from go2_supermimic.velocity import gait

# Joint i of the policy is motor JOINT_IDS_MAP[i] of the robot (FR, FL, RR, RL with hip, thigh, calf).
JOINT_IDS_MAP = [3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8]


def deploy_cfg() -> dict:
  def term(size: int, scale: float = 1.0, **params) -> dict:
    return {"params": params, "clip": [-100.0, 100.0], "scale": [scale] * size, "history_length": 1}

  default = list(gait.DEFAULT_JOINT_POS)
  return {
    "joint_ids_map": JOINT_IDS_MAP,
    "step_dt": gait.STEP_DT,
    "stiffness": [25.0] * 12,
    "damping": [1.5] * 12,
    "default_joint_pos": default,
    "commands": {
      "base_velocity": {
        "ranges": {"lin_vel_x": [-1.0, 1.0], "lin_vel_y": [-0.4, 0.4], "ang_vel_z": [-1.0, 1.0], "heading": None}
      },
      "gait": {
        "step_freq": gait.STEP_FREQ,
        "step_freq_max": gait.STEP_FREQ_MAX,
        "speed_at_max_freq": gait.SPEED_AT_MAX_FREQ,
        "duty_factor": gait.DUTY_FACTOR,
        "phase_offset": list(gait.PHASE_OFFSET),
        "stand_threshold": gait.STAND_THRESHOLD,
      },
    },
    "actions": {
      "JointPositionAction": {
        "clip": [[-100.0, 100.0] for _ in range(12)],
        "joint_names": [".*"],
        "scale": [gait.ACTION_SCALE] * 12,
        "offset": default,
        "joint_ids": None,
      }
    },
    "observations": {
      "base_ang_vel": term(3, 0.2),
      "projected_gravity": term(3),
      "velocity_commands": term(3, command_name="base_velocity"),
      "joint_pos_rel": term(12),
      "joint_vel_rel": term(12, 0.05),
      "last_action": term(12),
      "gait_clock": term(8, command_name="gait"),
    },
  }


def write_deploy_cfg(run_dir: Path) -> None:
  path = Path(run_dir) / "params" / "deploy.yaml"
  path.parent.mkdir(parents=True, exist_ok=True)
  with open(path, "w") as f:
    # The deep copy keeps yaml from writing references for lists that are used twice.
    yaml.safe_dump(copy.deepcopy(deploy_cfg()), f, default_flow_style=None, sort_keys=False)


class _Policy(nn.Module):
  def __init__(self, actor: nn.Module):
    super().__init__()
    self.actor = copy.deepcopy(actor).cpu().eval()

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.actor(obs)


def export_policy(actor: nn.Module, run_dir: Path) -> None:
  folder = Path(run_dir) / "exported"
  folder.mkdir(parents=True, exist_ok=True)
  policy, example = _Policy(actor), torch.zeros(1, 53)
  torch.jit.trace(policy, example).save(str(folder / "policy.pt"))
  torch.onnx.export(
    policy, (example,), str(folder / "policy.onnx"), input_names=["obs"], output_names=["actions"], opset_version=18,
    dynamo=False,
  )
